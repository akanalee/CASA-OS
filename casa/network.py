"""CASA network: constraint encoder, graph encoder, role-based cross-attention and the two-stage decoders."""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from casa.core import TOKEN_DIM


def seg_mean(h, seg, n_seg, counts):
    out = h.new_zeros((n_seg, h.size(1))).index_add_(0, seg, h)
    return out / counts.unsqueeze(1)


class SegNorm(nn.Module):

    def __init__(self, d, eps=1e-05):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, h, seg, n_seg, counts):
        mean = seg_mean(h, seg, n_seg, counts)
        hc = h - mean[seg]
        var = seg_mean(hc * hc, seg, n_seg, counts)
        return hc / torch.sqrt(var[seg] + self.eps) * self.weight + self.bias


class GINLayer(nn.Module):

    def __init__(self, din, d):
        super().__init__()
        self.lin1 = nn.Linear(din, d)
        self.norm1 = SegNorm(d)
        self.lin2 = nn.Linear(d, d)
        self.norm_out = SegNorm(d)
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, h, src, dst, seg, n_seg, counts):
        agg = (
            h.new_zeros(h.shape).index_add_(0, dst, h[src]) if src.numel() else torch.zeros_like(h)
        )
        z = (1.0 + self.eps) * h + agg
        z = self.lin2(F.relu(self.norm1(self.lin1(z), seg, n_seg, counts)))
        return F.relu(self.norm_out(z, seg, n_seg, counts))


class TanhMLP(nn.Module):

    def __init__(self, din, d, dout, layers=3):
        super().__init__()
        dims = [din] + [d] * (layers - 1) + [dout]
        self.lins = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(layers)])

    def forward(self, x):
        for lin in self.lins[:-1]:
            x = torch.tanh(lin(x))
        return self.lins[-1](x)


class CASAPolicy(nn.Module):

    def __init__(self, d=128, gin_layers=3, ct_layers=2, heads=4, input_dim=4):
        super().__init__()
        self.d = d
        self.gin = nn.ModuleList(
            [GINLayer(input_dim if i == 0 else d, d) for i in range(gin_layers)]
        )
        self.tok = nn.Sequential(nn.Linear(TOKEN_DIM, d), nn.ReLU(), nn.Linear(d, d))
        self.ctx = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d, nhead=heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True
                )
                for _ in range(ct_layers)
            ]
        )
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.role_emb = nn.Embedding(5, d)
        self.ln = nn.LayerNorm(d)
        self.op_dec = TanhMLP(2 * d, d, 1, 3)
        self.critic = TanhMLP(2 * d, d, 1, 3)
        self.ins_enc = nn.Sequential(nn.Linear(2, d), nn.Tanh(), nn.Linear(d, d))
        self.ins_dec = TanhMLP(3 * d, d, 1, 3)
        for name, p in self.named_parameters():
            if p.dim() >= 2 and "ctx" not in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif name.endswith("bias") and "ctx" not in name and ("norm" not in name):
                nn.init.zeros_(p)

    def encode_constraints(self, toks):
        out = []
        dev = self.role_emb.weight.device
        nonempty = [t for t in toks if t.size(0) > 0]
        if nonempty:
            ncmax = max((t.size(0) for t in nonempty))
            pad = torch.zeros(len(nonempty), ncmax, TOKEN_DIM, device=dev)
            kpm = torch.ones(len(nonempty), ncmax, dtype=torch.bool, device=dev)
            for i, t in enumerate(nonempty):
                pad[i, : t.size(0)] = t.to(dev)
                kpm[i, : t.size(0)] = False
            c = self.tok(pad)
            for lyr in self.ctx:
                c = lyr(c, src_key_padding_mask=kpm)
            it = iter(range(len(nonempty)))
        for t in toks:
            if t.size(0) == 0:
                out.append(torch.zeros(0, self.d, device=dev))
            else:
                i = next(it)
                out.append(c[i, : t.size(0)])
        return out

    def encode(self, B):
        (x, seg, S, counts) = (B["x"], B["seg"], B["S"], B["counts"])
        (src, dst) = (B["src"], B["dst"])
        h = x
        for lyr in self.gin:
            h = lyr(h, src, dst, seg, S, counts)
        C_list = B.get("C_list")
        if C_list is None:
            C_list = self.encode_constraints(B["toks"])
        role = B["role"]
        if role.size(1) > 0:
            q = self.q(h)
            qe = q @ self.role_emb.weight.t()
            scores = torch.full(role.shape, -1e309, device=h.device)
            for u, n0, n1 in B["node_epoch_slices"]:
                C = C_list[u]
                nc = C.size(0)
                if nc == 0:
                    continue
                kc = self.k(C)
                sc = q[n0:n1] @ kc.t()
                sc = sc + torch.gather(qe[n0:n1], 1, role[n0:n1, :nc])
                scores[n0:n1, :nc] = sc
            scores = scores * self.d ** (-0.5)
            bound = role > 0
            scores = scores.masked_fill(~bound, -1e309)
            unbound = ~bound.any(dim=1)
            scores = scores.masked_fill(unbound.unsqueeze(1), 0.0)
            attn = torch.softmax(scores, dim=1).masked_fill(unbound.unsqueeze(1), 0.0)
            out = torch.zeros_like(h)
            for u, n0, n1 in B["node_epoch_slices"]:
                C = C_list[u]
                nc = C.size(0)
                if nc == 0:
                    continue
                out[n0:n1] = attn[n0:n1, :nc] @ self.v(C)
            onehot = F.one_hot(role, 5).to(attn.dtype)
            w_role = torch.einsum("nc,ncr->nr", attn, onehot)
            out = out + w_role @ self.role_emb.weight
            h = torch.where(unbound.unsqueeze(1), h, self.ln(h + out))
        h_bar = seg_mean(h, seg, S, counts)
        return (h, h_bar)

    def op_logits_value(self, h, h_bar, B):
        (cand, cmask) = (B["cand"], B["cand_mask"])
        ce = h[cand.clamp(min=0)]
        hb = h_bar.unsqueeze(1).expand_as(ce)
        logits = self.op_dec(torch.cat([ce, hb], -1)).squeeze(-1) * 10.0
        logits = logits.masked_fill(~cmask, -1e309)
        cmean = (ce * cmask.unsqueeze(-1)).sum(1) / cmask.sum(1, keepdim=True).clamp(min=1)
        value = self.critic(torch.cat([h_bar, cmean], -1)).squeeze(-1)
        return (logits, value)

    def mch_logits(self, h_sel, mfeat, compat, allowed):
        z = self.ins_enc(mfeat)
        cm = compat.unsqueeze(-1).to(z.dtype)
        zbar = (z * cm).sum(1) / cm.sum(1).clamp(min=1)
        inp = torch.cat([z, zbar.unsqueeze(1).expand_as(z), h_sel.unsqueeze(1).expand_as(z)], -1)
        logits = self.ins_dec(inp).squeeze(-1) * 10.0
        return logits.masked_fill(~allowed, -1e309)


def collate(states, epochs):
    (xs, srcs, dsts, segs, cands) = ([], [], [], [], [])
    (roles, slices, toks, epoch_ix) = ([], [], [], {})
    off = 0
    counts = []
    ncmax = max((epochs[s["epoch"]]["tok"].size(0) for s in states), default=0)
    for i, s in enumerate(states):
        n = s["x"].size(0)
        xs.append(s["x"])
        e = s["edges"].long()
        if e.numel():
            srcs.append(e[0] + off)
            dsts.append(e[1] + off)
        segs.append(torch.full((n,), i, dtype=torch.long))
        cands.append(s["cand"].long() + off)
        counts.append(n)
        ep = epochs[s["epoch"]]
        if s["epoch"] not in epoch_ix:
            epoch_ix[s["epoch"]] = len(toks)
            toks.append(ep["tok"])
        u = epoch_ix[s["epoch"]]
        r = ep["role"]
        if r.size(1) < ncmax:
            r = torch.cat([r, torch.zeros(n, ncmax - r.size(1), dtype=torch.long)], 1)
        roles.append(r)
        if slices and slices[-1][0] == u and (slices[-1][2] == off):
            slices[-1] = (u, slices[-1][1], off + n)
        else:
            slices.append((u, off, off + n))
        off += n
    K = max((c.numel() for c in cands))
    cand = torch.full((len(states), K), -1, dtype=torch.long)
    for i, c in enumerate(cands):
        cand[i, : c.numel()] = c
    return dict(
        x=torch.cat(xs, 0),
        seg=torch.cat(segs),
        S=len(states),
        counts=torch.tensor(counts, dtype=torch.float32),
        src=torch.cat(srcs) if srcs else torch.zeros(0, dtype=torch.long),
        dst=torch.cat(dsts) if dsts else torch.zeros(0, dtype=torch.long),
        cand=cand,
        cand_mask=cand >= 0,
        role=torch.cat(roles, 0) if ncmax > 0 else torch.zeros(off, 0, dtype=torch.long),
        toks=toks,
        node_epoch_slices=slices,
    )


def collate_traj(trs, pieces):
    (xs, segs, srcs, dsts, roles, cands, slices, toks) = ([], [], [], [], [], [], [], [])
    counts = []
    (node_off, step_off) = (0, 0)
    groups = []
    for i, idx in pieces:
        tr = trs[i]
        eo = tr["epoch_of"][idx].long()
        if idx.numel() == 0:
            continue
        cut = torch.nonzero(eo[1:] != eo[:-1]).flatten() + 1
        bounds = [0] + cut.tolist() + [idx.numel()]
        for a, b in zip(bounds[:-1], bounds[1:]):
            groups.append((i, int(eo[a]), idx[a:b]))
    ncmax = max((trs[i]["epochs"][e]["tok"].size(0) for (i, e, _) in groups)) if groups else 0
    kmax = max((trs[i]["epochs"][e]["cand"].size(1) for (i, e, _) in groups)) if groups else 1
    for i, e, sidx in groups:
        tr = trs[i]
        E = tr["epochs"][e]
        p = tr["pos"][sidx].long()
        ne = tr["ne"][sidx].long()
        n_s = p.numel()
        N = E["x"].size(1)
        xs.append(E["x"][p].reshape(-1, E["x"].size(2)))
        segs.append(torch.arange(step_off, step_off + n_s).repeat_interleave(N))
        counts.append(torch.full((n_s,), float(N)))
        ed = E["edges"].long()
        base = node_off + torch.arange(n_s).unsqueeze(1) * N
        if ed.size(1):
            valid = torch.arange(ed.size(1)).unsqueeze(0) < ne.unsqueeze(1)
            srcs.append((ed[0].unsqueeze(0) + base)[valid])
            dsts.append((ed[1].unsqueeze(0) + base)[valid])
        C = E["cand"][p].long()
        cm = C >= 0
        C = torch.where(cm, C + base, torch.full_like(C, -1))
        if C.size(1) < kmax:
            C = torch.cat([C, torch.full((n_s, kmax - C.size(1)), -1, dtype=torch.long)], 1)
        cands.append(C)
        r = E["role"].long()
        if r.size(1) < ncmax:
            r = torch.cat([r, torch.zeros(N, ncmax - r.size(1), dtype=torch.long)], 1)
        roles.append(r.repeat(n_s, 1))
        u = len(toks)
        toks.append(E["tok"])
        slices.append((u, node_off, node_off + n_s * N))
        node_off += n_s * N
        step_off += n_s
    cand = torch.cat(cands, 0)
    return dict(
        x=torch.cat(xs, 0),
        seg=torch.cat(segs),
        S=step_off,
        counts=torch.cat(counts),
        src=torch.cat(srcs) if srcs else torch.zeros(0, dtype=torch.long),
        dst=torch.cat(dsts) if dsts else torch.zeros(0, dtype=torch.long),
        cand=cand,
        cand_mask=cand >= 0,
        role=torch.cat(roles, 0) if ncmax > 0 else torch.zeros(node_off, 0, dtype=torch.long),
        toks=toks,
        node_epoch_slices=slices,
    )


def evaluate_batch(policy, B, actions_op, actions_m, mrows):
    (h, h_bar) = policy.encode(B)
    (logits, value) = policy.op_logits_value(h, h_bar, B)
    logp_all = torch.log_softmax(logits, 1)
    lp_op = logp_all.gather(1, actions_op.unsqueeze(1)).squeeze(1)
    ent_op = -(logp_all.exp() * logp_all.masked_fill(~B["cand_mask"], 0.0)).sum(1)
    sel_nodes = B["cand"].gather(1, actions_op.unsqueeze(1)).squeeze(1)
    (mfeat, compat, allowed) = mrows
    ml = policy.mch_logits(h[sel_nodes], mfeat, compat, allowed)
    lpm_all = torch.log_softmax(ml, 1)
    lp_m = lpm_all.gather(1, actions_m.unsqueeze(1)).squeeze(1)
    ent_m = -(lpm_all.exp() * lpm_all.masked_fill(~allowed, 0.0)).sum(1)
    return dict(value=value, lp_op=lp_op, ent_op=ent_op, lp_m=lp_m, ent_m=ent_m)


def to_device(B, dev):
    if dev is None:
        return B
    for k in ("x", "seg", "counts", "src", "dst", "cand", "cand_mask", "role"):
        B[k] = B[k].to(dev, non_blocking=True)
    B["toks"] = [t.to(dev) for t in B["toks"]]
    return B
