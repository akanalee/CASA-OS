"""Proximal policy optimization of CASA."""

from __future__ import annotations
import torch
import torch.nn.functional as F
from casa.network import CASAPolicy
from casa.network import collate_traj
from casa.network import evaluate_batch
from casa.network import to_device


class Recorder:

    def __init__(self):
        self.epochs = {}
        self.steps = []

    def add(self, st, epoch, k, m, lp_op, lp_m, mfeat, compat, allowed, reward, forced, tau):
        eid = st["epoch"]
        e = self.epochs.get(eid)
        if e is None:
            self.epochs[eid] = e = dict(
                tok=epoch["tok"], role=epoch["role"], edges=st["edges"], xs=[], cands=[]
            )
        elif st["edges"].size(1) > e["edges"].size(1):
            e["edges"] = st["edges"]
        e["xs"].append(st["x"])
        e["cands"].append(st["cand"])
        self.steps.append(
            (
                eid,
                len(e["xs"]) - 1,
                int(st["edges"].size(1)),
                k,
                m,
                lp_op,
                lp_m,
                mfeat,
                compat,
                allowed,
                reward,
                forced,
                tau,
            )
        )

    def __len__(self):
        return len(self.steps)

    def pack(self):
        ep = {}
        for eid, e in self.epochs.items():
            K = max((c.numel() for c in e["cands"]))
            cand = torch.full((len(e["cands"]), K), -1, dtype=torch.int32)
            for i, c in enumerate(e["cands"]):
                cand[i, : c.numel()] = c.to(torch.int32)
            N = e["xs"][0].size(0)
            ed = e["edges"].to(torch.int16 if N < 32000 else torch.int32)
            ep[eid] = dict(
                tok=e["tok"],
                role=e["role"].to(torch.int8),
                edges=ed,
                x=torch.stack(e["xs"]),
                cand=cand,
            )
        s = self.steps
        return dict(
            epochs=ep,
            epoch_of=torch.tensor([t[0] for t in s], dtype=torch.int32),
            pos=torch.tensor([t[1] for t in s], dtype=torch.int32),
            ne=torch.tensor([t[2] for t in s], dtype=torch.int32),
            k=torch.tensor([t[3] for t in s], dtype=torch.long),
            m=torch.tensor([t[4] for t in s], dtype=torch.long),
            lp_op=torch.tensor([t[5] for t in s], dtype=torch.float32),
            lp_m=torch.tensor([t[6] for t in s], dtype=torch.float32),
            mfeat=torch.stack([t[7] for t in s]),
            compat=torch.stack([t[8] for t in s]),
            allowed=torch.stack([t[9] for t in s]),
            reward=torch.tensor([t[10] for t in s], dtype=torch.float32),
            forced=torch.tensor([t[11] for t in s], dtype=torch.bool),
            tau=torch.tensor([t[12] for t in s], dtype=torch.float32),
        )


def discounted_returns(reward, gamma, epoch_of=None):
    out = torch.zeros_like(reward)
    acc = 0.0
    last = None
    for i in range(reward.numel() - 1, -1, -1):
        if epoch_of is not None:
            e = int(epoch_of[i])
            if e != last:
                (acc, last) = (0.0, e)
        acc = float(reward[i]) + gamma * acc
        out[i] = acc
    return out


def _forward(policy, trs, pieces, device=None):
    B = to_device(collate_traj(trs, pieces), device)
    sel = lambda key: torch.cat([trs[i][key][idx] for (i, idx) in pieces])
    dev = lambda t: t.to(device) if device is not None else t
    (a_op, a_m) = (dev(sel("k")), dev(sel("m")))
    mmax = max((trs[i]["compat"].size(1) for (i, _) in pieces))

    def selpad(key, fill):
        out = []
        for i, idx in pieces:
            t = trs[i][key][idx]
            if t.size(1) < mmax:
                pad = torch.full(
                    (t.size(0), mmax - t.size(1)) + tuple(t.shape[2:]), fill, dtype=t.dtype
                )
                t = torch.cat([t, pad], 1)
            out.append(t)
        return torch.cat(out)

    mrows = (dev(selpad("mfeat", 0.0)), dev(selpad("compat", False)), dev(selpad("allowed", False)))
    return evaluate_batch(policy, B, a_op, a_m, mrows)


def values_on(policy, tr, chunk=256, device=None):
    n = tr["k"].numel()
    out = []
    with torch.no_grad():
        for c0 in range(0, n, chunk):
            idx = torch.arange(c0, min(n, c0 + chunk))
            out.append(_forward(policy, [tr], [(0, idx)], device)["value"].float().cpu())
    return torch.cat(out)


def advantages(values, target):
    adv = [t - v for (t, v) in zip(target, values)]
    cat = torch.cat(adv)
    (mu, sd) = (cat.mean(), cat.std() + 1e-08)
    return [(a - mu) / sd for a in adv]


def _loss_on(policy, trs, pieces, adv, target, ntot, eps_clip, vcoef, ecoef, device=None):
    sel = lambda key: torch.cat([trs[i][key][idx] for (i, idx) in pieces])
    dev = lambda t: t.to(device) if device is not None else t
    out = _forward(policy, trs, pieces, device)
    a = dev(torch.cat([adv[i][idx] for (i, idx) in pieces]))
    tgt = dev(torch.cat([target[i][idx] for (i, idx) in pieces]))
    (old_op, old_m) = (dev(sel("lp_op")), dev(sel("lp_m")))
    ratio = torch.exp(out["lp_op"] + out["lp_m"] - old_op - old_m)
    surr = -torch.min(ratio * a, torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * a)
    vloss = F.smooth_l1_loss(out["value"], tgt, reduction="none")
    ent = out["ent_op"] + out["ent_m"]
    loss = (surr.sum() + vcoef * vloss.sum() - ecoef * ent.sum()) / ntot
    loss.backward()
    kl = (old_op + old_m - (out["lp_op"] + out["lp_m"]).detach()).sum()
    return torch.stack(
        [
            surr.detach().sum(),
            vloss.detach().sum(),
            ent.detach().sum(),
            kl,
            torch.tensor(float(a.numel()), device=a.device),
        ]
    )


def grad_on_steps(policy, tr, idx, adv, target, ntot, eps_clip, vcoef, ecoef, chunk=256):
    tot = torch.zeros(5)
    for c0 in range(0, idx.numel(), chunk):
        tot = tot + _loss_on(
            policy, [tr], [(0, idx[c0 : c0 + chunk])], [adv], [target], ntot, eps_clip, vcoef, ecoef
        )
    return tuple((float(v) for v in tot))


def update_local(ppo, trs, target, device, node_budget=200000, block=64):
    import random as _r
    import numpy as _np

    units = []
    for i in range(len(trs)):
        n = target[i].numel()
        for c0 in range(0, n, block):
            units.append((i, c0, min(n, c0 + block)))
    n_steps = sum((target[i].numel() for i in range(len(trs))))
    sums_t = torch.zeros(5, device=device)
    (n_ep, kl_last) = (0, 0.0)
    for ep in range(ppo.k_epochs):
        adv = advantages([values_on(ppo.policy, tr, device=device) for tr in trs], target)
        _r.shuffle(units)
        kl_before = float(sums_t[3])
        for mb in _np.array_split(_np.arange(len(units)), ppo.minibatches):
            sel = sorted((units[q] for q in mb), key=lambda u: (u[0], u[1]))
            ntot = sum((c1 - c0 for (_, c0, c1) in sel))
            ppo.opt.zero_grad(set_to_none=True)
            (group, nodes) = ([], 0)
            for i, c0, c1 in sel:
                idx = torch.arange(c0, c1)
                eo = trs[i]["epoch_of"][c0:c1].tolist()
                nn_ = sum((trs[i]["epochs"][int(e)]["x"].size(1) for e in eo))
                if group and nodes + nn_ > node_budget:
                    sums_t += _loss_on(
                        ppo.policy,
                        trs,
                        group,
                        adv,
                        target,
                        ntot,
                        ppo.eps_clip,
                        ppo.vcoef,
                        ppo.ecoef,
                        device,
                    )
                    (group, nodes) = ([], 0)
                if group and group[-1][0] == i and (int(group[-1][1][-1]) == c0 - 1):
                    group[-1] = (i, torch.cat([group[-1][1], idx]))
                else:
                    group.append((i, idx))
                nodes += nn_
            if group:
                sums_t += _loss_on(
                    ppo.policy,
                    trs,
                    group,
                    adv,
                    target,
                    ntot,
                    ppo.eps_clip,
                    ppo.vcoef,
                    ppo.ecoef,
                    device,
                )
            torch.nn.utils.clip_grad_norm_(ppo.policy.parameters(), max_norm=1.0)
            ppo.opt.step()
        n_ep += 1
        kl_last = (float(sums_t[3]) - kl_before) / max(1, n_steps)
        if abs(kl_last) > ppo.target_kl:
            break
    return (sums_t.cpu().numpy().astype(float), n_ep, kl_last)


def flat_grad(policy):
    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
            for p in policy.parameters()
        ]
    )


def set_flat_grad(policy, vec):
    i = 0
    for p in policy.parameters():
        n = p.numel()
        p.grad = vec[i : i + n].view_as(p).clone()
        i += n


class PPO:

    def __init__(
        self,
        lr=0.0001,
        k_epochs=3,
        eps_clip=0.2,
        gamma=0.99,
        vcoef=0.5,
        ecoef=0.001,
        decay_step=50,
        decay_ratio=0.95,
        minibatches=4,
        target_kl=0.08,
    ):
        self.policy = CASAPolicy()
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.sched = torch.optim.lr_scheduler.StepLR(
            self.opt, step_size=decay_step, gamma=decay_ratio
        )
        (self.k_epochs, self.eps_clip, self.gamma) = (k_epochs, eps_clip, gamma)
        (self.vcoef, self.ecoef) = (vcoef, ecoef)
        (self.minibatches, self.target_kl) = (minibatches, target_kl)
        (self.ret_std, self.ret_alpha) = (1.0, 0.05)
        self.hparams = dict(
            lr=lr,
            k_epochs=k_epochs,
            eps_clip=eps_clip,
            gamma=gamma,
            vcoef=vcoef,
            ecoef=ecoef,
            decay_step=decay_step,
            decay_ratio=decay_ratio,
            minibatches=minibatches,
            target_kl=target_kl,
        )

    def save(self, path, extra=None):
        torch.save(
            dict(policy=self.policy.state_dict(), hparams=self.hparams, extra=extra or {}), path
        )

    def lr(self):
        return self.opt.param_groups[0]["lr"]
