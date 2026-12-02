"""Schedule construction by CASA for a candidate release, under the feasibility layer."""

from __future__ import annotations
import math
import os
import torch
from casa import core as V

ABLATION_FIXED_TAU = float(os.environ.get("CASA_ABLATION_FIXED_TAU") or 0.0)
ABLATION_NO_CONSTRAINT = os.environ.get("CASA_ABLATION_NO_CONSTRAINT") == "1"
ABLATION_NO_FEASIBILITY = os.environ.get("CASA_ABLATION_NO_FEASIBILITY") == "1"


def rollback_unstarted(env):
    g = env.graph
    t = float(env.current_time)
    (prev_ends, touched) = ({}, set())
    for op in g.operations.values():
        if op.is_scheduled and (not op.is_completed) and (op.scheduled_start > t + 0.0001):
            prev_ends[op.id] = float(op.scheduled_end)
            if op.scheduled_machine:
                touched.add(op.scheduled_machine)
            op.is_scheduled = False
            op.scheduled_machine = None
            op.scheduled_start = 0.0
            op.scheduled_end = 0.0
            g.scheduled_ops.discard(op.id)
    for m_id in touched:
        mach = g.machines[m_id]
        ends = [
            o.scheduled_end
            for o in g.operations.values()
            if o.scheduled_machine == m_id and o.is_scheduled and (not o.is_completed)
        ]
        mach.available_time = max([t] + ends)
    g._update_eligible_ops()
    return prev_ends


def place(env, op, m, start, end):
    g = env.graph
    op.is_scheduled = True
    op.scheduled_machine = m
    op.scheduled_start = float(start)
    op.scheduled_end = float(end)
    mach = g.machines[m]
    mach.available_time = max(float(mach.available_time), float(end))
    mach.queue.append(op.id)
    g.scheduled_ops.add(op.id)
    g.current_time = max(g.current_time, end)
    g.makespan = max(g.makespan, end)


class ScheduleBuilder:

    def __init__(self, env, sequence, tmax_list):
        self.env = env
        self.tmax = [(c[0], c[1], float(c[2])) for c in tmax_list]
        self.pairs = V.resolve_pairs(sequence, self.tmax)
        self.windows = []
        self.refresh_machines()

    def refresh_machines(self):
        self.mids = [m.id for m in self.env.machines]
        assert self.mids == sorted(self.mids), "instrument list must be sorted"
        self.midx = {m: i for (i, m) in enumerate(self.mids)}

    def set_windows(self, windows):
        self.windows = [
            dict(resource=w["resource"], a=float(w["a"]), b=float(w["b"])) for w in windows or []
        ]

    def _job_end(self, chain, t_k, prev_ends):
        prev = max(t_k, float(getattr(chain[0], "arrival_time", 0.0)))
        for op in chain:
            if op.is_completed or op.is_scheduled:
                prev = float(op.scheduled_end)
            else:
                lb = max(prev, t_k) + min(op.processing_times.values())
                oe = prev_ends.get(op.id) if prev_ends else None
                prev = max(oe, lb) if oe is not None else lb
        return prev

    def construct(self, policy, greedy, deadlock_guard, recorder=None, prev_ends=None, epoch_id=0):
        env = self.env
        g = env.graph
        ops = g.operations
        t_k = float(env.current_time)
        tau = V.tau_k(env)
        tau_in = ABLATION_FIXED_TAU or tau
        cap = V.class_capacity(env)
        timing = V.Timing(env, self.pairs, self.windows)
        op_list = sorted(
            (oid for (oid, op) in ops.items() if not op.is_completed),
            key=lambda oid: (ops[oid].job_id, ops[oid].op_index),
        )
        if not op_list:
            return dict(
                success=True,
                schedule=[],
                constructed=[],
                makespan=t_k,
                forced=0,
                reasons=[],
                tau=tau,
            )
        nidx = {oid: i for (i, oid) in enumerate(op_list)}
        N = len(op_list)
        (es, ed) = ([], [])
        for oid in op_list:
            for p in ops[oid].predecessors:
                if p in nidx:
                    es += [nidx[p], nidx[oid]]
                    ed += [nidx[oid], nidx[p]]
        prec = (es, ed)
        (arcs_s, arcs_d) = ([], [])
        last_on = {}
        running = sorted(
            (ops[oid] for oid in op_list if ops[oid].is_scheduled),
            key=lambda o: (o.scheduled_start, o.id),
        )
        for o in running:
            j = nidx[o.id]
            if o.scheduled_machine in last_on:
                i = last_on[o.scheduled_machine]
                arcs_s += [i, j]
                arcs_d += [j, i]
            last_on[o.scheduled_machine] = j
        (rows, kinds) = V.epoch_tokens(self.tmax, self.windows, tau_in, t_k)
        if ABLATION_NO_CONSTRAINT:
            (rows, kinds) = ([], [])
        tok = torch.tensor(rows, dtype=torch.float32).reshape(-1, V.TOKEN_DIM)
        role = torch.tensor(V.role_rows(op_list, ops, self.pairs, kinds), dtype=torch.long).reshape(
            N, len(kinds)
        )
        epoch = dict(tok=tok, role=role)
        C_cache = None
        chains = {}
        for op in ops.values():
            chains.setdefault(op.job_id, []).append(op)
        for c in chains.values():
            c.sort(key=lambda o: o.op_index)
        cls_of = {oid: tuple(sorted(ops[oid].processing_times)) for oid in op_list}
        classes = set(cls_of.values())
        md = env.machines_dict
        pmin = {oid: min(ops[oid].processing_times.values()) for oid in op_list}
        ncomp = {oid: len(ops[oid].processing_times) for oid in op_list}
        eligible = set(
            (
                oid
                for oid in op_list
                if not ops[oid].is_scheduled
                and all((ops[p].is_scheduled or ops[p].is_completed for p in ops[oid].predecessors))
            )
        )
        work_jobs = sorted(set((ops[oid].job_id for oid in op_list)))
        job_end = (
            {j: self._job_end(chains[j], t_k, prev_ends) for j in work_jobs}
            if recorder is not None
            else None
        )
        c_now = max(job_end.values()) if job_end else 0.0
        (schedule, constructed, forced, n) = ([], [], 0, 0)
        cap_steps = 4 * N + 16
        external = hasattr(policy, "act_operation")
        if external:
            policy.begin(env)
        while eligible:
            n += 1
            if n > cap_steps:
                return dict(
                    success=False,
                    schedule=schedule,
                    constructed=constructed,
                    makespan=math.inf,
                    forced=forced,
                    reasons=[("stall",)],
                    tau=tau,
                )
            if timing.interval:
                cmin = {c: min((timing.free(m, t_k, 0.0) for m in c)) for c in classes}
            else:
                cmin = {c: min((float(md[m].available_time) for m in c)) for c in classes}
            est_end = {}
            x = []
            for oid in op_list:
                op = ops[oid]
                if op.is_scheduled:
                    s = float(op.scheduled_start)
                    p = float(op.processing_times[op.scheduled_machine])
                    x.append([1.0, (s - t_k) / tau_in, p / tau_in, ncomp[oid] / cap])
                    est_end[oid] = float(op.scheduled_end)
                    continue
                cp = float(getattr(op, "arrival_time", 0.0))
                for pid in op.predecessors:
                    q = ops[pid]
                    cp = max(
                        cp,
                        (
                            float(q.scheduled_end)
                            if q.is_scheduled or q.is_completed
                            else est_end[pid]
                        ),
                    )
                te = max(cp, t_k, cmin[cls_of[oid]])
                est_end[oid] = te + pmin[oid]
                x.append([0.0, (te - t_k) / tau_in, pmin[oid] / tau_in, ncomp[oid] / cap])
            xt = torch.tensor(x, dtype=torch.float32)
            src = torch.tensor(prec[0] + arcs_s, dtype=torch.long)
            dst = torch.tensor(prec[1] + arcs_d, dtype=torch.long)
            cand_ids = sorted(eligible, key=lambda oid: nidx[oid])
            cand = torch.tensor([nidx[o] for o in cand_ids], dtype=torch.long)
            st = dict(x=xt, edges=torch.stack([src, dst]), cand=cand, epoch=epoch_id)
            if external:
                (k, lp_op, h_sel) = (policy.act_operation(env, cand_ids), 0.0, None)
            else:
                (k, lp_op, h_sel, C_cache) = policy_act_op(
                    policy, st, epoch, greedy, C_cache
                )
            op = ops[cand_ids[k]]
            M = len(self.mids)
            mfeat = torch.zeros(M, 2)
            compat = torch.zeros(M, dtype=torch.bool)
            allowed = torch.zeros(M, dtype=torch.bool)
            offers = {}
            for m, p in op.processing_times.items():
                if m not in self.midx:
                    continue
                if ABLATION_NO_FEASIBILITY:
                    (ok, s, exc) = (True, timing.base_start(op, m), [])
                else:
                    (ok, s, exc) = timing.offer(op, m)
                i = self.midx[m]
                offers[m] = (ok, s, exc)
                compat[i] = True
                allowed[i] = ok
                mfeat[i, 0] = (s - t_k) / tau_in
                mfeat[i, 1] = p / tau_in
            is_forced = not bool(allowed.any())
            if is_forced:
                if not deadlock_guard:
                    return dict(
                        success=False,
                        schedule=schedule,
                        constructed=constructed,
                        makespan=math.inf,
                        forced=forced + 1,
                        reasons=[("screened_out", op.id)],
                        tau=tau,
                    )
                allowed = compat.clone()
                forced += 1
            if external:
                (j_m, lp_m) = (policy.act_instrument(env, op, self.mids, allowed), 0.0)
            else:
                (j_m, lp_m) = policy_act_m(policy, h_sel, mfeat, compat, allowed, greedy)
            m = self.mids[j_m]
            (ok, s, exc) = offers[m]
            e = s + op.processing_times[m]
            place(env, op, m, s, e)
            timing.note(m, s, e)
            schedule.append((s, op.id, m, e))
            constructed.append(op.id)
            eligible.discard(op.id)
            for sid in op.successors:
                if (
                    sid in nidx
                    and (not ops[sid].is_scheduled)
                    and all(
                        (ops[p].is_scheduled or ops[p].is_completed for p in ops[sid].predecessors)
                    )
                ):
                    eligible.add(sid)
            j = nidx[op.id]
            if m in last_on:
                i = last_on[m]
                arcs_s += [i, j]
                arcs_d += [j, i]
            last_on[m] = j
            if recorder is not None:
                rs = tau
                job_end[op.job_id] = self._job_end(chains[op.job_id], t_k, prev_ends)
                c_new = max(job_end.values())
                r = (c_now - c_new) / rs
                c_now = c_new
                if is_forced:
                    if exc:
                        r -= 1.0 * sum((max(0.1, max(0.0, psi) / rs) for (_, psi) in exc))
                    else:
                        r -= 1.0 * 0.1
                recorder.add(
                    st=st,
                    epoch=epoch,
                    k=k,
                    m=j_m,
                    lp_op=lp_op,
                    lp_m=lp_m,
                    mfeat=mfeat,
                    compat=compat,
                    allowed=allowed,
                    reward=r,
                    forced=is_forced,
                    tau=tau,
                )
        g._update_eligible_ops()
        if ABLATION_NO_FEASIBILITY:
            (ok, reasons) = (True, [])
        else:
            (ok, reasons) = V.verify_construction(env, self.pairs, self.windows, constructed, t_k)
        mk = max(
            [float(o.scheduled_end) for o in ops.values() if o.is_scheduled or o.is_completed]
            + [t_k]
        )
        return dict(
            success=ok,
            schedule=schedule,
            constructed=constructed,
            makespan=mk,
            forced=forced,
            reasons=reasons,
            tau=tau,
        )


def policy_act_op(policy, st, epoch, greedy, C_cache=None):
    from casa.network import collate

    with torch.no_grad():
        B = collate([st], {st["epoch"]: epoch})
        if C_cache is None:
            C_cache = policy.encode_constraints(B["toks"])
        B["C_list"] = C_cache
        (h, h_bar) = policy.encode(B)
        (logits, _) = policy.op_logits_value(h, h_bar, B)
        lg = logits[0]
        if greedy:
            k = int(torch.argmax(lg).item())
        else:
            k = int(torch.distributions.Categorical(logits=lg).sample().item())
        lp = float(torch.log_softmax(lg, 0)[k].item())
        h_sel = h[B["cand"][0, k]]
    return (k, lp, h_sel, C_cache)


def policy_act_m(policy, h_sel, mfeat, compat, allowed, greedy):
    with torch.no_grad():
        lg = policy.mch_logits(
            h_sel.unsqueeze(0), mfeat.unsqueeze(0), compat.unsqueeze(0), allowed.unsqueeze(0)
        )[0]
        if greedy:
            j = int(torch.argmax(lg).item())
        else:
            j = int(torch.distributions.Categorical(logits=lg).sample().item())
        lp = float(torch.log_softmax(lg, 0)[j].item())
    return (j, lp)
