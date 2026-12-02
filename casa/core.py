"""Constraint representation and feasibility layer of CASA."""

from __future__ import annotations
import bisect
import math
from typing import Dict
from typing import List
from typing import Tuple

EPS = 1e-06
(ROLE_NONE, ROLE_FROM, ROLE_TO, ROLE_INTERIOR, ROLE_RESOURCE) = (0, 1, 2, 3, 4)
TOKEN_DIM = 7


def resolve_pairs(sequence: List[str], tmax_constraints) -> List[Tuple[int, int, float, int]]:
    out = []
    for ci, c in enumerate(tmax_constraints):
        (fs, ts, T) = (
            (c[0], c[1], float(c[2]))
            if not isinstance(c, dict)
            else (c["from_step"], c["to_step"], float(c["max_waiting_time"]))
        )
        pairs = []
        for b, s in enumerate(sequence):
            if s == ts:
                prev = [a for a in range(b) if sequence[a] == fs]
                if prev:
                    pairs.append((prev[-1], b))
        if len(pairs) != 1:
            raise ValueError(
                "constraint %s->%s binds %d operation pairs in %s; exactly one is required"
                % (fs, ts, len(pairs), sequence)
            )
        out.append((pairs[0][0], pairs[0][1], T, ci))
    return out


def anchor_end(op) -> float:
    e = float(op.scheduled_end)
    if op.is_completed:
        e += float(getattr(op, "_iv_anchor_shift", 0.0) or 0.0)
    return e


def windows_by_machine(windows) -> Dict[str, List[Tuple[float, float]]]:
    d: Dict[str, List[Tuple[float, float]]] = {}
    for w in windows or ():
        d.setdefault(w["resource"], []).append((float(w["a"]), float(w["b"])))
    for k in d:
        d[k].sort()
    return d


def defer(wins: List[Tuple[float, float]], start: float, proc: float) -> float:
    if not wins:
        return start
    for _ in range(32):
        moved = False
        for a, b in wins:
            if start < b - EPS and start + proc > a + EPS:
                (start, moved) = (b, True)
        if not moved:
            return start
    return start


class Timing:

    def __init__(self, env, pairs, windows):
        self.env = env
        self.pairs = pairs
        self.wins = windows_by_machine(windows)
        self.t_k = float(env.current_time)
        g = env.graph
        self.ops = g.operations
        jobs: Dict[str, List] = {}
        for op in g.operations.values():
            jobs.setdefault(op.job_id, []).append(op)
        for v in jobs.values():
            v.sort(key=lambda o: o.op_index)
        self.jobs = jobs
        self.md = env.machines_dict
        self.interval = bool(getattr(env, "_interval_occupancy", False))
        self.book: Dict[str, List[Tuple[float, float]]] = {}
        if self.interval:
            for op in g.operations.values():
                if op.is_scheduled and (not op.is_completed) and op.scheduled_machine:
                    self.book.setdefault(op.scheduled_machine, []).append(
                        (float(op.scheduled_start), float(op.scheduled_end))
                    )
            for v in self.book.values():
                v.sort()
        self.pairs_by_b = {}
        for a, b, T, ci in pairs:
            self.pairs_by_b.setdefault(b, []).append((a, T, ci))

    def m_avail(self, m: str) -> float:
        return float(self.md[m].available_time)

    def free(self, m: str, floor: float, p: float) -> float:
        t = float(floor)
        bk = self.book.get(m, ())
        wm = self.wins.get(m)
        for _ in range(4 * len(bk) + 16):
            t = defer(wm, t, p)
            clash = None
            for s, e in bk:
                if s >= t + p - EPS:
                    break
                if t < e - EPS and t + p > s + EPS:
                    clash = e
                    break
            if clash is None:
                return t
            t = clash
        return t

    def note(self, m: str, s: float, e: float) -> None:
        if self.interval:
            bisect.insort(self.book.setdefault(m, []), (float(s), float(e)))

    def _pred_end(self, op) -> float:
        pe = float(getattr(op, "arrival_time", 0.0))
        for p in op.predecessors:
            q = self.ops[p]
            if q.is_scheduled or q.is_completed:
                pe = max(pe, float(q.scheduled_end))
        return pe

    def base_start(self, op, m: str) -> float:
        p = op.processing_times[m]
        if self.interval:
            return self.free(m, max(self._pred_end(op), self.t_k), p)
        s = max(self._pred_end(op), self.m_avail(m), self.t_k)
        return defer(self.wins.get(m), s, p)

    def _down_earliest(self, op, x: float) -> Tuple[float, float]:
        (bs, bc) = (math.inf, math.inf)
        for m, p in op.processing_times.items():
            mo = self.md.get(m)
            if mo is None:
                continue
            if self.interval:
                s = self.free(m, max(x, self.t_k), p)
            else:
                s = defer(self.wins.get(m), max(x, float(mo.available_time), self.t_k), p)
            if s < bs:
                bs = s
            if s + p < bc:
                bc = s + p
        return (bs, bc)

    def offer(self, op, m: str):
        chain = self.jobs[op.job_id]
        pos = op.op_index
        n = len(chain)
        assert chain[pos] is op, "operation positions of %s are not contiguous" % op.job_id
        p0 = op.processing_times[m]
        s0 = self.base_start(op, m)
        wm = self.wins.get(m)
        fixed = []
        for a, b, T, ci in self.pairs:
            if a < pos <= b:
                ua = chain[a]
                fixed.append((b, anchor_end(ua) + T, ci))
        internal = [(a, b, T, ci) for (a, b, T, ci) in self.pairs if a >= pos]
        L = {}
        S = [0.0] * n
        C = [0.0] * n
        converged = False
        for _ in range(64):
            if self.interval:
                s = self.free(m, max(s0, L.get(pos, -math.inf)), p0)
            else:
                s = defer(wm, max(s0, L.get(pos, -math.inf)), p0)
            (S[pos], C[pos]) = (s, s + p0)
            for j in range(pos + 1, n):
                x = max(C[j - 1], L.get(j, -math.inf))
                (S[j], C[j]) = self._down_earliest(chain[j], x)
            raised = False
            for a, b, T, ci in internal:
                gap = S[b] - (C[a] + T)
                if gap > EPS:
                    L[a] = max(L.get(a, -math.inf), S[a] + gap)
                    raised = True
            if not raised:
                converged = True
                break
        excess = [(ci, S[b] - D) for (b, D, ci) in fixed if S[b] > D + EPS]
        feasible = converged and (not excess)
        return (feasible, S[pos], excess)


def tau_k(env) -> float:
    g = env.graph
    t = float(env.current_time)
    job_sum: Dict[str, float] = {}
    job_done: Dict[str, bool] = {}
    cls_load: Dict[frozenset, float] = {}
    for op in g.operations.values():
        pm = min(op.processing_times.values())
        job_sum[op.job_id] = job_sum.get(op.job_id, 0.0) + pm
        job_done[op.job_id] = job_done.get(op.job_id, True) and bool(op.is_completed)
        started = op.is_completed or (op.is_scheduled and op.scheduled_start <= t + EPS)
        if not started:
            key = frozenset(op.processing_times)
            cls_load[key] = cls_load.get(key, 0.0) + pm
    first = max((v for (j, v) in job_sum.items() if not job_done[j]), default=0.0)
    second = max((v / len(k) for (k, v) in cls_load.items()), default=0.0)
    return max(first, second, 1e-06)


def class_capacity(env) -> int:
    best = 1
    for op in env.graph.operations.values():
        if not op.is_completed:
            best = max(best, len(op.processing_times))
    return best


def epoch_tokens(tmax_list, windows, tau: float, t_k: float):
    (rows, kinds) = ([], [])
    for ci, c in enumerate(tmax_list):
        T = float(c[2])
        rows.append([1.0, 0.0, 1.0, 0.0, min(T / tau, 2.0), 0.0, 0.0])
        kinds.append(("int", ci))
    for w in windows or ():
        (a, b) = (float(w["a"]), float(w["b"]))
        if b <= t_k + EPS:
            continue
        a2 = max(a, t_k)
        rows.append([0.0, 1.0, 0.0, 1.0, 0.0, min((a2 - t_k) / tau, 2.0), min((b - a2) / tau, 2.0)])
        kinds.append(("unav", w["resource"]))
    return (rows, kinds)


def role_rows(op_list, ops, pairs, kinds):
    pair_of = {ci: (a, b) for (a, b, T, ci) in pairs}
    out = []
    for oid in op_list:
        op = ops[oid]
        j = op.op_index
        row = []
        for kind, key in kinds:
            if kind == "int":
                (a, b) = pair_of[key]
                row.append(
                    ROLE_FROM
                    if j == a
                    else ROLE_TO if j == b else ROLE_INTERIOR if a < j < b else ROLE_NONE
                )
            else:
                row.append(ROLE_RESOURCE if key in op.processing_times else ROLE_NONE)
        out.append(row)
    return out


def verify_construction(env, pairs, windows, constructed, t_k: float):
    ops = env.graph.operations
    reasons = []
    cons = set(constructed)
    jobs: Dict[str, Dict[int, object]] = {}
    for op in ops.values():
        jobs.setdefault(op.job_id, {})[op.op_index] = op
    for chain in jobs.values():
        for a, b, T, ci in pairs:
            (ua, ub) = (chain.get(a), chain.get(b))
            if ua is None or ub is None:
                continue
            if (
                ub.id not in cons
                and (ub.is_completed or ub.is_scheduled)
                and (float(ub.scheduled_start) < t_k - 0.0001)
            ):
                continue
            if (ua.is_scheduled or ua.is_completed) and (ub.is_scheduled or ub.is_completed):
                if float(ub.scheduled_start) - anchor_end(ua) > T + EPS:
                    reasons.append(("tmax", ub.id, ci))
    wins = windows_by_machine(windows)
    by_m: Dict[str, List[Tuple[float, float, str]]] = {}
    for oid in constructed:
        op = ops[oid]
        (s, e, m) = (float(op.scheduled_start), float(op.scheduled_end), op.scheduled_machine)
        if s < t_k - EPS:
            reasons.append(("causality", oid, s - t_k))
        for a, b in wins.get(m, ()):
            if s < b - EPS and e > a + EPS:
                reasons.append(("unavailability", oid, m))
    for op in ops.values():
        if op.is_scheduled and (not op.is_completed):
            by_m.setdefault(op.scheduled_machine, []).append(
                (float(op.scheduled_start), float(op.scheduled_end), op.id)
            )
    for m, iv in by_m.items():
        iv.sort()
        for p, q in zip(iv, iv[1:]):
            if q[0] < p[1] - EPS:
                reasons.append(("overlap", q[2], m))
    return (not reasons, reasons)
