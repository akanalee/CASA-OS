"""Verification of the executed workflow and of recovery from the execution log (Supplementary Note 4.4)."""

from typing import Dict
from typing import List
from typing import Tuple
from casa_os.events import EventLog
from casa_os.state import StateStore

EPS = 1e-06


def read_log(path: str) -> list:
    return EventLog.replay(path)


def _executed(events) -> List[dict]:
    out = []
    for e in events:
        if e.type != "op_complete" or e.data.get("actual_start") is None:
            continue
        (exp, k) = str(e.data["op_id"]).rsplit("_op", 1)
        out.append(
            dict(
                op_id=e.data["op_id"],
                experiment=exp,
                k=int(k),
                machine=e.data["machine"],
                start=float(e.data["actual_start"]),
                end=float(e.data["actual_end"]),
            )
        )
    return out


def timing_agreement(events) -> Dict:
    planned = {}
    for e in events:
        if e.type == "op_dispatch" and e.data.get("planned_start") is not None:
            planned[e.data["op_id"]] = (float(e.data["planned_start"]), float(e.data["planned_end"]))
    start_gap, end_gap = [], []
    for o in _executed(events):
        p = planned.get(o["op_id"])
        if p is None:
            continue
        start_gap.append(o["start"] - p[0])
        end_gap.append(o["end"] - p[1])
    if not start_gap:
        return {"operations": 0}
    return {
        "operations": len(start_gap),
        "start_minus_released_mean_min": sum(start_gap) / len(start_gap),
        "start_minus_released_max_min": max(start_gap),
        "completion_minus_released_mean_min": sum(end_gap) / len(end_gap),
        "completion_minus_released_max_min": max(end_gap),
    }


def _over(intervals, capacity):
    marks = sorted([(s, 1) for (s, _) in intervals] + [(c, -1) for (_, c) in intervals])
    level = 0
    for _, d in marks:
        level += d
        if level > capacity:
            return True
    return False


def check_instruments(events, platform) -> Tuple[List[str], List[str]]:
    by_unit, by_class = {}, {}
    for o in _executed(events):
        by_unit.setdefault(o["machine"], []).append((o["start"] + EPS, o["end"] - EPS))
        stage = platform["machine_stage"].get(o["machine"])
        by_class.setdefault(stage, []).append((o["start"] + EPS, o["end"] - EPS))
    units = {}
    for u, s in platform["machine_stage"].items():
        units.setdefault(s, set()).add(u)
    double = sorted(u for (u, iv) in by_unit.items() if _over(iv, 1))
    over = sorted(str(s) for (s, iv) in by_class.items() if _over(iv, len(units.get(s, ()))))
    return (double, over)


def check_precedence(events) -> List[str]:
    runs = {}
    for o in _executed(events):
        runs.setdefault(o["experiment"], []).append((o["k"], o["start"], o["end"]))
    bad = []
    for exp, ops in runs.items():
        ops.sort()
        if any(ops[i][1] < ops[i - 1][2] - EPS for i in range(1, len(ops))):
            bad.append(exp)
    return sorted(bad)


def check_waiting_times(events, platform) -> List[str]:
    from laboratories.common.decay import constrained_indices

    done = {}
    for o in _executed(events):
        done.setdefault(o["experiment"], {})[o["k"]] = o
    bad = set()
    for fs, ts, T in platform["tmax"]:
        (a, b) = constrained_indices(platform["sequence"], fs, ts)
        for exp, ops in done.items():
            if a in ops and b in ops and ops[b]["start"] - ops[a]["end"] > float(T) + EPS:
                bad.add(exp)
    return sorted(bad)


def check_unavailability(events, platform) -> List[str]:
    bad = []
    for o in _executed(events):
        for res, lo, hi in platform["availability"]:
            if res == o["machine"] and o["start"] < hi - EPS and lo < o["end"] - EPS:
                bad.append(o["op_id"])
    return sorted(bad)


def check_recovery(events, fractions=(0.25, 0.5, 0.75)) -> List[str]:
    events = list(events)
    final = StateStore.from_events(events).snapshot()
    bad = []
    for f in fractions:
        cut = max(1, min(len(events) - 1, int(round(len(events) * f))))
        persisted = StateStore.from_events(events[:cut]).snapshot()
        resumed = StateStore().restore(persisted)
        if resumed.snapshot() != persisted:
            bad.append("restore at event %d" % cut)
            continue
        for e in events[cut:]:
            resumed.apply(e)
        if resumed.snapshot() != final:
            bad.append("resume from event %d" % cut)
    return bad


def check_replay(log_path: str, live_snapshot: str) -> Tuple[bool, str]:
    replayed = StateStore.from_events(EventLog.replay(log_path))
    rep = replayed.snapshot()
    return (rep == live_snapshot, rep)


def verify_log(events, platform) -> Dict:
    events = list(events)
    (double, over) = check_instruments(events, platform)
    failed = {
        "one_operation_per_instrument": double,
        "instrument_class_capacity": over,
        "precedence": check_precedence(events),
        "maximum_waiting_times": check_waiting_times(events, platform),
        "instrument_unavailability": check_unavailability(events, platform),
        "recovery": check_recovery(events),
    }
    return {
        "passed": {k: not v for (k, v) in failed.items()},
        "failed": failed,
        "timing": timing_agreement(events),
    }
