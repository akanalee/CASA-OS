"""Metrics of an executed campaign."""

from __future__ import annotations
from typing import Dict
from typing import List
from typing import Sequence


def _successful(events: Sequence[Dict]) -> List[Dict]:
    out = []
    for e in events:
        if e.get("outcome") != "ok":
            continue
        if e.get("actual_start") is None or e.get("actual_end") is None:
            continue
        out.append(e)
    return out


def executed_makespan(events: Sequence[Dict]) -> float:
    ok = _successful(events)
    if not ok:
        return 0.0
    return max((float(e["actual_end"]) for e in ok)) - min((float(e["actual_start"]) for e in ok))


def operations_executed(events: Sequence[Dict]) -> int:
    return len(_successful(events))


def refused_operations(refusals) -> int:
    seen = set()
    for r in refusals or ():
        if isinstance(r, dict):
            seen.add(r.get("op_id"))
        else:
            seen.add(r)
    return len(seen)
