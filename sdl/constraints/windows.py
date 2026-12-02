"""Instrument-unavailability windows."""

from __future__ import annotations
from typing import Any
from typing import Dict
from typing import List
from sdl.constraints.spec import ConstraintSpec


def unavailability_windows(spec: ConstraintSpec) -> List[Dict[str, Any]]:
    out = []
    for c in spec.of_type("instrument_unavailability"):
        res = c.scope.get("resource")
        a = c.params.get("a")
        b = c.params.get("b")
        if res is not None and a is not None and (b is not None):
            out.append({"resource": res, "a": float(a), "b": float(b)})
    return out


def count_unavailability_violations(spec: ConstraintSpec, env):
    wins = unavailability_windows(spec)
    v = 0
    for w in wins:
        (res, a, b) = (w["resource"], w["a"], w["b"])
        for op in env.graph.operations.values():
            if (op.is_scheduled or op.is_completed) and op.scheduled_machine == res:
                if op.scheduled_start < b and op.scheduled_end > a:
                    v += 1
    return v
