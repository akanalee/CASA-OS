"""Timing-dependent degradation of experimental outcomes."""

from __future__ import annotations
import math

DECAY_MODELS = {
    "buchwald": {
        "kind": "half_life_yield",
        "half_life_min": 20.0,
        "measure_key": "yield",
        "objective_key": "yield",
    },
    "suzuki": {
        "kind": "half_life_yield",
        "half_life_min": 20.0,
        "measure_key": "yield",
        "objective_key": "yield",
    },
    "perovskite": {
        "kind": "drifting_band_gap",
        "tau_min": 30.0,
        "asymptotic_shift_ev": 0.08,
        "measure_key": "band_gap_ev",
        "objective_key": "band_gap_objective",
    },
}


def constrained_indices(sequence, from_stage, to_stage):
    to_k = None
    for k, s in enumerate(sequence, start=1):
        if s == to_stage:
            to_k = k
            break
    if to_k is None:
        return (None, None)
    from_k = None
    for k, s in enumerate(sequence, start=1):
        if s == from_stage and k < to_k:
            from_k = k
    return (from_k, to_k)


def apply_one(case, waiting, payload):
    model = DECAY_MODELS[case]
    waiting = 0.0 if waiting is None else max(0.0, float(waiting))
    rec = {"waiting_time_minutes": waiting, "raw": dict(payload)}
    if model["kind"] == "half_life_yield":
        raw = float(payload.get(model["measure_key"], 0.0))
        factor = 0.5 ** (waiting / model["half_life_min"])
        rec["decay_factor"] = factor
        rec["delivered"] = raw * factor
        rec["objective"] = rec["delivered"]
    elif model["kind"] == "drifting_band_gap":
        from laboratories.perovskite import chemistry as chem

        raw = float(payload.get(model["measure_key"], 0.0))
        shift = model["asymptotic_shift_ev"] * (1.0 - math.exp(-waiting / model["tau_min"]))
        rec["decay_shift_ev"] = shift
        rec["delivered"] = raw + shift
        rec["objective"] = chem.objective_from_band_gap(rec["delivered"])
    elif model["kind"] == "drifting_response":
        from laboratories.hil import chemistry as chem

        raw = float(payload.get(model["measure_key"], 0.0))
        shift = model["asymptotic_shift"] * (1.0 - math.exp(-waiting / model["tau_min"]))
        rec["decay_shift"] = shift
        rec["delivered"] = raw + shift
        rec["objective"] = chem.objective_from_response(rec["delivered"])
    else:
        raise RuntimeError("unknown decay model %r" % model["kind"])
    return rec
