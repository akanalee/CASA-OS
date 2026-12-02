"""Experiment emulator of the perovskite thin-film synthesis SDL."""

from __future__ import annotations
import math
import threading
from typing import Dict

PARAMETER_SPACE = {
    "temperature": (400.0, 600.0),
    "pressure": (1.0, 10.0),
    "flow_rate": (10.0, 100.0),
    "time": (5.0, 20.0),
}


def _unit(name: str, value: float) -> float:
    (lo, hi) = PARAMETER_SPACE[name]
    return min(1.0, max(0.0, (float(value) - lo) / (hi - lo)))


def precursor_quality(params: Dict, mix_bias: float = 0.0) -> float:
    x = _unit("pressure", params.get("pressure", 5.5)) + mix_bias
    return max(0.0, 1.0 - 0.55 * (x - 0.45) ** 2 / 0.25)


def film_thickness_nm(params: Dict, chuck_bias: float = 0.0) -> float:
    x = _unit("flow_rate", params.get("flow_rate", 55.0))
    return 180.0 + 420.0 * x * (1.0 + chuck_bias)


def thickness_factor(thickness_nm: float) -> float:
    return math.exp(-((thickness_nm - 390.0) ** 2) / (2.0 * 95.0**2))


def crystallinity(params: Dict, delivered_temperature_c: float, dwell_minutes: float) -> float:
    (lo, hi) = PARAMETER_SPACE["temperature"]
    xt = min(1.0, max(0.0, (delivered_temperature_c - lo) / (hi - lo)))
    (lo_d, hi_d) = PARAMETER_SPACE["time"]
    xd = min(1.0, max(0.0, (dwell_minutes - lo_d) / (hi_d - lo_d)))
    thermal = math.exp(-((xt - 0.62) ** 2) / (2.0 * 0.17**2))
    kinetic = 1.0 - math.exp(-max(0.0, dwell_minutes) / 6.0)
    overbake = math.exp(-max(0.0, xd - 0.8) ** 2 / (2.0 * 0.22**2))
    return max(0.0, min(1.0, thermal * kinetic * overbake))


def intrinsic_band_gap_ev(
    precursor: float, thickness_nm: float, crystallinity_frac: float
) -> float:
    q = (
        max(0.0, min(1.0, precursor))
        * thickness_factor(thickness_nm)
        * max(0.0, min(1.0, crystallinity_frac))
    )
    return 1.78 - 0.44 * q


def objective_from_band_gap(band_gap_ev: float) -> float:
    return 1.0 - min(1.0, abs(float(band_gap_ev) - 1.34) / 0.44)


class SampleLedger:

    def __init__(self):
        self._lock = threading.Lock()
        self._samples: Dict[str, Dict] = {}

    def record(self, experiment_id: str, **state) -> None:
        with self._lock:
            self._samples.setdefault(experiment_id, {}).update(state)

    def state(self, experiment_id: str) -> Dict:
        with self._lock:
            return dict(self._samples.get(experiment_id, {}))
