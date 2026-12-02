"""Experiment emulator of the Buchwald–Hartwig amination SDL."""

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


def charge_accuracy(params: Dict, dispense_bias: float = 0.0) -> float:
    x = _unit("flow_rate", params.get("flow_rate", 55.0)) + dispense_bias
    return max(0.0, 1.0 - 0.7 * (x - 0.52) ** 2 / 0.25)


def catalyst_activity(params: Dict, station_efficiency: float = 1.0) -> float:
    x = _unit("pressure", params.get("pressure", 5.5))
    base = 0.55 + 0.45 * (1.0 - math.exp(-2.4 * x))
    return max(0.0, min(1.0, base * station_efficiency))


def reactor_conversion(
    params: Dict, delivered_temperature_k: float, residence_minutes: float
) -> float:
    (lo, hi) = PARAMETER_SPACE["temperature"]
    xt = min(1.0, max(0.0, (delivered_temperature_k - lo) / (hi - lo)))
    (lo_r, hi_r) = PARAMETER_SPACE["time"]
    thermal = math.exp(-((xt - 0.58) ** 2) / (2.0 * 0.19**2))
    kinetic = 1.0 - math.exp(-max(0.0, residence_minutes) / 5.0)
    decomposition = math.exp(-max(0.0, xt - 0.72) ** 2 / (2.0 * 0.15**2))
    return max(0.0, min(1.0, thermal * kinetic * decomposition))


def intrinsic_yield(
    charge: float, activity: float, conversion: float, quench_recovery: float = 1.0
) -> float:
    y = (
        0.94
        * max(0.0, min(1.0, charge))
        * max(0.0, min(1.0, activity))
        * max(0.0, min(1.0, conversion))
        * max(0.0, min(1.0, quench_recovery))
    )
    return max(0.0, min(1.0, y))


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
