"""Hardware-in-the-loop SDL."""

from laboratories.common import decay as _decay
from laboratories.common import fleet as _fleet

_fleet.CASE_CONFIG["hil"] = "hil_unavailability.yaml"
_decay.DECAY_MODELS["hil"] = {
    "kind": "drifting_response",
    "tau_min": 2.0,
    "asymptotic_shift": 0.13,
    "measure_key": "response",
    "objective_key": "response_objective",
}
