"""Emulated robot arm of the hardware-in-the-loop SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.hil import chemistry as chem


class RobotArm2(InstrumentDevice):
    instrument_class = "robot_arm"
    supported_operation_types = frozenset({"S2"})
    base_minutes = {"S2": 0.5}
    base_sigma = {"S2": 0.01}
    duration_factor = 1.0012
    jitter_seconds = 1.1
    warmup_minutes = 0.0
    fault_rate = 0.0
    chuck_bias = +0.018

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        transfer = chem.transfer_factor(params, chuck_bias=self.chuck_bias)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                transfer_factor=transfer,
                transferred_by=self.name,
                cast_at_minute=end_minute,
            )
        return {"transfer_factor": round(transfer, 3), "transferred_by": self.name}


DEVICE = RobotArm2
