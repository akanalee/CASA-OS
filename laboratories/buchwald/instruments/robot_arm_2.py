"""Emulated robot arm of the Buchwald–Hartwig amination SDL."""

from laboratories.common.device import InstrumentDevice


class RobotArm2(InstrumentDevice):
    instrument_class = "robot_arm"
    supported_operation_types = frozenset({"S3"})
    base_minutes = {"S3": 1.0}
    base_sigma = {"S3": 0.015}
    duration_factor = 1.000333
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        if self.ledger is not None:
            prior = self.ledger.state(experiment_id).get("transfers", 0)
            self.ledger.record(experiment_id, transfers=prior + 1, last_transfer_by=self.name)
        return {"transferred_by": self.name}


DEVICE = RobotArm2
