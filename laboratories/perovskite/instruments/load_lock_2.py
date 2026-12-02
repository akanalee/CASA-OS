"""Emulated load lock of the perovskite thin-film synthesis SDL."""

from laboratories.common.device import InstrumentDevice


class LoadLock2(InstrumentDevice):
    instrument_class = "load_lock"
    supported_operation_types = frozenset({"S5"})
    base_minutes = {"S5": 2.0}
    base_sigma = {"S5": 0.015}
    duration_factor = 1.0005
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        if self.ledger is not None:
            self.ledger.record(experiment_id, loaded_by=self.name, loaded_at_minute=end_minute)
        return {"loaded_by": self.name}


DEVICE = LoadLock2
