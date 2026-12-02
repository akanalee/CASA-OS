"""Emulated quench module of the Buchwald–Hartwig amination SDL."""

from laboratories.common.device import InstrumentDevice


class QuenchModule2(InstrumentDevice):
    instrument_class = "quench_module"
    supported_operation_types = frozenset({"S5"})
    base_minutes = {"S5": 0.3}
    base_sigma = {"S5": 0.015}
    duration_factor = 1.000375
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    quench_recovery = 0.978

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                quench_recovery=self.quench_recovery,
                quenched_by=self.name,
                quenched_at_minute=end_minute,
            )
        return {"quench_recovery": self.quench_recovery, "quenched_by": self.name}


DEVICE = QuenchModule2
