"""Emulated liquid handler of the Suzuki–Miyaura coupling SDL."""

from laboratories.common.device import InstrumentDevice


class LiquidHandler3(InstrumentDevice):
    instrument_class = "liquid_handler"
    supported_operation_types = frozenset({"S6"})
    base_minutes = {"S6": 3.0}
    base_sigma = {"S6": 0.015}
    duration_factor = 1.000233
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    dilution_accuracy = 0.999

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                dilution_accuracy=self.dilution_accuracy,
                diluted_by=self.name,
                diluted_at_minute=end_minute,
            )
        return {"dilution_accuracy": self.dilution_accuracy, "diluted_by": self.name}


DEVICE = LiquidHandler3
