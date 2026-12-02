"""Emulated liquid handler of the Buchwald–Hartwig amination SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.buchwald import chemistry as chem


class LiquidHandler1(InstrumentDevice):
    instrument_class = "liquid_handler"
    supported_operation_types = frozenset({"S1"})
    base_minutes = {"S1": 0.5}
    base_sigma = {"S1": 0.015}
    duration_factor = 0.999833
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    dispense_bias = -0.014

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        charge = chem.charge_accuracy(params, dispense_bias=self.dispense_bias)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                charge_accuracy=charge,
                charged_by=self.name,
                charged_at_minute=end_minute,
            )
        return {"charge_accuracy": round(charge, 6), "charged_by": self.name}


DEVICE = LiquidHandler1
