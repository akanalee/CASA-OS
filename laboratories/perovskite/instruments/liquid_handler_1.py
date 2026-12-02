"""Emulated liquid handler of the perovskite thin-film synthesis SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.perovskite import chemistry as chem


class LiquidHandler1(InstrumentDevice):
    instrument_class = "liquid_handler"
    supported_operation_types = frozenset({"S1"})
    base_minutes = {"S1": 5.0}
    base_sigma = {"S1": 0.015}
    duration_factor = 0.999875
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    mix_bias = -0.012

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        quality = chem.precursor_quality(params, mix_bias=self.mix_bias)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                precursor_quality=quality,
                mixed_by=self.name,
                mixed_at_minute=end_minute,
            )
        return {"precursor_quality": round(quality, 6), "mixed_by": self.name}


DEVICE = LiquidHandler1
