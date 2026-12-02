"""Emulated mixer of the Suzuki–Miyaura coupling SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.suzuki import chemistry as chem


class Mixer6(InstrumentDevice):
    instrument_class = "mixer"
    supported_operation_types = frozenset({"S2"})
    base_minutes = {"S2": 2.0}
    base_sigma = {"S2": 0.015}
    duration_factor = 0.999818
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    mixer_bias = -0.007

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        quality = chem.mix_quality(params, mixer_bias=self.mixer_bias)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id, mix_quality=quality, mixed_by=self.name, mixed_at_minute=end_minute
            )
        return {"mix_quality": round(quality, 6), "mixed_by": self.name}


DEVICE = Mixer6
