"""Emulated spin coater of the perovskite thin-film synthesis SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.perovskite import chemistry as chem


class SpinCoater2(InstrumentDevice):
    instrument_class = "spin_coater"
    supported_operation_types = frozenset({"S3"})
    base_minutes = {"S3": 5.0}
    base_sigma = {"S3": 0.015}
    duration_factor = 0.999918
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    chuck_bias = -0.035

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        thickness = chem.film_thickness_nm(params, chuck_bias=self.chuck_bias)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                film_thickness_nm=thickness,
                cast_by=self.name,
                cast_at_minute=end_minute,
            )
        return {"film_thickness_nm": round(thickness, 3), "cast_by": self.name}


DEVICE = SpinCoater2
