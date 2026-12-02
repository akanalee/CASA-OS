"""Emulated reactor of the hardware-in-the-loop SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.hil import chemistry as chem


class Reactor4(InstrumentDevice):
    instrument_class = "reactor"
    supported_operation_types = frozenset({"S3"})
    base_minutes = {"S3": 1.0}
    base_sigma = {"S3": 0.015}
    duration_factor = 1.001
    jitter_seconds = 1.15
    warmup_minutes = 0.0
    fault_rate = 0.0
    thermal_offset_c = -1.8

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        set_point = float(params.get("temperature", 500.0))
        delivered = set_point + self.thermal_offset_c
        dwell = float(params.get("time", 12.5))
        conv = chem.reaction_extent(params, delivered, dwell)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                reaction_extent=conv,
                delivered_temperature_c=delivered,
                reacted_by=self.name,
                reacted_at_minute=end_minute,
            )
        return {
            "reaction_extent": round(conv, 6),
            "delivered_temperature_c": round(delivered, 3),
            "reacted_by": self.name,
        }


DEVICE = Reactor4
