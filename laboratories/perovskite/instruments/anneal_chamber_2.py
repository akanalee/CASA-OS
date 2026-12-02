"""Emulated anneal chamber of the perovskite thin-film synthesis SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.perovskite import chemistry as chem


class AnnealChamber2(InstrumentDevice):
    instrument_class = "anneal_chamber"
    supported_operation_types = frozenset({"S4"})
    base_minutes = {"S4": 40.0}
    base_sigma = {"S4": 0.015}
    duration_factor = 0.999875
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    thermal_offset_c = -7.5

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        set_point = float(params.get("temperature", 500.0))
        delivered = set_point + self.thermal_offset_c
        dwell = float(params.get("time", 12.5))
        crys = chem.crystallinity(params, delivered, dwell)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                crystallinity=crys,
                delivered_temperature_c=delivered,
                dwell_minutes=dwell,
                annealed_by=self.name,
                annealed_at_minute=end_minute,
            )
        return {
            "crystallinity": round(crys, 6),
            "delivered_temperature_c": round(delivered, 3),
            "annealed_by": self.name,
        }


DEVICE = AnnealChamber2
