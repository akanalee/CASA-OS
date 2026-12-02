"""Emulated glovebox station of the Suzuki–Miyaura coupling SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.suzuki import chemistry as chem


class GloveboxStation4(InstrumentDevice):
    instrument_class = "glovebox_station"
    supported_operation_types = frozenset({"S1"})
    base_minutes = {"S1": 4.0}
    base_sigma = {"S1": 0.015}
    duration_factor = 0.999833
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    glovebox_efficiency = 0.997

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        activity = chem.catalyst_activity(params, self.glovebox_efficiency)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                catalyst_activity=activity,
                activated_by=self.name,
                activated_at_minute=end_minute,
            )
        return {"catalyst_activity": round(activity, 6), "activated_by": self.name}


DEVICE = GloveboxStation4
