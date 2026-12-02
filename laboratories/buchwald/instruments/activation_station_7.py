"""Emulated activation station of the Buchwald–Hartwig amination SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.buchwald import chemistry as chem


class ActivationStation7(InstrumentDevice):
    instrument_class = "activation_station"
    supported_operation_types = frozenset({"S2"})
    base_minutes = {"S2": 1.0}
    base_sigma = {"S2": 0.015}
    duration_factor = 0.999968
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    station_efficiency = 0.975

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        activity = chem.catalyst_activity(params, self.station_efficiency)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                catalyst_activity=activity,
                activated_by=self.name,
                activated_at_minute=end_minute,
            )
        return {"catalyst_activity": round(activity, 6), "activated_by": self.name}


DEVICE = ActivationStation7
