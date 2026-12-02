"""Emulated flow reactor of the Buchwald–Hartwig amination SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.buchwald import chemistry as chem


class FlowReactor4(InstrumentDevice):
    instrument_class = "flow_reactor"
    supported_operation_types = frozenset({"S4"})
    base_minutes = {"S4": 10.0}
    base_sigma = {"S4": 0.015}
    duration_factor = 1.000018
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    thermal_offset_k = -2.0

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        set_point = float(params.get("temperature", 500.0))
        delivered = set_point + self.thermal_offset_k
        residence = float(params.get("time", 12.5))
        conversion = chem.reactor_conversion(params, delivered, residence)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                conversion=conversion,
                delivered_temperature_k=delivered,
                residence_minutes=residence,
                reacted_by=self.name,
                reacted_at_minute=end_minute,
            )
        return {
            "conversion": round(conversion, 6),
            "delivered_temperature_k": round(delivered, 3),
            "reacted_by": self.name,
        }


DEVICE = FlowReactor4
