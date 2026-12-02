"""Emulated HPLC of the Buchwald–Hartwig amination SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.buchwald import chemistry as chem


class Hplc2(InstrumentDevice):
    instrument_class = "hplc"
    supported_operation_types = frozenset({"S6"})
    base_minutes = {"S6": 14.0}
    base_sigma = {"S6": 0.015}
    duration_factor = 1.00025
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    read_noise = 0.006

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        st = self.ledger.state(experiment_id) if self.ledger is not None else {}
        charge = float(st.get("charge_accuracy", 0.0))
        activity = float(st.get("catalyst_activity", 0.0))
        conversion = float(st.get("conversion", 0.0))
        recovery = float(st.get("quench_recovery", 1.0))
        intrinsic = chem.intrinsic_yield(charge, activity, conversion, recovery)
        reading = max(0.0, min(1.0, intrinsic + self._rng.gauss(0.0, self.read_noise)))
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                intrinsic_yield=intrinsic,
                analysed_by=self.name,
                analysed_at_minute=start_minute,
            )
        return {
            "yield": round(reading, 6),
            "intrinsic_yield": round(intrinsic, 6),
            "charge_accuracy": round(charge, 6),
            "catalyst_activity": round(activity, 6),
            "conversion": round(conversion, 6),
            "quench_recovery": round(recovery, 6),
            "analysed_by": self.name,
        }


DEVICE = Hplc2
