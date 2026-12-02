"""Emulated LC-MS of the Suzuki–Miyaura coupling SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.suzuki import chemistry as chem


class Lcms2(InstrumentDevice):
    instrument_class = "lcms"
    supported_operation_types = frozenset({"S7"})
    base_minutes = {"S7": 12.0}
    base_sigma = {"S7": 0.015}
    duration_factor = 1.000293
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    read_noise = 0.006

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        st = self.ledger.state(experiment_id) if self.ledger is not None else {}
        activity = float(st.get("catalyst_activity", 0.0))
        mixing = float(st.get("mix_quality", 0.0))
        conversion = float(st.get("conversion", 0.0))
        recovery = float(st.get("quench_recovery", 1.0))
        dilution = float(st.get("dilution_accuracy", 1.0))
        intrinsic = chem.intrinsic_yield(activity, mixing, conversion, recovery, dilution)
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
            "catalyst_activity": round(activity, 6),
            "mix_quality": round(mixing, 6),
            "conversion": round(conversion, 6),
            "quench_recovery": round(recovery, 6),
            "dilution_accuracy": round(dilution, 6),
            "analysed_by": self.name,
        }


DEVICE = Lcms2
