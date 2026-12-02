"""Emulated XRD of the perovskite thin-film synthesis SDL."""

from laboratories.common.device import InstrumentDevice
from laboratories.perovskite import chemistry as chem


class Xrd2(InstrumentDevice):
    instrument_class = "xrd"
    supported_operation_types = frozenset({"S6"})
    base_minutes = {"S6": 40.0}
    base_sigma = {"S6": 0.015}
    duration_factor = 1.000168
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0
    read_noise_ev = 0.006

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        st = self.ledger.state(experiment_id) if self.ledger is not None else {}
        precursor = float(st.get("precursor_quality", 0.0))
        thickness = float(st.get("film_thickness_nm", 0.0))
        crys = float(st.get("crystallinity", 0.0))
        intrinsic = chem.intrinsic_band_gap_ev(precursor, thickness, crys)
        reading = intrinsic + self._rng.gauss(0.0, self.read_noise_ev)
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                intrinsic_band_gap_ev=intrinsic,
                measured_by=self.name,
                measured_at_minute=start_minute,
            )
        return {
            "band_gap_ev": round(reading, 6),
            "intrinsic_band_gap_ev": round(intrinsic, 6),
            "precursor_quality": round(precursor, 6),
            "film_thickness_nm": round(thickness, 3),
            "crystallinity": round(crys, 6),
            "measured_by": self.name,
        }


DEVICE = Xrd2
