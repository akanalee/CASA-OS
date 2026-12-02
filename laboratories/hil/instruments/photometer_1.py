"""Photometric characterization of the hardware-in-the-loop SDL by the remote instrument Claude-Light
(offline stand-in without --go)."""

import threading
import time
from laboratories.common.device import InstrumentDevice
from laboratories.common.device import Outcome
from laboratories.hil import chemistry as chem

TRANSDUCER = None
_LOCK = threading.Lock()
READS = []


class Photometer1(InstrumentDevice):
    instrument_class = "photometer"
    supported_operation_types = frozenset({"S4"})
    base_minutes = {"S4": 1.0}
    base_sigma = {"S4": 0.015}
    duration_factor = 1.0
    jitter_seconds = 0.9
    warmup_minutes = 0.0
    fault_rate = 0.0

    def execute(self, operation_id, operation_type, experiment_id, params, progress=None):
        start = self.clock.minute()
        nominal = self.sample_duration(operation_type, params)
        t0 = self.clock.minute()
        payload = self.measure(operation_type, experiment_id, params, start, start)
        spent = self.clock.minute() - t0
        remaining = nominal - spent
        if remaining > 0:
            self.clock.sleep_minutes(remaining, tick=(lambda f: None) if progress else None)
        end = self.clock.minute()
        out = Outcome(
            start,
            end,
            succeeded=True,
            payload=payload,
            sample_consumed=self.consumes_sample_on_success,
            instrument_fit=self.is_fit(),
        )
        self._history.append((operation_id, operation_type, start, end))
        with self._lock:
            self._records[operation_id] = {
                "finished": True,
                "succeeded": True,
                "sample_consumed": out.sample_consumed,
                "start_minute": out.start_minute,
                "end_minute": out.end_minute,
                "payload": out.payload,
            }
        return out

    def measure(self, operation_type, experiment_id, params, start_minute, end_minute):
        st = self.ledger.state(experiment_id) if self.ledger is not None else {}
        mixing = float(st.get("mixing_quality", 0.0))
        transfer = float(st.get("transfer_factor", 0.0))
        extent = float(st.get("reaction_extent", 0.0))
        intrinsic = chem.intrinsic_response(mixing, transfer, extent)
        if TRANSDUCER is None:
            raise RuntimeError("no transducer is attached to the photometer")
        with _LOCK:
            ep = getattr(TRANSDUCER, "ep", None)
            at_min = float(self.clock.minute())
            if hasattr(ep, "context"):
                ep.context = {
                    "experiment_id": experiment_id,
                    "commanded": intrinsic,
                    "campaign_min": at_min,
                }
            t0 = time.time()
            reading = TRANSDUCER.measure(intrinsic)
            t1 = time.time()
            if hasattr(ep, "note_decoded"):
                ep.note_decoded(experiment_id, intrinsic, reading, at_min)
        if reading is None:
            raise RuntimeError(
                "the photometric instrument returned no reading for %s" % experiment_id
            )
        READS.append(
            {
                "experiment_id": experiment_id,
                "commanded": intrinsic,
                "measured": float(reading),
                "seconds": t1 - t0,
            }
        )
        if self.ledger is not None:
            self.ledger.record(
                experiment_id,
                intrinsic_response=intrinsic,
                measured_by=self.name,
                measured_at_minute=start_minute,
            )
        return {
            "response": round(float(reading), 6),
            "intrinsic_response": round(intrinsic, 6),
            "mixing_quality": round(mixing, 6),
            "transfer_factor": round(transfer, 3),
            "reaction_extent": round(extent, 6),
            "measured_by": self.name,
        }


DEVICE = Photometer1
