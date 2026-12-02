"""Emulated instrument module that executes operations with deviations from their expected processing times."""

from __future__ import annotations
import hashlib
import os
import random
import threading
import time
from datetime import timedelta
from dataclasses import dataclass
from dataclasses import field
from typing import Dict
from typing import Optional
from typing import Set

TIME_SCALE = 60.0
_OFFSET_ENV = os.environ.get("INSTRUMENT_EXECUTION_DEVIATION")
EXEC_OFFSET = None if _OFFSET_ENV in (None, "") else float(_OFFSET_ENV)


def stable_seed(*parts: str) -> int:
    h = hashlib.sha256("|".join((str(p) for p in parts)).encode("utf-8")).hexdigest()
    return int(h[:16], 16)


@dataclass
class Outcome:
    start_minute: float
    end_minute: float
    succeeded: bool = True
    detail: str = ""
    payload: Dict = field(default_factory=dict)
    sample_consumed: bool = False
    instrument_fit: bool = True


class CampaignClock:

    def __init__(self, t0: Optional[float] = None, time_scale: float = TIME_SCALE):
        self.t0 = float(t0) if t0 is not None else time.monotonic()
        self.time_scale = float(time_scale)

    def minute(self) -> float:
        return (time.monotonic() - self.t0) / self.time_scale

    def sleep_minutes(self, minutes: float, tick=None, tick_every: float = 5.0) -> None:
        deadline = time.monotonic() + max(0.0, float(minutes)) * self.time_scale
        total = max(1e-09, deadline - time.monotonic())
        while True:
            now = time.monotonic()
            if now >= deadline:
                return
            if tick is not None:
                try:
                    tick(1.0 - (deadline - now) / total)
                except Exception:
                    pass
            time.sleep(min(tick_every, deadline - now))


class InstrumentDevice:
    instrument_class: str = "instrument"
    supported_operation_types: Set[str] = frozenset()
    base_minutes: Dict[str, float] = {}
    base_sigma: Dict[str, float] = {}
    duration_factor: float = 1.0
    jitter_seconds: float = 0.0
    warmup_minutes: float = 0.0
    parameter_ranges: Dict = {}
    fault_rate: float = 0.0
    fault_consumes_sample: float = 1.0
    fault_disables: float = 0.0
    consumes_sample_on_success: bool = False

    def __init__(
        self, name: str, clock: CampaignClock, ledger=None, seed_salt: str = "", maintenance=None
    ):
        self.name = name
        self.clock = clock
        self.ledger = ledger
        self.maintenance = [(float(a), float(b)) for (a, b) in maintenance or []]
        self._rng = random.Random(stable_seed(self.instrument_class, name, seed_salt))
        self._lock = threading.Lock()
        self._busy_with: Optional[str] = None
        self._ran: Set[str] = set()
        self._history = []
        self._fit = True
        self._records: Dict[str, Dict] = {}

    def acquire(self, operation_id: str) -> bool:
        with self._lock:
            if self._busy_with is not None:
                return False
            self._busy_with = operation_id
            self._records.setdefault(
                operation_id,
                {
                    "finished": False,
                    "succeeded": False,
                    "sample_consumed": False,
                    "start_minute": self.clock.minute(),
                    "end_minute": 0.0,
                    "payload": {},
                },
            )
            return True

    def release(self, operation_id: str, ok: bool = True) -> None:
        with self._lock:
            if self._busy_with == operation_id:
                self._busy_with = None
            self._ran.add(operation_id)

    def has_run(self, operation_id: str) -> bool:
        with self._lock:
            return operation_id in self._ran

    def current_operation_id(self) -> str:
        with self._lock:
            return self._busy_with or ""

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy_with is not None

    def nominal_minutes(self, operation_type: str, params: Dict) -> float:
        return self.base_minutes.get(operation_type, 1.0) * self.duration_factor

    def sample_duration(self, operation_type: str, params: Dict) -> float:
        if EXEC_OFFSET is not None:
            base = self.base_minutes.get(operation_type, 1.0)
            if EXEC_OFFSET <= 0:
                return base
            for _ in range(64):
                e = self._rng.gauss(0.0, EXEC_OFFSET)
                if abs(e) <= 3.0 * EXEC_OFFSET:
                    return base * (1.0 + e)
            return base
        nominal = self.nominal_minutes(operation_type, params)
        platform_sigma = self.base_sigma.get(operation_type, 0.0) * self.duration_factor
        unit_sigma = self.jitter_seconds / 60.0
        sigma = (platform_sigma**2 + unit_sigma**2) ** 0.5
        if sigma <= 0:
            return nominal + self.warmup_minutes
        bound = max(0.05 * nominal, 8.0 / 60.0)
        sigma = min(sigma, bound / 3.0)
        d = nominal
        for _ in range(16):
            candidate = self._rng.gauss(nominal, sigma)
            if abs(candidate - nominal) <= bound:
                d = candidate
                break
        else:
            d = nominal + (bound if self._rng.random() < 0.5 else -bound)
        return max(nominal - bound, d) + self.warmup_minutes

    def measure(
        self,
        operation_type: str,
        experiment_id: str,
        params: Dict,
        start_minute: float,
        end_minute: float,
    ) -> Dict:
        return {}

    def will_fault(self) -> bool:
        return self.fault_rate > 0 and self._rng.random() < self.fault_rate

    def maintenance_window_now(self):
        t = self.clock.minute()
        for a, b in self.maintenance:
            if a - 1e-09 <= t <= b + 1e-09:
                return (a, b)
        return None

    def maintenance_conflict(self, minutes):
        t = self.clock.minute()
        end = t + max(0.0, float(minutes))
        for a, b in self.maintenance:
            if t < b + 1e-09 and end > a - 1e-09:
                return (a, b)
        return None

    def state_label(self) -> str:
        if not self.is_fit():
            return "Unfit"
        if self.maintenance_window_now() is not None:
            return "Maintenance"
        return "Busy" if self.is_busy() else "Idle"

    def is_fit(self) -> bool:
        with self._lock:
            return self._fit

    def operation_record(self, operation_id: str) -> Optional[Dict]:
        with self._lock:
            rec = self._records.get(operation_id)
            return dict(rec) if rec else None

    def supported_parameters(self) -> Dict:
        return dict(self.parameter_ranges or {})

    def check_parameters(self, params: Dict) -> str:
        for name, spec in (self.parameter_ranges or {}).items():
            if name not in params:
                return "parameter %s was not supplied" % name
            try:
                v = float(params[name])
            except (TypeError, ValueError):
                return "parameter %s is not a number" % name
            (lo, hi) = (float(spec["low"]), float(spec["high"]))
            if v < lo - 1e-09 or v > hi + 1e-09:
                return "parameter %s = %g is outside [%g, %g]" % (name, v, lo, hi)
        return ""

    def max_operation_seconds(self) -> float:
        if not self.base_minutes:
            return 60.0
        longest = max(self.base_minutes.values()) * self.duration_factor + self.warmup_minutes
        return longest * self.clock.time_scale

    def execute(
        self,
        operation_id: str,
        operation_type: str,
        experiment_id: str,
        params: Dict,
        progress=None,
    ) -> Outcome:
        start = self.clock.minute()
        duration = self.sample_duration(operation_type, params)

        def tick(frac):
            if progress is None:
                return
            f = float(min(1.0, max(0.0, frac)))
            try:
                progress.progress = f
            except Exception:
                pass
            try:
                remaining_min = max(0.0, duration * (1.0 - f))
                progress.estimated_remaining_time = timedelta(
                    seconds=remaining_min * self.clock.time_scale
                )
            except Exception:
                pass

        faulted = self.will_fault()
        if faulted:
            duration *= 0.35 + 0.5 * self._rng.random()
        self.clock.sleep_minutes(duration, tick=tick)
        end = self.clock.minute()
        if faulted:
            consumed = self._rng.random() < self.fault_consumes_sample
            disabling = self._rng.random() < self.fault_disables
            if disabling:
                with self._lock:
                    self._fit = False
            out = Outcome(
                start,
                end,
                succeeded=False,
                detail="%s fault during %s" % (self.name, operation_type),
                sample_consumed=consumed,
                instrument_fit=not disabling,
            )
        else:
            payload = self.measure(operation_type, experiment_id, params, start, end)
            self._history.append((operation_id, operation_type, start, end))
            out = Outcome(
                start,
                end,
                succeeded=True,
                payload=payload,
                sample_consumed=self.consumes_sample_on_success,
                instrument_fit=self.is_fit(),
            )
        with self._lock:
            self._records[operation_id] = {
                "finished": True,
                "succeeded": out.succeeded,
                "sample_consumed": out.sample_consumed,
                "start_minute": out.start_minute,
                "end_minute": out.end_minute,
                "payload": out.payload,
            }
        return out
