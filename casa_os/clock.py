"""Laboratory clock of CASA-OS."""

import time
import threading


class VirtualClock:

    def __init__(self, time_scale: float = 1.0):
        if time_scale <= 0:
            raise ValueError(f"time_scale must be > 0, got {time_scale}")
        self.time_scale = float(time_scale)
        self._base_min = 0.0
        self._anchor_real = time.time()
        self._lock = threading.RLock()
        self._paused = False
        self._paused_min = 0.0
        self._last_reported_min = 0.0

    def _now_min_unlocked(self) -> float:
        if self._paused:
            return self._paused_min
        return self._base_min + (time.time() - self._anchor_real) / self.time_scale / 60.0

    def now_minutes(self) -> float:
        with self._lock:
            t = self._now_min_unlocked()
            if t < self._last_reported_min:
                t = self._last_reported_min
            else:
                self._last_reported_min = t
            return t

    def pause(self):
        with self._lock:
            if self._paused:
                return
            self._paused_min = self._now_min_unlocked()
            self._paused = True

    def resume_with_delay(self, real_seconds: float):
        delay_min = float(real_seconds) / 60.0
        with self._lock:
            base = self._paused_min if self._paused else self._now_min_unlocked()
            self._base_min = base + delay_min
            self._anchor_real = time.time()
            self._paused = False
            self._paused_min = 0.0
