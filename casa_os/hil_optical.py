"""Encoding of responses as light-source commands and calibration of the photometric instrument."""

import math
import random

(Y_LO, Y_HI) = (1.3, 1.9)
(BLUE_CH, RED_CH) = ("445nm", "680nm")


def _rgb_for(y):
    g = min(Y_HI, max(Y_LO, float(y)))
    u = math.log(g / Y_LO) / math.log(Y_HI / Y_LO)
    return (round(0.05 + 0.9 * (1.0 - u), 4), 0.15, round(0.05 + 0.9 * u, 4))


def _channels(payload):
    src = payload if isinstance(payload, dict) else {}
    for k in ("out", "data", "result", "measurement"):
        if isinstance(src.get(k), dict):
            src = src[k]
            break
    return {
        str(k): float(v)
        for (k, v) in src.items()
        if isinstance(v, (int, float)) and (not isinstance(v, bool))
    }


def _ratio(payload):
    ch = _channels(payload)
    (b, r) = (ch.get(BLUE_CH), ch.get(RED_CH))
    if b is None or r is None or r <= 0:
        raise KeyError(f"channels {BLUE_CH}/{RED_CH} unavailable; got {sorted(ch)[:12]}")
    return math.log(max(b, 1e-09) / r)


class OpticalTransducer:
    REF_U = 0.5
    WARMUP_READS = 12
    SAMPLE_READS = 1
    REFERENCE_READS = 1

    @staticmethod
    def _combine(vals):
        if not vals:
            return None
        if len(vals) < 3:
            return sum(vals) / len(vals)
        mid = sorted(vals)[1:-1]
        return sum(mid) / len(mid)

    def __init__(self, endpoint, cal=None):
        self.ep = endpoint
        self.cal = cal or []
        self.reads = 0
        self.ref_y = Y_LO * (Y_HI / Y_LO) ** self.REF_U
        self.ref0 = None
        self.drift = 0.0
        self.drift_log = []
        if self.cal:
            self.check_range()

    def warmup(self, n=None):
        n = self.WARMUP_READS if n is None else n
        (r, g, b) = _rgb_for(self.ref_y)
        last = None
        for i in range(n):
            payload = self.ep({"id": "warmup%d" % i, "_machine": "photometer_1", "rgb": (r, g, b)})
            self.reads += 1
            if payload is False:
                continue
            last = _ratio(payload)
        return last

    def read_reference(self):
        (r, g, b) = _rgb_for(self.ref_y)
        vals = []
        for _i in range(self.REFERENCE_READS):
            payload = self.ep({"id": "ref", "_machine": "photometer_1", "rgb": (r, g, b)})
            if payload is False:
                continue
            self.reads += 1
            vals.append(_ratio(payload))
        if not vals:
            return None
        now = self._combine(vals)
        if self.ref0 is None:
            self.ref0 = now
        self.drift = now - self.ref0
        self.drift_log.append(self.drift)
        return self.drift

    def check_range(self):
        (lo, hi) = (self.cal[0][0], self.cal[-1][0])
        if abs(lo - Y_LO) > 1e-06 or abs(hi - Y_HI) > 1e-06:
            raise RuntimeError(
                "this calibration spans %.3f-%.3f but the encoding spans %.3f-%.3f; recalibrate"
                % (lo, hi, Y_LO, Y_HI)
            )

    def calibrate(self, n_points=9, repeats=2):
        pts = []
        for i in range(n_points):
            y = Y_LO * (Y_HI / Y_LO) ** (i / (n_points - 1))
            vals = []
            for _ in range(repeats):
                (r, g, b) = _rgb_for(y)
                payload = self.ep({"id": f"cal{i}", "_machine": "photometer_1", "rgb": (r, g, b)})
                self.reads += 1
                if payload is False:
                    continue
                vals.append(_ratio(payload))
            if vals:
                pts.append((y, sum(vals) / len(vals)))
        self.cal = pts
        self.ref0 = None
        self.read_reference()
        return pts

    VERIFY_AT = (1.36, 1.48, 1.6, 1.72, 1.84)
    VERIFY_TOL = 0.02
    VERIFY_TRIES = 3

    def verify(self):
        errs = []
        for g in self.VERIFY_AT:
            (r, gg, b) = _rgb_for(g)
            payload = self.ep({"id": "verify", "_machine": "photometer_1", "rgb": (r, gg, b)})
            if payload is False:
                continue
            self.reads += 1
            errs.append(self.decode(_ratio(payload) - self.drift) - g)
        if not errs:
            return None
        return (sum(errs) / len(errs), max((abs(e) for e in errs)))

    def monotone(self):
        return all((b[1] > a[1] for (a, b) in zip(self.cal, self.cal[1:])))

    RECAL_EVERY = 4

    def measure(self, y_true):
        self._since_cal = getattr(self, "_since_cal", 0) + 1
        if self.RECAL_EVERY and self._since_cal > self.RECAL_EVERY:
            self._since_cal = 0
            (keep_cal, keep_ref0) = (list(self.cal), self.ref0)
            pts = self.calibrate(n_points=9, repeats=1)
            if len(pts) >= 9 and self.monotone():
                self.ref0 = None
                self.read_reference()
            else:
                (self.cal, self.ref0) = (keep_cal, keep_ref0)
        self.read_reference()
        (r, g, b) = _rgb_for(y_true)
        vals = []
        for _i in range(self.SAMPLE_READS):
            payload = self.ep({"id": "meas", "_machine": "photometer_1", "rgb": (r, g, b)})
            if payload is False:
                continue
            self.reads += 1
            vals.append(_ratio(payload))
        if not vals:
            return None
        self.last_spread = max(vals) - min(vals) if len(vals) > 1 else 0.0
        return self.decode(self._combine(vals) - self.drift)

    def decode(self, lr):
        if len(self.cal) < 2:
            raise RuntimeError("transducer used before calibration")
        if lr <= self.cal[0][1]:
            return self.cal[0][0]
        if lr >= self.cal[-1][1]:
            return self.cal[-1][0]
        for (g0, r0), (g1, r1) in zip(self.cal, self.cal[1:]):
            if r0 <= lr <= r1:
                f = (lr - r0) / (r1 - r0) if r1 > r0 else 0.0
                return g0 + f * (g1 - g0)
        return self.cal[-1][0]

    _noise = 0.0


class OfflineEndpoint:

    def __init__(self, seed=0, noise=0.02):
        self.rng = random.Random(seed)
        self.noise = noise

    def __call__(self, op):
        (r, g, b) = op["rgb"]
        blue = 900.0 * b**1.15 + 40.0
        red = 900.0 * r**1.08 + 40.0
        j = lambda v: v * (1.0 + self.rng.gauss(0.0, self.noise))
        return {"445nm": j(blue), "680nm": j(red), "clear": j(blue + red)}
