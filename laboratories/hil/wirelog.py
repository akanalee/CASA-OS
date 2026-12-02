"""Log of the requests exchanged with the remote instrument."""

from __future__ import annotations
import datetime
import io
import json
import os
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
LOG_DIR = os.path.join(_ROOT, "results", "hil", "wire")


def _iso(t):
    return datetime.datetime.fromtimestamp(t).isoformat(timespec="microseconds")


class WireLoggingEndpoint:

    def __init__(self, inner, path, clock=None, kind="measurement"):
        self.inner = inner
        self.clock = clock
        self.kind = kind
        self.path = path
        self.seq = 0
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._fh = io.open(path, "a", encoding="utf-8")
        self.context = {"experiment_id": None, "commanded": None, "campaign_min": None}

    def __call__(self, op):
        t0 = time.time()
        payload = self.inner(op)
        t1 = time.time()
        with self._lock:
            self.seq += 1
            rec = {
                "seq": self.seq,
                "kind": self.kind,
                "t_request": _iso(t0),
                "t_response": _iso(t1),
                "t_request_epoch": t0,
                "t_response_epoch": t1,
                "rtt_seconds": t1 - t0,
                "campaign_min": self.context.get("campaign_min"),
                "experiment_id": self.context.get("experiment_id"),
                "commanded": self.context.get("commanded"),
                "rgb": list(op.get("rgb", ())),
                "op_id": op.get("id"),
                "machine": op.get("_machine"),
                "ok": payload is not False and payload is not None,
                "response": payload if isinstance(payload, dict) else None,
            }
            self._fh.write(json.dumps(rec, default=float) + "\n")
            self._fh.flush()
        return payload

    def note_decoded(self, experiment_id, commanded, decoded, campaign_min=None):
        with self._lock:
            self._fh.write(
                json.dumps(
                    {
                        "seq": self.seq,
                        "kind": "decode",
                        "experiment_id": experiment_id,
                        "commanded": commanded,
                        "decoded": decoded,
                        "error": (
                            None if decoded is None or commanded is None else decoded - commanded
                        ),
                        "campaign_min": campaign_min,
                    },
                    default=float,
                )
                + "\n"
            )
            self._fh.flush()

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass


def log_path(case, seed, physical):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return os.path.join(
        LOG_DIR,
        "%s_seed%d_%s_%s.jsonl" % (case, seed, "physical" if physical else "offline", stamp),
    )


def summarize(path):
    rows = []
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        return {}
    rows = [r for r in rows if r.get("kind") != "decode"]
    rtt = [r["rtt_seconds"] for r in rows if r["ok"]]
    rtt_sorted = sorted(rtt)
    return {
        "path": path,
        "exchanges": len(rows),
        "calibration": sum((1 for r in rows if r["kind"] == "calibration")),
        "measurement": sum((1 for r in rows if r["kind"] == "measurement")),
        "failed": sum((1 for r in rows if not r["ok"])),
        "rtt_mean_s": sum(rtt) / len(rtt) if rtt else None,
        "rtt_min_s": rtt_sorted[0] if rtt else None,
        "rtt_median_s": rtt_sorted[len(rtt_sorted) // 2] if rtt else None,
        "rtt_max_s": rtt_sorted[-1] if rtt else None,
        "first": rows[0]["t_request"],
        "last": rows[-1]["t_response"],
    }
