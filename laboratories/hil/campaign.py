"""One hardware-in-the-loop campaign of CASA-OS with the photometric instrument."""

from __future__ import annotations
import argparse
import io
import json
import os
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
import importlib

(CAL_POINTS, CAL_REPEATS) = (9, 2)


def _physical_module():
    return importlib.import_module("laboratories.hil.instruments.photometer_1")


def attach_transducer(offline: bool, seed: int = 0, wire_path=None, clock=None):
    from casa_os.hil_optical import OpticalTransducer
    from casa_os.hil_optical import OfflineEndpoint

    physical = _physical_module()
    from laboratories.hil.wirelog import WireLoggingEndpoint

    wire = None
    if offline:
        endpoint = OfflineEndpoint(seed=seed)
        kind = "offline stand-in (no external traffic)"
    else:
        from casa_os.claude_light import ClaudeLightEndpoint

        endpoint = ClaudeLightEndpoint()
        kind = "Claude-Light, Carnegie Mellon, over the public internet"
    if wire_path:
        wire = WireLoggingEndpoint(endpoint, wire_path, clock=clock, kind="calibration")
        endpoint = wire
    t = OpticalTransducer(endpoint)
    t.warmup()
    ok = None
    for attempt in range(1, t.VERIFY_TRIES + 1):
        t.calibrate(n_points=CAL_POINTS, repeats=CAL_REPEATS)
        if len(t.cal) < CAL_POINTS or not t.monotone():
            print(
                "  calibration attempt %d: incomplete or not monotone, redoing" % attempt,
                flush=True,
            )
            continue
        v = t.verify()
        if v is None:
            continue
        (bias, peak) = v
        print(
            "  calibration attempt %d: round-trip bias %+.4f, worst %.4f" % (attempt, bias, peak),
            flush=True,
        )
        if abs(bias) <= t.VERIFY_TOL and peak <= 2 * t.VERIFY_TOL:
            ok = v
            break
    if ok is None:
        raise SystemExit("the calibration could not be verified in %d attempts" % t.VERIFY_TRIES)
    if wire is not None:
        wire.kind = "measurement"
    physical.TRANSDUCER = t
    return (t, kind, wire)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--seed", type=int, default=11111)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seconds-per-minute", type=float, default=60.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--wire", default=None)
    a = ap.parse_args()
    from laboratories.hil.wirelog import log_path
    from laboratories.hil.wirelog import summarize

    out_dir = a.out or os.path.join(_ROOT, "results", "hil", "hil_casa_seed%d" % a.seed)
    os.makedirs(out_dir, exist_ok=True)
    wire_path = a.wire or log_path("hil", a.seed, physical=a.go)
    from laboratories.common.device import CampaignClock

    probe_clock = CampaignClock(time_scale=a.seconds_per_minute)
    (transducer, kind, wire) = attach_transducer(
        offline=not a.go, seed=a.seed, wire_path=wire_path, clock=probe_clock
    )
    from laboratories.common.campaign import run_casa_online

    physical = _physical_module()
    print("hardware-in-the-loop campaign")
    print("  photometer          : %s" % kind)
    print("  calibration         : %d points x %d repeats" % (CAL_POINTS, CAL_REPEATS))
    print("  clock               : %g wall-clock seconds per laboratory minute" % a.seconds_per_minute)
    print("  experiments         : %d, seed %d" % (a.n, a.seed))
    print("  wire log            : %s" % wire_path)
    print("  out                 : %s\n" % out_dir, flush=True)
    t0 = time.time()
    res = run_casa_online(
        "hil", seed=a.seed, n_jobs=a.n, seconds_per_minute=a.seconds_per_minute, out_dir=out_dir
    )
    wall = time.time() - t0
    reads = list(physical.READS)
    if wire is not None:
        wire.close()
    summary = {
        "case": "hil",
        "seed": a.seed,
        "endpoint": kind,
        "physical": bool(a.go),
        "seconds_per_minute": a.seconds_per_minute,
        "wall_seconds": wall,
        "physical_reads": len(reads),
        "read_seconds_mean": sum((r["seconds"] for r in reads)) / len(reads) if reads else None,
        "read_seconds_max": max((r["seconds"] for r in reads)) if reads else None,
        "calibration": [list(p) for p in transducer.cal],
        "makespan": res.makespan,
        "status": res.status,
        "wire_log": wire_path,
        "wire": summarize(wire_path) if os.path.exists(wire_path) else {},
        "reads": reads,
    }
    io.open(os.path.join(out_dir, "hil_summary.json"), "w", encoding="utf-8").write(
        json.dumps(summary, indent=1, default=float)
    )
    print("\n  status              : %s" % res.status)
    print("  makespan            : %.2f laboratory min in %.0f s wall-clock" % (res.makespan or 0.0, wall))
    print("  physical reads      : %d" % len(reads))
    w = summary.get("wire") or {}
    if w.get("rtt_mean_s") is not None:
        print(
            "  round trip          : min %.3f  median %.3f  max %.3f s"
            % (w["rtt_min_s"], w["rtt_median_s"], w["rtt_max_s"])
        )
    print("  written             : %s/hil_summary.json" % out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
