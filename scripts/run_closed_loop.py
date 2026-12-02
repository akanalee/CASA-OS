"""Closed-loop studies of CASA-OS with Bayesian optimization on the Suzuki–Miyaura, Buchwald–Hartwig and
perovskite SDLs (Supplementary Table 10)."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SDLS = ["suzuki", "buchwald", "perovskite"]
DEVIATIONS = [0.03, 0.05, 0.1]
SEEDS = [11111, 22222, 33333, 44444, 55555]


def run_cell(sdl, seed, n_jobs, seconds_per_minute, out_dir):
    from laboratories.common.campaign import run_casa_online

    deviation = float(os.environ["INSTRUMENT_EXECUTION_DEVIATION"])
    r = run_casa_online(
        sdl,
        seed=seed,
        n_jobs=n_jobs,
        seconds_per_minute=seconds_per_minute,
        out_dir=out_dir,
        execution_tolerance=3.0 * deviation,
    )
    result = {
        "sdl": sdl,
        "seed": seed,
        "deviation": deviation,
        "execution_tolerance": 3.0 * deviation,
        "delivered": r.delivered,
        "n_experiments": r.n_jobs,
        "valid_experiments": r.within_limit,
        "makespan": r.makespan,
        "operations_executed": r.plan_drift.get("operations_executed"),
        "operations_expected": r.plan_drift.get("operations_expected"),
        "invariants": r.invariants,
        "verification": r.verification["passed"],
        "solve_seconds": r.solve_seconds,
        "seconds_per_minute": r.seconds_per_minute,
        "best_objective": getattr(r, "best_objective", None),
        "status": r.status,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


def _launch(cell):
    (sdl, dev, seed, n_jobs, spm, out) = cell
    os.makedirs(out, exist_ok=True)
    env = dict(
        os.environ,
        INSTRUMENT_EXECUTION_DEVIATION=repr(dev),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    t0 = time.time()
    with open(os.path.join(out, "campaign.log"), "w", encoding="utf-8") as log:
        rc = subprocess.call(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--cell",
                sdl,
                str(seed),
                str(n_jobs),
                repr(spm),
                out,
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
        )
    return (cell, rc, time.time() - t0)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cell":
        (sdl, seed, n_jobs, spm, out) = sys.argv[2:7]
        run_cell(sdl, int(seed), int(n_jobs), float(spm), out)
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdl", nargs="*", default=SDLS, choices=SDLS)
    ap.add_argument(
        "--deviation",
        nargs="*",
        type=float,
        default=DEVIATIONS,
        help="standard deviation of the relative execution deviation",
    )
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--experiments", type=int, default=30, help="experiments per campaign")
    ap.add_argument(
        "--seconds-per-minute",
        type=float,
        default=60.0,
        help="wall-clock seconds per laboratory minute (60: real time)",
    )
    ap.add_argument("--workers", type=int, default=1, help="campaigns run at the same time")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "closed_loop"))
    a = ap.parse_args()
    cells = [
        (
            sdl,
            dev,
            seed,
            a.experiments,
            a.seconds_per_minute,
            os.path.join(a.out, "deviation_%g" % dev, "%s_seed%d" % (sdl, seed)),
        )
        for dev in a.deviation
        for sdl in a.sdl
        for seed in a.seeds
    ]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for (sdl, dev, seed, *_), rc, wall in ex.map(_launch, cells):
            print(
                "%-11s deviation %.2f seed %d  %s  (%.0f s)"
                % (sdl, dev, seed, "done" if rc == 0 else "failed", wall),
                flush=True,
            )


if __name__ == "__main__":
    main()
