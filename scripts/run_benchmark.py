"""Event-driven scheduling benchmarks across the five SDLs (Supplementary Tables 7 and 9): CASA, the
source-specific DRL scheduler and the MILP, without and with instrument unavailability."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
CHECKPOINTS = {
    "casa": os.path.join(ROOT, "checkpoints", "casa.pt"),
    "specific": os.path.join(ROOT, "checkpoints", "specific.pt"),
    "milp": None,
}


def _cell(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from benchmark.methods import Benchmark, load_policy

    (method, ckpt, bench, sdl, seed, n_jobs, out) = task
    b = Benchmark(sdl, bench, n_jobs=n_jobs)
    workload = b.workload(seed)
    policy = load_policy(method, ckpt)
    r = b.run(method, seed, policy=policy, workload=workload)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(r, f)
    return (sdl, seed, r["makespan"], r["valid"])


def main():
    from benchmark.methods import METHODS, SDLS, SEEDS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", choices=["main", "unavailability"], default="main")
    ap.add_argument("--method", choices=METHODS, default="casa")
    ap.add_argument("--sdl", nargs="*", default=SDLS, choices=SDLS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--experiments", type=int, default=30, help="experiments per campaign")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "benchmark"))
    a = ap.parse_args()
    ckpt = a.checkpoint or CHECKPOINTS[a.method]
    out_dir = os.path.join(a.out, a.benchmark, a.method)
    os.makedirs(out_dir, exist_ok=True)
    tasks = [
        (
            a.method,
            ckpt,
            a.benchmark,
            sdl,
            seed,
            a.experiments,
            os.path.join(out_dir, "%s_seed%d.json" % (sdl, seed)),
        )
        for sdl in a.sdl
        for seed in a.seeds
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for sdl, seed, mk, valid in ex.map(_cell, tasks):
            print(
                "%-15s seed %d  makespan %8.2f min  valid %d/%d"
                % (sdl, seed, mk, valid, a.experiments),
                flush=True,
            )


if __name__ == "__main__":
    main()
