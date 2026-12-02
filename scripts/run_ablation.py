"""Ablation of CASA on the cross-SDL benchmark (Supplementary Table 8): CASA without the deterministic
feasibility layer, without learned constraint conditioning, or without tau normalization."""

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
VARIANTS = {
    "no_feasibility": ("CASA_ABLATION_NO_FEASIBILITY", "1", os.path.join("checkpoints", "casa.pt")),
    "no_constraint": (
        "CASA_ABLATION_NO_CONSTRAINT",
        "1",
        os.path.join("results", "training", "casa_no_constraint", "best.pt"),
    ),
    "no_tau": (
        "CASA_ABLATION_FIXED_TAU",
        "100",
        os.path.join("results", "training", "casa_no_tau", "best.pt"),
    ),
}


def _cell(task):
    (variant, ckpt, sdl, seed, n_jobs, out) = task
    (key, value, _) = VARIANTS[variant]
    os.environ[key] = value
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from benchmark.methods import Benchmark, load_casa

    b = Benchmark(sdl, "main", n_jobs=n_jobs)
    workload = b.workload(seed)
    policy = load_casa(ckpt)
    r = b.run("casa", seed, policy=policy, workload=workload)
    r["variant"] = variant
    with open(out, "w", encoding="utf-8") as f:
        json.dump(r, f)
    return (sdl, seed, r["makespan"], r["valid"])


def main():
    from benchmark.methods import SDLS, SEEDS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--sdl", nargs="*", default=SDLS, choices=SDLS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--experiments", type=int, default=30, help="experiments per campaign")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="policy of the variant (default: checkpoints/casa.pt for no_feasibility, otherwise the run of "
        "train_casa.py with the same --ablation)",
    )
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ablation"))
    a = ap.parse_args()
    ckpt = a.checkpoint or os.path.join(ROOT, VARIANTS[a.variant][2])
    if not os.path.exists(ckpt):
        if a.variant == "no_feasibility":
            how = "--run casa, then pass --checkpoint %s" % os.path.join("results", "training", "casa", "best.pt")
        else:
            how = "--run casa_%s --ablation %s" % (a.variant, a.variant)
        raise SystemExit("no policy at %s; train it with: python scripts/train_casa.py %s" % (ckpt, how))
    out_dir = os.path.join(a.out, a.variant)
    os.makedirs(out_dir, exist_ok=True)
    tasks = [
        (
            a.variant,
            ckpt,
            sdl,
            seed,
            a.experiments,
            os.path.join(out_dir, "%s_seed%d.json" % (sdl, seed)),
        )
        for sdl in a.sdl
        for seed in a.seeds
    ]
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")
    ) as ex:
        for sdl, seed, mk, valid in ex.map(_cell, tasks):
            print(
                "%-15s seed %d  makespan %8.2f min  valid %d/%d"
                % (sdl, seed, mk, valid, a.experiments),
                flush=True,
            )


if __name__ == "__main__":
    main()
