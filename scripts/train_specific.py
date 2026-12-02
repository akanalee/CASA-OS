"""Training of the source-specific DRL scheduler on the thin-film deposition SDL."""

import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
import numpy as np
import torch
from specific.training.config import get_default_config
from specific.training.trainer import Trainer
from specific.training.ppo import PPO
from specific.training.evaluate import greedy_rollout
from specific.training.collect import Collector
from specific.training.collect import quiet
from specific.training.update import ParallelUpdater


def build_parent(args):
    pc = get_default_config()
    pc.device = args.device
    pc.lr = args.lr
    pc.k_epochs = args.k_epochs
    pc.gamma = args.gamma
    pc.decay_step_size = args.decay_step_size
    pc.decay_ratio = args.decay_ratio
    cfg = os.path.join(_ROOT, "configs", "deposition.yaml")
    with quiet():
        tr = Trainer(cfg, pc)
        if args.n_j and args.n_j != pc.n_j:
            pc.n_j = args.n_j
            tr.ppo = PPO(pc)
    tr.env.n_jobs = args.probe_jobs
    assert pc.input_dim == 5, "the scheduler uses five operation features"
    assert pc.n_j >= max(
        args.train_jobs, args.probe_jobs
    ), "padded candidate dimension n_j=%d is below the workload (%d/%d); raise --n-j" % (
        pc.n_j,
        args.train_jobs,
        args.probe_jobs,
    )
    return (tr, cfg, pc)


def save_state(ppo, path):
    torch.save(
        {"job_actor": ppo.policy_job.state_dict(), "mch_actor": ppo.policy_mch.state_dict()}, path
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads-per-worker", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--k-epochs", type=int, default=3)
    ap.add_argument("--target-kl", type=float, default=0.0)
    ap.add_argument("--train-jobs", type=int, default=30)
    ap.add_argument("--probe-jobs", type=int, default=30)
    ap.add_argument("--n-j", type=int, default=0)
    ap.add_argument("--decay-step-size", type=int, default=50)
    ap.add_argument("--decay-ratio", type=float, default=0.95)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-seed", type=int, default=99991)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--out", default="results/training/specific/specific.pt")
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    if args.device == "cuda" and (not torch.cuda.is_available()):
        raise SystemExit("--device cuda requested but CUDA is not available")
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    (tr, cfg, pc) = build_parent(args)
    out = os.path.join(_ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    logp = args.log or os.path.splitext(out)[0] + "_log.jsonl"
    weights_bus = os.path.splitext(out)[0] + "_bus.pt"
    ckpt = os.path.splitext(out)[0] + "_last.pt"
    hist = os.path.splitext(out)[0] + "_ckpts"
    os.makedirs(hist, exist_ok=True)
    traj_dir = os.path.splitext(out)[0] + "_traj"
    (ep_counter, best) = (0, None)
    collector = Collector(
        _ROOT,
        cfg,
        pc.n_j,
        args.lr,
        args.k_epochs,
        args.train_jobs,
        args.workers,
        args.threads_per_worker,
        weights_bus,
        args.gamma,
    )
    updater = ParallelUpdater(
        collector.pool, tr.ppo, weights_bus, n_shards=max(1, args.workers), cache=True
    )

    def probe():
        tr.env.n_jobs = args.probe_jobs
        return greedy_rollout(tr, seed=args.eval_seed)

    n_par = sum((p.numel() for p in tr.ppo.policy_job.parameters())) + sum(
        (p.numel() for p in tr.ppo.policy_mch.parameters())
    )
    print(
        "K=%d workers=%d train_jobs=%d probe_jobs=%d"
        % (args.k, args.workers, args.train_jobs, args.probe_jobs)
    )
    print(
        "  device=%s  lr=%g  k_epochs=%d  gamma=%g  target_kl=%g  n_j=%d  n_mch=%d  params=%d"
        % (
            args.device,
            args.lr,
            args.k_epochs,
            args.gamma,
            args.target_kl,
            pc.n_j,
            pc.n_machines,
            n_par,
        )
    )
    p0 = probe()
    print(
        "  [probe @ it0] mk=%.1f tmax=%d completed=%s"
        % (p0["makespan"], p0["tmax_viol"], p0["completed"])
    )
    print(
        "%4s %9s %7s %6s %7s %7s %7s %6s %7s %7s"
        % ("it", "reward", "mk", "tmaxV", "jobL", "KL", "pMk", "pTmax", "coll_s", "upd_s")
    )
    with open(logp, "a", encoding="utf-8") as logf:
        for it in range(args.iters):
            t0 = time.time()
            got = collector.collect(
                tr.ppo,
                args.k,
                ep_counter,
                seed_base=args.seed * 100003 + it * 1009,
                n_jobs=args.train_jobs,
                traj_dir=traj_dir,
            )
            ep_counter += args.k
            t_coll = time.time() - t0
            paths = [g[0] for g in got]
            rets = {g[0]: g[1] for g in got}
            rewards = [g[2] for g in got]
            mks = [g[3] for g in got]
            tmaxs = [g[4] for g in got]
            steps = [g[5] for g in got]
            t1 = time.time()
            with quiet():
                (jl, ml, kl) = updater.update(
                    paths, rets, k_epochs=args.k_epochs, target_kl=args.target_kl
                )
            t_upd = time.time() - t1
            for q in paths:
                os.remove(q)
            row = dict(
                it=it,
                reward=float(np.mean(rewards)),
                mk=float(np.mean(mks)),
                tmax=float(np.mean(tmaxs)),
                steps=float(np.mean(steps)),
                job_loss=float(jl),
                mch_loss=float(ml),
                kl=float(kl),
                lr=float(tr.ppo.job_optimizer.param_groups[0]["lr"]),
                coll_s=round(t_coll, 1),
                upd_s=round(t_upd, 1),
                k=len(got),
            )
            if it % args.eval_every == 0 or it == args.iters - 1:
                p = probe()
                row.update(
                    probe_mk=float(p["makespan"]),
                    probe_tmax=int(p["tmax_viol"]),
                    probe_completed=bool(p["completed"]),
                )
                print(
                    "%4d %9.2f %7.1f %6.1f %7.3f %7.4f %7.1f %6d %7.1f %7.1f"
                    % (
                        it,
                        row["reward"],
                        row["mk"],
                        row["tmax"],
                        jl,
                        kl,
                        p["makespan"],
                        p["tmax_viol"],
                        t_coll,
                        t_upd,
                    ),
                    flush=True,
                )
                key = (p["tmax_viol"], p["makespan"])
                if best is None or key < best[0]:
                    best = (key, it)
                    bpath = os.path.join(
                        hist, "best_it%04d_tmax%d_mk%.1f.pt" % (it, p["tmax_viol"], p["makespan"])
                    )
                    with quiet():
                        tr.ppo.save(out)
                        tr.ppo.save(bpath)
                    print(
                        "     [best -> %s  and  %s]" % (args.out, os.path.basename(bpath)),
                        flush=True,
                    )
            else:
                print(
                    "%4d %9.2f %7.1f %6.1f %7.3f %7.4f %7s %6s %7.1f %7.1f"
                    % (it, row["reward"], row["mk"], row["tmax"], jl, kl, "-", "-", t_coll, t_upd),
                    flush=True,
                )
            logf.write(json.dumps(row) + "\n")
            logf.flush()
            if it % args.save_every == 0 or it == args.iters - 1:
                save_state(tr.ppo, ckpt)
                save_state(tr.ppo, os.path.join(hist, "it%04d.pt" % it))
    collector.close()
    print(
        "finished; best (violations, makespan) = %s at iteration %s; %s"
        % (best[0] if best else None, best[1] if best else None, args.out)
    )


if __name__ == "__main__":
    main()
