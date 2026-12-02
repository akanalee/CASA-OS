"""Training of CASA on the thin-film deposition SDL (Supplementary Note 3); with --ablation, of the
ablated variants of Supplementary Table 8."""

import argparse
import json
import math
import os
import random
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import torch

CONFIG = os.path.join(ROOT, "configs", "deposition.yaml")
PROBE_SEEDS = [990001, 990002, 990003]
_W = {}


def _init_worker(n_jobs, p_none, gamma):
    torch.set_num_threads(1)
    import contextlib
    import io
    from casa.collect import make_env
    from casa.collect import platform_info
    from casa.ppo import PPO
    from casa.scheduler import ScheduleBuilder

    with contextlib.redirect_stdout(io.StringIO()):
        info = platform_info(CONFIG)
        env = make_env(CONFIG, n_jobs)
    _W.update(
        info=info,
        env=env,
        sched=ScheduleBuilder(env, info["seq"], env.tmax_constraints),
        stamp=None,
        ck_path=None,
        p_none=p_none,
        gamma=gamma,
        cache={},
        ppo=PPO(),
    )


def _load_bus(path, stamp):
    if _W["stamp"] != stamp:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        _W["ppo"].policy.load_state_dict(ck["policy"])
        _W["stamp"] = stamp


def _rollout(task):
    from casa.collect import run_episode
    from casa.collect import sample_windows
    from casa.ppo import discounted_returns

    (wpath, stamp, ep_idx, seed, traj_dir) = task
    _load_bus(wpath, stamp)
    (info, env, sched) = (_W["info"], _W["env"], _W["sched"])
    wins = sample_windows(np.random.default_rng(seed + 7919), info, env.n_jobs, p_none=_W["p_none"])
    t0 = time.time()
    (rec, st) = run_episode(
        env, info, sched, _W["ppo"].policy, seed, wins, greedy=False, record=True
    )
    tr = rec.pack()
    R = discounted_returns(tr["reward"], _W["gamma"], tr["epoch_of"])
    path = os.path.join(traj_dir, "ep%07d.pt" % ep_idx)
    torch.save(tr, path)
    st.update(
        seed=seed,
        wall=time.time() - t0,
        rsum=float(tr["reward"].sum()),
        n=int(tr["k"].numel()),
        ep=ep_idx,
    )
    return (path, R, st)


def _values(task):
    from casa.ppo import values_on

    (wpath, stamp, path) = task
    _load_bus(wpath, stamp)
    tr = torch.load(path, map_location="cpu", weights_only=False)
    return values_on(_W["ppo"].policy, tr)


def _grad(task):
    from casa.ppo import flat_grad
    from casa.ppo import grad_on_steps

    (wpath, stamp, items, ntot, eps_clip, vcoef, ecoef) = task
    _load_bus(wpath, stamp)
    pol = _W["ppo"].policy
    pol.zero_grad(set_to_none=True)
    cache = _W["cache"]
    sums = np.zeros(5)
    for path, idx, adv, tgt in items:
        tr = cache.get(path)
        if tr is None:
            if len(cache) > 12:
                cache.clear()
            tr = cache[path] = torch.load(path, map_location="cpu", weights_only=False)
        sums += np.array(grad_on_steps(pol, tr, idx, adv, tgt, ntot, eps_clip, vcoef, ecoef))
    return (flat_grad(pol), sums)


def _probe(task):
    from casa.collect import sample_windows
    from casa.deploy import run_campaign

    (ck_path, seed, with_w) = task
    if _W["ck_path"] != ck_path:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        _W["ppo"].policy.load_state_dict(ck["policy"])
        _W["ck_path"] = ck_path
    (info, env, sched) = (_W["info"], _W["env"], _W["sched"])
    wins = (
        sample_windows(np.random.default_rng(seed + 31337), info, env.n_jobs, p_none=0.0)
        if with_w
        else []
    )
    t0 = time.time()
    r = run_campaign(env, info, sched, _W["ppo"].policy, seed, wins)
    r.update(seed=seed, with_w=with_w, wall=time.time() - t0)
    return r


def probe_key(rows):
    inc = sum((0 if r.get("ok") and r.get("complete") else 1 for r in rows))
    viol = sum((int(r.get("viol", 10**6)) for r in rows))
    good = [
        r["ratio"] for r in rows if r.get("ok") and r.get("complete") and math.isfinite(r["ratio"])
    ]
    ratio = float(np.mean(good)) if good else math.inf
    return (inc, viol, round(ratio, 5))


def lpt_shards(sizes, n):
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    load = [0] * n
    out = [[] for _ in range(n)]
    for i in order:
        j = int(np.argmin(load))
        out[j].append(i)
        load[j] += sizes[i]
    return [s for s in out if s]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="casa", help="name of the training run (output directory)")
    ap.add_argument(
        "--ablation",
        default="none",
        choices=["none", "no_constraint", "no_tau"],
        help="train CASA without learned constraint conditioning or without tau normalization",
    )
    ap.add_argument("--iters", type=int, default=1000, help="training iterations")
    ap.add_argument("--k", type=int, default=24, help="episodes per iteration")
    ap.add_argument("--workers", type=int, default=24, help="rollout worker processes")
    ap.add_argument("--probe-workers", type=int, default=3)
    ap.add_argument("--train-jobs", type=int, default=36, help="experiments per training campaign")
    ap.add_argument("--probe-jobs", type=int, default=30)
    ap.add_argument(
        "--p-none",
        type=float,
        default=0.4,
        help="share of episodes without instrument unavailability",
    )
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--k-epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--target-kl", type=float, default=0.08)
    ap.add_argument("--decay-step", type=int, default=50)
    ap.add_argument("--decay-ratio", type=float, default=0.95)
    ap.add_argument("--ecoef", type=float, default=0.001, help="entropy coefficient")
    ap.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--update",
        default="gpu",
        choices=["gpu", "cpu"],
        help="gpu: the update runs on the GPU in this process; cpu: on the worker pool",
    )
    args = ap.parse_args()
    if args.ablation == "no_constraint":
        os.environ["CASA_ABLATION_NO_CONSTRAINT"] = "1"
    elif args.ablation == "no_tau":
        os.environ["CASA_ABLATION_FIXED_TAU"] = "100"
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures import as_completed
    from casa.ppo import PPO
    from casa.ppo import set_flat_grad
    from casa.ppo import update_local
    from casa.ppo import advantages

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    K = args.k
    run_dir = os.path.join(ROOT, "results", "training", args.run)
    ck_dir = os.path.join(run_dir, "ckpts")
    traj_dir = os.path.join(run_dir, "traj")
    os.makedirs(ck_dir, exist_ok=True)
    os.makedirs(traj_dir, exist_ok=True)
    bus = os.path.join(run_dir, "bus.pt")
    logp = os.path.join(run_dir, "log.jsonl")
    probep = os.path.join(run_dir, "probe.jsonl")
    ppo = PPO(
        lr=args.lr,
        k_epochs=args.k_epochs,
        gamma=args.gamma,
        ecoef=args.ecoef,
        decay_step=args.decay_step,
        decay_ratio=args.decay_ratio,
        minibatches=args.minibatches,
        target_kl=args.target_kl,
    )
    device = None
    if args.update == "gpu":
        if not torch.cuda.is_available():
            raise SystemExit("--update gpu requested but CUDA is not available")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda")
        ppo.policy.to(device)
        print("  update on %s" % torch.cuda.get_device_name(0), flush=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            dict(
                vars(args),
                probe_seeds=PROBE_SEEDS,
                hparams=ppo.hparams,
                n_params=sum((p.numel() for p in ppo.policy.parameters())),
            ),
            f,
            indent=1,
        )
    pool = ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.train_jobs, args.p_none, ppo.gamma),
    )
    ppool = ProcessPoolExecutor(
        max_workers=args.probe_workers,
        initializer=_init_worker,
        initargs=(args.probe_jobs, 0.0, ppo.gamma),
    )
    pending = {}
    best = None

    def publish(stamp):
        tmp = bus + ".tmp"
        torch.save(
            dict(
                policy={k: v.detach().cpu() for (k, v) in ppo.policy.state_dict().items()},
                stamp=stamp,
            ),
            tmp,
        )
        os.replace(tmp, bus)
        return stamp

    def submit_probe(ck_path, it):
        pending[ck_path] = (
            it,
            [ppool.submit(_probe, (ck_path, s, w)) for s in PROBE_SEEDS for w in (False, True)],
        )

    def harvest(block=False):
        nonlocal best
        done = []
        for ck, (it, futs) in list(pending.items()):
            if not (block or all((f.done() for f in futs))):
                continue
            rows = [f.result() for f in futs]
            key = probe_key(rows)
            rec = dict(
                it=it,
                key=list(key),
                ck=os.path.basename(ck),
                ratio=round(float(np.mean([r["ratio"] for r in rows])), 4),
                mk=round(float(np.mean([r["mk"] for r in rows])), 2),
                evals=float(np.mean([r.get("evals", 0) for r in rows])),
                viol=int(sum((r.get("viol", 0) for r in rows))),
                rows=[{k: v for (k, v) in r.items() if k != "tb"} for r in rows],
            )
            with open(probep, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            tag = ""
            if best is None or tuple(key) < tuple(best[0]):
                best = (tuple(key), it)
                shutil.copyfile(ck, os.path.join(run_dir, "best.pt"))
                tag = "  <- best"
            print(
                "     [probe it%04d] incomplete=%d viol=%d ratio=%.4f evals=%.0f%s"
                % (it, key[0], key[1], key[2], rec["evals"], tag),
                flush=True,
            )
            done.append(ck)
        for ck in done:
            pending.pop(ck)

    print(
        "run %s | K=%d workers=%d probe_workers=%d | %d iterations"
        % (args.run, K, args.workers, args.probe_workers, args.iters),
        flush=True,
    )
    print("  hparams %s" % ppo.hparams, flush=True)
    p0 = os.path.join(ck_dir, "init.pt")
    ppo.save(p0, extra=dict(it=-1))
    submit_probe(p0, -1)
    print(
        "%5s %8s %8s %6s %6s %6s %7s %7s %7s %7s %6s %8s %6s %6s"
        % (
            "it",
            "reward",
            "mk",
            "forced",
            "Tviol",
            "steps",
            "pLoss",
            "vLoss",
            "ent",
            "KL",
            "ep",
            "lr",
            "coll",
            "upd",
        ),
        flush=True,
    )

    def submit_batch(it_):
        stamp_ = publish(("c", it_))
        seed_base = args.seed * 1000003 + it_ * 1009
        tasks = [(bus, stamp_, it_ * K + i, seed_base + i, traj_dir) for i in range(K)]
        return ([pool.submit(_rollout, t) for t in tasks], time.time())

    (futs, t_sub) = submit_batch(0)
    for it in range(args.iters):
        t0 = time.time()
        got = [f.result() for f in as_completed(futs)]
        got.sort(key=lambda g: g[2]["ep"])
        t_coll = time.time() - t_sub
        t_wait = time.time() - t0
        harvest()
        t1 = time.time()
        paths = [g[0] for g in got]
        R = [g[1] for g in got]
        allR = torch.cat(R)
        ppo.ret_std = (1 - ppo.ret_alpha) * ppo.ret_std + ppo.ret_alpha * (
            float(allR.std()) + 1e-08
        )
        tgt = [r / ppo.ret_std for r in R]
        steps_all = [(i, j) for i in range(len(paths)) for j in range(R[i].numel())]
        (n_epochs_done, kl_last) = (0, 0.0)
        sums_tot = np.zeros(5)
        if device is not None:
            trs = [torch.load(p_, map_location="cpu", weights_only=False) for p_ in paths]
            (sums_tot, n_epochs_done, kl_last) = update_local(ppo, trs, tgt, device)
            del trs
        else:
            n_published = 0
            for ep in range(ppo.k_epochs):
                stamp = publish(("v", it, ep))
                vals = list(pool.map(_values, [(bus, stamp, p_) for p_ in paths]))
                adv = advantages(vals, tgt)
                random.shuffle(steps_all)
                mbs = np.array_split(np.arange(len(steps_all)), ppo.minibatches)
                (kl_sum, kl_n) = (0.0, 0)
                for mb in mbs:
                    per = {}
                    for q in mb:
                        (i, j) = steps_all[q]
                        per.setdefault(i, []).append(j)
                    ntot = len(mb)
                    trajs = sorted(per)
                    shards = lpt_shards([len(per[i]) for i in trajs], args.workers)
                    stamp = publish(("u", it, ep, n_published))
                    n_published += 1
                    gtasks = []
                    for sh in shards:
                        items = []
                        for s in sh:
                            i = trajs[s]
                            idx = torch.tensor(sorted(per[i]), dtype=torch.long)
                            items.append((paths[i], idx, adv[i], tgt[i]))
                        gtasks.append((bus, stamp, items, ntot, ppo.eps_clip, ppo.vcoef, ppo.ecoef))
                    res = list(pool.map(_grad, gtasks))
                    g = res[0][0].clone()
                    for r in res[1:]:
                        g += r[0]
                    s = sum((r[1] for r in res))
                    sums_tot += s
                    kl_sum += s[3]
                    kl_n += s[4]
                    set_flat_grad(ppo.policy, g)
                    torch.nn.utils.clip_grad_norm_(ppo.policy.parameters(), max_norm=1.0)
                    ppo.opt.step()
                    ppo.opt.zero_grad(set_to_none=True)
                n_epochs_done += 1
                kl_last = kl_sum / max(1, kl_n)
                if abs(kl_last) > ppo.target_kl:
                    break
        ppo.sched.step()
        t_upd = time.time() - t1
        if it + 1 < args.iters:
            (futs, t_sub) = submit_batch(it + 1)
        for p in paths:
            os.remove(p)
        cpath = os.path.join(ck_dir, "it%04d.pt" % it)
        ppo.save(cpath, extra=dict(it=it))
        stats = [g[2] for g in got]
        n_steps = max(1.0, sums_tot[4])
        row = dict(
            it=it,
            k=len(got),
            reward=float(np.mean([s["rsum"] for s in stats])),
            mk=float(np.mean([s["makespan"] for s in stats])),
            forced=float(np.mean([s["forced"] for s in stats])),
            tmax_viol=float(np.mean([s["tmax_viol"] for s in stats])),
            unavailability_viol=float(np.mean([s["unavailability_viol"] for s in stats])),
            steps=float(np.mean([s["n"] for s in stats])),
            epochs=float(np.mean([s["epochs"] for s in stats])),
            incomplete=int(sum((0 if s["completed"] else 1 for s in stats))),
            ploss=float(sums_tot[0] / n_steps),
            vloss=float(sums_tot[1] / n_steps),
            entropy=float(sums_tot[2] / n_steps),
            kl=float(kl_last),
            ppo_epochs=n_epochs_done,
            lr=ppo.lr(),
            ret_std=ppo.ret_std,
            coll_s=round(t_coll, 1),
            upd_s=round(t_upd, 1),
            wait_s=round(t_wait, 1),
            it_s=round(time.time() - t0, 1),
        )
        with open(logp, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(
            "%5d %8.3f %8.1f %6.1f %6.2f %6.0f %7.4f %7.4f %7.3f %7.4f %6d %8.2e %6.1f %6.1f"
            % (
                it,
                row["reward"],
                row["mk"],
                row["forced"],
                row["tmax_viol"],
                row["steps"],
                row["ploss"],
                row["vloss"],
                row["entropy"],
                row["kl"],
                n_epochs_done,
                row["lr"],
                t_coll,
                t_upd,
            ),
            flush=True,
        )
        if len(pending) < 2 or it % 10 == 0:
            submit_probe(cpath, it)
    harvest(block=True)
    pool.shutdown()
    ppool.shutdown()
    print("finished; best %s" % (best,), flush=True)


if __name__ == "__main__":
    main()
