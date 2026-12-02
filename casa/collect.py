"""Training trajectories of CASA on simulated campaigns."""

from __future__ import annotations
import contextlib
import io
import math
import numpy as np
import yaml
from casa import core as V
from casa.scheduler import rollback_unstarted
from casa.ppo import Recorder

_Q = io.StringIO
BO_DELAY_S = (5.0, 15.0)


def platform_info(cfg_path):
    y = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    seq = list(y["job_types"].values())[0]["sequence"]
    steps = {}
    for k, v in y["process_steps"].items():
        steps[k.split("_")[0]] = dict(
            machines=[m["id"] for m in v["machines"]], base=float(v["processing_time"]["base"])
        )
    tmax = (y.get("env_config") or {}).get("tmax_constraints") or []
    tmax = [(c["from_step"], c["to_step"], float(c["max_waiting_time"])) for c in tmax]
    return dict(seq=seq, steps=steps, tmax=tmax, raw=y)


def campaign_scale(info, n_jobs):
    (seq, steps) = (info["seq"], info["steps"])
    cp = sum((steps[s]["base"] for s in seq))
    load = {}
    for s in seq:
        load[s] = load.get(s, 0.0) + steps[s]["base"]
    lb_load = max((n_jobs * w / len(steps[s]["machines"]) for (s, w) in load.items()))
    return max(cp, lb_load)


def sample_windows(rng, info, n_jobs, p_none=0.4):
    if rng.random() < p_none:
        return []
    (seq, steps) = (info["seq"], info["steps"])
    Tc = campaign_scale(info, n_jobs)
    load = {}
    for s in seq:
        load[s] = load.get(s, 0.0) + steps[s]["base"] / len(steps[s]["machines"])
    bott = max(load, key=load.get)
    ends = set()
    for fs, ts, T in info["tmax"]:
        for pa, pb, _, _ in V.resolve_pairs(seq, [(fs, ts, T)]):
            ends.update([seq[pa], seq[pb], seq[pb - 1]])
    ends = sorted(ends) or list(steps)
    n_w = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
    out = []
    for _ in range(n_w):
        u = rng.random()
        step = (
            bott
            if u < 0.35
            else ends[rng.integers(len(ends))] if u < 0.7 else list(steps)[rng.integers(len(steps))]
        )
        ms = list(steps[step]["machines"])
        a = rng.uniform(0.05, 0.75) * Tc
        ln = math.exp(rng.uniform(math.log(0.03), math.log(0.35))) * Tc
        v = rng.random()
        if v < 0.4 or len(ms) == 1:
            k = 1
        elif v < 0.7:
            k = max(1, len(ms) // 2)
        else:
            k = len(ms)
        chosen = list(rng.choice(ms, size=k, replace=False))
        for m in chosen:
            j = rng.uniform(-0.05, 0.05) * Tc if rng.random() < 0.5 else 0.0
            aa = max(0.0, a + j)
            out.append(dict(resource=str(m), a=round(aa, 4), b=round(aa + ln, 4)))
    return out


def release_gurobi(env):
    buf = list(env.job_buffer.buffer)
    for k in range(len(buf), 0, -1):
        snap = env.graph.snapshot()
        try:
            env._build_static_subproblem(buf[:k])
            feasible = env._solve_milp(time_limit=0.5)["status"] == "ok"
        finally:
            env.graph.restore(snap)
        if feasible:
            return buf[:k]
    return []


def make_env(cfg_path, n_jobs):
    from sdl.env import SDLEnv
    from sdl.workload import DatasetGenerator

    raw = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    with contextlib.redirect_stdout(_Q()):
        env = SDLEnv(raw)
        (machines, seen) = ([], set())
        for step in raw["process_steps"].values():
            for m in step["machines"]:
                if m["id"] not in seen:
                    machines.append(m)
                    seen.add(m["id"])
        env.machines = env._init_machines(machines)
        env.machines.sort(key=lambda m: m.id)
        env.machines_dict = {m.id: m for m in env.machines}
        env.dataset_generator = DatasetGenerator(config_path=cfg_path)
    env.n_jobs = n_jobs
    return env


def check_bindings(env, info):
    for job in env.job_buffer.buffer:
        assert len(job.operations) == len(info["seq"]), "operation count differs from workflow"
        for i, od in enumerate(job.operations):
            step = info["seq"][i]
            assert od.get("op_type") == step, "op %s is %s, workflow says %s" % (
                od["id"],
                od.get("op_type"),
                step,
            )
            want = set(info["steps"][step]["machines"])
            got = set(od["processing_times"])
            assert got == want, "op %s instruments %s != declared %s" % (od["id"], got, want)
            assert all((p > 0 for p in od["processing_times"].values()))


def run_episode(
    env,
    info,
    sched,
    policy,
    seed,
    windows,
    greedy=False,
    record=True,
    release_time_limit=0.5,
    max_events=20000,
):
    import torch

    rng = np.random.RandomState(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    for sim in (
        getattr(env.dataset_generator, "parameter_generator", None),
        getattr(env, "parameter_generator", None),
    ):
        if sim is not None:
            sim.rng = np.random.RandomState(seed + 3000000)
            sim.job_counter = 0
    env.bo_delays_map = {
        "job_%d" % i: float(rng.uniform(*BO_DELAY_S)) / 60.0 for i in range(env.n_jobs)
    }
    with contextlib.redirect_stdout(_Q()):
        env.reset(seed=seed)
    check_bindings(env, info)
    env._unavailability_windows = list(windows)
    sched.refresh_machines()
    sched.set_windows(windows)
    rec = Recorder() if record else None
    st = dict(
        epochs=0, steps=0, forced=0, invalid_constructions=0, releases=0, release_fail=0, taus=[]
    )
    epoch_id = 0
    events = 0
    with contextlib.redirect_stdout(_Q()):
        while not env._check_all_jobs_completed() and events < max_events:
            events += 1
            if len(env.job_buffer.buffer) > 0:
                rel = release_gurobi(env)
                if rel:
                    for j in rel:
                        env.job_buffer.buffer.remove(j)
                    prev_ends = rollback_unstarted(env)
                    env._build_static_subproblem(rel)
                    env.graph._update_eligible_ops()
                    res = sched.construct(
                        policy,
                        greedy=greedy,
                        deadlock_guard=True,
                        recorder=rec,
                        prev_ends=prev_ends,
                        epoch_id=epoch_id,
                    )
                    epoch_id += 1
                    st["epochs"] += 1
                    st["releases"] += len(rel)
                    st["forced"] += res["forced"]
                    st["taus"].append(res["tau"])
                    if not res["success"]:
                        st["invalid_constructions"] += 1
                else:
                    st["release_fail"] += 1
            env._advance_time_and_inject_jobs()
    with contextlib.redirect_stdout(_Q()):
        st["completed"] = bool(env._check_all_jobs_completed())
    st["steps"] = len(rec) if rec is not None else 0
    st["makespan"] = max(
        [
            float(o.scheduled_end)
            for o in env.graph.operations.values()
            if o.is_completed or o.is_scheduled
        ]
        + [0.0]
    )
    (ok, reasons) = V.verify_construction(env, sched.pairs, windows, [], 0.0)
    st["tmax_viol"] = sum((1 for r in reasons if r[0] == "tmax"))
    st["overlap_viol"] = sum((1 for r in reasons if r[0] == "overlap"))
    out_win = 0
    wbm = V.windows_by_machine(windows)
    for o in env.graph.operations.values():
        if o.is_completed or o.is_scheduled:
            for a, b in wbm.get(o.scheduled_machine, ()):
                if o.scheduled_start < b - V.EPS and o.scheduled_end > a + V.EPS:
                    out_win += 1
    st["unavailability_viol"] = out_win
    st["n_windows"] = len(windows)
    st["tau_mean"] = float(np.mean(st.pop("taus"))) if st["epochs"] else float("nan")
    return (rec, st)
