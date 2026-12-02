"""Scheduling methods of the event-driven benchmarks: CASA, the source-specific DRL scheduler and the MILP,
each releasing experiments through the rolling-horizon release of CASA-OS."""

import contextlib
import io
import os
import time
import numpy as np
import torch
from benchmark import engine as E
from sdl import unavailability as unav
from casa import core as V
from casa.collect import check_bindings, platform_info
from casa.deploy import audit_executed, campaign_lb, progressive_release
from casa.scheduler import ScheduleBuilder, rollback_unstarted

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SDLS = ["deposition", "benzylation", "buchwald", "suzuki", "perovskite"]
SEEDS = [11111, 22222, 33333, 44444, 55555]
BENCHMARKS = {"main": ".yaml", "unavailability": "_unavailability.yaml"}
METHODS = ("casa", "specific", "milp")
MILP_TIME_LIMIT = 300
MILP_EPS = 0.001


def config_path(sdl, bench):
    return os.path.join(ROOT, "configs", "benchmark", sdl + BENCHMARKS[bench])


def _release_with(env, sched, build, eps=None):
    buf = list(env.job_buffer.buffer)
    tried = 0
    feas = list(buf)
    while feas:
        tried += 1
        snap = env.graph.snapshot()
        env._build_static_subproblem(list(feas))
        rollback_unstarted(env)
        t_k = float(env.current_time)
        before = {
            oid for (oid, o) in env.graph.operations.items() if o.is_scheduled or o.is_completed
        }
        schedule = build(env)
        if schedule is not None:
            built = [
                oid
                for (oid, o) in env.graph.operations.items()
                if o.is_scheduled and (not o.is_completed) and (oid not in before)
            ]
            saved_eps = V.EPS
            try:
                if eps is not None:
                    V.EPS = eps
                (ok, _) = V.verify_construction(env, sched.pairs, sched.windows, built, t_k)
            finally:
                V.EPS = saved_eps
            if ok:
                mk = max(
                    [
                        float(o.scheduled_end)
                        for o in env.graph.operations.values()
                        if o.is_scheduled or o.is_completed
                    ]
                    + [t_k]
                )
                return dict(
                    success=True,
                    released_jobs=list(feas),
                    makespan=mk,
                    schedule=schedule,
                    k_value=len(feas),
                    combinations_tried=tried,
                )
        env.graph.restore(snap)
        feas = feas[:-1]
    return dict(
        success=False,
        released_jobs=[],
        makespan=0.0,
        schedule=[],
        k_value=0,
        combinations_tried=tried,
    )


def _milp_release(env, sched, windows):
    env._unavailability_windows = [dict(w) for w in windows]

    def build(e):
        r = E._schedule_with_milp(e, time_limit=MILP_TIME_LIMIT, mip_gap_abs=None)
        return r["schedule"] if r["success"] else None

    with contextlib.redirect_stdout(io.StringIO()):
        return _release_with(env, sched, build, eps=MILP_EPS)


class Benchmark(E.CampaignSimulator):

    def __init__(self, sdl, bench, n_jobs=30):
        cfg = config_path(sdl, bench)
        with contextlib.redirect_stdout(io.StringIO()):
            super().__init__(env_config_path=cfg)
        self.episode_n_jobs = n_jobs
        self.with_unavailability = bench == "unavailability"
        self.sdl = sdl
        self.bench = bench
        self.info = platform_info(cfg)

    def workload(self, seed):
        with contextlib.redirect_stdout(io.StringIO()):
            return self._pre_generate_jobs(seed, n_jobs=self.episode_n_jobs)

    def run(self, method, seed, policy=None, workload=None):
        assert method in METHODS
        n_jobs = self.episode_n_jobs
        (jobs, bo) = workload if workload is not None else self.workload(seed)
        windows = (
            unav.windows_from_config(self.env_config_raw) if self.bench == "unavailability" else []
        )
        ctx = dict(env=None, epochs=0)

        def scheduler(env):
            s = getattr(env, "_casa_scheduler", None)
            if s is None:
                s = ScheduleBuilder(env, self.info["seq"], env.tmax_constraints)
                s.set_windows(windows)
                env._casa_scheduler = s
            return s

        def kernel(env):
            ctx["env"] = env
            check_bindings(env, self.info)
            ctx["epochs"] += 1
            if method == "milp":
                return _milp_release(env, scheduler(env), windows)
            r = progressive_release(env, scheduler(env), policy)
            return r

        np.random.seed(seed)
        torch.manual_seed(seed)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            r = self.run_episode(kernel, seed=seed, pregenerated_jobs=jobs, bo_delays=bo)
        wall = time.time() - t0
        env = ctx["env"]
        ops = list(env.graph.operations.values())
        done = [o for o in ops if o.is_completed]
        mk_exec = max([float(o.scheduled_end) for o in done] + [0.0])
        jobs_done = {o.job_id for o in done}
        complete = (
            len(done) == len(ops)
            and len({o.job_id for o in ops}) == n_jobs
            and (not r.get("livelocked"))
        )
        sched = getattr(env, "_casa_scheduler", None) or ScheduleBuilder(
            env, self.info["seq"], env.tmax_constraints
        )
        aud = audit_executed(env, sched, windows)
        rh = r.get("release_history", []) or []
        failed = int(r.get("failed_experiments", 0))
        return dict(
            sdl=self.sdl,
            benchmark=self.bench,
            method=method,
            seed=seed,
            complete=bool(complete),
            n_done_jobs=len(jobs_done),
            makespan=mk_exec,
            tmax=int(r["tmax_violations"]),
            avail=int(r.get("unavailability_violations", 0)),
            failed=failed,
            valid=n_jobs - failed,
            evals=sum((int(e.get("combinations_tried", 0)) for e in rh)),
            releases=sum((1 for e in rh if e.get("success", True))),
            epochs=ctx["epochs"],
            solve_time=float(r["total_solve_time"]),
            wall=wall,
            audit=aud,
            audit_viol=sum(aud.values()),
            lb=campaign_lb(env),
            livelocked=bool(r.get("livelocked")),
            final_schedule=[
                dict(
                    op=o.id,
                    job=o.job_id,
                    k=o.op_index,
                    machine=o.scheduled_machine,
                    start=float(o.scheduled_start),
                    end=float(o.scheduled_end),
                )
                for o in env.graph.operations.values()
            ],
        )


def load_casa(path):
    from casa.ppo import PPO

    ppo = PPO()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ppo.policy.load_state_dict(ck["policy"])
    ppo.policy.eval()
    return ppo.policy


def load_policy(method, path):
    if method == "casa":
        return load_casa(path)
    if method == "specific":
        from specific.policy import SpecificPolicy

        return SpecificPolicy(path)
    return None
