"""Rolling-horizon release of experiments with CASA, and the audit of the executed schedule."""

from __future__ import annotations
import contextlib
import io
import time
import numpy as np
from casa import core as V
from casa.scheduler import rollback_unstarted

_Q = io.StringIO


def progressive_release(env, sched, policy):
    buf = list(env.job_buffer.buffer)
    tried = 0
    t0 = time.time()
    feas = list(buf)
    while feas:
        tried += 1
        snap = env.graph.snapshot()
        env._build_static_subproblem(list(feas))
        rollback_unstarted(env)
        res = sched.construct(policy, greedy=True, deadlock_guard=False)
        if res["success"]:
            return dict(
                success=True,
                released_jobs=list(feas),
                makespan=res["makespan"],
                schedule=res["schedule"],
                k_value=len(feas),
                combinations_tried=tried,
                time=time.time() - t0,
                tau=res["tau"],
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
        time=time.time() - t0,
        tau=None,
    )


def campaign_lb(env):
    (job_sum, cls) = ({}, {})
    for op in env.graph.operations.values():
        pm = min(op.processing_times.values())
        job_sum[op.job_id] = job_sum.get(op.job_id, 0.0) + pm
        k = frozenset(op.processing_times)
        cls[k] = cls.get(k, 0.0) + pm
    return max(max(job_sum.values()), max((v / len(k) for (k, v) in cls.items())))


def audit_executed(env, sched, windows):
    ops = list(env.graph.operations.values())
    (ok, reasons) = V.verify_construction(env, sched.pairs, windows, [], 0.0)
    out = dict(
        tmax=sum((1 for r in reasons if r[0] == "tmax")),
        overlap=sum((1 for r in reasons if r[0] == "overlap")),
    )
    wbm = V.windows_by_machine(windows)
    out["unavailability"] = sum(
        (
            1
            for o in ops
            if o.is_completed
            and any(
                (
                    o.scheduled_start < b - V.EPS and o.scheduled_end > a + V.EPS
                    for (a, b) in wbm.get(o.scheduled_machine, ())
                )
            )
        )
    )
    out["incompatible"] = sum(
        (1 for o in ops if o.is_completed and o.scheduled_machine not in o.processing_times)
    )
    out["precedence"] = 0
    byid = {o.id: o for o in ops}
    for o in ops:
        for p in o.predecessors:
            if byid[p].scheduled_end > o.scheduled_start + V.EPS:
                out["precedence"] += 1
    return out


def run_campaign(env, info, sched, policy, seed, windows, max_events=20000):
    import torch
    from casa.collect import BO_DELAY_S
    from casa.collect import check_bindings

    try:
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
        (evals, epochs, releases, events, t_sched) = (0, 0, 0, 0, 0.0)
        with contextlib.redirect_stdout(_Q()):
            while not env._check_all_jobs_completed() and events < max_events:
                events += 1
                if len(env.job_buffer.buffer) > 0:
                    r = progressive_release(env, sched, policy)
                    evals += r["combinations_tried"]
                    t_sched += r["time"]
                    epochs += 1
                    if r["success"]:
                        releases += r["k_value"]
                        for j in r["released_jobs"]:
                            env.job_buffer.buffer.remove(j)
                env._advance_time_and_inject_jobs()
        with contextlib.redirect_stdout(_Q()):
            complete = bool(env._check_all_jobs_completed())
        mk = max(
            [
                float(o.scheduled_end)
                for o in env.graph.operations.values()
                if o.is_completed or o.is_scheduled
            ]
            + [0.0]
        )
        aud = audit_executed(env, sched, windows)
        lb = campaign_lb(env)
        return dict(
            ok=True,
            complete=complete,
            mk=mk,
            lb=lb,
            ratio=mk / lb,
            evals=evals,
            epochs=epochs,
            releases=releases,
            sched_time=t_sched,
            viol=aud["tmax"]
            + aud["unavailability"]
            + aud["overlap"]
            + aud["precedence"]
            + aud["incompatible"],
            audit=aud,
            n_windows=len(windows),
        )
    except Exception as e:
        import traceback

        return dict(
            ok=False,
            complete=False,
            mk=1e309,
            lb=1.0,
            ratio=1e309,
            evals=0,
            viol=10**6,
            err="%s: %s" % (type(e).__name__, e),
            tb=traceback.format_exc()[-1500:],
        )
