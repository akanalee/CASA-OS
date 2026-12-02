"""Rolling-horizon scheduling and release of CASA-OS during closed-loop execution."""

import os
import time
import types
import torch
import numpy as np
import yaml
from sdl.env import SDLEnv


def _update_rescheduling_horizon(env, elapsed_real_seconds):
    spm = float(getattr(env, "_seconds_per_minute", 0.0) or 0.0)
    if spm <= 0.0:
        return
    cost_min = float(elapsed_real_seconds) / spm
    prev = float(getattr(env, "_rescheduling_horizon_min", 0.0) or 0.0)
    _floor_min = 30.0 / 60.0
    env._rescheduling_horizon_min = max(min(max(cost_min * 2.0, prev * 0.5), 2.0), _floor_min)


def _unavailable_windows(env):
    w = getattr(env, "_unavailability_windows", None)
    if w:
        return w
    return []


def global_reschedule(env, adapter):
    try:
        return _global_reschedule_impl(env, adapter)
    finally:
        _cd = getattr(env, "_dispatch_thread", None)
        if _cd is not None:
            _cd.end()


def _global_reschedule_impl(env, adapter):
    _sync = getattr(env, "_execution_sync", None)
    if not _sync is None:
        _sync()
    time_start = time.time()
    rollback_start = time.time()
    machines_to_update = set()
    rollback_count = 0
    _horizon = float(getattr(env, "_rescheduling_horizon_min", 0.0) or 0.0)
    _plan_capture = {
        "ops": dict(
            (
                (
                    _o.id,
                    (
                        bool(_o.is_scheduled),
                        _o.scheduled_machine,
                        float(_o.scheduled_start),
                        float(_o.scheduled_end),
                    ),
                )
                for _o in env.graph.operations.values()
                if not getattr(_o, "is_completed", False)
            )
        ),
        "scheduled": set(env.graph.scheduled_ops),
        "mach": dict(
            (
                (_m, float(getattr(_mm, "available_time", 0.0)))
                for (_m, _mm) in env.graph.machines.items()
            )
        ),
    }
    for op in env.graph.operations.values():
        if not op.is_completed and op.is_scheduled:
            if op.scheduled_start > env.current_time + max(0.0001, _horizon):
                rollback_count += 1
                if op.scheduled_machine:
                    machines_to_update.add(op.scheduled_machine)
                op.is_scheduled = False
                op.scheduled_machine = None
                op.scheduled_start = 0.0
                op.scheduled_end = 0.0
                if op.id in env.graph.scheduled_ops:
                    env.graph.scheduled_ops.remove(op.id)
    _cd = getattr(env, "_dispatch_thread", None)
    if _cd is not None:
        _cd.begin(env)
    for m_id, machine in env.graph.machines.items():
        running_ops = [
            op
            for op in env.graph.operations.values()
            if op.scheduled_machine == m_id and op.is_scheduled and (not op.is_completed)
        ]
        if m_id in machines_to_update:
            _floor = float(env.current_time)
            for _w in _unavailable_windows(env) or ():
                if _w.get("resource") != m_id:
                    continue
                if float(_w["a"]) - 1e-09 <= _floor <= float(_w["b"]) + 1e-09:
                    _floor = max(_floor, float(_w["b"]))
            machine.available_time = (
                max(_floor, max((op.scheduled_end for op in running_ops)))
                if running_ops
                else _floor
            )
        elif running_ops:
            machine.available_time = max(
                float(machine.available_time),
                float(env.current_time),
                max((op.scheduled_end for op in running_ops)),
            )
    env.graph._update_eligible_ops()
    rollback_time = time.time() - rollback_start
    schedule_start = time.time()
    result = _schedule_with_casa(env)
    schedule_time = time.time() - schedule_start
    total_time = time.time() - time_start
    if not result.get("success"):
        for _oid, (_sch, _m, _st, _en) in _plan_capture["ops"].items():
            _o = env.graph.operations.get(_oid)
            if _o is None or getattr(_o, "is_completed", False):
                continue
            _o.is_scheduled = _sch
            _o.scheduled_machine = _m
            _o.scheduled_start = _st
            _o.scheduled_end = _en
        env.graph.scheduled_ops.clear()
        env.graph.scheduled_ops.update(
            (_oid for _oid in _plan_capture["scheduled"] if _oid in env.graph.operations)
        )
        for _m, _av in _plan_capture["mach"].items():
            _mm = env.graph.machines.get(_m)
            if _mm is not None:
                _mm.available_time = _av
        env.graph._update_eligible_ops()
    result["rollback_count"] = rollback_count
    result["scheduled_count"] = len(result.get("schedule", []))
    result["time_breakdown"] = {
        "rollback": rollback_time,
        "scheduling": schedule_time,
        "total": total_time,
    }
    return result


_CASA = {}
CHECKPOINT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints", "casa.pt"
)


def _casa_policy():
    if "policy" not in _CASA:
        from casa.ppo import PPO

        ppo_ = PPO()
        ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        ppo_.policy.load_state_dict(ck["policy"])
        ppo_.policy.eval()
        _CASA["policy"] = ppo_.policy
        _CASA["margin"] = 9.0 / 60.0
    return _CASA["policy"]


def _schedule_with_casa(env):
    policy = _casa_policy()
    sched = getattr(env, "_casa_scheduler", None)
    if sched is None:
        from casa.scheduler import ScheduleBuilder

        ops = sorted(env.graph.operations.values(), key=lambda o: (o.job_id, o.op_index))
        job0 = ops[0].job_id
        seq = [o.op_type for o in ops if o.job_id == job0]
        for o in ops:
            assert o.op_type == seq[o.op_index], (o.id, o.op_type, seq)
        _tol = float(env._get_conf("execution_tolerance", 0.0) or 0.0)
        _stages = env._execution.fleet.platform["stages"]

        def _spread(step):
            return 2.0 * _tol * float(_stages[step]["base"]) + 0.05

        tmax = [
            (f, t, float(T) - _CASA["margin"] - _spread(f)) for (f, t, T) in env.tmax_constraints
        ]
        sched = ScheduleBuilder(env, seq, tmax)
        env._casa_scheduler = sched
        env._anchor_shift = {
            a: _spread(env.tmax_constraints[ci][0]) for (a, b, T, ci) in sched.pairs
        }
        env._early_dispatch = True
        env._upstream_positions = {a + 1 for (a, b, T, ci) in sched.pairs}
    _sh = env._anchor_shift
    for _o in env.graph.operations.values():
        if _o.is_completed and _o.op_index in _sh:
            _o._iv_anchor_shift = _sh[_o.op_index]
    sched.set_windows(_unavailable_windows(env) or [])
    sched.refresh_machines()
    env._interval_occupancy = True
    _now = float(env.current_time)
    _t_eff = _now + max(0.0001, float(getattr(env, "_rescheduling_horizon_min", 0.0) or 0.0))
    env.current_time = _t_eff
    try:
        res = sched.construct(policy, greedy=True, deadlock_guard=False)
    finally:
        env.current_time = _now
    _ex = getattr(env, "_execution", None)
    if res["success"] and _ex is not None:
        _lab = float(_ex.clock.minute())
        if _lab > _t_eff - 1e-06:
            res = dict(res, success=False, reasons=[("stale", _lab, _t_eff)])
    return {
        "success": bool(res["success"]),
        "schedule": res["schedule"],
        "makespan": float(res["makespan"]),
        "reasons": res.get("reasons"),
    }


def progressive_release(env, adapter):
    buffer_jobs = list(env.job_buffer.buffer)
    n = len(buffer_jobs)
    if n == 0:
        return {
            "success": False,
            "released_jobs": [],
            "makespan": 0.0,
            "schedule": [],
            "k_value": 0,
            "combinations_tried": 0,
        }
    feas = list(buffer_jobs)
    tried = 0
    while feas:
        tried += 1
        snap = env.graph.snapshot()
        env._build_static_subproblem(list(feas))
        _rs_t0 = time.time()
        result = global_reschedule(env, adapter)
        _update_rescheduling_horizon(env, time.time() - _rs_t0)
        if result["success"]:
            sched_snap = env.graph.snapshot()
            env.graph.restore(snap)
            env._build_static_subproblem(list(feas))
            env.graph.restore(sched_snap)
            return {
                "success": True,
                "released_jobs": list(feas),
                "makespan": result["makespan"],
                "schedule": result["schedule"],
                "k_value": len(feas),
                "combinations_tried": tried,
            }
        env.graph.restore(snap)
        feas = feas[:-1]
    return {
        "success": False,
        "released_jobs": [],
        "makespan": 0.0,
        "schedule": [],
        "k_value": 0,
        "combinations_tried": tried,
    }


class CampaignSimulator:

    def __init__(self, env_config_path):
        self.env_config_path = env_config_path
        with open(env_config_path, "r", encoding="utf-8") as f:
            self.env_config_raw = yaml.safe_load(f)
        from sdl.config import Config

        self.env_config = Config(self.env_config_raw)
        self.env = SDLEnv(self.env_config)
        self._apply_deployed_machine_pool(self.env)
        self._unavailable_windows = list(
            self.env_config_raw.get("unavailability_windows", []) or []
        )
        self.unavailability_spec = None
        if self._unavailable_windows:
            from sdl.constraints.spec import ConstraintSpec as _CS

            _ai = [
                {
                    "type": "instrument_unavailability",
                    "scope": {"resource": w["resource"]},
                    "params": {"a": float(w["a"]), "b": float(w["b"])},
                }
                for w in self._unavailable_windows
            ]
            self.unavailability_spec = _CS.from_dict({"constraints": _ai})

    def _pre_generate_jobs(self, seed, n_jobs=80):
        import os
        from sdl.workload import DatasetGenerator

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = getattr(self, "env_config_path", None) or os.path.join(
            project_root, "configs", "deposition.yaml"
        )
        gen = DatasetGenerator(config_path=config_path)
        _wf_types = list(getattr(gen, "job_types", {}).keys()) or ["SDL_experiment"]
        _wf = _wf_types[0]
        np.random.seed(seed)
        gen.parameter_generator.rng = np.random.RandomState(seed + 3000000)
        jobs = []
        _warm = int(getattr(self, "warm_start", 12) or 12)
        _warm = max(1, min(_warm, int(n_jobs)))
        self._warm_start_used = _warm
        warmstart_types = [_wf] * _warm
        for i, job_type in enumerate(warmstart_types):
            job = gen.generate_job(job_id=f"job_{i}", job_type=job_type, arrival_time=0.0)
            jobs.append(job)
        for i in range(_warm, n_jobs):
            job_type = np.random.choice([_wf])
            job = gen.generate_job(job_id=f"job_{i}", job_type=job_type, arrival_time=0.0)
            jobs.append(job)
        bo_rng = np.random.RandomState(seed + 9999999)
        bo_delays = {}
        for i in range(_warm, n_jobs):
            bo_delays[f"job_{i}"] = float(bo_rng.uniform(5.0, 15.0)) / 60.0
        return (jobs, bo_delays)

    def _apply_deployed_machine_pool(self, env):
        (md, seen) = ([], set())
        for step in self.env_config_raw.get("process_steps", {}).values():
            if isinstance(step, dict):
                for m in step.get("machines", []):
                    if isinstance(m, dict) and m.get("id") and (m["id"] not in seen):
                        md.append(m)
                        seen.add(m["id"])
        if md and {m["id"] for m in md} != {mm.id for mm in env.machines}:
            env.machines = env._init_machines(md)
            env.machines.sort(key=lambda m: m.id)
            env.machines_dict = {m.id: m for m in env.machines}
            return True
        return False

    def run_episode(self, seed, pregenerated_jobs=None, bo_delays=None):
        episode_start = time.time()
        env = SDLEnv(self.env_config)
        self._apply_deployed_machine_pool(env)
        import sdl.unavailability as unav

        self._unav_windows = unav.windows_from_config(self.env_config_raw)
        _attach = getattr(self, "_attach_execution", None)
        if _attach is not None:
            _attach(env)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if pregenerated_jobs is not None:
            env.reset(seed=seed, skip_warmstart=True)
            from sdl.job_buffer import Job as JobClass

            _warm = min(int(getattr(self, "_warm_start_used", 12)), len(pregenerated_jobs))
            for i in range(_warm):
                job_data = pregenerated_jobs[i]
                job_obj = JobClass(
                    id=job_data["id"],
                    job_type=job_data["type"],
                    operations=job_data["operations"],
                    arrival_time=job_data["arrival_time"],
                    priority=job_data.get("priority", "normal"),
                )
                env.job_buffer.add_job(job_obj)
            env.job_counter = _warm
            _next_idx = [_warm]
            _bo_delays = bo_delays or {}

            def _replay_try_gen(count=1):
                for _ in range(count):
                    if _next_idx[0] >= len(pregenerated_jobs):
                        break
                    if env.job_counter >= env.n_jobs:
                        break
                    job_data = pregenerated_jobs[_next_idx[0]]
                    delay = _bo_delays.get(job_data["id"], 10.0 / 60.0)
                    arrival_time = env.current_time + delay
                    job_obj = JobClass(
                        id=job_data["id"],
                        job_type=job_data["type"],
                        operations=job_data["operations"],
                        arrival_time=arrival_time,
                        priority=job_data.get("priority", "normal"),
                    )
                    env.job_buffer.add_job(job_obj)
                    env.job_counter += 1
                    _next_idx[0] += 1

            env._try_generate_new_jobs = _replay_try_gen
            env.bo_delays_map = dict(_bo_delays)
        else:
            env.reset(seed=seed)
        env.machines.sort(key=lambda m: m.id)
        env.machines_dict = {m.id: m for m in env.machines}
        adapter = types.SimpleNamespace()
        _avw = getattr(self, "_unavailable_windows", None) or []
        adapter.unavailability_spec = getattr(self, "unavailability_spec", None)
        if _avw:
            env._unavailability_windows = [
                {"resource": w["resource"], "a": float(w["a"]), "b": float(w["b"])} for w in _avw
            ]
        _adapter = adapter
        step_count = 0
        _stall = 0
        _prev_fp = None
        _livelocked = False
        release_history = []
        schedule_sequence = []
        time_breakdown = {"release": 0.0, "time_advance": 0.0}
        while not env._check_all_jobs_completed() and step_count < 10000:
            step_count += 1
            _fp = (
                len(env.job_buffer),
                int(getattr(env, "job_counter", -1)),
                sum(
                    (
                        1
                        for _o in (env.graph.operations.values() if env.graph else ())
                        if getattr(_o, "is_scheduled", False)
                    )
                ),
                sum(
                    (
                        1
                        for _o in (env.graph.operations.values() if env.graph else ())
                        if getattr(_o, "is_completed", False)
                    )
                ),
            )
            _bx = getattr(env, "_execution", None)
            if _bx is not None and _bx.n_inflight() > 0:
                _stall = 0
                _prev_fp = _fp
            elif (
                _bx is not None
                and env.graph
                and any(
                    (
                        _o.is_scheduled
                        and (not _o.is_completed)
                        and (float(_o.scheduled_start) > float(env.current_time))
                        for _o in env.graph.operations.values()
                    )
                )
            ):
                _stall = 0
                _prev_fp = _fp
            elif _fp == _prev_fp:
                _stall += 1
                if _stall >= 400:
                    _livelocked = True
                    break
            else:
                _stall = 0
            _prev_fp = _fp
            if len(env.job_buffer) == 0:
                advance_start = time.time()
                env._advance_time_and_inject_jobs()
                _done_seen = (
                    sum((1 for _o in env.graph.operations.values() if _o.is_completed))
                    if env.graph
                    else 0
                )
                while (
                    len(env.job_buffer) == 0
                    and env.graph
                    and any(
                        (
                            op.is_scheduled and (not op.is_completed)
                            for op in env.graph.operations.values()
                        )
                    )
                ):
                    env._advance_time_and_inject_jobs()
                    _dn = sum((1 for _o in env.graph.operations.values() if _o.is_completed))
                    if _dn != _done_seen:
                        _done_seen = _dn
                        _t_e = time.time()
                        global_reschedule(env, _adapter)
                        _update_rescheduling_horizon(env, time.time() - _t_e)
                time_breakdown["time_advance"] += time.time() - advance_start
                continue
            release_start = time.time()
            if self._unav_windows:
                import sdl.unavailability as unav

                with unav.epoch_pool(env, self._unav_windows):
                    release_result = progressive_release(env, _adapter)
            else:
                release_result = progressive_release(env, _adapter)
            time_breakdown["release"] += time.time() - release_start
            if not release_result["success"] and env.graph is not None:
                _dn0 = sum((1 for _o in env.graph.operations.values() if _o.is_completed))
                if _dn0 != getattr(env, "_empty_epoch_seen", -1):
                    env._empty_epoch_seen = _dn0
                    _t_e = time.time()
                    global_reschedule(env, _adapter)
                    _update_rescheduling_horizon(env, time.time() - _t_e)
            if not release_result["success"]:
                release_history.append(
                    {
                        "step": step_count,
                        "current_time": env.current_time,
                        "released_jobs": [],
                        "k_value": 0,
                        "makespan": None,
                        "combinations_tried": release_result.get("combinations_tried", 0),
                        "success": False,
                    }
                )
                advance_start = time.time()
                env._advance_time_and_inject_jobs()
                _done_seen = (
                    sum((1 for _o in env.graph.operations.values() if _o.is_completed))
                    if env.graph
                    else 0
                )
                while (
                    len(env.job_buffer) == 0
                    and env.graph
                    and any(
                        (
                            op.is_scheduled and (not op.is_completed)
                            for op in env.graph.operations.values()
                        )
                    )
                ):
                    env._advance_time_and_inject_jobs()
                    _dn = sum((1 for _o in env.graph.operations.values() if _o.is_completed))
                    if _dn != _done_seen:
                        _done_seen = _dn
                        _t_e = time.time()
                        global_reschedule(env, _adapter)
                        _update_rescheduling_horizon(env, time.time() - _t_e)
                time_breakdown["time_advance"] += time.time() - advance_start
                continue
            release_info = {
                "step": step_count,
                "current_time": env.current_time,
                "released_jobs": [j.id for j in release_result["released_jobs"]],
                "k_value": release_result.get("k_value", 0),
                "makespan": release_result["makespan"],
                "combinations_tried": release_result.get("combinations_tried", 0),
                "success": True,
            }
            release_history.append(release_info)
            for sched in release_result.get("schedule", []):
                schedule_sequence.append(
                    {
                        "step": step_count,
                        "start": sched[0],
                        "op_id": sched[1],
                        "machine": sched[2],
                        "end": sched[3],
                    }
                )
            released_jobs = release_result["released_jobs"]
            for job in released_jobs:
                if job in env.job_buffer.buffer:
                    env.job_buffer.buffer.remove(job)
            advance_start = time.time()
            env._advance_time_and_inject_jobs()
            _done_seen = (
                sum((1 for _o in env.graph.operations.values() if _o.is_completed))
                if env.graph
                else 0
            )
            while (
                len(env.job_buffer) == 0
                and env.graph
                and any(
                    (
                        op.is_scheduled and (not op.is_completed)
                        for op in env.graph.operations.values()
                    )
                )
            ):
                env._advance_time_and_inject_jobs()
                _dn = sum((1 for _o in env.graph.operations.values() if _o.is_completed))
                if _dn != _done_seen:
                    _done_seen = _dn
                    _t_e = time.time()
                    global_reschedule(env, _adapter)
                    _update_rescheduling_horizon(env, time.time() - _t_e)
            time_breakdown["time_advance"] += time.time() - advance_start
        total_time = time.time() - episode_start
        total_solve_time = time_breakdown["release"]
        final_makespan = env.graph.makespan if env.graph else 0.0
        (tmax_violations, tmax_details) = self._check_tmax_violations(env)
        _av_spec = self.unavailability_spec
        unavailability_violations = 0
        if _av_spec is not None and getattr(_av_spec, "instances", None):
            from sdl.constraints import windows as _he

            unavailability_violations = _he.count_unavailability_violations(_av_spec, env)
        job_details = self._collect_job_details(env)
        final_schedule = []
        if getattr(env, "graph", None) is not None:
            for _oid, _op in env.graph.operations.items():
                if (
                    getattr(_op, "is_scheduled", False)
                    and getattr(_op, "scheduled_machine", None) is not None
                ):
                    final_schedule.append(
                        (
                            float(_op.scheduled_start),
                            _oid,
                            _op.scheduled_machine,
                            float(_op.scheduled_end),
                        )
                    )
        _invalid = {d["job_id"] for d in tmax_details or [] if d.get("job_id")}
        return {
            "makespan": final_makespan,
            "livelocked": _livelocked,
            "job_details": job_details,
            "tmax_violations": tmax_violations,
            "unavailability_violations": unavailability_violations,
            "failed_experiments": len(_invalid),
            "total_solve_time": total_solve_time,
            "total_time": total_time,
            "time_breakdown": time_breakdown,
            "schedule_sequence": schedule_sequence,
            "final_schedule": final_schedule,
            "release_history": release_history,
        }

    def _check_tmax_violations(self, env):
        violations = 0
        details = []
        for constraint in env.tmax_constraints:
            (from_step, to_step, max_waiting_time) = constraint
            for op in env.graph.operations.values():
                if op.op_type == to_step and op.is_scheduled:
                    candidates = [
                        o
                        for o in env.graph.operations.values()
                        if o.job_id == op.job_id
                        and o.op_type == from_step
                        and (o.op_index < op.op_index)
                    ]
                    if candidates:
                        pred = max(candidates, key=lambda o: o.op_index)
                        if pred.is_scheduled or pred.is_completed:
                            interval = op.scheduled_start - pred.scheduled_end
                            if interval > max_waiting_time + 0.0001:
                                violations += 1
                                details.append(
                                    {
                                        "job_id": op.job_id,
                                        "constraint": f"{from_step}->{to_step}",
                                        "max_waiting_time": max_waiting_time,
                                        "actual": round(interval, 3),
                                        "excess": round(interval - max_waiting_time, 3),
                                    }
                                )
        return (violations, details)

    def _collect_job_details(self, env):
        job_details = {}
        for op in env.graph.operations.values():
            if op.job_id not in job_details:
                job_details[op.job_id] = {"ops": [], "completed": 0, "scheduled": 0, "total": 0}
            job_details[op.job_id]["ops"].append(
                {
                    "op_id": op.id,
                    "op_index": op.op_index,
                    "is_completed": op.is_completed,
                    "is_scheduled": op.is_scheduled,
                    "scheduled_start": op.scheduled_start if op.is_scheduled else None,
                    "scheduled_end": op.scheduled_end if op.is_scheduled else None,
                    "scheduled_machine": op.scheduled_machine if op.is_scheduled else None,
                }
            )
            job_details[op.job_id]["total"] += 1
            if op.is_scheduled:
                job_details[op.job_id]["scheduled"] += 1
            if op.is_completed:
                job_details[op.job_id]["completed"] += 1
        return job_details
