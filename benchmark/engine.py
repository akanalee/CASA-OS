"""Event-driven simulation of SDL campaigns for the scheduling benchmarks."""

import os
import time
import torch
import numpy as np
import yaml
from sdl.env import SDLEnv
import sdl.unavailability as unav


def _schedule_with_milp(env, time_limit=30, mip_gap_abs=None):
    result = env._solve_milp(time_limit=time_limit, mip_gap_abs=mip_gap_abs)
    if result["status"] != "ok":
        return {"success": False, "makespan": 1e309, "schedule": []}
    schedule = result["schedule"]
    for start_time, op_id, machine_id, end_time in schedule:
        env.graph.schedule_operation(op_id, machine_id, start_time, end_time)
    return {"success": True, "makespan": env.graph.makespan, "schedule": schedule}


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
        warmstart_types = [_wf] * 12
        for i, job_type in enumerate(warmstart_types):
            job = gen.generate_job(job_id=f"job_{i}", job_type=job_type, arrival_time=0.0)
            jobs.append(job)
        for i in range(12, n_jobs):
            job_type = np.random.choice([_wf])
            job = gen.generate_job(job_id=f"job_{i}", job_type=job_type, arrival_time=0.0)
            jobs.append(job)
        bo_rng = np.random.RandomState(seed + 9999999)
        bo_delays = {}
        for i in range(12, n_jobs):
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

    def run_episode(self, kernel, seed, pregenerated_jobs=None, bo_delays=None):
        episode_start = time.time()
        env = SDLEnv(self.env_config)
        self._apply_deployed_machine_pool(env)
        self._unav_windows = []
        if getattr(self, "with_unavailability", False):
            self._unav_windows = unav.windows_from_config(self.env_config_raw)
            if self._unav_windows:
                unav.install(env, self._unav_windows)
        if not self._unav_windows:
            unav.install_execution_only(env)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if pregenerated_jobs is not None:
            env.reset(seed=seed, skip_warmstart=True)
            from sdl.job_buffer import Job as JobClass

            for i in range(min(12, len(pregenerated_jobs))):
                job_data = pregenerated_jobs[i]
                job_obj = JobClass(
                    id=job_data["id"],
                    job_type=job_data["type"],
                    operations=job_data["operations"],
                    arrival_time=job_data["arrival_time"],
                    priority=job_data.get("priority", "normal"),
                )
                env.job_buffer.add_job(job_obj)
            env.job_counter = min(12, len(pregenerated_jobs))
            _next_idx = [12]
            _bo_delays = bo_delays or {}

            def _replay_try_gen(count=1):
                generated = 0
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
                    generated += 1

            env._try_generate_new_jobs = _replay_try_gen
            env.bo_delays_map = dict(_bo_delays)
        else:
            env.reset(seed=seed)
        env.machines.sort(key=lambda m: m.id)
        env.machines_dict = {m.id: m for m in env.machines}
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
                round(float(env.current_time), 6),
                len(env.job_buffer),
                int(getattr(env, "job_counter", -1)),
                sum(
                    (
                        1
                        for _o in (env.graph.operations.values() if env.graph else ())
                        if getattr(_o, "is_scheduled", False)
                    )
                ),
            )
            if _fp == _prev_fp:
                _stall += 1
                if _stall >= 20:
                    _livelocked = True
                    break
            else:
                _stall = 0
            _prev_fp = _fp
            if len(env.job_buffer) == 0:
                advance_start = time.time()
                env._advance_time_and_inject_jobs()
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
                time_breakdown["time_advance"] += time.time() - advance_start
                continue
            release_start = time.time()
            if self._unav_windows:
                with unav.epoch_pool(env, self._unav_windows):
                    release_result = kernel(env)
            else:
                release_result = kernel(env)
            time_breakdown["release"] += time.time() - release_start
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
            time_breakdown["time_advance"] += time.time() - advance_start
        total_time = time.time() - episode_start
        total_solve_time = time_breakdown["release"]
        final_makespan = env.graph.makespan if env.graph else 0.0
        (_, tmax_details) = self._check_tmax_violations(env)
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
            "tmax_violations": len(_invalid),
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
