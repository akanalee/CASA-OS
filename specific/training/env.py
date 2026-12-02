"""Simulated SDL of the training of the source-specific DRL scheduler."""

import gymnasium as gym
import numpy as np
import torch
from typing import Tuple
from typing import Dict
from specific.training.specification import Config
from specific.training.masking.mask_manager import MaskManager
from specific.training.job_buffer import JobBuffer
from specific.training.graph import DisjunctiveGraph
from specific.training.graph import Machine
from specific.training.graph import Operation
import os
import yaml
from specific.training.workload import DatasetGenerator


class SDLEnv(gym.Env):

    def __init__(self, config):
        super().__init__()
        if isinstance(config, dict) and (not isinstance(config, Config)):
            config = Config(config)
        if hasattr(config, "env_config"):
            config = config.env_config
            if isinstance(config, dict) and (not isinstance(config, Config)):
                config = Config(config)
        elif isinstance(config, dict) and "env_config" in config:
            config = Config(config["env_config"])
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        config_path = os.path.join(project_root, "configs", "deposition.yaml")
        self.config = config
        self.n_jobs = self._get_conf("n_jobs", 50)
        self.buffer_size = self._get_conf("buffer_size", 100)
        self.job_counter = 0
        self._completed_job_ids = set()
        self.dataset_generator = DatasetGenerator(config_path=config_path)
        from specific.training.response import ParameterGenerator
        from specific.training.process_config import GENERATION_CONFIG

        full_generation_config = GENERATION_CONFIG
        self.parameter_generator = ParameterGenerator(full_generation_config)
        tmax_constraints_raw = self._get_conf("tmax_constraints", [])
        self.tmax_constraints = self._normalize_tmax_constraints(tmax_constraints_raw)
        setup_times_config = self._get_conf("setup_times", {})
        self.setup_times_map = self._parse_setup_times(setup_times_config)
        self.job_buffer = JobBuffer(max_size=self.buffer_size)
        self.current_time = 0.0
        mask_config = self._get_conf(
            "mask_config",
            {"tmax_lookahead_depth": 2, "tmax_time_budget_ms": 10, "cache_enabled": True},
        )
        if isinstance(mask_config, dict) and (not isinstance(mask_config, Config)):
            mask_config = Config(mask_config)
        mask_config_with_context = Config(
            {
                "tmax_lookahead_depth": mask_config.get("tmax_lookahead_depth", 2),
                "tmax_time_budget_ms": mask_config.get("tmax_time_budget_ms", 10),
                "cache_enabled": mask_config.get("cache_enabled", True),
                "tmax_constraints": self.tmax_constraints,
                "setup_times": setup_times_config,
            }
        )
        self.mask_manager = MaskManager(mask_config_with_context)
        machine_list = []
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                laboratory_spec = yaml.safe_load(f)
            if "process_steps" in laboratory_spec:
                extracted_machines = []
                seen_ids = set()
                for step_info in laboratory_spec["process_steps"].values():
                    if isinstance(step_info, dict) and "machines" in step_info:
                        for m in step_info["machines"]:
                            if isinstance(m, dict) and "id" in m:
                                machine_id = m["id"]
                                if machine_id not in seen_ids:
                                    extracted_machines.append(m)
                                    seen_ids.add(machine_id)
                if extracted_machines:
                    machine_list = extracted_machines
        self.machines = self._init_machines(machine_list)
        self.machines.sort(key=lambda m: m.id)
        self.machines_dict = {m.id: m for m in self.machines}
        self.completed_jobs_count = 0
        self.last_step_completed_count = 0
        self.total_steps = 0
        self.graph = None
        self.bo_delays_map = {}
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Dict({})

    @property
    def machine_available_time(self):
        if not hasattr(self, "machines") or not self.machines:
            return {}
        return {m.id: m.available_time for m in self.machines}

    def _get_conf(self, key, default):
        if hasattr(self.config, "get"):
            return self.config.get(key, default)
        return getattr(self.config, key, default)

    def _init_machines(self, config_list):
        machines = []
        if not config_list:
            raise RuntimeError("the laboratory specification declares no instruments")
        if isinstance(config_list, dict):
            flat = []
            for v in config_list.values():
                if isinstance(v, list):
                    flat.extend(v)
                elif isinstance(v, dict) and "machines" in v:
                    flat.extend(v["machines"])
            config_list = flat
        for m in config_list:
            mid = m.get("id") if isinstance(m, dict) else m.id
            mtype = (
                m.get("type", "default") if isinstance(m, dict) else getattr(m, "type", "default")
            )
            machines.append(Machine(id=mid, machine_type=mtype))
        return machines

    def _normalize_tmax_constraints(self, constraints_raw):
        if not constraints_raw:
            return []
        normalized = []
        for constraint in constraints_raw:
            if isinstance(constraint, dict):
                from_step = (
                    constraint.get("from_step") or constraint.get("from_id") or constraint.get("A")
                )
                to_step = (
                    constraint.get("to_step") or constraint.get("to_id") or constraint.get("B")
                )
                max_waiting_time = constraint.get("max_waiting_time") or constraint.get("Tmax")
                if from_step and to_step and (max_waiting_time is not None):
                    normalized.append((from_step, to_step, max_waiting_time))
            elif isinstance(constraint, (tuple, list)) and len(constraint) == 3:
                normalized.append(tuple(constraint))
        return normalized

    def reset(self, seed=None, options=None, skip_warmstart=False):
        super().reset(seed=seed)
        self._skip_warmstart = skip_warmstart
        self.job_buffer.clear()
        self.current_time = 0.0
        self.total_steps = 0
        self.job_counter = 0
        self._completed_job_ids = set()
        self.execution_history = []
        for m in self.machines:
            m.available_time = 0.0
            m.utilization = 0.0
            m.queue = []
            m.last_op_id = None
            m.last_op_material = None
        if hasattr(self, "parameter_generator"):
            self.parameter_generator.reset()
        self.graph = DisjunctiveGraph(machines={m.id: m for m in self.machines}, env=self)
        self.completed_jobs_count = 0
        if not getattr(self, "_skip_warmstart", False):
            warmstart_jobs = [
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
                ("SDL_experiment", 0.0),
            ]
            for job_type, arrival_time in warmstart_jobs:
                self._inject_generated_job(job_type, arrival_time)
        self.machines.sort(key=lambda m: m.id)
        self.machines_dict = {m.id: m for m in self.machines}
        return (self._get_observation(), {})

    def _inject_generated_job(self, job_type, arrival_time):
        job_id = f"job_{self.job_counter}"
        self.job_counter += 1
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        job = self.dataset_generator.generate_job(
            job_id=job_id, job_type=job_type, arrival_time=arrival_time
        )
        from specific.training.job_buffer import Job

        job_obj = Job(
            id=job["id"],
            job_type=job["type"],
            operations=job["operations"],
            arrival_time=job["arrival_time"],
            priority=job.get("priority", "normal"),
        )
        self.job_buffer.add_job(job_obj)

    def _advance_time_and_inject_jobs(self):
        if not self.graph or not self.graph.operations:
            if self.job_counter < self.n_jobs:
                self._try_generate_new_jobs(count=1)
            return
        pending_end_times = []
        past_uncompleted = []
        for op in self.graph.operations.values():
            if op.is_scheduled and (not op.is_completed):
                if op.scheduled_end > self.current_time:
                    pending_end_times.append(op.scheduled_end)
                else:
                    past_uncompleted.append(op)
        if pending_end_times:
            target_time = min(pending_end_times)
        else:
            future_idle = [
                m.available_time for m in self.machines if m.available_time > self.current_time
            ]
            target_time = min(future_idle) if future_idle else self.current_time + 1.0
        if target_time > self.current_time:
            self.current_time = target_time
        completed_count = 0
        for op in self.graph.operations.values():
            if op.is_scheduled and (not op.is_completed):
                if (
                    op.scheduled_end <= self.current_time + 0.0001
                    and op.scheduled_start <= self.current_time + 0.0001
                ):
                    op.is_completed = True
                    completed_count += 1
                    self.execution_history.append(
                        {
                            "job_id": op.job_id,
                            "op_id": op.id,
                            "machine": op.scheduled_machine,
                            "start": op.scheduled_start,
                            "end": op.scheduled_end,
                        }
                    )
        self._process_completed_ops()

    def _process_completed_ops(self):
        completed_jobs = []
        job_ops_map = {}
        for op in self.graph.operations.values():
            if op.job_id not in job_ops_map:
                job_ops_map[op.job_id] = {"total": 0, "completed": 0, "scheduled": 0}
            job_ops_map[op.job_id]["total"] += 1
            if op.is_scheduled:
                job_ops_map[op.job_id]["scheduled"] += 1
            if op.is_completed:
                job_ops_map[op.job_id]["completed"] += 1
        for job_id, counts in job_ops_map.items():
            if counts["total"] == counts["completed"] and counts["total"] > 0:
                if job_id not in self._completed_job_ids:
                    completed_jobs.append(job_id)
                    self._completed_job_ids.add(job_id)
        if completed_jobs:
            self._try_generate_new_jobs(count=len(completed_jobs))

    def _try_generate_new_jobs(self, count=1):
        for _ in range(count):
            if self.job_counter >= self.n_jobs:
                break
            job_id = f"job_{self.job_counter}"
            if job_id in self.bo_delays_map:
                bo_delay = self.bo_delays_map[job_id]
            else:
                bo_delay = float(np.random.uniform(5.0, 15.0))
            arrival_time = self.current_time + bo_delay
            self._inject_generated_job("SDL_experiment", arrival_time)

    def _build_static_subproblem(self, jobs):
        for job in jobs:
            job_arrival = job.arrival_time
            for i, op_data in enumerate(job.operations):
                op = Operation(
                    id=op_data["id"],
                    job_id=job.id,
                    op_index=i,
                    processing_times=op_data["processing_times"],
                    op_type=op_data.get("op_type", "default"),
                    material=op_data.get("material", ""),
                )
                op.arrival_time = job_arrival
                self.graph.add_operation(op)
                if i > 0:
                    if i - 1 < len(job.operations):
                        self.graph.add_precedence_edge(job.operations[i - 1]["id"], op.id)
                    else:
                        expected_prev_id = f"{job.id}_op{i}"
                        if expected_prev_id in self.graph.operations:
                            self.graph.add_precedence_edge(expected_prev_id, op.id)

    def _check_all_jobs_completed(self):
        condition1 = self.job_counter >= self.n_jobs
        condition2 = len(self.job_buffer) == 0
        condition3 = self.graph.is_complete() if self.graph else True
        return condition1 and condition2 and condition3

    def _get_observation(self):
        queue_features_base = torch.zeros(3)
        machine_status = torch.zeros(2)
        material_counts = {"sample": 0}
        for job in self.job_buffer.buffer:
            if job.operations and len(job.operations) > 0:
                material = job.operations[0].get("material", "")
                if material in material_counts:
                    material_counts[material] += 1
        material_stats = torch.tensor([material_counts["sample"]], dtype=torch.float)
        ms_machines = [m for m in self.machines if "ICP_MS" in m.id]
        total_queue = sum((len(m.queue) for m in ms_machines)) if ms_machines else 0
        bottleneck_status = torch.tensor([min(total_queue / 10.0, 1.0)])
        queue_features_full = torch.cat([queue_features_base, material_stats, bottleneck_status])
        return {
            "graph": None,
            "queue_features": queue_features_full,
            "machine_status": machine_status,
        }

    def _parse_setup_times(self, config: Dict) -> Dict[Tuple[str, str, str], float]:
        result = {}
        for machine_type, setup_list in config.items():
            if isinstance(setup_list, list):
                for item in setup_list:
                    key = (item["from_material"], item["to_material"], machine_type)
                    result[key] = item["time"]
        return result
