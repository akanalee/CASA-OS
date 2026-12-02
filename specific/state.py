"""State features of the source-specific DRL scheduler."""

import torch
from typing import Dict


class SDLEnvAdapter:

    def __init__(self, env, config):
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        assert env.machines == sorted(
            env.machines, key=lambda m: m.id
        ), "instruments must be sorted by identifier"
        self.machine_id_to_idx = {m.id: idx for (idx, m) in enumerate(env.machines)}
        self.idx_to_machine_id = {idx: m.id for (idx, m) in enumerate(env.machines)}
        self.has_tmax_checking = True

    def get_state(self, _use_cache: bool = True) -> Dict:
        graph = self.env.graph
        eligible_ops = graph.eligible_ops
        n_candidates = len(eligible_ops)
        if n_candidates == 0:
            return None
        op_list = sorted([op_id for (op_id, op) in graph.operations.items() if not op.is_completed])
        n_ops = len(op_list)
        op_to_idx = {op_id: idx for (idx, op_id) in enumerate(op_list)}
        _ALPHA = self.config.et_normalize_coef
        has_tmax = self.has_tmax_checking and hasattr(self.env, "tmax_constraints")
        if has_tmax:
            job_op_type_map = {}
            for oid, o in graph.operations.items():
                key = (o.job_id, o.op_type)
                if key not in job_op_type_map:
                    job_op_type_map[key] = (oid, o)
        node_features = []
        for op_id in op_list:
            op = graph.operations[op_id]
            is_scheduled = 1.0 if op.is_scheduled else 0.0
            if op.is_scheduled:
                est_start_raw = op.scheduled_start
                min_proc_raw = op.processing_times.get(
                    op.scheduled_machine, op.get_min_processing_time()
                )
            else:
                pred_end = 0.0
                for pred_id in op.predecessors:
                    pred_op = graph.operations[pred_id]
                    if pred_op.is_scheduled or pred_op.is_completed:
                        pred_end = max(pred_end, pred_op.scheduled_end)
                est_start_raw = 1e309
                min_proc_raw = 1e309
                for mach_id, proc_time in op.processing_times.items():
                    if mach_id in self.env.machines_dict:
                        m_avail = self.env.machines_dict[mach_id].available_time
                        s = max(pred_end, m_avail)
                        if s < est_start_raw:
                            est_start_raw = s
                    if proc_time < min_proc_raw:
                        min_proc_raw = proc_time
                if est_start_raw == 1e309:
                    est_start_raw = pred_end
                if min_proc_raw == 1e309:
                    min_proc_raw = op.get_min_processing_time()
            f2 = est_start_raw / _ALPHA
            f3 = min_proc_raw / _ALPHA
            n_compat = sum((1 for m_id in op.processing_times if m_id in self.machine_id_to_idx))
            f_ncompat = n_compat / 10.0
            urgency = 0.0
            if has_tmax:
                urgency_candidates = []
                for constraint in self.env.tmax_constraints:
                    (from_step, to_step, max_waiting_time) = constraint
                    if max_waiting_time <= 0:
                        continue
                    from_entry = job_op_type_map.get((op.job_id, from_step))
                    to_entry = job_op_type_map.get((op.job_id, to_step))
                    if not from_entry or not to_entry:
                        continue
                    (from_op_id_c, from_op) = from_entry
                    (to_op_id_c, to_op) = to_entry
                    if not (from_op.is_scheduled or from_op.is_completed):
                        if op_id != from_op_id_c:
                            continue
                        remaining_window = max_waiting_time
                    else:
                        if to_op.is_scheduled or to_op.is_completed:
                            continue
                        if not self._is_on_path(op_id, from_op_id_c, to_op_id_c):
                            continue
                        deadline = from_op.scheduled_end + max_waiting_time
                        remaining_window = deadline - est_start_raw
                    if remaining_window <= 1e-06:
                        urgency_candidates.append(2.0)
                        continue
                    est_to_start = self._bfs_est_start(op_id, to_op_id_c, est_start_raw)
                    if est_to_start == 1e309:
                        continue
                    urgency_candidates.append((est_to_start - est_start_raw) / remaining_window)
                if urgency_candidates:
                    urgency = max(urgency_candidates)
                    if urgency == 1e309:
                        urgency = 2.0
            node_features.append([is_scheduled, f2, f3, urgency, f_ncompat])
        fea = torch.tensor(node_features, dtype=torch.float32, device=self.device)
        _st = self._static_tensors(op_list, op_to_idx, n_ops, graph, use_cache=_use_cache)
        adj = _st["adj"]
        candidate_indices = [op_to_idx[op_id] for op_id in eligible_ops]
        max_candidates = self.config.n_j
        padding_value = candidate_indices[0] if candidate_indices else 0
        padded_candidates = candidate_indices + [padding_value] * (
            max_candidates - len(candidate_indices)
        )
        padded_candidates = padded_candidates[:max_candidates]
        candidate = torch.tensor([padded_candidates], dtype=torch.long, device=self.device)
        mask = torch.zeros((1, max_candidates), dtype=torch.bool, device=self.device)
        mask[0, n_candidates:] = True
        n_machines = len(self.env.machines)
        mask_mch = torch.ones((1, n_ops, n_machines), dtype=torch.bool, device=self.device)
        for idx, op_id in enumerate(op_list):
            for mach_id in graph.operations[op_id].compatible_machines:
                if mach_id in self.machine_id_to_idx:
                    mask_mch[0, idx, self.machine_id_to_idx[mach_id]] = False
        dur = _st["dur"]
        mch_time = torch.zeros((1, n_machines), dtype=torch.float32, device=self.device)
        for mach_id, avail_time in self.env.machine_available_time.items():
            if mach_id in self.machine_id_to_idx:
                mach_idx = self.machine_id_to_idx[mach_id]
                mch_time[0, mach_idx] = avail_time
        return {
            "adj": adj,
            "fea": fea,
            "candidate": candidate,
            "mask": mask,
            "mask_mch": mask_mch,
            "dur": dur,
            "mch_time": mch_time,
            "op_list": op_list,
            "eligible_ops": eligible_ops,
        }

    def _static_tensors(self, op_list, op_to_idx, n_ops, graph, use_cache=True):
        _key = op_list
        cached = getattr(self, "_static_cache", None)
        if use_cache and cached is not None and (cached["key"] == _key):
            return cached
        n_machines = len(self.env.machines)
        edge_indices = []
        edge_values = []
        for pred_id, succ_id in graph.precedence_edges:
            if pred_id in op_to_idx and succ_id in op_to_idx:
                pred_idx = op_to_idx[pred_id]
                succ_idx = op_to_idx[succ_id]
                edge_indices.append([pred_idx, succ_idx])
                edge_values.append(1.0)
        if len(edge_indices) > 0:
            edge_indices_t = torch.tensor(edge_indices, dtype=torch.long, device=self.device).t()
            edge_values_t = torch.tensor(edge_values, dtype=torch.float32, device=self.device)
            adj = torch.sparse_coo_tensor(
                edge_indices_t, edge_values_t, size=(n_ops, n_ops), device=self.device
            )
        else:
            adj = torch.sparse_coo_tensor(
                torch.zeros((2, 0), dtype=torch.long, device=self.device),
                torch.zeros(0, dtype=torch.float32, device=self.device),
                size=(n_ops, n_ops),
                device=self.device,
            )
        dur = torch.zeros((1, n_ops, n_machines), dtype=torch.float32, device=self.device)
        for idx, op_id in enumerate(op_list):
            op = graph.operations[op_id]
            for mach_id, proc_time in op.processing_times.items():
                if mach_id in self.machine_id_to_idx:
                    mach_idx = self.machine_id_to_idx[mach_id]
                    dur[0, idx, mach_idx] = proc_time
        out = {"key": _key, "op_list": list(op_list), "adj": adj, "dur": dur}
        if use_cache:
            self._static_cache = out
        return out

    def _is_on_path(self, op_id: str, from_op_id: str, to_op_id: str) -> bool:
        graph = self.env.graph
        if op_id == from_op_id or op_id == to_op_id:
            return True
        queue = [from_op_id]
        visited = set()
        while queue:
            curr_id = queue.pop(0)
            if curr_id in visited:
                continue
            visited.add(curr_id)
            if curr_id == to_op_id:
                continue
            if curr_id not in graph.operations:
                continue
            for succ_id in graph.operations[curr_id].successors:
                if succ_id == op_id:
                    return self._can_reach(op_id, to_op_id)
                if succ_id not in visited:
                    queue.append(succ_id)
        return False

    def _can_reach(self, from_id: str, to_id: str) -> bool:
        graph = self.env.graph
        queue = [from_id]
        visited = set()
        while queue:
            curr_id = queue.pop(0)
            if curr_id == to_id:
                return True
            if curr_id in visited:
                continue
            visited.add(curr_id)
            if curr_id not in graph.operations:
                continue
            for succ_id in graph.operations[curr_id].successors:
                queue.append(succ_id)
        return False

    def _bfs_est_start(self, from_op_id: str, to_op_id: str, from_end_time: float) -> float:
        graph = self.env.graph
        if from_op_id not in graph.operations:
            return 1e309
        from_op = graph.operations[from_op_id]
        queue = [(succ_id, from_end_time) for succ_id in from_op.successors]
        visited = set()
        while queue:
            (curr_id, acc_time) = queue.pop(0)
            if curr_id not in graph.operations or curr_id in visited:
                continue
            visited.add(curr_id)
            curr_op = graph.operations[curr_id]
            min_machine_avail = 1e309
            for m_id in curr_op.compatible_machines:
                if m_id in self.env.machines_dict:
                    m_avail = self.env.machines_dict[m_id].available_time
                    min_machine_avail = min(min_machine_avail, m_avail)
            if min_machine_avail == 1e309:
                min_machine_avail = acc_time
            est_start = max(acc_time, min_machine_avail)
            if curr_id == to_op_id:
                return est_start
            min_proc = curr_op.get_min_processing_time()
            next_acc = est_start + min_proc
            for succ_id in curr_op.successors:
                if succ_id not in visited:
                    queue.append((succ_id, next_acc))
        return 1e309
