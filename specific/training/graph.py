"""Scheduling state as a disjunctive graph (training of the source-specific DRL scheduler)."""

from typing import List
from typing import Dict
from typing import Tuple
from typing import Set
from typing import Optional
from dataclasses import dataclass
from dataclasses import field
from collections import defaultdict


@dataclass
class Operation:
    id: str
    job_id: str
    op_index: int
    processing_times: Dict[str, float]
    predecessors: List[str] = field(default_factory=list)
    successors: List[str] = field(default_factory=list)
    is_scheduled: bool = False
    scheduled_machine: Optional[str] = None
    scheduled_start: float = 0.0
    scheduled_end: float = 0.0
    is_completed: bool = False
    op_type: str = "default"
    material: str = ""

    @property
    def compatible_machines(self) -> List[str]:
        return list(self.processing_times.keys())

    def get_min_processing_time(self) -> float:
        if not self.processing_times:
            return 0.0
        return min(self.processing_times.values())


@dataclass
class Machine:
    id: str
    machine_type: str
    capacity: int = 1
    available_time: float = 0.0
    utilization: float = 0.0
    queue: List[str] = field(default_factory=list)


class DisjunctiveGraph:

    def __init__(self, machines: Dict[str, Machine] = None, env=None):
        self.env = env
        self.operations: Dict[str, Operation] = {}
        self.machines: Dict[str, Machine] = machines if machines is not None else {}
        self.precedence_edges: List[Tuple[str, str]] = []
        self.disjunctive_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.scheduled_ops: Set[str] = set()
        self.eligible_ops: List[str] = []
        self.current_time: float = 0.0
        self.makespan: float = 0.0
        self.source_id = "SOURCE"
        self.sink_id = "SINK"

    def add_operation(self, op: Operation):
        self.operations[op.id] = op
        self._update_eligible_ops()

    def add_precedence_edge(self, pred_id: str, succ_id: str):
        if pred_id in self.operations and succ_id in self.operations:
            self.precedence_edges.append((pred_id, succ_id))
            self.operations[pred_id].successors.append(succ_id)
            self.operations[succ_id].predecessors.append(pred_id)

    def schedule_operation(
        self, op_id: str, machine_id: str, start_time: float, end_time: float = None
    ):
        op = self.operations[op_id]
        machine = self.machines[machine_id]
        if end_time is not None:
            actual_start = start_time
        else:
            actual_start = max(start_time, machine.available_time)
            processing_time = op.processing_times[machine_id]
            end_time = actual_start + processing_time
        op.is_scheduled = True
        op.scheduled_machine = machine_id
        op.scheduled_start = actual_start
        op.scheduled_end = end_time
        machine.available_time = end_time
        machine.queue.append(op_id)
        self.scheduled_ops.add(op_id)
        self.current_time = max(self.current_time, end_time)
        self._update_eligible_ops()
        self.makespan = max(self.makespan, end_time)

    def _update_eligible_ops(self):
        self.eligible_ops = []
        for op_id, op in self.operations.items():
            if op.is_scheduled:
                continue
            if all((pred_id in self.scheduled_ops for pred_id in op.predecessors)):
                self.eligible_ops.append(op_id)
        self.eligible_ops.sort()

    def is_complete(self) -> bool:
        if not self.operations:
            return True
        completed_count = sum((1 for op in self.operations.values() if op.is_completed))
        total_count = len(self.operations)
        return completed_count == total_count

    def reset(self):
        for op in self.operations.values():
            op.is_scheduled = False
            op.scheduled_machine = None
            op.scheduled_start = 0.0
            op.scheduled_end = 0.0
        for machine in self.machines.values():
            machine.available_time = 0.0
            machine.utilization = 0.0
            machine.queue.clear()
        self.scheduled_ops.clear()
        self.eligible_ops = []
        self.current_time = 0.0
        self.makespan = 0.0
        self._update_eligible_ops()

    def __repr__(self):
        return f"DisjunctiveGraph(ops={len(self.operations)}, machines={len(self.machines)}, scheduled={len(self.scheduled_ops)})"
