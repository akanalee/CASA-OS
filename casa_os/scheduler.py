"""Scheduler interface of CASA-OS."""

from abc import ABC
from abc import abstractmethod
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Dict
from typing import List
from typing import Tuple


@dataclass
class Problem:
    machines: List[Dict[str, Any]]
    jobs: List[Dict[str, Any]]
    constraints: Dict[str, Any] = field(default_factory=dict)
    now_min: float = 0.0


@dataclass
class Plan:
    schedule: List[Tuple[float, str, str, float]]
    released_jobs: List[str] = field(default_factory=list)
    makespan: float = 0.0
    solve_seconds: float = 0.0
    success: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)


class Scheduler(ABC):
    name = "abstract"

    @abstractmethod
    def solve(self, problem: Problem) -> Plan:
        pass
