"""Declared operational constraints in the common form of type, scope and parameters."""

from __future__ import annotations
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

CONSTRAINT_TYPES = {"max_time_lag", "seq_dep_setup", "instrument_unavailability"}


@dataclass
class ConstraintInstance:
    type: str
    scope: Dict[str, Any] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    name: Optional[str] = None

    def __post_init__(self):
        if self.type not in CONSTRAINT_TYPES:
            raise ValueError(
                f"Unknown constraint type '{self.type}'. Known: {sorted(CONSTRAINT_TYPES)}"
            )


@dataclass
class ConstraintSpec:
    instances: List[ConstraintInstance] = field(default_factory=list)
    time_scale: Optional[float] = None

    def of_type(self, ctype: str) -> List[ConstraintInstance]:
        return [c for c in self.instances if c.type == ctype]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConstraintSpec":
        raw = d.get("constraints", []) or []
        instances = []
        for i, item in enumerate(raw):
            instances.append(
                ConstraintInstance(
                    type=item["type"],
                    scope=item.get("scope", {}) or {},
                    params=item.get("params", {}) or {},
                    name=item.get("name", f"{item['type']}_{i}"),
                )
            )
        return cls(instances=instances)
