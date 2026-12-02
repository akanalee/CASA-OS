"""Generated experiments waiting for release (training of the source-specific DRL scheduler)."""

from typing import List
from typing import Dict
from typing import Optional
from dataclasses import dataclass
from collections import deque


@dataclass
class Job:
    id: str
    job_type: str
    operations: List[Dict]
    arrival_time: float
    priority: str = "normal"
    due_date: Optional[float] = None

    def __post_init__(self):
        if self.due_date is None:
            total_time = self._estimate_total_processing_time()
            self.due_date = self.arrival_time + total_time * 3.0

    def _estimate_total_processing_time(self) -> float:
        total = 0.0
        for op in self.operations:
            if "processing_time" in op:
                total += op["processing_time"]
            elif "processing_times" in op:
                times = list(op["processing_times"].values())
                if times:
                    total += sum(times) / len(times)
        return total


class JobBuffer:

    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
        self.current_time = 0

    def add_job(self, job: Job):
        if len(self.buffer) >= self.max_size:
            self.buffer.popleft()
        self.buffer.append(job)

    def flush(self) -> List[Job]:
        jobs = list(self.buffer)
        self.buffer.clear()
        return jobs

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)

    def __repr__(self):
        return f"JobBuffer(size={len(self.buffer)}/{self.max_size})"
