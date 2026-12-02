"""Ordered execution log of CASA-OS."""

import os
import json
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Dict
from typing import List
from typing import Optional


@dataclass
class Event:
    seq: int
    type: str
    t: float
    data: Dict[str, Any] = field(default_factory=dict)
    wall: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {"seq": self.seq, "type": self.type, "t": self.t, "data": self.data, "wall": self.wall},
            separators=(",", ":"),
        )

    @staticmethod
    def from_json(line: str) -> "Event":
        d = json.loads(line)
        return Event(
            seq=d["seq"], type=d["type"], t=d["t"], data=d.get("data", {}), wall=d.get("wall", 0.0)
        )


class EventLog:

    def __init__(self, path: Optional[str] = None, fsync: bool = True):
        self.path = path
        self.fsync = fsync
        self._seq = 0
        self._mem: List[Event] = []
        self._fh = None
        if path:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8")

    def append(self, type: str, t: float, **data) -> Event:
        ev = Event(seq=self._seq, type=type, t=float(t), data=data)
        self._seq += 1
        self._mem.append(ev)
        if self._fh:
            self._fh.write(ev.to_json() + "\n")
            self._fh.flush()
            if self.fsync:
                os.fsync(self._fh.fileno())
        return ev

    def events(self) -> List[Event]:
        return list(self._mem)

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None

    @staticmethod
    def replay(path: str) -> List[Event]:
        out: List[Event] = []
        if not os.path.exists(path):
            return out
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(Event.from_json(line))
            except (json.JSONDecodeError, KeyError):
                if i == len(lines) - 1:
                    break
                raise
        out.sort(key=lambda e: e.seq)
        return out

    def __len__(self):
        return len(self._mem)
