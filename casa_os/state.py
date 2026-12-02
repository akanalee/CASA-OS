"""Laboratory state rebuilt from the execution log."""

import json
from typing import Any
from typing import Dict


class StateStore:

    def __init__(self):
        self.devices: Dict[str, Dict[str, Any]] = {}
        self.ops: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.t: float = 0.0
        self.makespan: float = 0.0

    def register_device(self, machine_id: str):
        if machine_id not in self.devices:
            self.devices[machine_id] = {
                "status": "idle",
                "op": None,
                "free_at": 0.0,
                "avail": "running",
            }

    def apply(self, ev) -> None:
        (typ, d, t) = (ev.type, ev.data, ev.t)
        self.t = max(self.t, t)
        if typ == "pool_register":
            for m in d.get("machines", []):
                self.register_device(m["id"])
        elif typ == "job_arrival":
            jid = d["job_id"]
            self.jobs.setdefault(jid, {"status": "buffered", "ops": []})
        elif typ == "op_dispatch":
            (op_id, jid, m) = (d["op_id"], d["job_id"], d["machine"])
            self.register_device(m)
            self.ops[op_id] = {
                "job_id": jid,
                "machine": m,
                "status": "running",
                "sched_start": d["scheduled_start"],
                "sched_end": d["scheduled_end"],
                "act_start": t,
                "act_end": None,
            }
            self.devices[m]["status"] = "busy"
            self.devices[m]["op"] = op_id
            self.devices[m]["free_at"] = d["scheduled_end"]
            j = self.jobs.setdefault(jid, {"status": "active", "ops": []})
            j["status"] = "active"
            if op_id not in j["ops"]:
                j["ops"].append(op_id)
        elif typ == "op_complete":
            (op_id, m) = (d["op_id"], d["machine"])
            op = self.ops.get(op_id)
            if op is not None:
                op["status"] = "done"
                op["act_start"] = d.get("actual_start", op.get("act_start"))
                op["act_end"] = d["actual_end"]
            if m in self.devices and self.devices[m]["op"] == op_id:
                self.devices[m]["status"] = "idle"
                self.devices[m]["op"] = None
            self.makespan = max(self.makespan, float(d["actual_end"]))
        elif typ == "job_complete":
            jid = d["job_id"]
            if jid in self.jobs:
                self.jobs[jid]["status"] = "done"
        elif typ == "instrument_state":
            m = d.get("resource")
            if m is not None:
                self.register_device(m)
                self.devices[m]["avail"] = d.get("state", "running")
        elif typ == "fault":
            m = d.get("resource")
            if m in self.devices:
                self.devices[m]["status"] = "down"

    def snapshot(self) -> str:
        payload = {
            "devices": self.devices,
            "ops": self.ops,
            "jobs": {
                k: {"status": v["status"], "ops": sorted(v["ops"])} for (k, v) in self.jobs.items()
            },
            "makespan": round(self.makespan, 6),
            "t": round(self.t, 6),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def restore(self, payload) -> "StateStore":
        if isinstance(payload, str):
            payload = json.loads(payload)
        self.devices = {k: dict(v) for (k, v) in payload["devices"].items()}
        self.ops = {k: dict(v) for (k, v) in payload["ops"].items()}
        self.jobs = {
            k: {"status": v["status"], "ops": list(v["ops"])} for (k, v) in payload["jobs"].items()
        }
        self.makespan = float(payload["makespan"])
        self.t = float(payload.get("t", 0.0))
        return self

    @classmethod
    def from_events(cls, events) -> "StateStore":
        s = cls()
        for ev in events:
            s.apply(ev)
        return s
