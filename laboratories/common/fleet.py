"""The instruments of an emulated SDL and their SiLA 2 servers."""

from __future__ import annotations
import importlib
import io
import os
import socket
import time
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from uuid import uuid4
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_CS = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_CS)
from laboratories.common.device import CampaignClock
from laboratories.common.device import InstrumentDevice

CASE_CONFIG = {
    "perovskite": "perovskite_unavailability.yaml",
    "buchwald": "buchwald_unavailability.yaml",
    "suzuki": "suzuki_unavailability.yaml",
}


def _free_port(host: str = "127.0.0.1") -> int:
    s = socket.socket()
    s.bind((host, 0))
    p = s.getsockname()[1]
    s.close()
    return p


def load_platform(case: str) -> Dict:
    name = CASE_CONFIG[case]
    path = os.path.join(_ROOT, "configs", "closed_loop", name)
    cfg = yaml.safe_load(io.open(path, encoding="utf-8"))
    (stages, machine_stage) = ({}, {})
    for stage_key, spec in cfg["process_steps"].items():
        stage = stage_key.split("_")[0]
        pt = spec["processing_time"]
        ids = [m["id"] for m in spec["machines"]]
        stages[stage] = {
            "key": stage_key,
            "units": ids,
            "base": float(pt["base"]),
            "std": float(pt["std"]),
            "class": spec["machines"][0]["type"],
        }
        for m in ids:
            machine_stage[m] = stage
    seq = list(list(cfg["job_types"].values())[0]["sequence"])
    tm = cfg.get("tmax_constraints") or cfg["env_config"]["tmax_constraints"]
    return {
        "path": path,
        "config": cfg,
        "stages": stages,
        "machine_stage": machine_stage,
        "sequence": seq,
        "tmax": [(t["from_step"], t["to_step"], float(t["max_waiting_time"])) for t in tm],
        "n_jobs": int(cfg["env_config"]["n_jobs"]),
        "availability": [
            (w["resource"], float(w["a"]), float(w["b"]))
            for w in cfg.get("unavailability_windows") or []
        ],
    }


def discover_devices(case: str) -> Dict[str, type]:
    pkg = "laboratories.%s.instruments" % case
    folder = os.path.join(_CS, case, "instruments")
    out = {}
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        unit = fn[:-3]
        mod = importlib.import_module("%s.%s" % (pkg, unit))
        cls = getattr(mod, "DEVICE", None)
        if cls is None:
            raise RuntimeError("%s/%s defines no DEVICE" % (pkg, fn))
        out[unit] = cls
    return out


def check_against_platform(case: str, devices: Dict[str, type], plat: Dict) -> List[str]:
    bad = []
    declared = set(plat["machine_stage"])
    written = set(devices)
    for missing in sorted(declared - written):
        bad.append("%s is declared in the configuration but has no device module" % missing)
    for extra in sorted(written - declared):
        bad.append("%s has a device module but is not in the configuration" % extra)
    for unit in sorted(declared & written):
        cls = devices[unit]
        stage = plat["machine_stage"][unit]
        spec = plat["stages"][stage]
        if cls.instrument_class != spec["class"]:
            bad.append(
                "%s: module says class %s, configuration says %s"
                % (unit, cls.instrument_class, spec["class"])
            )
        if set(cls.supported_operation_types) != {stage}:
            bad.append(
                "%s: module performs %s, configuration puts it on %s"
                % (unit, sorted(cls.supported_operation_types), stage)
            )
        got = float(cls.base_minutes.get(stage, -1.0))
        if abs(got - spec["base"]) > 1e-09:
            bad.append("%s: module base time %.4f, configuration %.4f" % (unit, got, spec["base"]))
        got = float(cls.base_sigma.get(stage, -1.0))
        if abs(got - spec["std"]) > 1e-09:
            bad.append("%s: module time sigma %.4f, configuration %.4f" % (unit, got, spec["std"]))
    return bad


class InstrumentFleet:

    def __init__(
        self,
        case: str,
        clock: CampaignClock,
        ledger=None,
        host: str = "127.0.0.1",
        seed_salt: str = "",
        units: Optional[List[str]] = None,
    ):
        from laboratories.common.sila.sdl_sila.server import Server
        from sila2.server.encryption import generate_self_signed_certificate

        self.case = case
        self.host = host
        self.clock = clock
        self.platform = load_platform(case)
        windows: Dict[str, List] = {}
        for res, a, b in self.platform["availability"]:
            windows.setdefault(res, []).append((a, b))
        classes = discover_devices(case)
        problems = check_against_platform(case, classes, self.platform)
        if problems:
            raise RuntimeError(
                "instrument modules disagree with %s:\n  %s"
                % (self.platform["path"], "\n  ".join(problems))
            )
        if units is not None:
            classes = {k: v for (k, v) in classes.items() if k in set(units)}
        self.devices: Dict[str, InstrumentDevice] = {}
        self.servers: Dict[str, object] = {}
        self.ports: Dict[str, int] = {}
        self.certs: Dict[str, bytes] = {}
        import importlib

        chem = importlib.import_module("laboratories.%s.chemistry" % case)
        ranges = {
            k: {"type": "continuous", "low": float(lo), "high": float(hi)}
            for (k, (lo, hi)) in chem.PARAMETER_SPACE.items()
        }
        for unit in sorted(classes):
            cls = classes[unit]
            if not getattr(cls, "parameter_ranges", None):
                cls.parameter_ranges = ranges
            dev = classes[unit](
                unit, clock, ledger=ledger, seed_salt=seed_salt, maintenance=windows.get(unit)
            )
            uid = uuid4()
            srv = Server(device=dev, server_uuid=uid)
            (key, cert) = generate_self_signed_certificate(uid, host)
            for _try in range(20):
                port = _free_port(host)
                try:
                    srv.start(host, port, private_key=key, cert_chain=cert, enable_discovery=False)
                    break
                except Exception:
                    if _try == 19:
                        raise
                    time.sleep(0.05)
            self.devices[unit] = dev
            self.servers[unit] = srv
            self.ports[unit] = port
            self.certs[unit] = cert

    def endpoints(self) -> Dict[str, Tuple[str, int, bytes]]:
        return {u: (self.host, self.ports[u], self.certs[u]) for u in self.servers}

    def stop(self) -> None:
        for s in self.servers.values():
            try:
                s.stop()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
