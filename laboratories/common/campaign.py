"""One closed-loop campaign: CASA-OS, the emulated instruments and Bayesian optimization."""

from __future__ import annotations
import io
import json
import os
import tempfile
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_CS = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_CS)
from casa_os.clock import VirtualClock
from casa_os.events import EventLog
from casa_os.state import StateStore
from casa_os.verify import check_replay
from casa_os.bo import SpaceBO
from laboratories.common.device import CampaignClock
from laboratories.common.fleet import InstrumentFleet
from laboratories.common.fleet import CASE_CONFIG
from laboratories.common.alignment import check_clock_alignment
from laboratories.common import decay
from laboratories.common.metrics import executed_makespan
from laboratories.common.metrics import operations_executed


def warm_start_count(plat):
    return len(plat["machine_stage"])


def bo_space(parameter_space: Dict[str, Tuple[float, float]]) -> List[Dict]:
    return [
        {"name": k, "type": "continuous", "low": float(lo), "high": float(hi)}
        for (k, (lo, hi)) in sorted(parameter_space.items())
    ]


def config_for(
    case: str, n_jobs: Optional[int], out_dir: str, execution_tolerance: Optional[float] = None
) -> str:
    name = CASE_CONFIG[case]
    src = os.path.join(_ROOT, "configs", "closed_loop", name)
    cfg = yaml.safe_load(io.open(src, encoding="utf-8"))
    if n_jobs is not None:
        cfg["env_config"]["n_jobs"] = int(n_jobs)
    if execution_tolerance is not None:
        cfg["env_config"]["execution_tolerance"] = float(execution_tolerance)
    if os.environ.get("INSTRUMENT_EXECUTION_DEVIATION") not in (None, ""):
        for spec in cfg["process_steps"].values():
            spec["processing_time"]["std"] = 0.0
        cfg["env_config"]["min_processing_time"] = 0.0
    dst = os.path.join(out_dir, "%s_campaign.yaml" % case)
    io.open(dst, "w", encoding="utf-8").write(yaml.safe_dump(cfg, sort_keys=False))
    return dst


class BOLoop:

    def __init__(self, case, clock, sequence, tmax, bo_seed=0, n_init=6):
        self.case = case
        self.clock = clock
        self.sequence = list(sequence)
        self.n_ops = len(self.sequence)
        self.tmax = list(tmax)
        chem = __import__("laboratories.%s.chemistry" % case, fromlist=["x"])
        self.chem = chem
        bo_cls = getattr(chem, "BO_CLASS", None) or SpaceBO
        self.bo = bo_cls(bo_space(chem.PARAMETER_SPACE), seed=bo_seed, n_init=n_init)
        (self.from_k, self.to_k) = decay.constrained_indices(self.sequence, tmax[0][0], tmax[0][1])
        self.max_waiting_time = float(tmax[0][2])
        self.params: Dict[str, dict] = {}
        self.op_start: Dict[str, Dict[int, float]] = {}
        self.op_end: Dict[str, Dict[int, float]] = {}
        self.op_unit: Dict[str, Dict[int, str]] = {}
        self.pending: List[Tuple[str, float]] = []
        self.asked: set = set()
        self.records: Dict[str, Dict] = {}
        self.curve: List[float] = []
        self.completion_min: List[float] = []
        self.bo_seconds = 0.0
        self.n_asks = 0

    def _charge(self, fn):
        self.clock.pause()
        t0 = time.time()
        out = fn()
        dt = time.time() - t0
        self.bo_seconds += dt
        self.clock.resume_with_delay(dt)
        return out

    def _drain_and_ask(self, jid):

        def _work():
            for cj, y in self.pending:
                self.bo.observe(self.params[cj], float(y))
            self.pending.clear()
            return (self.bo.suggest(), self.bo.recommend())

        (p, rec) = self._charge(_work)
        self.n_asks += 1
        self.params[jid] = p

    def parameters_for(self, op) -> dict:
        return self.params.get(str(op.get("job_id") or ""), {})

    def executed_waiting_time(self, jid) -> Optional[float]:
        if self.from_k is None or self.to_k is None:
            return None
        e = self.op_end.get(jid, {}).get(self.from_k)
        s = self.op_start.get(jid, {}).get(self.to_k)
        if e is None or s is None:
            return None
        return max(0.0, s - e)

    def parameters_for_experiment(self, experiment_id: str) -> dict:
        if experiment_id not in self.asked:
            self.asked.add(experiment_id)
            self._drain_and_ask(experiment_id)
        return self.params.get(experiment_id, {})

    def on_execution_event(self, rec: dict) -> None:
        if rec.get("outcome") != "ok":
            return
        jid = rec.get("experiment_id")
        k = int(rec.get("op_index") or 0)
        if not jid or k <= 0:
            return
        self.op_start.setdefault(jid, {})[k] = float(rec["actual_start"])
        self.op_end.setdefault(jid, {})[k] = float(rec["actual_end"])
        self.op_unit.setdefault(jid, {})[k] = rec.get("unit")
        if k >= self.n_ops and jid not in self.records:
            self._measure_online(jid, rec)

    def _measure_online(self, jid, rec):
        payload = rec.get("payload") or {}
        waiting = self.executed_waiting_time(jid)
        out = decay.apply_one(self.case, waiting, payload)
        out["waiting_time_minutes"] = waiting
        out["experiment_id"] = jid
        out["max_waiting_time_minutes"] = self.max_waiting_time
        out["within_limit"] = waiting is not None and waiting <= self.max_waiting_time + 1e-09
        out["completed_at_minute"] = float(rec["actual_end"])
        out["units"] = dict(self.op_unit.get(jid, {}))
        self.records[jid] = out
        self.pending.append((jid, float(out["objective"])))
        self.completion_min.append(float(rec["actual_end"]))
        self.curve.append(max((r["objective"] for r in self.records.values())))


@dataclass
class CampaignResult:
    case: str
    seed: int
    n_jobs: int
    seconds_per_minute: float
    status: str = ""
    makespan: float = 0.0
    plan_makespan: float = 0.0
    solve_seconds: float = 0.0
    bo_seconds: float = 0.0
    wall_seconds: float = 0.0
    delivered: int = 0
    within_limit: int = 0
    best_objective: Optional[float] = None
    mean_waiting_time: float = 0.0
    worst_waiting_time: float = 0.0
    refusals: Dict[str, int] = field(default_factory=dict)
    refused_operations: int = 0
    invariants: Dict[str, bool] = field(default_factory=dict)
    verification: Dict = field(default_factory=dict)
    clock_drift_seconds: float = 0.0
    env_clock_drift_minutes: float = 0.0
    plan_drift: Dict[str, float] = field(default_factory=dict)
    solve_meta: Dict = field(default_factory=dict)
    log_path: str = ""
    records: Dict[str, Dict] = field(default_factory=dict)
    curve: List[float] = field(default_factory=list)

    def to_json(self) -> str:
        d = dict(self.__dict__)
        return json.dumps(d, indent=2, default=float)


def run_casa_online(
    case: str,
    seed: int = 11111,
    n_jobs: Optional[int] = None,
    seconds_per_minute: float = 60.0,
    out_dir: Optional[str] = None,
    execution_tolerance: Optional[float] = None,
) -> CampaignResult:
    from casa_os.casa_scheduler import CASAScheduler
    from casa_os.command_check import CommandCheck
    from casa_os.executor import Execution
    from casa_os.verify import read_log, verify_log
    from casa_os.executor import attach_to_env

    out_dir = out_dir or tempfile.mkdtemp(prefix="casa_os_%s_" % case)
    os.makedirs(out_dir, exist_ok=True)
    cfg_path = config_for(case, n_jobs, out_dir, execution_tolerance)
    lab_clock = CampaignClock(time_scale=seconds_per_minute)
    os_clock = VirtualClock(time_scale=seconds_per_minute / 60.0)
    chem = __import__("laboratories.%s.chemistry" % case, fromlist=["x"])
    ledger = chem.SampleLedger()
    fleet = InstrumentFleet(case, lab_clock, ledger=ledger, seed_salt=str(seed))
    plat = fleet.platform
    seq = plat["sequence"]
    result = CampaignResult(
        case=case,
        seed=seed,
        n_jobs=int(n_jobs or plat["n_jobs"]),
        seconds_per_minute=seconds_per_minute,
        log_path=os.path.join(out_dir, "run.jsonl"),
    )
    try:
        scheduler = CASAScheduler(
            cfg_path,
            n_jobs=int(n_jobs or plat["n_jobs"]),
            seed=seed,
            warm_start=warm_start_count(plat),
        )
        loop = BOLoop(case, os_clock, seq, plat["tmax"], bo_seed=seed)
        log = EventLog(result.log_path, fsync=False)
        state = StateStore()
        state.apply(
            log.append(
                "run_start",
                0.0,
                scheduler="casa",
                case=case,
                seed=seed,
                seconds_per_minute=seconds_per_minute,
                model="casa.pt",
                instruments=len(fleet.devices),
            )
        )
        state.apply(
            log.append(
                "pool_register",
                0.0,
                machines=[{"id": u, "capacity": 1} for u in sorted(fleet.devices)],
            )
        )
        execution = Execution(
            fleet,
            lab_clock,
            parameters_for=CommandCheck(fleet.endpoints(), plat["machine_stage"]).wrap(
                loop.parameters_for_experiment
            ),
            on_event=loop.on_execution_event,
            event_log=log,
            state=state,
        )
        scheduler._tw._attach_execution = lambda env: attach_to_env(env, execution, seq)
        t0 = time.time()
        plan = scheduler.solve(use_cache=False)
        result.solve_seconds = float(
            plan.meta.get("solve_seconds", 0.0) or plan.solve_seconds or 0.0
        )
        result.wall_seconds = time.time() - t0
        result.status = "done" if plan.success else "no schedule"
        result.solve_meta = {
            k: plan.meta.get(k)
            for k in (
                "evals",
                "releases",
                "tmax_violations",
                "unavailability_violations",
                "schedule_n_jobs",
                "livelocked",
            )
        }
        if plan.meta.get("livelocked"):
            result.status = "livelocked"
        result.plan_makespan = float(plan.makespan)
    finally:
        try:
            execution.drain()
        except Exception:
            pass
        fleet.stop()
    events = execution.executed_events()
    result.makespan = executed_makespan(events)
    try:
        log.append("run_end", max([e.get("actual_end") or 0.0 for e in events] + [0.0]))
        log.close()
    except Exception:
        pass
    io.open(os.path.join(out_dir, "executed.jsonl"), "w", encoding="utf-8").write(
        "\n".join((json.dumps(e, default=float) for e in events))
    )
    result.bo_seconds = loop.bo_seconds
    result.refusals = execution.refusal_summary()
    result.refused_operations = execution.refused_operation_count()
    (drift_s, aligned) = check_clock_alignment(
        os_clock, lab_clock, tol_seconds=max(10.0, 0.05 * result.wall_seconds)
    )
    result.clock_drift_seconds = drift_s
    _env = getattr(execution, "env", None)
    if _env is None:
        raise RuntimeError("the laboratory clock of the campaign was not recorded")
    _pair = getattr(execution, "last_clock_pair", None)
    if _pair is not None:
        (_env_now, _lab_now) = (float(_pair[0]), float(_pair[1]))
    else:
        (_env_now, _lab_now) = (float(_env.current_time), float(lab_clock.minute()))
    result.env_clock_drift_minutes = abs(_env_now - _lab_now)
    _limit = min([float(m) for (_f, _t, m) in plat["tmax"]] or [3.0])
    aligned = aligned and result.env_clock_drift_minutes <= 0.2 * _limit
    by_unit: Dict[str, List] = {}
    for e in events:
        if e.get("actual_start") is None or not e.get("ok"):
            continue
        by_unit.setdefault(e["unit"], []).append((e["actual_start"], e["actual_end"], e["op_id"]))
    overlaps = 0
    for u, ivs in by_unit.items():
        ivs.sort()
        for i in range(1, len(ivs)):
            if ivs[i][0] < ivs[i - 1][1] - 1e-06:
                overlaps += 1
    gaps = [
        abs(e["actual_end"] - e["planned_end"]) for e in events if e.get("actual_end") is not None
    ]
    result.plan_drift = {
        "mean_end_drift_min": sum(gaps) / len(gaps) if gaps else 0.0,
        "max_end_drift_min": max(gaps) if gaps else 0.0,
        "operations_executed": operations_executed(events),
    }
    want_ops = int(n_jobs or plat["n_jobs"]) * len(seq)
    ran_ops = sum(
        (1 for e in events if e.get("ok") and e["experiment_id"] not in execution.void_experiments)
    )
    result.plan_drift["operations_expected"] = want_ops
    (ok_replay, _) = check_replay(result.log_path, state.snapshot())
    result.invariants = {
        "log_replays_to_the_same_state": bool(ok_replay),
        "no_instrument_double_booked": overlaps == 0,
        "clocks_aligned": bool(aligned),
        "no_refusals": not any(execution.refusal_summary().values()),
        "all_experiments_delivered": len(loop.records) == int(n_jobs or plat["n_jobs"]),
        "every_operation_executed": ran_ops == want_ops,
        "every_waiting_time_measurable": all(
            (r.get("waiting_time_minutes") is not None for r in loop.records.values())
        ),
    }
    result.invariants["_all"] = all(result.invariants.values())
    result.verification = verify_log(read_log(result.log_path), plat)
    recs = loop.records
    result.records = recs
    result.curve = loop.curve
    result.delivered = len(recs)
    result.within_limit = len([r for r in recs.values() if r.get("within_limit")])
    waiting_times = [r["waiting_time_minutes"] for r in recs.values() if r["waiting_time_minutes"] is not None]
    result.mean_waiting_time = sum(waiting_times) / len(waiting_times) if waiting_times else 0.0
    result.worst_waiting_time = max(waiting_times) if waiting_times else 0.0
    result.best_objective = max((r["objective"] for r in recs.values())) if recs else None
    io.open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8").write(result.to_json())
    return result
