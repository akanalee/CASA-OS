"""CASA-OS runtime: dispatch of released operations to the instruments, monitoring of their reports and
failure handling."""

from __future__ import annotations
import json
import threading
import time
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional

REFUSALS = (
    "InstrumentBusy",
    "OperationTypeNotSupported",
    "DuplicateOperation",
    "ParameterOutOfRange",
    "InstrumentUnfit",
    "InstrumentInMaintenance",
)


class Execution:

    def __init__(
        self,
        fleet,
        clock,
        parameters_for: Optional[Callable] = None,
        on_event: Optional[Callable] = None,
        max_attempts: int = 2,
        reply_timeout_s: Optional[float] = None,
        event_log=None,
        state=None,
    ):
        from laboratories.common.sila.sdl_sila.generated.client import Client

        self.fleet = fleet
        self.clock = clock
        self.env = None
        self.last_clock_pair = None
        self._parameters_for = parameters_for
        self._on_event = on_event
        self.max_attempts = int(max_attempts)
        self.reply_timeout_s = reply_timeout_s
        self.event_log = event_log
        self.state = state
        self._jobs_seen = set()
        self._job_ops_done = {}
        self._job_ops_total = {}
        self._clients = {
            u: Client(h, p, root_certs=c).SDLInstrument
            for (u, (h, p, c)) in fleet.endpoints().items()
        }
        self._lock = threading.Lock()
        self.inflight: Dict[str, Dict] = {}
        self.done: Dict[str, Dict] = {}
        self.events: List[Dict] = []
        self.payloads: Dict[str, Dict] = {}
        self.refusals: List[Dict] = []
        self.unfit: Dict[str, float] = {}
        self.void_experiments: Dict[str, str] = {}
        self.lost: List[str] = []
        self.restart_of: Dict[str, str] = {}
        self.retired = set()
        self.needs_operator: List[Dict] = []
        self.attempts: Dict[str, int] = {}
        self._unit_free_at: Dict[str, float] = {}
        self._op_done_at: Dict[tuple, float] = {}
        self._unit_state: Dict[str, str] = {}
        self._retry_not_before: Dict[str, float] = {}
        self._maintenance: Dict[str, List[tuple]] = {}
        for res, a, b in (getattr(fleet, "platform", {}) or {}).get("availability", []):
            self._maintenance.setdefault(res, []).append((float(a), float(b)))

    def declare_experiment(self, experiment_id: str, n_ops: int, minute: float) -> None:
        if experiment_id in self._jobs_seen:
            return
        self._jobs_seen.add(experiment_id)
        self._job_ops_total[experiment_id] = int(n_ops)
        self._log("job_arrival", float(minute), job_id=experiment_id)

    def _log(self, kind, minute, **data):
        if self.event_log is None:
            return
        ev = self.event_log.append(kind, float(minute), **data)
        if self.state is not None:
            try:
                self.state.apply(ev)
            except Exception:
                pass

    @staticmethod
    def _base(op_id: str) -> str:
        return op_id.split("#", 1)[0]

    def unit_busy(self, unit: str) -> bool:
        with self._lock:
            return any((r["unit"] == unit for r in self.inflight.values()))

    def unit_available(self, unit: str) -> bool:
        with self._lock:
            return unit not in self.unfit

    def sync_instrument_states(self, minute: float) -> None:
        for unit in sorted(self._clients):
            if unit in self.unfit:
                s = "unfit"
            elif self._maintenance_end(unit, minute):
                s = "maintenance"
            else:
                s = "running"
            if self._unit_state.get(unit) != s:
                self._unit_state[unit] = s
                self._log("instrument_state", float(minute), resource=unit, state=s)

    def _maintenance_end(self, unit: str, minute: float) -> float:
        for a, b in self._maintenance.get(unit, ()):
            if a - 1e-09 <= float(minute) < b - 1e-09:
                return float(b)
        return 0.0

    def may_dispatch(self, unit: str, op_id: str) -> bool:
        with self._lock:
            now = self.clock.minute()
            if self._retry_not_before.get(self._base(op_id), 0.0) > now:
                return False
        return not self._maintenance_end(unit, self.clock.minute())

    def n_inflight(self) -> int:
        with self._lock:
            return len(self.inflight)

    def settled(self, op_id: str) -> bool:
        with self._lock:
            rec = self.done.get(self._base(op_id))
            return bool(rec) and rec.get("outcome") in ("ok", "fault_lost", "unknown")

    def succeeded(self, op_id: str) -> bool:
        with self._lock:
            rec = self.done.get(self._base(op_id))
            return bool(rec) and rec.get("outcome") == "ok"

    def earliest_start(self, unit, experiment_id, op_index, planned_start, now) -> float:
        with self._lock:
            t = max(float(now), float(planned_start))
            t = max(t, self._unit_free_at.get(unit, 0.0))
            for r in self.inflight.values():
                if r["unit"] == unit:
                    t = max(t, float(r["began_at"]) + float(r.get("planned_dur") or 0.0))
            if op_index > 1:
                t = max(t, self._op_done_at.get((experiment_id, op_index - 1), 0.0))
            for a, b in self._maintenance.get(unit, ()):
                if a - 1e-09 <= t < b - 1e-09:
                    t = float(b)
            return t

    def dispatch(
        self,
        op_id: str,
        op_type: str,
        experiment_id: str,
        unit: str,
        planned_start: float,
        planned_end: float,
        op_index: int = 0,
        began_at: Optional[float] = None,
    ) -> bool:
        base = self._base(op_id)
        with self._lock:
            if base in self.inflight:
                return False
            if int(op_index) > 1 and (experiment_id, int(op_index) - 1) not in self._op_done_at:
                return False
            if self.done.get(base, {}).get("outcome") in ("ok", "fault_lost", "unknown"):
                return False
            if experiment_id in self.void_experiments or unit in self.unfit:
                return False
            attempt = self.attempts.get(base, 0) + 1
            self.attempts[base] = attempt
            wire_id = base if attempt == 1 else "%s#a%d" % (base, attempt)
            rec = {
                "op_id": base,
                "wire_id": wire_id,
                "attempt": attempt,
                "stage": op_type,
                "experiment_id": experiment_id,
                "unit": unit,
                "op_index": op_index,
                "planned_start": float(planned_start),
                "planned_end": float(planned_end),
                "began_at": float(planned_start if began_at is None else began_at),
                "planned_dur": max(0.0, float(planned_end) - float(planned_start)),
                "actual_start": None,
                "actual_end": None,
                "ok": None,
                "outcome": None,
                "error": None,
                "sample_consumed": None,
                "instrument_fit": None,
                "payload": {},
            }
            self.inflight[base] = rec
        self._log(
            "op_dispatch",
            rec["began_at"],
            op_id=base,
            job_id=experiment_id,
            machine=unit,
            scheduled_start=rec["began_at"],
            scheduled_end=rec["began_at"] + rec["planned_dur"],
            planned_start=float(planned_start),
            planned_end=float(planned_end),
            attempt=attempt,
            wire_id=rec["wire_id"],
        )
        params = {}
        if self._parameters_for is not None:
            try:
                params = (
                    self._parameters_for(self.restart_of.get(experiment_id, experiment_id)) or {}
                )
            except Exception:
                params = {}
        client = self._clients.get(unit)
        began = float(planned_start if began_at is None else began_at)
        if client is None:
            self._settle(
                base, began, began, "unknown", "no instrument named %s" % unit, None, None, {}
            )
            return True

        def _worker():
            try:
                _run_one()
            except BaseException as exc:
                try:
                    self._settle(
                        base,
                        began,
                        began,
                        "unknown",
                        "executor thread failed: %r" % (exc,),
                        None,
                        None,
                        {},
                    )
                except BaseException:
                    with self._lock:
                        self.inflight.pop(base, None)

        def _run_one():
            try:
                inst = client.RunOperation(
                    rec["wire_id"], op_type, experiment_id, json.dumps(params)
                )
                if self.reply_timeout_s is not None:
                    deadline = time.time() + float(self.reply_timeout_s)
                else:
                    dev = self.fleet.devices.get(unit)
                    longest = (
                        dev.max_operation_seconds()
                        if dev is not None
                        else max(1.0, rec["planned_dur"]) * self.clock.time_scale
                    )
                    deadline = time.time() + longest * 6.0 + 600.0
                while not inst.done:
                    if time.time() > deadline:
                        raise TimeoutError("no reply for %s" % rec["wire_id"])
                    time.sleep(0.02)
                r = inst.get_responses()
                a_start = float(r.ActualStartMinute)
                a_end = max(a_start, float(r.ActualEndMinute))
                if bool(r.Succeeded):
                    (outcome, err) = ("ok", None)
                elif bool(r.SampleConsumed):
                    (outcome, err) = ("fault_lost", "fault, sample consumed")
                else:
                    (outcome, err) = ("fault_intact", "fault, sample intact")
                self._settle(
                    base,
                    a_start,
                    a_end,
                    outcome,
                    err,
                    bool(r.SampleConsumed),
                    bool(r.InstrumentFit),
                    json.loads(r.ResultPayload or "{}"),
                )
            except TimeoutError:
                self._resolve_unknown(base, rec["wire_id"], unit, began)
            except Exception as exc:
                ident = getattr(exc, "identifier", type(exc).__name__)
                if ident in REFUSALS:
                    self._settle(base, began, began, "refused", ident, False, True, {})
                else:
                    self._resolve_unknown(base, rec["wire_id"], unit, began)

        threading.Thread(target=_worker, daemon=True, name="instrument-%s" % rec["wire_id"]).start()
        return True

    def _resolve_unknown(self, base, wire_id, unit, began):
        try:
            q = self._clients[unit].QueryOperation(wire_id)
        except Exception as exc:
            self._settle(
                base,
                began,
                began,
                "unknown",
                "instrument could not be queried: %s" % exc,
                None,
                None,
                {},
            )
            return
        if bool(q.Known) and bool(q.Finished):
            q_start = float(q.ActualStartMinute)
            q_end = max(q_start, float(q.ActualEndMinute))
            if bool(q.Succeeded):
                (outcome, err) = ("ok", None)
            elif bool(q.SampleConsumed):
                (outcome, err) = ("fault_lost", "fault, sample consumed")
            else:
                (outcome, err) = ("fault_intact", "fault, sample intact")
            self._settle(
                base,
                q_start,
                q_end,
                outcome,
                err,
                bool(q.SampleConsumed),
                bool(q.InstrumentFit),
                json.loads(q.ResultPayload or "{}"),
            )
        elif bool(q.Known):
            self._settle(
                base,
                began,
                began,
                "unknown",
                "still executing when the reply was lost",
                None,
                bool(q.InstrumentFit),
                {},
            )
        else:
            self._settle(
                base,
                began,
                began,
                "refused",
                "no record at the instrument",
                False,
                bool(q.InstrumentFit),
                {},
            )

    def _settle(
        self,
        base,
        actual_start,
        actual_end,
        outcome,
        error,
        sample_consumed,
        instrument_fit,
        payload,
    ):
        with self._lock:
            rec = self.inflight.pop(base, None)
            if rec is None:
                return
            rec.update(
                actual_start=float(actual_start),
                actual_end=float(actual_end),
                ok=outcome == "ok",
                outcome=outcome,
                error=error,
                sample_consumed=sample_consumed,
                instrument_fit=instrument_fit,
                payload=payload or {},
            )
            (unit, exp) = (rec["unit"], rec["experiment_id"])
            if outcome in ("ok", "fault_intact", "fault_lost"):
                self._unit_free_at[unit] = max(self._unit_free_at.get(unit, 0.0), float(actual_end))
            if outcome == "ok":
                self._op_done_at[exp, int(rec["op_index"])] = float(actual_end)
                if payload:
                    self.payloads[base] = payload
            elif outcome == "fault_intact" and rec["attempt"] >= self.max_attempts:
                rec["outcome"] = outcome = "fault_lost"
                rec["error"] = "fault, sample intact, attempts exhausted"
            if outcome == "fault_lost":
                self.void_experiments.setdefault(exp, rec.get("error") or "sample lost")
                self.lost.append(exp)
            elif outcome == "unknown":
                self.needs_operator.append(
                    {
                        "op_id": base,
                        "unit": unit,
                        "experiment_id": exp,
                        "reason": error,
                        "minute": float(actual_end),
                    }
                )
                self.void_experiments.setdefault(exp, "execution state unknown")
                self.unfit.setdefault(unit, float(actual_end))
            elif outcome == "refused":
                self.refusals.append(
                    {"op_id": base, "unit": unit, "experiment_id": exp, "identifier": error}
                )
                if error == "InstrumentInMaintenance":
                    back = self._maintenance_end(unit, self.clock.minute())
                    if back:
                        self._retry_not_before[base] = back
            if instrument_fit is False:
                self.unfit.setdefault(unit, float(actual_end))
            if outcome != "fault_intact":
                self.done[base] = rec
            self.events.append(dict(rec))
            out_rec = dict(rec)
        if outcome == "ok":
            self._log(
                "op_complete",
                float(actual_end),
                op_id=base,
                job_id=exp,
                machine=unit,
                actual_start=float(actual_start),
                actual_end=float(actual_end),
            )
            n = self._job_ops_done.get(exp, 0) + 1
            self._job_ops_done[exp] = n
            if n >= self._job_ops_total.get(exp, 1 << 30):
                self._log("job_complete", float(actual_end), job_id=exp)
        else:
            self._log(
                "fault",
                float(actual_end),
                resource=unit,
                outcome=outcome,
                op_id=base,
                job_id=exp,
                detail=error,
                sample_consumed=sample_consumed,
                instrument_fit=instrument_fit,
            )
        if self._on_event is not None:
            try:
                self._on_event(dict(out_rec, experiment_id=self.restart_of.get(exp, exp)))
            except Exception:
                pass

    def wait_for_next_completion(
        self, timeout_s: float = 3600.0, until_minute: Optional[float] = None
    ) -> Optional[Dict]:
        with self._lock:
            seen = len(self.events)
            if not self.inflight:
                return None
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            with self._lock:
                if len(self.events) > seen:
                    return self.events[-1]
                if not self.inflight:
                    return None
            if until_minute is not None and self.clock.minute() >= float(until_minute) - 1e-09:
                return None
            time.sleep(0.02)
        raise TimeoutError("no instrument reported within %.0f s" % timeout_s)

    def drain(self, timeout_s: float = 3600.0) -> int:
        deadline = time.time() + timeout_s
        while self.n_inflight():
            if time.time() > deadline:
                break
            time.sleep(0.05)
        return self.n_inflight()

    def refusal_summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        with self._lock:
            for r in self.refusals:
                out[r["identifier"]] = out.get(r["identifier"], 0) + 1
        return out

    def unit_free_time(self, unit, now=0.0):
        with self._lock:
            free = float(self._unit_free_at.get(unit, 0.0))
            for rec in self.inflight.values():
                if rec["unit"] == unit:
                    free = max(free, float(rec["began_at"]) + float(rec.get("planned_dur") or 0.0))
        back = self._maintenance_end(unit, max(free, float(now)))
        if back:
            free = max(free, float(back))
        return free

    def refused_operation_count(self) -> int:
        from laboratories.common.metrics import refused_operations

        with self._lock:
            return refused_operations(list(self.refusals))

    def executed_events(self) -> List[Dict]:
        with self._lock:
            return [dict(r) for r in self.events]


def attach_to_env(env, execution: Execution, sequence: List[str]):
    execution.env = env
    env._seconds_per_minute = float(execution.clock.time_scale)

    def _execution_sync():
        _sync_to_laboratory_clock()
        now = float(env.current_time)
        _use_declared_durations()
        _write_back()
        _clear_voided()
        _restart_lost()
        _withdraw_unfit()
        _retime_unrun(now)
        _resync_machines(now)
        _declare_arrivals(now)

    env._execution_sync = _execution_sync
    original_advance = env._advance_time_and_inject_jobs
    original_complete = env._process_completed_ops
    machines = {m.id: m for m in env.machines}

    def _op_index(op):
        try:
            return int(str(op.id).rsplit("_op", 1)[1])
        except Exception:
            return 0

    def _clear_voided():
        for op in env.graph.operations.values():
            if op.job_id not in execution.void_experiments:
                continue
            if getattr(op, "is_completed", False) or execution.succeeded(op.id):
                continue
            if op.id in execution.inflight:
                continue
            if not getattr(op, "is_scheduled", False):
                continue
            op.is_scheduled = False
            op.scheduled_machine = None
            op.scheduled_start = 0.0
            op.scheduled_end = 0.0
            try:
                env.graph.scheduled_ops.discard(op.id)
            except AttributeError:
                if op.id in env.graph.scheduled_ops:
                    env.graph.scheduled_ops.remove(op.id)

    def _restart_lost():
        from sdl.job_buffer import Job

        while execution.lost:
            exp = execution.lost.pop(0)
            ops = sorted(
                (o for o in env.graph.operations.values() if o.job_id == exp),
                key=lambda o: o.op_index,
            )
            for o in ops:
                if not o.is_completed and o.id not in execution.inflight:
                    o.is_completed = True
                    execution.retired.add(o.id)
                    o.is_scheduled = False
                    o.scheduled_machine = None
                    env.graph.scheduled_ops.discard(o.id)
            root = execution.restart_of.get(exp, exp)
            new = "%s_r%d" % (
                root,
                1 + sum((1 for r in execution.restart_of.values() if r == root)),
            )
            execution.restart_of[new] = root
            operations = [
                {
                    "id": "%s_op%d" % (new, o.op_index + 1),
                    "processing_times": dict(o.processing_times),
                    "op_type": o.op_type,
                    "material": getattr(o, "material", ""),
                }
                for o in ops
            ]
            env.job_buffer.add_job(
                Job(
                    id=new,
                    job_type="experiment",
                    operations=operations,
                    arrival_time=float(env.current_time),
                )
            )

    def _withdraw_unfit():
        for unit, since in list(execution.unfit.items()):
            m = machines.get(unit)
            if m is not None and m.available_time < 10000.0:
                m.available_time = 10000.0
                spec = getattr(env, "_unavailability_windows", None)
                if isinstance(spec, list):
                    spec.append({"resource": unit, "a": float(since), "b": 10000.0})

    def _early_ok(op, now):
        if not getattr(env, "_early_dispatch", False):
            return False
        k = _op_index(op)
        if k in getattr(env, "_upstream_positions", ()):
            return False
        if k > 1 and (op.job_id, k - 1) not in execution._op_done_at:
            return False
        m = op.scheduled_machine
        s0 = float(op.scheduled_start)
        for o in env.graph.operations.values():
            if o is op or o.scheduled_machine != m or (not getattr(o, "is_scheduled", False)):
                continue
            if getattr(o, "is_completed", False) or execution.settled(o.id):
                continue
            if o.id in execution.inflight:
                return False
            if float(o.scheduled_start) < s0 - 1e-09:
                return False
        dur = float(op.scheduled_end) - s0
        for a, b in execution._maintenance.get(m, ()):
            if now < float(b) + 1e-09 and now + dur > float(a) - 1e-09:
                return False
        return True

    def _due_ops(now):
        out = []
        for op in env.graph.operations.values():
            if not getattr(op, "is_scheduled", False):
                continue
            if getattr(op, "is_completed", False):
                continue
            if execution.settled(op.id) or op.id in execution.inflight:
                continue
            if op.job_id in execution.void_experiments:
                continue
            if not execution.unit_available(op.scheduled_machine):
                continue
            if not execution.may_dispatch(op.scheduled_machine, op.id):
                continue
            if float(op.scheduled_start) > now + 1e-09 and (not _early_ok(op, now)):
                continue
            out.append(op)
        return sorted(out, key=lambda o: float(o.scheduled_start))

    def _write_back():
        for op in env.graph.operations.values():
            if not execution.succeeded(op.id):
                continue
            rec = execution.done.get(execution._base(op.id))
            if rec is None:
                raise RuntimeError("%s reports success but has no completion record" % op.id)
            (_s, _e) = (float(rec["actual_start"]), float(rec["actual_end"]))
            if op.scheduled_start != _s or op.scheduled_end != _e:
                op.scheduled_start = _s
                op.scheduled_end = _e
        for op in env.graph.operations.values():
            r = execution.inflight.get(op.id)
            if r is None or getattr(op, "is_completed", False):
                continue
            _b = float(r.get("began_at", op.scheduled_start))
            if float(op.scheduled_start) > _b + 1e-09:
                op.scheduled_end = _b + (float(op.scheduled_end) - float(op.scheduled_start))
                op.scheduled_start = _b

    _normalised = set()
    _tol = float(env._get_conf("execution_tolerance", 0.0) or 0.0)

    def _stage_bases():
        return {
            s: float(v["base"]) * (1.0 + _tol) + 0.05
            for (s, v) in execution.fleet.platform["stages"].items()
        }

    def _use_declared_durations():
        bases = _stage_bases()
        buf = getattr(getattr(env, "job_buffer", None), "buffer", None) or []
        for job in list(buf):
            if getattr(job, "id", None) in _normalised:
                continue
            ops = getattr(job, "operations", None)
            if not ops:
                continue
            for i, op_data in enumerate(ops):
                if i >= len(sequence):
                    break
                base = bases.get(sequence[i])
                pts = op_data.get("processing_times") if isinstance(op_data, dict) else None
                if base is None or not isinstance(pts, dict):
                    continue
                for mid in list(pts):
                    pts[mid] = base
            _normalised.add(getattr(job, "id", None))
        for op in env.graph.operations.values():
            if op.id in _normalised:
                continue
            k = _op_index(op)
            if not 1 <= k <= len(sequence):
                continue
            stage = sequence[k - 1]
            pts = getattr(op, "processing_times", None)
            if not isinstance(pts, dict):
                continue
            base = bases.get(stage)
            if base is None:
                continue
            for mid in list(pts):
                pts[mid] = base
            _normalised.add(op.id)

    def _resync_machines(now):
        for mid, m in machines.items():
            if mid in execution.unfit:
                continue
            m.available_time = execution.unit_free_time(mid, float(now))

    def _retime_unrun(now):
        _by_mach = {}
        for _o in env.graph.operations.values():
            if getattr(_o, "is_completed", False) or not getattr(_o, "is_scheduled", False):
                continue
            if _o.scheduled_machine:
                _by_mach.setdefault(_o.scheduled_machine, []).append(_o)

        def _instrument_busy(_op, _a, _b):
            for _o in _by_mach.get(_op.scheduled_machine, ()):
                if _o is _op:
                    continue
                if _a < float(_o.scheduled_end) - 1e-09 and float(_o.scheduled_start) < _b - 1e-09:
                    return True
            return False

        for op in sorted(
            env.graph.operations.values(),
            key=lambda o: (str(getattr(o, "job_id", "")), _op_index(o)),
        ):
            if not getattr(op, "is_scheduled", False):
                continue
            if getattr(op, "is_completed", False) or execution.succeeded(op.id):
                continue
            k = _op_index(op)
            planned = float(op.scheduled_end) - float(op.scheduled_start)
            try:
                nominal = float(op.processing_times.get(op.scheduled_machine, 0.0))
            except Exception:
                nominal = 0.0
            dur = nominal if nominal > 0.0 else max(planned, 0.001)
            rec = execution.inflight.get(op.id)
            if rec is not None:
                if float(rec["began_at"]) > float(op.scheduled_start) + 1e-09:
                    op.scheduled_start = float(rec["began_at"])
                op.scheduled_end = max(float(op.scheduled_start) + dur, float(now) + 0.001)
                continue
            pred_floor = 0.0
            for _pid in getattr(op, "predecessors", None) or ():
                _pop = env.graph.operations.get(_pid)
                if _pop is None or getattr(_pop, "is_completed", False):
                    continue
                pred_floor = max(pred_floor, float(getattr(_pop, "scheduled_end", 0.0) or 0.0))
            est = execution.earliest_start(op.scheduled_machine, op.job_id, k, pred_floor, now)
            if est < float(op.scheduled_start) - 1e-09:
                if _instrument_busy(op, est, max(est + dur, float(now) + 0.001)):
                    est = execution.earliest_start(
                        op.scheduled_machine,
                        op.job_id,
                        k,
                        max(float(op.scheduled_start), pred_floor),
                        now,
                    )
            _new_end = max(est + dur, float(now) + 0.001)
            _mw = (getattr(execution, "_maintenance", None) or {}).get(op.scheduled_machine, ())
            if any((est < float(_b) - 1e-09 and float(_a) < _new_end - 1e-09 for (_a, _b) in _mw)):
                for _a, _b in sorted(_mw):
                    if est < float(_b) - 1e-09 and float(_a) < est + dur - 1e-09:
                        est = float(_b)
                _new_end = max(est + dur, float(now) + 0.001)
            _fact = max(pred_floor, float(execution.unit_free_time(op.scheduled_machine, now)))
            for _wa, _wb in _mw:
                if float(_wa) - 1e-09 <= _fact < float(_wb) - 1e-09:
                    _fact = float(_wb)
            if _fact > float(op.scheduled_start) + 1e-09:
                op.scheduled_start = _fact
                op.scheduled_end = _fact + dur
        _byu = {}
        for op in env.graph.operations.values():
            if getattr(op, "is_completed", False) or execution.settled(op.id):
                continue
            if not getattr(op, "is_scheduled", False) or op.id in execution.inflight:
                continue
            if not op.scheduled_machine:
                continue
            _byu.setdefault(op.scheduled_machine, []).append(op)
        for _mid, _ops in _byu.items():
            _ops.sort(key=lambda o: (float(o.scheduled_start), _op_index(o)))
            _floor = None
            for _o in _ops:
                if _floor is not None and float(_o.scheduled_start) < _floor - 1e-09:
                    _d = float(_o.scheduled_end) - float(_o.scheduled_start)
                    _o.scheduled_start = _floor
                    _o.scheduled_end = _floor + _d
                _floor = float(_o.scheduled_end)

    _beat = [0]

    def _sync_to_laboratory_clock():
        lab = float(execution.clock.minute())
        env.current_time = lab
        if execution.n_inflight():
            execution.last_clock_pair = (float(env.current_time), lab)

    def _declare_arrivals(now):
        seen = set()
        buf = getattr(getattr(env, "job_buffer", None), "buffer", None) or []
        for j in buf:
            jid = getattr(j, "job_id", None)
            if jid is None:
                jid = getattr(j, "id", j)
            seen.add(str(jid))
        for op in env.graph.operations.values():
            jid = getattr(op, "job_id", None)
            if jid is not None:
                seen.add(str(jid))
        for jid in sorted(seen):
            execution.declare_experiment(jid, len(sequence), float(now))

    def _advance_body(*args, **kwargs):
        _beat[0] += 1
        _execution_sync()
        now = float(env.current_time)
        if now >= 10000.0:
            ops = list(env.graph.operations.values())
            unsched = [o for o in ops if not getattr(o, "is_scheduled", False)]
            by_job = {}
            for o in unsched:
                by_job[o.job_id] = by_job.get(o.job_id, 0) + 1
            raise RuntimeError(
                "campaign clock reached %.1f min, past the availability horizon (%.0f min)\n  jobs: counter=%s n_jobs=%s buffered=%s\n  operations: %d total, %d scheduled, %d completed, %d never scheduled\n  never scheduled, by experiment: %s\n  instruments: %d in flight, %d settled, %d refusals, unfit=%s"
                % (
                    now,
                    10000.0,
                    getattr(env, "job_counter", "?"),
                    getattr(env, "n_jobs", "?"),
                    len(getattr(getattr(env, "job_buffer", None), "buffer", []) or []),
                    len(ops),
                    sum((1 for o in ops if getattr(o, "is_scheduled", False))),
                    sum((1 for o in ops if getattr(o, "is_completed", False))),
                    len(unsched),
                    by_job,
                    execution.n_inflight(),
                    len(execution.done),
                    len(execution.refusals),
                    dict(execution.unfit),
                )
            )
        _execution_sync()
        now = float(env.current_time)
        execution.sync_instrument_states(now)
        for op in _due_ops(now):
            if execution.unit_busy(op.scheduled_machine):
                continue
            k = _op_index(op)
            stage = sequence[k - 1] if 1 <= k <= len(sequence) else getattr(op, "op_type", "") or ""
            (_s0, _e0) = (float(op.scheduled_start), float(op.scheduled_end))
            _early = _s0 > now + 1e-09
            began = execution.earliest_start(
                op.scheduled_machine, op.job_id, k, min(_s0, now) if _early else _s0, now
            )
            if execution.dispatch(
                op.id, stage, op.job_id, op.scheduled_machine, _s0, _e0, op_index=k, began_at=began
            ):
                if _early and began < _s0 - 1e-09:
                    (op.scheduled_start, op.scheduled_end) = (began, began + (_e0 - _s0))
        if execution.n_inflight():
            _execution_sync()
            _next_due = None
            for _op in env.graph.operations.values():
                if not getattr(_op, "is_scheduled", False):
                    continue
                if getattr(_op, "is_completed", False) or execution.settled(_op.id):
                    continue
                if _op.id in execution.inflight:
                    continue
                _st = float(_op.scheduled_start)
                if _st <= now + 1e-09:
                    continue
                _k = _op_index(_op)
                if _k > 1 and (_op.job_id, _k - 1) not in execution._op_done_at:
                    continue
                _u = _op.scheduled_machine
                if not _u or execution.unit_busy(_u):
                    continue
                if _next_due is None or _st < _next_due:
                    _next_due = _st
            execution.wait_for_next_completion(until_minute=_next_due)
        _execution_sync()
        out = original_advance(*args, **kwargs)
        _execution_sync()
        return out

    def advance_with_execution(*args, **kwargs):
        return _advance_body(*args, **kwargs)

    def complete_with_execution(*args, **kwargs):
        _execution_sync()
        out = original_complete(*args, **kwargs)
        ghosts = [
            op
            for op in env.graph.operations.values()
            if getattr(op, "is_completed", False)
            and (not execution.succeeded(op.id))
            and (op.id not in execution.retired)
        ]
        if ghosts:
            detail = [
                "%s on %s sched=[%.4f,%.4f] now=%.4f"
                % (
                    op.id,
                    getattr(op, "scheduled_machine", None),
                    float(op.scheduled_start),
                    float(op.scheduled_end),
                    float(env.current_time),
                )
                for op in ghosts[:4]
            ]
            raise RuntimeError(
                "%d operation(s) were completed without an instrument reporting success:%s"
                % (len(ghosts), "".join(("\n  " + d for d in detail)))
            )
        return out

    _build_subproblem = env._build_static_subproblem

    def _build_with_declared_durations(jobs, *a, **k):
        _use_declared_durations()
        try:
            for job in jobs or []:
                for i, op_data in enumerate(getattr(job, "operations", []) or []):
                    if i >= len(sequence) or not isinstance(op_data, dict):
                        break
                    base = _stage_bases().get(sequence[i])
                    pts = op_data.get("processing_times")
                    if base is None or not isinstance(pts, dict):
                        continue
                    for mid in list(pts):
                        pts[mid] = base
        except Exception:
            pass
        return _build_subproblem(jobs, *a, **k)

    env._build_static_subproblem = _build_with_declared_durations
    env._may_complete = lambda op: execution.succeeded(op.id)
    env._advance_time_and_inject_jobs = advance_with_execution
    env._process_completed_ops = complete_with_execution
    env._execution = execution
    env._dispatch_thread = _ComputeDispatch(execution, sequence, _op_index)
    return env


class _ComputeDispatch:

    def __init__(self, execution, sequence, op_index):
        self.ex = execution
        self.seq = list(sequence)
        self.op_index = op_index
        self.lock = threading.Lock()
        self.active = False
        self.committed = []
        threading.Thread(target=self._loop, daemon=True, name="casa-dispatch").start()

    def begin(self, env):
        ex = self.ex
        now = float(env.current_time)
        horizon = now + max(0.0001, float(getattr(env, "_rescheduling_horizon_min", 0.0) or 0.0))
        snap = []
        for op in env.graph.operations.values():
            if not getattr(op, "is_scheduled", False) or getattr(op, "is_completed", False):
                continue
            if ex.settled(op.id) or op.id in ex.inflight or op.job_id in ex.void_experiments:
                continue
            if float(op.scheduled_start) > horizon or not op.scheduled_machine:
                continue
            k = self.op_index(op)
            stage = self.seq[k - 1] if 1 <= k <= len(self.seq) else getattr(op, "op_type", "") or ""
            snap.append(
                (
                    float(op.scheduled_start),
                    op.id,
                    op.job_id,
                    k,
                    stage,
                    op.scheduled_machine,
                    float(op.scheduled_end),
                )
            )
        snap.sort()
        with self.lock:
            self.committed = snap
            self.active = True

    def end(self):
        with self.lock:
            self.active = False
            self.committed = []

    def _loop(self):
        ex = self.ex
        while True:
            time.sleep(0.05)
            with self.lock:
                if not self.active or not self.committed:
                    continue
                now = float(ex.clock.minute())
                for ps, oid, job, k, stage, unit, pe in self.committed:
                    if ps > now + 1e-09:
                        break
                    if ex.settled(oid) or oid in ex.inflight:
                        continue
                    if k > 1 and (job, k - 1) not in ex._op_done_at:
                        continue
                    if (
                        ex.unit_busy(unit)
                        or not ex.unit_available(unit)
                        or (not ex.may_dispatch(unit, oid))
                    ):
                        continue
                    began = ex.earliest_start(unit, job, k, ps, now)
                    ex.dispatch(oid, stage, job, unit, ps, pe, op_index=k, began_at=began)
