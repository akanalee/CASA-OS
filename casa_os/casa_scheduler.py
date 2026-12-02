"""CASA as the scheduling kernel of CASA-OS."""

import io
import contextlib
from typing import Optional
from casa_os.scheduler import Scheduler
from casa_os.scheduler import Problem
from casa_os.scheduler import Plan


class CASAScheduler(Scheduler):
    name = "casa"

    def __init__(
        self,
        config_path: str,
        n_jobs: int = 30,
        seed: int = 12345,
        time_norm: bool = True,
        warm_start: int = None,
    ):
        from casa_os.engine import CampaignSimulator

        self.config_path = config_path
        self.n_jobs = int(n_jobs)
        self.seed = int(seed)
        self._tw = CampaignSimulator(env_config_path=config_path)
        self._tw.episode_n_jobs = self.n_jobs
        if warm_start is not None:
            self._tw.warm_start = int(warm_start)
        with contextlib.redirect_stdout(io.StringIO()):
            (self._jobs, self._bo) = self._tw._pre_generate_jobs(self.seed, n_jobs=self.n_jobs)

    def get_tmax(self):
        return list(getattr(self._tw.env, "tmax_constraints", []) or [])

    def solve(self, problem: Optional[Problem] = None, use_cache: bool = True) -> Plan:
        _buf = io.StringIO()
        with contextlib.redirect_stdout(_buf):
            r = self._tw.run_episode(
                seed=self.seed, pregenerated_jobs=self._jobs, bo_delays=self._bo
            )
        fs = r.get("final_schedule", []) or []
        if fs:
            schedule = [(float(s), oid, mac, float(e)) for (s, oid, mac, e) in fs]
        else:
            by_op = {}
            for i, s in enumerate(r.get("schedule_sequence", []) or []):
                by_op[s["op_id"]] = (i, float(s["start"]), s["machine"], float(s["end"]))
            schedule = [(v[1], oid, v[2], v[3]) for (oid, v) in by_op.items()]
        schedule.sort(key=lambda x: (x[0], x[1]))
        rh = r.get("release_history", []) or []
        evals = sum((int(e.get("combinations_tried", 0)) for e in rh))
        jd = r.get("job_details", []) or []
        sched_jobs = {s[1].rsplit("_op", 1)[0] for s in schedule}
        mtype = {m.id: getattr(m, "machine_type", "?") for m in self._tw.env.machines}
        op_machine_type = {s[1]: mtype.get(s[2], "?") for s in schedule}
        plan = Plan(
            schedule=schedule,
            released_jobs=sorted(sched_jobs),
            makespan=float(r.get("makespan", 0.0)),
            solve_seconds=float(r.get("total_solve_time", 0.0)),
            success=len(schedule) > 0,
            meta={
                "scheduler": self.name,
                "tmax_violations": int(r.get("tmax_violations", 0)),
                "unavailability_violations": int(r.get("unavailability_violations", 0)),
                "evals": evals,
                "releases": len(rh),
                "livelocked": bool(r.get("livelocked", False)),
                "completed_jobs": len(jd),
                "n_jobs_requested": self.n_jobs,
                "schedule_n_jobs": len(sched_jobs),
                "op_machine_type": op_machine_type,
                "tmax_constraints": [list(c) for c in self.get_tmax()],
            },
        )
        return plan
