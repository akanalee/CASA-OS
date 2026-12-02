"""Instrument-unavailability windows applied to the simulated SDL during scheduling and execution."""

from __future__ import annotations
import contextlib


def windows_from_config(cfg_raw):
    out = []
    for w in (cfg_raw or {}).get("unavailability_windows", []) or []:
        if w.get("resource") is None:
            continue
        out.append({"resource": str(w["resource"]), "a": float(w["a"]), "b": float(w["b"])})
    return out


def down_now(windows, t):
    out = {}
    for w in windows:
        if w["a"] <= t < w["b"]:
            out[w["resource"]] = max(out.get(w["resource"], 0.0), w["b"])
    return out


def defer(windows, machine_id, start, proc, max_iter=16):
    mine = [w for w in windows if w["resource"] == machine_id]
    if not mine:
        return start
    for _ in range(max_iter):
        moved = False
        for w in mine:
            if start < w["b"] - 1e-06 and start + proc > w["a"] + 1e-06:
                (start, moved) = (w["b"], True)
        if not moved:
            break
    return start


@contextlib.contextmanager
def epoch_pool(env, windows):
    down = down_now(windows, float(env.current_time)) if windows else {}
    if not down or env.graph is None:
        yield
        return
    (removed, held) = ([], [])
    for op in env.graph.operations.values():
        if op.is_scheduled or op.is_completed:
            continue
        for res, b in down.items():
            if res not in op.processing_times:
                continue
            if [m for m in op.processing_times if m != res and m not in down]:
                removed.append((op, res, op.processing_times[res]))
                del op.processing_times[res]
            else:
                m = env.machines_dict.get(res)
                if m is not None and m.available_time < b:
                    held.append((m, m.available_time))
                    m.available_time = b
    try:
        yield
    finally:
        for op, res, pt in removed:
            op.processing_times[res] = pt
        for m, prev in held:
            m.available_time = prev


def apply_execution_timing(env, windows):
    if env.graph is None:
        return
    now = float(env.current_time)
    (free, ends) = ({}, {})
    shiftable = []
    for o in env.graph.operations.values():
        started = o.is_completed or (o.is_scheduled and o.scheduled_start < now - 0.0001)
        if started:
            ends[o.id] = o.scheduled_end
            if o.scheduled_machine:
                free[o.scheduled_machine] = max(free.get(o.scheduled_machine, now), o.scheduled_end)
        elif o.is_scheduled:
            shiftable.append(o)
    for op in sorted(shiftable, key=lambda o: (o.scheduled_start, o.id)):
        mid = op.scheduled_machine
        if not mid:
            continue
        dur = op.processing_times.get(mid)
        if dur is None:
            dur = max(0.0, op.scheduled_end - op.scheduled_start)
        est = max([float(op.scheduled_start), free.get(mid, now)] + [ends[p] for p in op.predecessors if p in ends])
        new = defer(windows, mid, est, dur)
        if new > op.scheduled_start + 1e-06:
            op.scheduled_start = new
            op.scheduled_end = new + dur
        free[mid] = op.scheduled_end
        ends[op.id] = op.scheduled_end


def install_execution_only(env):
    if getattr(env, "_exec_timing_installed", False) or getattr(env, "_unavailability_installed", False):
        return
    advance = env._advance_time_and_inject_jobs

    def advance_wrapped(*a, **k):
        apply_execution_timing(env, [])
        return advance(*a, **k)

    env._advance_time_and_inject_jobs = advance_wrapped
    env._exec_timing_installed = True


def install(env, windows):
    if not windows or getattr(env, "_unavailability_installed", False):
        return
    advance = env._advance_time_and_inject_jobs

    def advance_wrapped(*a, **k):
        apply_execution_timing(env, windows)
        return advance(*a, **k)

    env._advance_time_and_inject_jobs = advance_wrapped
    env._unavailability_installed = True
