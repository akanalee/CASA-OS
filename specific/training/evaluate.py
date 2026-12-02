"""Greedy evaluation of the source-specific DRL scheduler during training."""

from __future__ import annotations
import contextlib
import io
import numpy as np
import torch

QUIET = io.StringIO


def count_tmax_violations(env):
    v = 0
    for fs, ts, mi in env.tmax_constraints:
        for op in env.graph.operations.values():
            if op.op_type == ts and op.is_scheduled:
                preds = [
                    o
                    for o in env.graph.operations.values()
                    if o.job_id == op.job_id and o.op_type == fs and o.is_scheduled
                ]
                if preds and op.scheduled_start - preds[0].scheduled_end > mi + 1e-06:
                    v += 1
    return v


def final_makespan(env):
    ends = [
        op.scheduled_end
        for op in env.graph.operations.values()
        if (op.is_scheduled or op.is_completed) and op.scheduled_end > 0
    ]
    return max(ends) if ends else 0.0


def greedy_rollout(tr, seed=0):
    from specific.training.graph_pool import g_pool_cal

    (env, adapter, ppo) = (tr.env, tr.adapter, tr.ppo)
    device = ppo.device
    (buf_out, buf_err) = (QUIET(), QUIET())
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err), torch.no_grad():
        np.random.seed(seed)
        env.reset(seed=seed, skip_warmstart=True)
        for _ in range(int(env.n_jobs)):
            env._inject_generated_job("SDL_experiment", 0.0)
        jobs = list(env.job_buffer.buffer)
        for j in jobs:
            env.job_buffer.buffer.remove(j)
        env._build_static_subproblem(jobs)
        env.graph._update_eligible_ops()
        guard = 0
        max_ops = len(env.graph.operations) + 5
        while len(env.graph.eligible_ops) > 0 and guard < max_ops:
            guard += 1
            state = adapter.get_state()
            if state is None:
                break
            n_ops = state["fea"].size(0)
            g_pool = g_pool_cal(
                tr.ppo_config.graph_pool_type, torch.Size([1, n_ops, n_ops]), n_ops, device
            )
            (action, a_idx, log_a, action_node, action_feature, mask_mch_action, hx, _) = (
                ppo.policy_old_job(
                    x=state["fea"].to(device),
                    graph_pool=g_pool,
                    padded_nei=None,
                    adj=state["adj"].to(device),
                    candidate=state["candidate"].to(device),
                    mask=state["mask"].to(device),
                    mask_mch=state["mask_mch"].to(device),
                    dur=state["dur"].to(device),
                    a_index=0,
                    old_action=0,
                    old_policy=True,
                    greedy=True,
                )
            )
            (pi_mch, _) = ppo.policy_old_mch(
                action_node=action_node,
                action_feature=action_feature,
                mask_mch_action=mask_mch_action,
                mch_time=state["mch_time"].to(device),
                mch_a=None,
                last_hh=None,
                policy=False,
                et_normalize_coef=tr.ppo_config.et_normalize_coef,
            )
            mch_a = torch.argmax(pi_mch, dim=1)
            (op_id, machine_id) = adapter.action_to_op_and_machine(
                a_idx.cpu().numpy(), mch_a.cpu().numpy(), state
            )
            op = env.graph.operations[op_id]
            proc = op.processing_times[machine_id]
            pred_max = max(
                [env.graph.operations[p].scheduled_end for p in op.predecessors],
                default=env.current_time,
            )
            start = max(
                pred_max, env.machine_available_time[machine_id], getattr(op, "arrival_time", 0.0)
            )
            env.graph.schedule_operation(op_id, machine_id, start, start + proc)
            env.graph._update_eligible_ops()
    return dict(
        makespan=final_makespan(env),
        tmax_viol=count_tmax_violations(env),
        completed=bool(len(env.graph.eligible_ops) == 0),
        steps=guard,
    )
