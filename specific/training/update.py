"""PPO update on a batch of episodes."""

from __future__ import annotations
import torch
from torch.distributions import Categorical


def flat_grads(*modules):
    (out, present) = ([], [])
    for m in modules:
        for p in m.parameters():
            if p.grad is None:
                out.append(torch.zeros(p.numel()))
                present.append(False)
            else:
                out.append(p.grad.detach().reshape(-1))
                present.append(True)
    return (torch.cat(out), present)


def set_grads(vec, present, *modules):
    (i, j) = (0, 0)
    for m in modules:
        for p in m.parameters():
            n = p.numel()
            p.grad = vec[i : i + n].view_as(p).clone() if present[j] else None
            i += n
            j += 1
    assert i == vec.numel(), "gradient vector length does not match the parameters"


def adv_normalize(adv):
    std = adv.std()
    if not torch.isfinite(std) or float(std) == 0.0:
        return None
    return (adv - adv.mean()) / (std + 1e-08)


def memory_to(mem, device):

    def move(x):
        if torch.is_tensor(x):
            return x.to(device)
        if isinstance(x, list):
            return [move(v) for v in x]
        if isinstance(x, tuple):
            return tuple((move(v) for v in x))
        return x

    for field, value in list(vars(mem).items()):
        if isinstance(value, list):
            setattr(mem, field, move(value))
    return mem


def forward_trajectory(ppo, mem):
    from specific.training.graph_pool import g_pool_cal

    cfg = ppo.config
    device = ppo.device
    (job_logp, mch_logp, vals, jent, ment) = ([], [], [], [], [])
    for i in range(len(mem.fea_mb)):
        env_fea = mem.fea_mb[i]
        n_ops = env_fea.size(0)
        g_pool_step = g_pool_cal(
            graph_pool_type=cfg.graph_pool_type,
            batch_size=torch.Size([1, n_ops, n_ops]),
            n_nodes=n_ops,
            device=device,
        )
        (a_entropy, v, log_a, action_node, action_feature, mask_mch_action, _hx) = ppo.policy_job(
            x=env_fea,
            graph_pool=g_pool_step,
            padded_nei=None,
            adj=mem.adj_mb[i],
            candidate=mem.candidate_mb[i],
            mask=mem.mask_mb[i],
            mask_mch=mem.mask_mch[i],
            dur=mem.dur[i],
            a_index=mem.a_mb[i],
            old_action=mem.action[i],
            old_policy=False,
        )
        (pi_mch, _) = ppo.policy_mch(
            action_node=action_node,
            action_feature=action_feature,
            mask_mch_action=mask_mch_action,
            mch_time=mem.mch_time[i],
            mch_a=None,
            last_hh=None,
            policy=True,
            et_normalize_coef=cfg.et_normalize_coef,
        )
        dist_mch = Categorical(pi_mch)
        mch_logp.append(dist_mch.log_prob(mem.mch[i]).reshape(-1))
        ment.append(dist_mch.entropy().reshape(-1))
        job_logp.append(log_a.reshape(-1))
        jent.append(a_entropy.reshape(-1))
        vals.append(v.reshape(-1))
    return (
        torch.cat(job_logp),
        torch.cat(mch_logp),
        torch.cat(vals),
        torch.cat(jent),
        torch.cat(ment),
    )


_U = {"trainer": None, "cache_key": None, "cache": None}


def use_inprocess_ppo(ppo):
    import types

    _U["trainer"] = types.SimpleNamespace(ppo=ppo)
    _U["inprocess"] = True


def _trainer():
    from specific.training.collect import _W

    return _U["trainer"] or _W.get("trainer")


def _load_weights(path, stamp):
    if _U.get("inprocess"):
        return
    from specific.training.collect import _W
    from specific.training.collect import quiet

    if _W.get("weights_stamp") == stamp:
        return
    with quiet():
        _trainer().ppo.load(path)
    _W["weights_stamp"] = stamp


def _load_shard(paths, cache, device="cpu"):
    key = tuple(paths)
    if cache and _U["cache_key"] == key:
        return _U["cache"]
    mems = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    if str(device) != "cpu":
        mems = [memory_to(m, device) for m in mems]
    if cache:
        (_U["cache_key"], _U["cache"]) = (key, mems)
    else:
        (_U["cache_key"], _U["cache"]) = (None, None)
    return mems


def phase_grads(task):
    (paths, weights, stamp, returns_by_path, k_total, eps_clip, cache) = task
    _load_weights(weights, stamp)
    ppo = _trainer().ppo
    ppo.job_optimizer.zero_grad(set_to_none=True)
    ppo.mch_optimizer.zero_grad(set_to_none=True)
    job_loss = mch_loss = 0.0
    (kl_sum, kl_n, used) = (0.0, 0, 0)
    mse = torch.nn.MSELoss()
    for p, mem in zip(paths, _load_shard(paths, cache, ppo.device)):
        ret = returns_by_path[p].clone().detach().to(torch.float32).to(ppo.device)
        (j_logp, m_logp, vals, jent, ment) = forward_trajectory(ppo, mem)
        job_old = torch.cat([t.reshape(-1) for t in mem.job_logprobs[0]]).detach()
        mch_old = torch.cat([t.reshape(-1) for t in mem.mch_logprobs[0]]).detach()
        adv = adv_normalize(ret - vals.detach())
        if adv is None:
            continue
        used += 1
        jr = torch.exp(j_logp - job_old)
        js1 = jr * adv
        js2 = torch.clamp(jr, 1 - eps_clip, 1 + eps_clip) * adv
        jloss = ((-torch.min(js1, js2) - 0.01 * jent).mean() + 0.5 * mse(vals, ret)) / k_total
        mr = torch.exp(m_logp - mch_old)
        ms1 = mr * adv
        ms2 = torch.clamp(mr, 1 - eps_clip, 1 + eps_clip) * adv
        mloss = (-torch.min(ms1, ms2) - 0.01 * ment).mean() / k_total
        (jloss + mloss).backward()
        job_loss += float(jloss.item())
        mch_loss += float(mloss.item())
        d = job_old - j_logp.detach()
        kl_sum += float(d.sum())
        kl_n += d.numel()
    (g, present) = flat_grads(ppo.policy_job, ppo.policy_mch)
    ppo.job_optimizer.zero_grad(set_to_none=True)
    ppo.mch_optimizer.zero_grad(set_to_none=True)
    return (g, present, job_loss, mch_loss, kl_sum, kl_n, used)


class ParallelUpdater:

    def __init__(self, pool, ppo, weights_path, n_shards, cache=True):
        (self.pool, self.ppo, self.weights_path) = (pool, ppo, weights_path)
        self.n_shards = max(1, n_shards)
        self.cache = cache
        if pool is None:
            use_inprocess_ppo(ppo)

    def _publish(self):
        if self.pool is None:
            return None
        from specific.training.collect import publish_weights

        return publish_weights(self.ppo, self.weights_path)

    def _shards(self, paths):
        k = max(1, (len(paths) + self.n_shards - 1) // self.n_shards)
        return [paths[i : i + k] for i in range(0, len(paths), k)]

    def _map(self, fn, tasks):
        if self.pool is None:
            return [fn(t) for t in tasks]
        return list(self.pool.map(fn, tasks))

    def update(self, traj_paths, returns_by_path, k_epochs, target_kl=0.0):
        ppo = self.ppo
        paths = list(traj_paths)
        k_total = max(1, len(paths))
        shards = self._shards(paths)
        job_loss = mch_loss = kl_val = 0.0
        for _ in range(k_epochs):
            stamp = self._publish()
            res = self._map(
                phase_grads,
                [
                    (
                        sh,
                        self.weights_path,
                        stamp,
                        {p: returns_by_path[p] for p in sh},
                        k_total,
                        ppo.eps_clip,
                        self.cache,
                    )
                    for sh in shards
                ],
            )
            g = res[0][0].clone()
            present = list(res[0][1])
            for r in res[1:]:
                g += r[0]
                present = [a or b for (a, b) in zip(present, r[1])]
            job_loss = sum((r[2] for r in res))
            mch_loss = sum((r[3] for r in res))
            kl_val = sum((r[4] for r in res)) / max(1, sum((r[5] for r in res)))
            set_grads(g, present, ppo.policy_job, ppo.policy_mch)
            torch.nn.utils.clip_grad_norm_(ppo.policy_job.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(ppo.policy_mch.parameters(), max_norm=1.0)
            ppo.job_optimizer.step()
            ppo.mch_optimizer.step()
            if target_kl > 0 and abs(kl_val) > target_kl:
                break
        ppo.policy_old_job.load_state_dict(ppo.policy_job.state_dict())
        ppo.policy_old_mch.load_state_dict(ppo.policy_mch.state_dict())
        if ppo.config.decayflag:
            ppo.job_scheduler.step()
            ppo.mch_scheduler.step()
        return (job_loss, mch_loss, kl_val)
