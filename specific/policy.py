"""The source-specific DRL scheduler on the release and feasibility layer of CASA-OS."""

from __future__ import annotations
import torch


class SpecificPolicy:

    def __init__(self, ckpt_path, n_j=30):
        self.ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.n_j = n_j
        self._env = None
        self._pending = None
        self._mch_a = None

    def _bind(self, env):
        if self._env is env:
            return
        from specific.config import get_default_config
        from specific.state import SDLEnvAdapter
        from specific.ppo import PPO

        cfg = get_default_config()
        cfg.n_j = self.n_j
        ad = SDLEnvAdapter(env, cfg)
        ppo = PPO(cfg)
        for net in (ppo.policy_job, ppo.policy_old_job):
            net.load_state_dict(self.ckpt["job_actor"])
            net.eval()
        for net in (ppo.policy_mch, ppo.policy_old_mch):
            net.load_state_dict(self.ckpt["mch_actor"])
            net.eval()
        ids = [m.id for m in env.machines]
        assert ids == sorted(ids), "instrument order must match the schedule builder"
        assert all((ad.machine_id_to_idx[m] == i for (i, m) in enumerate(ids)))
        (self._env, self.ad, self.ppo, self.cfg) = (env, ad, ppo, cfg)

    def begin(self, env):
        self._bind(env)
        self._mch_a = None
        self._pending = None

    def act_operation(self, env, cand_ids):
        from specific.graph_pool import g_pool_cal

        self._bind(env)
        env.graph._update_eligible_ops()
        st = self.ad.get_state()
        assert st is not None and set(st["eligible_ops"]) == set(
            cand_ids
        ), "eligible operations differ from the candidates"
        n_ops = st["fea"].size(0)
        gp = g_pool_cal(self.cfg.graph_pool_type, torch.Size([1, n_ops, n_ops]), n_ops, "cpu")
        with torch.no_grad():
            (_, a_idx, _, action_node, action_feature, mask_act, _, _) = self.ppo.policy_old_job(
                x=st["fea"],
                graph_pool=gp,
                padded_nei=None,
                adj=st["adj"],
                candidate=st["candidate"],
                mask=st["mask"],
                mask_mch=st["mask_mch"],
                dur=st["dur"],
                a_index=0,
                old_action=0,
                old_policy=True,
                greedy=True,
            )
        a = int(a_idx) if not torch.is_tensor(a_idx) else int(a_idx.reshape(-1)[0].item())
        op_id = st["op_list"][int(st["candidate"][0, a].item())]
        self._pending = (action_node, action_feature, mask_act, st["mch_time"])
        return cand_ids.index(op_id)

    def act_instrument(self, env, op, mids, allowed):
        from specific.agent_utils import greedy_select_action2

        (action_node, action_feature, mask_act, mch_time) = self._pending
        mask = torch.ones_like(mask_act, dtype=torch.bool)
        for i, m in enumerate(mids):
            if bool(allowed[i]):
                mask[..., self.ad.machine_id_to_idx[m]] = False
        with torch.no_grad():
            (pi, _) = self.ppo.policy_old_mch(
                action_node=action_node,
                action_feature=action_feature,
                mask_mch_action=mask,
                mch_time=mch_time,
                mch_a=self._mch_a,
                last_hh=None,
                policy=False,
                et_normalize_coef=self.cfg.et_normalize_coef,
            )
            self._mch_a = greedy_select_action2(pi)
        mid = self.ad.idx_to_machine_id[int(self._mch_a.reshape(-1)[0].item())]
        j = mids.index(mid)
        assert bool(allowed[j]), "the instrument network chose a screened-out instrument"
        return j
