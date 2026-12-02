"""Proximal policy optimization of the source-specific DRL scheduler."""

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from copy import deepcopy
from specific.training.network import JobActor
from specific.training.network import MachineActor
from specific.training.memory import adv_normalize
from specific.training.graph_pool import g_pool_cal
from specific.training.config import TrainingConfig


class PPO:

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.lr = config.lr
        self.gamma = config.gamma
        self.eps_clip = config.eps_clip
        self.k_epochs = config.k_epochs
        self.policy_job = JobActor(
            n_j=config.n_j,
            n_m=config.n_m,
            num_layers=config.num_layers,
            learn_eps=config.learn_eps,
            neighbor_pooling_type=config.neighbor_pooling_type,
            input_dim=config.input_dim,
            hidden_dim=config.hidden_dim,
            num_mlp_layers_feature_extract=config.num_mlp_layers_feature_extract,
            num_mlp_layers_critic=config.num_mlp_layers_critic,
            hidden_dim_critic=config.hidden_dim_critic,
            device=self.device,
        ).to(self.device)
        self.policy_mch = MachineActor(
            n_j=config.n_j,
            n_m=config.n_m,
            num_layers=config.num_layers,
            learn_eps=config.learn_eps,
            neighbor_pooling_type=config.neighbor_pooling_type,
            input_dim=config.input_dim,
            hidden_dim=config.hidden_dim,
            num_mlp_layers_feature_extract=config.num_mlp_layers_feature_extract,
            device=self.device,
        ).to(self.device)
        self.policy_old_job = deepcopy(self.policy_job)
        self.policy_old_mch = deepcopy(self.policy_mch)
        self.policy_old_job.load_state_dict(self.policy_job.state_dict())
        self.policy_old_mch.load_state_dict(self.policy_mch.state_dict())
        self.job_optimizer = torch.optim.Adam(self.policy_job.parameters(), lr=self.lr)
        self.mch_optimizer = torch.optim.Adam(self.policy_mch.parameters(), lr=self.lr)
        self.job_scheduler = StepLR(
            self.job_optimizer, step_size=config.decay_step_size, gamma=config.decay_ratio
        )
        self.mch_scheduler = StepLR(
            self.mch_optimizer, step_size=config.decay_step_size, gamma=config.decay_ratio
        )
        self.MSE = nn.MSELoss()
        self.vloss_coef = config.vloss_coef
        self.ploss_coef = config.ploss_coef
        self.entloss_coef = config.entloss_coef

    def update(self, memories, epoch):
        rewards_all_env = []
        for i in range(self.config.batch_size):
            rewards = []
            discounted_reward = 0
            for reward, is_terminal in zip(
                reversed(memories.r_mb[0][i].tolist()), reversed(memories.done_mb[0][i].tolist())
            ):
                if is_terminal:
                    discounted_reward = 0
                discounted_reward = reward + self.gamma * discounted_reward
                rewards.insert(0, discounted_reward)
            rewards = torch.tensor(rewards, dtype=torch.float).to(self.device)
            rewards_all_env.append(rewards)
        rewards_all_env = torch.stack(rewards_all_env, 0)
        for _ in range(self.k_epochs):
            actual_n_ops = memories.fea_mb[0].size(0)
            g_pool_step = g_pool_cal(
                graph_pool_type=self.config.graph_pool_type,
                batch_size=torch.Size([self.config.batch_size, actual_n_ops, actual_n_ops]),
                n_nodes=actual_n_ops,
                device=self.device,
            )
            job_log_prob = []
            mch_log_prob = []
            val = []
            job_entropy = []
            mch_entropies = []
            job_log_old_prob = memories.job_logprobs[0]
            mch_log_old_prob = memories.mch_logprobs[0]
            for i in range(len(memories.fea_mb)):
                env_fea = memories.fea_mb[i]
                env_adj = memories.adj_mb[i]
                env_candidate = memories.candidate_mb[i]
                env_mask = memories.mask_mb[i]
                a_index = memories.a_mb[i]
                env_mch_time = memories.mch_time[i]
                old_action = memories.action[i]
                old_mch = memories.mch[i]
                env_mask_mch = memories.mask_mch[i]
                env_dur = memories.dur[i]
                actual_n_ops_step = env_fea.size(0)
                g_pool_step = g_pool_cal(
                    graph_pool_type=self.config.graph_pool_type,
                    batch_size=torch.Size(
                        [self.config.batch_size, actual_n_ops_step, actual_n_ops_step]
                    ),
                    n_nodes=actual_n_ops_step,
                    device=self.device,
                )
                (a_entropy, v, log_a, action_node, action_feature, mask_mch_action, hx) = (
                    self.policy_job(
                        x=env_fea,
                        graph_pool=g_pool_step,
                        padded_nei=None,
                        adj=env_adj,
                        candidate=env_candidate,
                        mask=env_mask,
                        mask_mch=env_mask_mch,
                        dur=env_dur,
                        a_index=a_index,
                        old_action=old_action,
                        old_policy=False,
                    )
                )
                (pi_mch, _) = self.policy_mch(
                    action_node=action_node,
                    action_feature=action_feature,
                    mask_mch_action=mask_mch_action,
                    mch_time=env_mch_time,
                    mch_a=None,
                    last_hh=None,
                    policy=True,
                    et_normalize_coef=self.config.et_normalize_coef,
                )
                from torch.distributions.categorical import Categorical

                dist = Categorical(pi_mch)
                log_mch = dist.log_prob(old_mch)
                mch_entropy = dist.entropy()
                val.append(v)
                job_entropy.append(a_entropy)
                mch_entropies.append(mch_entropy)
                job_log_prob.append(log_a)
                mch_log_prob.append(log_mch)
            job_log_prob = torch.stack(job_log_prob, 0).permute(1, 0)
            job_log_old_prob = torch.stack(job_log_old_prob, 0).permute(1, 0)
            mch_log_prob = torch.stack(mch_log_prob, 0).permute(1, 0)
            mch_log_old_prob = torch.stack(mch_log_old_prob, 0).permute(1, 0)
            val = torch.stack(val, 0).squeeze(-1).permute(1, 0)
            job_entropy = torch.stack(job_entropy, 0).permute(1, 0)
            mch_entropies = torch.stack(mch_entropies, 0).permute(1, 0)
            job_loss_sum = 0
            mch_loss_sum = 0
            for j in range(self.config.batch_size):
                job_ratios = torch.exp(job_log_prob[j] - job_log_old_prob[j].detach())
                advantages = rewards_all_env[j] - val[j].detach()
                advantages = adv_normalize(advantages)
                job_surr1 = job_ratios * advantages
                job_surr2 = (
                    torch.clamp(job_ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
                )
                job_v_loss = self.MSE(val[j], rewards_all_env[j])
                job_loss = (
                    -1 * torch.min(job_surr1, job_surr2) + 0.5 * job_v_loss - 0.01 * job_entropy[j]
                )
                job_loss_sum += job_loss
                mch_ratios = torch.exp(mch_log_prob[j] - mch_log_old_prob[j].detach())
                mch_surr1 = mch_ratios * advantages
                mch_surr2 = (
                    torch.clamp(mch_ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
                )
                mch_loss = -1 * torch.min(mch_surr1, mch_surr2) - 0.01 * mch_entropies[j]
                mch_loss_sum += mch_loss
            self.job_optimizer.zero_grad()
            job_loss_sum.mean().backward(retain_graph=True)
            torch.nn.utils.clip_grad_norm_(self.policy_job.parameters(), max_norm=1.0)
            self.job_optimizer.step()
            self.mch_optimizer.zero_grad()
            mch_loss_sum.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy_mch.parameters(), max_norm=1.0)
            self.mch_optimizer.step()
            self.policy_old_job.load_state_dict(self.policy_job.state_dict())
            self.policy_old_mch.load_state_dict(self.policy_mch.state_dict())
        with torch.no_grad():
            kl_approx = 0.0
            for j in range(self.config.batch_size):
                log_ratio = job_log_old_prob[j].detach() - job_log_prob[j].detach()
                kl_approx += log_ratio.mean().item()
            kl_approx /= max(1, self.config.batch_size)
        if self.config.decayflag:
            self.job_scheduler.step()
            self.mch_scheduler.step()
        return (job_loss_sum.mean().item(), mch_loss_sum.mean().item(), kl_approx)

    def save(self, path):
        torch.save(
            {
                "job_actor": self.policy_job.state_dict(),
                "mch_actor": self.policy_mch.state_dict(),
                "job_optimizer": self.job_optimizer.state_dict(),
                "mch_optimizer": self.mch_optimizer.state_dict(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path)
        self.policy_job.load_state_dict(checkpoint["job_actor"])
        self.policy_mch.load_state_dict(checkpoint["mch_actor"])
        self.policy_old_job.load_state_dict(checkpoint["job_actor"])
        self.policy_old_mch.load_state_dict(checkpoint["mch_actor"])
