"""Policy networks of the source-specific DRL scheduler."""

import torch
from copy import deepcopy
from specific.network import JobActor
from specific.network import MachineActor
from specific.config import SpecificConfig


class PPO:

    def __init__(self, config: SpecificConfig):
        self.config = config
        self.device = torch.device(config.device)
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
