"""Training settings of the source-specific DRL scheduler."""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    n_j: int = 40
    n_m: int = 9
    n_machines: int = 36
    num_layers: int = 3
    neighbor_pooling_type: str = "sum"
    input_dim: int = 5
    hidden_dim: int = 128
    num_mlp_layers_feature_extract: int = 2
    num_mlp_layers_critic: int = 3
    hidden_dim_critic: int = 128
    learn_eps: bool = False
    lr: float = 3e-05
    gamma: float = 0.99
    k_epochs: int = 5
    eps_clip: float = 0.2
    vloss_coef: float = 0.5
    ploss_coef: float = 1.0
    entloss_coef: float = 0.01
    batch_size: int = 1
    decayflag: bool = True
    decay_step_size: int = 100
    decay_ratio: float = 0.75
    et_normalize_coef: float = 100.0
    graph_pool_type: str = "average"
    device: str = "cuda"


def get_default_config():
    return TrainingConfig()
