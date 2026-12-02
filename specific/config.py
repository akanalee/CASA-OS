"""Network and state settings of the source-specific DRL scheduler."""

from dataclasses import dataclass


@dataclass
class SpecificConfig:
    n_j: int = 30
    n_m: int = 9
    num_layers: int = 3
    neighbor_pooling_type: str = "sum"
    input_dim: int = 5
    hidden_dim: int = 128
    num_mlp_layers_feature_extract: int = 2
    num_mlp_layers_critic: int = 3
    hidden_dim_critic: int = 128
    learn_eps: bool = False
    et_normalize_coef: float = 100.0
    graph_pool_type: str = "average"
    device: str = "cpu"


def get_default_config():
    return SpecificConfig()
