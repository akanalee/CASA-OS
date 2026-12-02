"""Eligibility masks (training of the source-specific DRL scheduler)."""

from specific.training.masking.tmax_mask import TmaxMaskBuilder
from specific.training.specification import Config


class MaskManager:

    def __init__(self, config):
        from specific.training.specification import Config

        if isinstance(config, dict) and (not isinstance(config, Config)):
            config = Config(config)
        self.config = config
        self.tmax_builder = TmaxMaskBuilder(
            constraints=config.tmax_constraints,
            depth=config.tmax_lookahead_depth,
            time_budget_ms=config.tmax_time_budget_ms,
        )
