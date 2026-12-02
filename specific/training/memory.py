"""Rollout memory of the source-specific DRL scheduler."""

import torch


class Memory:

    def __init__(self):
        self.adj_mb = []
        self.fea_mb = []
        self.candidate_mb = []
        self.mask_mb = []
        self.a_mb = []
        self.r_mb = []
        self.done_mb = []
        self.job_logprobs = []
        self.mch_logprobs = []
        self.mask_mch = []
        self.first_task = []
        self.pre_task = []
        self.action = []
        self.mch = []
        self.dur = []
        self.mch_time = []


def adv_normalize(adv):
    std = adv.std()
    assert std != 0.0 and (not torch.isnan(std)), "Need nonzero std"
    n_advs = (adv - adv.mean()) / (adv.std() + 1e-08)
    return n_advs
