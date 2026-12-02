"""Action selection of the source-specific DRL scheduler."""

import torch
from torch.distributions.categorical import Categorical


def select_action1(p, candidate):
    dist = Categorical(p.squeeze())
    s = dist.sample()
    log_a = dist.log_prob(s)
    if s.dim() == 0:
        s = s.unsqueeze(0)
        log_a = log_a.unsqueeze(0)
    action = []
    for i in range(s.size(0)):
        a = candidate[i][s[i]]
        action.append(a)
    action = torch.stack(action, 0)
    return (action, s, log_a)


def select_action2(p):
    if torch.isnan(p).any():
        raise RuntimeError("instrument probabilities contain NaN")
    dist = Categorical(p.squeeze())
    s = dist.sample()
    log_a = dist.log_prob(s)
    if s.dim() == 0:
        s = s.unsqueeze(0)
        log_a = log_a.unsqueeze(0)
    return (s, log_a)


def greedy_select_action(p, candidate):
    (_, index) = p.squeeze(-1).max(1) if p.dim() > 1 else p.squeeze(-1).max(0)
    if index.dim() == 0:
        index = index.unsqueeze(0)
    action = []
    for i in range(index.size(0)):
        a = candidate[i][index[i]]
        action.append(a)
    action = torch.stack(action, 0)
    return (action, index)
