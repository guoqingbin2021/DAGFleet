import torch
from torch import nn

HIDDEN = 64


def _network(n):
    return nn.Sequential(
        nn.Linear(n, HIDDEN),
        nn.SiLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.SiLU(),
        nn.Linear(HIDDEN, 1),
    )


def _update(opt, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite RL training objective")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(
        [p for g in opt.param_groups for p in g["params"]], 1.0, error_if_nonfinite=True
    )
    opt.step()
