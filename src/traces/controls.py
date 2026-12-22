from copy import copy
import numpy as np
from system_model import classic


class _Blocks(classic._Search):
    """SCA proposals do not depend on outer scores. Rank all in one batch."""

    def score(self, x):
        self.left -= len(x)
        self.blocks.append(np.clip(x, -1.0, 1.0))


def act(method, c, seed):
    if method not in ("greedy", "weighted_kmeans"):
        raise ValueError(method)
    ctx = copy(c)
    ctx._u, ctx.calls = {}, 0
    action = classic.build(method, 64, "volume")(ctx, seed)
    return action, int(ctx.calls)
