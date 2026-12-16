"""Online placement controls for study 8. Actual grants are chosen by the caller.

All methods see only Context. c.next is a velocity extrapolation. Search costs
refer to projected endpoints, while returned actions are pre-projection.
"""
from copy import copy
import numpy as np
from scipy.optimize import linear_sum_assignment
from revision import classic
from revision.physics import STEP
from finish_study.engine import norms
from finish_study.planner import Rule
from opportunity.policy import Choice

BUDGET = 64
DIRECT = ('stationary', 'weighted_kmeans', 'greedy')
METHODS = DIRECT + ('expert', 'sca', 'mbd', 'dre', 'sca_match', 'mbd_match', 'dre_match')
_PLAIN = {k: classic.build(k, BUDGET, 'volume') for k in DIRECT + ('expert',)}


class _ProbeRank:
    """Score placements exactly as in Choice.choose, with arbitrary proposals."""
    def __init__(self, c):
        self.c = c
        self.choice = Choice(c, None, 'probe')

    def scores(self, actions):
        c = self.c
        x = np.asarray(actions, float).reshape(-1, c.f, 2)
        c.calls += len(x)
        y = c.guard.project(c.q + STEP * x)
        score = -.0125 * norms(y - c.q).sum(1) / STEP
        if self.choice.w.any():
            for j, mat in enumerate(self.choice.scores(y)):
                a, b = linear_sum_assignment(mat, maximize=True)
                score[j] += mat[a, b].sum()
        return score


class _Blocks(classic._Search):
    """SCA proposals do not depend on outer scores. Rank all in one batch."""
    def score(self, x):
        self.left -= len(x)
        self.blocks.append(np.clip(x, -1., 1.))


def act(method, c, seed):
    """Return (normalized action, projected-layout calls), leaving c unchanged."""
    if method not in METHODS:
        raise ValueError(method)
    ctx = copy(c)
    ctx._u, ctx.calls = {}, 0
    base = method.removesuffix('_match')
    if method not in DIRECT:
        ctx.rules = _ProbeRank(ctx) if method.endswith('_match') else Rule(ctx, 'aligned')
    if base in _PLAIN:
        action = _PLAIN[base](ctx, seed)
    elif base == 'sca':
        search = _Blocks(ctx, 'volume', BUDGET, np.random.default_rng(seed))
        search.blocks = []
        search.sca()
        x = np.concatenate(search.blocks)
        action = x[ctx.scores(x).argmax()]
    else:
        if base == 'mbd':
            from revision.sota_a import adapter as external
        elif base == 'dre':
            from revision.sota_b import dre as external
        def cost(x):
            return -ctx.scores(x)
        action = np.asarray(external.solve(cost, 2 * ctx.f, BUDGET, seed)).reshape(ctx.f, 2)
    if ctx.calls != (0 if method in DIRECT else BUDGET):
        raise RuntimeError(f'{method} used {ctx.calls} layouts')
    if action.shape != (ctx.f, 2) or not np.all(np.abs(action) <= 1. + 1e-12):
        raise ValueError(f'{method} gave invalid placement')
    return action, int(ctx.calls)

