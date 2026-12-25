"""Additional fixed, reactive, and search policies. No changes to job execution or flight safety."""

from functools import lru_cache
from pathlib import Path
import sys
from trial import ROOT, df, sim, radio, policy, field, patch, Counter, np, STEP, match, cdist
from system_model import classic
from system_model.physics import docks, DIST
from scipy.optimize import minimize, LinearConstraint
from copy import copy

FIXED = []
REACTIVE = ["current_match", "kmeans"]
SEARCH = ["pso", "ga"]
NEW = REACTIVE + SEARCH


def layout(c, draw, m):
    if m == "current_match":
        # Minimum-total-distance one-to-one assignment using current positions.
        i, j = match(c.current)
        x = np.zeros_like(c.q)
        x[i] = classic._unit((c.p[j] - c.q[i]) / STEP)
        return x, 0
    if m in SEARCH:
        # Existing particle swarm and GA. Use exactly the same score as SCA,
        # MBD and DRE, with all calls including the hold charged to the budget.
        z = copy(c)
        budget = 64
        calls = 0

        def evaluate(x, info):
            nonlocal calls
            calls += len(x)
            assert calls <= budget
            return policy.score(c, x)

        z.scores = evaluate
        action = classic.build(m, budget, "volume")(z, draw)
        assert calls == budget
        return action, calls
    assert m == "kmeans"
    return classic.build(m, 64, "volume")(c, draw), 0
