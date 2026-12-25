"""DAGFleet decisions, paired counterfactuals, and comparison methods."""

from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment as match

from traces import sim
from traces.radio import bps
from controllers import policy, learn, virtual_force
from simulator import jobs, planning, field, bounded
from simulator.safety.exact import peak
from system_model.physics import STEP
from aligned import aligned


FAST = 180.0
orig = planning.transform


def light(part, session, seed, v, count, source):
    # Synthetic small service class. Generate by the public day-one history,
    # never inspecting the eventual day-two time or the contact length.
    pool = jobs.split(part)
    rng = jobs.random.Random(jobs.seedof(seed, session, v, "bundle10"))
    ar = jobs.profiles(pool)
    L = jobs.templates(pool)
    group = []
    while len(group) < count:
        ix = tuple(rng.randrange(len(ar)) for _ in range(3))
        history, truth, warm = zip(*(ar[i] for i in ix))
        layers = rng.choice(rng.choice(L))
        if history[0] + history[1] * len(layers) + history[2] > 15.0:
            continue
        group.append(jobs.Job((ix, layers), layers, history, truth, 3 - sum(warm)))
    return group


# One shared scenario library. Modify both proposal generation and ranking in the credit ablations.
def histories(c, flags):
    if not hasattr(c, "st"):
        tree, shift, live = c.library
        _, ix = tree.query(policy.feature(c.p, c.next - c.p, c.fresh), k=c.neighbors)
        c.st = (c.p[:, None] + shift[ix], live[ix], None, None)
    return c.st


def kernel(c, x, live, arm):
    if arm == "entry":
        return (live & (x <= 1.0)).mean(-1)
    val = (live / (1.0 + x)).mean(-1)
    if arm == "now":
        val *= 0.0
    if arm == "outer":
        val *= ~c.eligible
    if arm == "inner":
        val *= c.eligible
    return val


def guided(c, x, draw, flags, lane, beta):
    # Forty history-guided destinations fit in the same 64-candidate budget.
    loc, ok, f, ok2 = histories(c, flags)
    mu = ((loc - c.p[:, None]) * ok[:, :, None]).sum(1) / np.maximum(ok.sum(1, keepdims=True), 1)
    rng = np.random.default_rng(draw ^ 313)
    vel = c.next - c.p
    shifts = np.stack([mu, np.zeros_like(mu), vel, 0.5 * vel, (mu + vel) * 0.5])
    if "sample" in flags:
        pos = np.concatenate([shifts, loc[:, :4].transpose(1, 0, 2) - c.p])
    else:
        pos = shifts
    delta = (c.p + pos[:, None] - c.q[:, None]) / STEP
    actions = field._unit(delta)
    pred = c.q[:, None] + actions * STEP
    x0 = np.sum((pred[:, :, :, None] - loc) ** 2, axis=-1) / c.c.radius**2
    on = c.eligible * ((x0 <= 1.0) & ok).mean(-1)
    proximity = kernel(c, x0, ok, lane)
    # Unserved vehicles can form new contacts after this step.
    p = c.price
    payoff = np.maximum(on, beta * proximity) * p
    a = payoff.argmax(0)
    rows, cols = np.indices(a.shape)
    pref = payoff[a, rows, cols]
    anchors = actions[a, rows, cols]
    directions = actions[0]
    n = 40
    dest = np.zeros((n, c.f, 2))
    for i in range(n):
        w = pref if not i else pref * rng.lognormal(0.0, 0.35 if i < 16 else 0.95, pref.shape)
        u, j = match(w, maximize=True)
        if i < 18:
            dest[i, u] = anchors[u, j]
        elif i < 24:
            dest[i, u] = directions[u, j]
        else:
            dest[i, u] = actions[rng.integers(0, len(actions), len(j)), u, j]
    dest[1:] += rng.normal(0.0, 0.165, dest[1:].shape)
    dest = field._unit(dest)
    dest[peak(c.q, c.q + STEP * dest) > 3.0] *= 0.5
    x[4 : 4 + n] = dest
    return x


def checked(row, variant):
    assert (
        row["timeout"] == 0
        and row["max_vz"] <= 3.000001
        and row["min_sep"] >= 179.999999
        and row["min_margin"] >= -1.0e-6
    )
    assert variant in ("weighted_kmeans", "greedy") or row["calls"] == 64 * row["decisions"]
    assert row["booked"] == sum(row[t] for t in ["absent", "lost", "grants", "blocked"])
    row["method"] = variant
    return row
