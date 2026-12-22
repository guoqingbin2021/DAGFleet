"""Online field. Candidate geometry is independent of workload or graph."""

import numpy as np
from scipy.optimize import linear_sum_assignment as match
from system_model.physics import STEP
from fleet.engine import norms
from system_model.classic import _unit
from traces.controls import act, _Blocks

from traces.radio import bps
from functools import lru_cache
from copy import copy


def proposals(c, draw):
    # Same geometric anchors for every learned and sampled-ranking policy.
    rng = np.random.default_rng(draw)
    x = rng.uniform(-1.0, 1.0, (64, c.f, 2))
    x[0] = 0.0
    delta = (c.next[None] - c.q[:, None]) / STEP
    d = norms(delta)
    m = (1.0 + c.eligible) / (1.0 + d * d)
    i, j = match(m, maximize=True)
    base = np.zeros_like(c.q)
    base[i] = _unit(delta[i, j])
    x[1] = base
    x[2] = base * 0.5
    x[3:16] = base + 0.35 * x[3:16]
    for k in range(16, 52):
        i, j = match(m * rng.exponential(size=m.shape), maximize=True)
        x[k] *= 0.18
        x[k, i] += _unit(delta[i, j]) * rng.uniform(0.5, 1.35)
    return _unit(x)


def packet(j, u, mb):
    return mb * ((1 if j.last is None else 0 if j.last == u else 0.1) + 0.1)


def order(queue, mode):
    if mode == "fifo":
        return queue[:]
    key = {
        "work": "volume",
        "blind": "flat",
        "ready": "ready",
        "critical": "cp",
        "count": "count",
    }.get(mode, "span")
    return sorted(queue, key=lambda j: getattr(j, key))


def profile(queue, mode, mb):
    # Left-continuous processor clock; aggregate the area of the completion staircase.
    key = {"work": "volume", "blind": "flat", "ready": "ready", "critical": "cp"}.get(
        mode, "span"
    )
    tx = 8.0e6 * mb / bps(0.0)
    clock = value = 0.0
    for j in queue:
        t = getattr(j, key) / (16 if key in ("volume", "ready") else 1)
        clock += t + tx * (1.1 if j.last is None else 0.1)
        value += 15.0 / max(15.0, clock)
    if mode == "uniform":
        value = 1.0
    if mode == "head":
        value = 15.0 / max(15.0, queue[0].span + tx)
    return value, getattr(queue[0], key) / (16 if key in ("volume", "ready") else 1)


def score(c, x, style="field"):
    x = np.asarray(x).reshape(-1, c.f, 2)
    y = c.guard.project(c.q + STEP * x)
    d = norms(y[:, :, None, :] - c.next) / c.c.radius
    hit = (d <= 1 + 1.0e-7 / c.c.radius) & c.eligible
    w = c.bonus
    if style == "equal":
        w = np.ones_like(w)
    now = w / (1 + 0.25 * d * d)
    future = w / (1.0 + d * d)
    scale = 0.0 if style == "stay" or c.left == 1 else 0.6
    value = np.where(hit, now, scale * future)
    s = -0.0125 * norms(y - c.q).sum(1) / STEP
    for k, m in enumerate(value):
        i, j = match(m, maximize=True)
        s[k] += m[i, j].sum()
    return s


def decide(c, draw, arm, policy):
    if arm == "ppo":
        c.proposals = proposals(c, draw)
        return policy(c, draw), 64
    if arm in ("weighted_kmeans", "greedy", "expert", "stationary"):
        return act(arm, c, draw)
    if arm in ("mbd", "dre"):
        if arm == "mbd":
            from system_model.sota_a import adapter as ext
        else:
            from system_model.sota_b import dre as ext

        def f(x):
            x = np.asarray(x).reshape(-1, c.f, 2)
            c.calls += len(x)
            return -score(c, x)

        ans = ext.solve(f, 2 * c.f, 64, draw).reshape(c.f, 2)
        assert c.calls == 64
        return ans, 64
    if arm == "sca":
        s = _Blocks(c, "volume", 64, np.random.default_rng(draw))
        s.blocks = []
        s.sca()
        x = np.concatenate(s.blocks)
    else:
        x = proposals(c, draw)
    sc = score(c, x, arm)
    return x[sc.argmax()], len(x)


def associate(c, end):
    d = norms(end[:, None] - c.next)
    w = np.where(
        c.eligible & (d <= c.c.radius + 1.0e-7), c.bonus / (1 + 0.25 * (d / c.c.radius) ** 2), 0.0
    )
    i, j = match(w, maximize=True)
    return [(int(u), int(k)) for u, k in zip(i, j) if w[u, k] > 0]
