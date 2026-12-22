"""Evaluate the flight layer's contraction before assigning credit to a candidate."""

import numpy as np
from . import field
from traces.controls import _Blocks
from system_model.physics import STEP, elevation
from fleet.engine import norms
from scipy.optimize import linear_sum_assignment as match


def preview(c, y, levels=1):
    from .safety.exact import peak

    q = c.q
    ind = np.arange(len(y))
    for _ in range(levels):
        bad = peak(q, y[ind]).max(1) > 3.0 + 1e-7
        if not bad.any():
            break
        ind = ind[bad]
        y[ind] = q + (y[ind] - q) * 0.5
    return y


def rank(c, x, style):
    y = c.guard.project(c.q + STEP * x)
    y = preview(c, y, levels=3 if style == "safe3" else 1)
    d = norms(y[:, :, None] - c.next) / c.c.radius
    hit = (d <= 1 + 1.0e-7 / c.c.radius) & c.eligible
    w = c.bonus
    now = w / (1 + 0.25 * d * d)
    future = w / (1.0 + d * d)
    if style == "safeoff":
        future = 0.0
    if style == "safeequal":
        now = 1.0 / (1 + 0.25 * d * d)
        future = 1.0 / (1.0 + d * d)
    if style == "safeflat":
        now = w / (1.0 + 0.05 * d * d)
    if style == "safemove":
        future = w / (
            1.0 + norms(y[:, :, None] - (1.5 * c.next - 0.5 * c.p)) ** 2 / c.c.radius**2
        )
    if style == "safeincl":
        future = w * np.where(d <= 1.0, 1.0 - 0.25 * d * d, 0.75 / (d * d + 1e-7))
    scale = {"safe4": 0.4, "safe8": 0.8}.get(style, 0.6)
    v = np.where(hit, now, scale * future if c.left > 1 else 0.0)
    s = -0.0125 * norms(y - c.q).sum(1) / STEP
    for k, a in enumerate(v):
        i, j = match(a, maximize=True)
        s[k] += a[i, j].sum()
    return s


def solve(c, draw, style, base, policy):
    if base == "sca":
        search = _Blocks(c, "volume", 64, np.random.default_rng(draw))
        search.blocks = []
        search.sca()
        x = np.concatenate(search.blocks)
    elif base in ("mbd", "dre"):
        if base == "mbd":
            from system_model.sota_a import adapter as ext
        else:
            from system_model.sota_b import dre as ext

        def f(x):
            x = np.asarray(x).reshape(-1, c.f, 2)
            c.calls += len(x)
            return -rank(c, x, style)

        ans = ext.solve(f, 2 * c.f, 64, draw).reshape(c.f, 2)
        assert c.calls == 64
        return ans, 64
    elif base == "field":
        x = field.proposals(c, draw)
    else:
        return field.decide(c, draw, base, policy)
    return x[rank(c, x, style).argmax()], len(x)
