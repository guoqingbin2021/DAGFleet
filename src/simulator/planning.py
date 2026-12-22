"""Ablatable terrain-aware proposals. Every submitted candidate uses the shared Guard."""

from . import field, safe
from .safety.exact import peak
from system_model.physics import STEP
from fleet.engine import norms
from scipy.optimize import linear_sum_assignment as match
import numpy as np


def transform(c, x, style, draw):
    if style in (
        "movefocus",
        "movejoint",
        "moveanchor",
        "movehalf",
        "movehybrid",
        "movetether",
        "movepark",
    ):
        rng = np.random.default_rng(draw)
        delta = (c.next[None] - c.q[:, None]) / STEP
        d = norms(delta)
        m = (1.0 + c.eligible) * c.bonus / (1.0 + d * d)
        i, j = match(m, maximize=True)
        base = np.zeros_like(c.q)
        base[i] = field._unit(delta[i, j])
        x[1] = base
        x[2] = base * 0.5
        x[3:12] = base + 0.25 * x[3:12]
        for k in range(12, 40):
            i, j = match(m * rng.exponential(size=m.shape), maximize=True)
            x[k] *= 0.15
            x[k, i] += field._unit(delta[i, j]) * rng.uniform(0.45, 1.25)
        x = field._unit(x)
    if style in ("movepark", "movepause", "movehold"):
        rng = np.random.default_rng(draw)
        hold = rng.random(x[24:].shape[:2]) < 0.33
        x[24:][hold] = 0.0
    if style not in ("moveanchor", "movehold"):
        for l in range(3 if style in ("movebis", "movehybrid") else 1):
            v = peak(c.q, c.q + STEP * x)
            if style in ("movebis", "movehybrid", "movehalf"):
                x[v > 3.0] *= 0.5
            else:
                x *= np.minimum(1.0, 2.999 / np.maximum(v, 1.0e-7))[..., None]
    return x


def solve(c, draw, style, base):
    assert base == "field"
    x = transform(c, field.proposals(c, draw), style, draw)
    return x[safe.rank(c, x, "safe3" if style in ("move3", "movejoint") else "safe").argmax()], 64
