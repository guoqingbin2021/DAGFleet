"""Residual estimates for old, censored, and structural controls. No future service access."""

from . import field, alternatives
from .jobs import Job
import numpy as np, math, bisect
from scipy.optimize import linear_sum_assignment
from system_model.physics import STEP
from fleet.engine import norms
from traces.controls import _Blocks


def residual(j, mode):
    first = mode.split("_")[0]
    base = j.span
    if first == "plain":
        return base
    if first == "work":
        base = j.volume / 16.0
    if first == "flat":
        base = j.flat
    if first == "path":
        base = j.cp
    if first == "ready":
        return j.ready / 16.0
    if not isinstance(j, Job):
        return base
    k = j.stage
    n = len(j.widths)
    if 2 <= k < n - 1:
        return base
    p = j.pred[0 if k == 0 else 1 if k == 1 else 2]
    age = j.elapsed - (j.ends[k - 1] if k else 0.0)
    if age < p - 1e-9:
        return base
    H = alternatives.table()
    arr = H.get(round(math.log2(p)), H[None])
    i = bisect.bisect_right(arr, age)
    if len(arr) - i < 5:
        arr = H[None]
        i = bisect.bisect_right(arr, age)
    quant = {"q25": 0.25, "q75": 0.75}.get(first, 0.5)
    q = arr[i + int((len(arr) - i) * quant)] if i < len(arr) else 2 * age
    diff = q - age - p / 2
    if first in ("flat", "work"):
        updated = j.volume + j.widths[k] * diff + (64 - j.widths[k]) * (q - p) * (k == 1)
        if first == "work":
            return updated / 16.0
        if k == 0:
            return base + diff
        if k == 1:
            return max(q, j.pred[2], updated / 16.0)
        return q - age
    if k == 1:
        diff += ((j.depth if first == "path" else n - 2) - 1) * (q - p)
    return max(0.000001, base + diff)


def order(queue, mode):
    return sorted(queue, key=lambda j: residual(j, mode))


def profile(queue, mode, mb):
    tx = 8.0e6 * mb / field.bps(0.0)
    key = mode.split("_")[0]
    l = [residual(j, mode) for j in queue]
    clock = value = 0.0
    for j, t in zip(queue, l):
        clock += t + tx * (1.1 if j.last is None else 0.1)
        value += min(1.0, 15.0 / clock)
    if key == "head":
        value = min(1.0, 15.0 / (l[0] + tx))
    if key == "equal":
        value = 1.0
    return value, l[0]


def decide(c, draw, arm, policy):
    tokens = arm.split("_", 3)
    style = tokens[2] if len(tokens) > 2 else "std"
    base = tokens[3] if len(tokens) > 3 else "field"
    if style.startswith("move"):
        from .planning import solve

        return solve(c, draw, style, base)
    if style.startswith("safe"):
        from .safe import solve

        return solve(c, draw, style, base, policy)
    if base != "field" and style == "std":
        return field.decide(c, draw, base, policy)
    x = field.proposals(c, draw)
    if style == "std":
        z = field.score(c, x)
        return x[z.argmax()], 64
    y = c.guard.project(c.q + STEP * x)
    raise ValueError(style)


associate = field.associate
