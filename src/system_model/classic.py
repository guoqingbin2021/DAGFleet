"""Geometric and online search controls using only the causal placement context.

ctx.next is a velocity-based estimate derived from observations available before
the current decision. The simulator alone reads the measured next boundary.
The five online searches score every candidate through ctx.scores, where the
same physical projection and service association apply to all methods.
"""

from __future__ import annotations

from functools import partial
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from .physics import STEP


DIRECT = ("stationary", "random", "greedy", "kmeans", "weighted_kmeans")
SEARCH = ("pso", "ga", "random_search", "sca", "expert")
NAMES = DIRECT + SEARCH


def _unit(x):
    return x / np.maximum(1.0, np.linalg.norm(x, axis=-1, keepdims=True))


def _greedy(ctx, info, *, assignment=False):
    """One vehicle per UAV, preferring eligible whole-slot links, then reposition."""
    out = np.zeros_like(ctx.q, dtype=float)
    n = len(ctx.next)
    if n == 0:
        return out
    delta = (ctx.next[None] - ctx.q[:, None]) / STEP
    d = np.linalg.norm(delta, axis=-1)
    r = ctx.c.radius / STEP
    w = ctx.utility(info)
    # Every reachable reservation outranks the weaker repositioning option.
    remaining = np.maximum(d - 1.0, 0.0)
    possible = ctx.eligible & (remaining <= r + 1e-9)
    value = np.where(
        possible, 1.0 + w * (1.0 - 0.25 * (remaining / r) ** 2), 0.08 * w / (1.0 + d)
    ) - 0.01 * np.minimum(1.0, d)
    if assignment:
        # Dummy targets make holding available if all real bids are negative.
        gains = np.c_[value, np.zeros((ctx.f, ctx.f))]
        i, j = linear_sum_assignment(gains, maximize=True)
        pairs = [(a, b) for a, b in zip(i, j) if b < n and value[a, b] > 0.0]
    else:
        pairs = []
        for _ in range(min(ctx.f, n)):
            a, b = np.unravel_index(value.argmax(), value.shape)
            if value[a, b] <= 0.0:
                break
            pairs.append((a, b))
            value[a, :] = -np.inf
            value[:, b] = -np.inf
    for a, b in pairs:
        out[a] = delta[a, b]
    return _unit(out)


def _cluster(ctx, info, weighted, rng):
    """Four k-means++ starts, 20 Lloyd iterations, minimum-travel matching."""
    points = ctx.next
    w = ctx.utility(info) if weighted else np.ones(len(points))
    points, w = points[w > 0.0], w[w > 0.0]
    out = np.zeros_like(ctx.q, dtype=float)
    if not len(points):
        return out
    k = min(ctx.f, len(np.unique(points, axis=0)))
    best, centers = math.inf, None
    for _ in range(4):
        pick = w.copy()
        centers0 = []
        closest = np.full(len(w), np.inf)
        for _ in range(k):
            c = points[rng.choice(len(w), p=pick / pick.sum())]
            centers0.append(c)
            closest = np.minimum(closest, np.square(points - c).sum(-1))
            pick = closest * w
        c = np.array(centers0)
        for _ in range(20):
            labels = np.square(points[:, None] - c).sum(-1).argmin(axis=1)
            sums = np.bincount(labels, weights=w, minlength=k)
            weighted_sum = np.zeros_like(c)
            np.add.at(weighted_sum, labels, points * w[:, None])
            new = np.divide(weighted_sum, sums[:, None], out=c.copy(), where=sums[:, None] > 0)
            if np.max(np.abs(new - c)) < 1.0e-7:
                c = new
                break
            c = new
        loss = w @ np.square(points[:, None] - c).sum(-1).min(axis=1)
        if loss < best:
            best, centers = loss, c
    i, j = linear_sum_assignment(np.linalg.norm(ctx.q[:, None] - centers, axis=-1))
    out[i] = (centers[j] - ctx.q[i]) / STEP
    return _unit(out)


class _Search:
    def __init__(self, ctx, info, budget, rng):
        self.ctx, self.info, self.left, self.rng = ctx, info, budget, rng
        self.best, self.value = None, -math.inf
        self.pop = min(budget, max(4, math.ceil(math.sqrt(budget))))

    def score(self, x):
        if (
            x.shape[1:] != (self.ctx.f, 2)
            or not 0 < len(x) <= self.left
            or not np.all(np.abs(x) <= 1 + 1.0e-12)
        ):
            raise ValueError("Invalid search candidate or query count")
        x = np.clip(x, -1.0, 1.0)
        values = np.asarray(self.ctx.scores(x, self.info), dtype=float)
        if values.shape != (len(x),) or not np.isfinite(values).all():
            raise ValueError("One finite score required per displacement")
        self.left -= len(x)
        j = int(values.argmax())
        if values[j] > self.value:
            self.best, self.value = x[j].copy(), float(values[j])
        return values

    def initial(self, n):
        x = self.rng.uniform(-1.0, 1.0, (n, self.ctx.f, 2))
        x[0] = 0.0
        return x

    def random_search(self):
        self.score(self.initial(self.left))

    def pso(self):
        x = self.initial(self.pop)
        v = self.rng.uniform(-0.2, 0.2, x.shape)
        personal, fitness = x.copy(), self.score(x)
        while self.left:
            n = min(self.pop, self.left)
            block = x[:n]
            velocity = (
                0.7298 * v[:n]
                + 1.496 * self.rng.random(block.shape) * (personal[:n] - block)
                + 1.496 * self.rng.random(block.shape) * (self.best - block)
            )
            v[:n] = np.clip(velocity, -0.5, 0.5)
            raw = block + v[:n]
            v[:n] = np.where(np.abs(raw) > 1.0, -0.5 * v[:n], v[:n])
            x[:n] = np.clip(raw, -1.0, 1.0)
            f = self.score(x[:n])
            wins = np.flatnonzero(f > fitness[:n])
            personal[wins], fitness[wins] = x[wins], f[wins]

    def ga(self):
        x = self.initial(self.pop)
        fitness = self.score(x)
        while self.left:
            n = min(self.pop, self.left)
            groups = self.rng.integers(self.pop, size=(2, n, 3))
            winners = np.take_along_axis(
                groups, fitness[groups].argmax(axis=2, keepdims=True), axis=2
            )
            a, b = x[winners[..., 0]]
            mask = self.rng.random((n, self.ctx.f, 1)) < 0.5
            children = np.where(mask, a, b)
            # Each child has at least one mutated coordinate.
            mutate = self.rng.random((n, 2 * self.ctx.f)) < 1.0 / (2 * self.ctx.f)
            mutate[np.arange(n), self.rng.integers(2 * self.ctx.f, size=n)] = True
            children += mutate.reshape(children.shape) * self.rng.normal(
                0, 0.2, size=children.shape
            )
            children = np.clip(children, -1.0, 1.0)
            f = np.r_[fitness, self.score(children)]
            elite = np.argsort(-f, kind="stable")[: self.pop]
            x = np.concatenate((x, children))[elite]
            fitness = f[elite]

    def sca(self):
        """Successive convex approximation of a smooth coverage surrogate.

        For normalized target offsets t_ij, maximize the sum of
        w_ij exp(-||x_i-t_ij||^2/(2s^2)) minus .015/2 times ||x||^2, with
        per-UAV unit motion discs. A tangent to exp(-u) in squared distance u
        minorizes each kernel globally and is tight in value and gradient.
        The resulting separable concave quadratic has the projected weighted
        mean below as its exact maximizer. Original hard assignment and coupled
        safety projection enter the outer evaluation of every iterate only.
        """
        ctx = self.ctx
        t = (ctx.next[None] - ctx.q[:, None]) / STEP
        s2 = (ctx.c.radius / STEP) ** 2
        w = ctx.utility(self.info)[None] * np.where(ctx.eligible, 1.0, 0.08)
        x = _unit(self.initial(math.ceil(self.left / 8)))
        while self.left:
            x = x[: self.left]
            self.score(x)
            if not self.left:
                break
            k = w * np.exp(-0.5 * np.square(x[:, :, None] - t).sum(-1) / s2)
            x = _unit(np.einsum("bfv,fvd->bfd", k, t) / (k.sum(-1, keepdims=True) + 0.015 * s2))

    def expert(self):
        """Assignment starts followed by blockwise vehicle moves and local noise."""
        ctx, rng = self.ctx, self.rng
        greedy = _greedy(ctx, self.info)
        target = _greedy(ctx, self.info, assignment=True)
        starts = np.stack(
            [
                np.zeros_like(target),
                target,
                greedy,
                0.5 * target,
                0.75 * target,
                _cluster(ctx, self.info, True, rng),
            ]
        )
        self.score(starts[: self.left])
        delta = (ctx.next[None] - ctx.q[:, None]) / STEP
        dist = np.linalg.norm(delta, axis=-1)
        r = ctx.c.radius / STEP
        prior = (
            (ctx.utility(self.info)[None] + 0.01)
            * np.where(ctx.eligible, 1.0, 0.1)
            / (1.0 + dist)
        )
        p = prior / prior.sum(axis=1, keepdims=True) if prior.shape[1] else None
        n0 = max(1, self.left)
        while self.left:
            n = min(2 * ctx.f, self.left)
            x = np.repeat(self.best[None], n, axis=0)
            order = rng.permutation(ctx.f)
            scale = 0.03 + 0.35 * self.left / n0
            for k in range(n):
                i = order[k % ctx.f]
                if k < ctx.f and p is not None:
                    j = rng.choice(len(ctx.next), p=p[i])
                    # Alternate between the target center and a closer intercept.
                    length = dist[i, j]
                    margin = rng.choice([0.0, 0.5, 0.85]) * r
                    move = max(0.0, length - margin) / max(length, 1e-12)
                    x[k, i] = delta[i, j] * move
                elif k == n - 1:
                    x[k] += scale * rng.normal(size=x[k].shape)
                else:
                    x[k, i] += scale * rng.normal(size=2)
            self.score(_unit(x))


def _run(ctx, seed, *, name, budget, info):
    rng = np.random.default_rng(seed)
    if name == "stationary":
        return np.zeros((ctx.f, 2))
    if name == "random":
        return rng.uniform(-1.0, 1.0, (ctx.f, 2))
    if name == "greedy":
        return _greedy(ctx, info)
    if name in ("kmeans", "weighted_kmeans"):
        return _cluster(ctx, info, name == "weighted_kmeans", rng)
    search = _Search(ctx, info, budget, rng)
    getattr(search, name)()
    if search.left or search.best is None:
        raise RuntimeError("Incomplete baseline search")
    return search.best


def build(name, budget, info="dag"):
    """Create a policy. Only the SEARCH controllers consume ctx.scores calls."""
    if name not in NAMES or info not in ("ready", "volume", "dag"):
        raise ValueError((name, info))
    if name in SEARCH and (
        isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 1
    ):
        raise ValueError("Search budgets must be positive integers")
    return partial(_run, name=name, budget=int(budget) if name in SEARCH else None, info=info)
