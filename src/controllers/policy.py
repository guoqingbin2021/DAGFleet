"""One-slot service value with empirical contact scenarios. All fits use May training only."""

from functools import lru_cache
from unittest.mock import patch
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment as match
import numpy as np
from simulator import bounded, priority, execution, field, safe, planning
from traces import sim
from system_model.physics import STEP, OFFSET
from fleet.engine import norms

K = 96
BETA = 0.6


def feature(p, d, fresh):
    return np.column_stack(((p - OFFSET) / 180.0, d / 90.0, fresh * 2.0))


@lru_cache(None)
def data():
    points = []
    shift = []
    live = []
    day = []
    for s in sim.sessions("train"):
        frames = sim.obs("train", s)
        for t, obs in enumerate(frames[:59]):
            last = frames[t - 1] if t else {}
            for v, p in obs.items():
                d = p - last.get(v, p)
                points.append(
                    feature(
                        p[None],
                        (d / max(1.0, np.linalg.norm(d) / 400.0))[None],
                        np.array([v not in last]),
                    )[0]
                )
                shift.append(frames[t + 1].get(v, p) - p)
                live.append(v in frames[t + 1])
                day.append(s.split("_")[0])
    return np.asarray(points), np.asarray(shift), np.asarray(live), np.asarray(day)


@lru_cache(None)
def model(exclude):
    points, shift, live, dates = data()
    ok = dates != exclude
    return cKDTree(points[ok]), shift[ok], live[ok]


def matrices(c, z):
    if not hasattr(c, "scenarios"):
        tree, shift, live = c.library
        _, ix = tree.query(feature(c.p, c.next - c.p, c.fresh), k=c.neighbors)
        c.scenarios = (c.p[:, None] + shift[ix], live[ix])
    pos, live = c.scenarios
    d2 = (
        cdist(z.reshape(-1, 2), pos.reshape(-1, 2), "sqeuclidean").reshape(
            len(z), c.f, len(c.p), -1
        )
        / c.c.radius**2
    )
    now = c.eligible * ((d2 <= 1.0) & live).mean(-1)
    future = (live / (1.0 + d2)).mean(-1) if c.left > 1 else np.zeros_like(now)
    return now, future


def utility(c, now, future):
    mats = np.maximum(now, c.beta * future) * c.price
    return np.array([m[match(m, maximize=True)].sum() for m in mats])


def score(c, x, style=None):
    y = safe.preview(c, c.guard.project(c.q + STEP * x))
    return utility(c, *matrices(c, y)) - 0.0125 * norms(y - c.q).sum(1) / STEP


def replay(part, session, seed, policy=None, base="ppo", audit=None, **config):
    library = model(session.split("_")[0] if part == "train" else "")
    signals = []

    def delay(j):
        return bounded.corrected(j, {"flat": "flat", "waves": "dag"}.get(base, "path"))

    def order(queue, mode):
        return sorted(queue, key=delay)

    def profile(q, mode, mb):
        costs = [delay(j) for j in q]
        tx = 8.0e6 * mb / field.bps(0.0)
        ts = [d + tx * (1.1 if j.last is None else 0.1) for j, d in zip(q, costs)]
        head = min(1.0, 15.0 / ts[0])
        capacity = 0.0
        elapsed = 0.0
        for x in ts:
            capacity += min(1.0, max(0.0, 15.0 - elapsed) / x)
            elapsed += x
        if base in ("head", "reserve"):
            capacity = head
        if base == "prefix":
            capacity = sum(min(1.0, 15.0 / sum(ts[: i + 1])) for i in range(len(ts)))
        signals.append(capacity)
        return head, costs[0]

    def decide(c, draw, arm, p):
        c.price = np.asarray(signals)
        signals.clear()
        c.library = library
        c.neighbors = {"k24": 24, "k48": 48}.get(base, K)
        c.beta = {"b04": 0.4, "b08": 0.8, "nostage": 0.0}.get(base, BETA)
        if base in ("mbd", "sca", "dre"):
            with patch.object(safe, "rank", score):
                return safe.solve(c, draw, "safe", base, None)
        if base in ("weighted_kmeans", "greedy"):
            return field.decide(c, draw, base, None)
        x = planning.transform(c, field.proposals(c, draw), "movehalf", draw)
        if policy is not None:
            c.proposals = x
            return policy(c, draw), 64
        if base in ("reserve", "queue"):
            c.bonus = c.price
            return x[safe.rank(c, x, "safe").argmax()], 64
        return x[score(c, x).argmax()], 64

    def associate(c, end):
        if base in ("rank", "queue"):
            c.bonus = c.price if base == "queue" else c.bonus
            return field.associate(c, end)
        now, _ = matrices(c, end[None])
        w = c.price * now[0]
        i, j = match(w, maximize=True)
        return [(int(u), int(k)) for u, k in zip(i, j) if w[u, k] > 0]

    with (
        patch.object(priority, "order", order),
        patch.object(priority, "profile", profile),
        patch.object(priority, "decide", decide),
        patch.object(priority, "associate", associate),
    ):
        r, rew = execution.run(part, session, seed, "risk_path_movehalf", audit=audit, **config)
    r["method"] = base
    assert not signals
    return r, rew
