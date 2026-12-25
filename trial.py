"""Fixed four-slot evaluation. Rank by immediate service, continuation and spatial demand."""

import sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
for k in [
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[k] = "1"
from functools import lru_cache
from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import numpy as np
import dagfleet as df
from traces import sim, radio
from simulator import priority, execution, field, bounded, simple, planning
from controllers import policy, learn
from system_model.physics import STEP
from fleet.engine import norms
from scipy.optimize import linear_sum_assignment as match
from scipy.spatial.distance import cdist


@lru_cache(None)
def persistence():
    # Follow each training observation only. Must exactly preserve policy.data indexing.
    times = []
    for s in sim.sessions("train"):
        frames = sim.obs("train", s)
        for t, obs in enumerate(frames[:59]):
            for vehicle in obs:
                n = 0
                for q in frames[t + 1 :]:
                    if vehicle not in q:
                        break
                    n += 1
                times.append(n)
    assert np.array_equal(np.array(times) > 0, policy.data()[2])
    return np.array(times)


def forecast(c):
    tree, shift, live = c.library
    _, ix = tree.query(policy.feature(c.p, c.next - c.p, c.fresh), k=c.neighbors)
    c.st = (c.p[:, None] + shift[ix], live[ix], None, None)
    return persistence()[ix]


def prepare(c, queues, flags):
    c.life = forecast(c)
    c.next_price = next_prices(queues)


def best(m):
    return np.array([m0[match(m0, maximize=True)].sum() for m0 in m])


def next_prices(queues):
    after = []
    tx = 8e6 / radio.bps(0.0)
    for q in queues:
        budget = 15.0
        v = 0.0
        for j in q:
            t = bounded.corrected(j, "path") + tx * (1.1 if j.last is None else 0.1)
            remaining = max(0.0, t - max(budget, 0.0))
            if remaining > 0:
                v += min(1.0, max(0.0, 15.0 + min(0.0, budget)) / remaining)
            budget -= t
            if budget <= -15.0:
                break
        after.append(v)
    return np.array(after)


orig_score = policy.score
orig_run = execution.run


def inject(flags):
    def wrapper(*args, **kw):
        q = []
        order = priority.order

        def record(queue, mode):
            z = order(queue, mode)
            q.append(z)
            return z

        saved = planning.transform

        def setup(c, x, style, draw):
            assert len(q) == len(c.ids)
            prepare(c, q, flags)
            q.clear()
            return saved(c, x, style, draw)

        with patch.object(priority, "order", record), patch.object(
            planning, "transform", setup
        ), patch.object(policy, "score", lambda c, x: refine(c, x, flags)):
            return orig_run(*args, **kw)

    return wrapper


def one(args):
    panel, part, s, k, short, n, f, band, variant = args
    opts = dict(batch=n, fleet=f, radius=df.FAST if short else 180.0)
    ppo = variant.startswith("ppo")
    log = []
    with ExitStack() as st:

        def patchit(mod, name, val):
            st.enter_context(patch.object(mod, name, val))

        if part != "aug":
            st.enter_context(df.aligned())
        if short:
            patchit(df.jobs, "batch", df.light)
        patchit(radio, "B", float(band) * 1e6)
        patchit(policy, "K", 32)
        patchit(policy, "matrices", lambda c, z: matrices(c, z))
        if variant == "point":
            row, _ = bounded.run_bounded(part, s, k, audit=log, **opts)
        else:

            def make(c, x, style, draw):
                return df.guided(
                    c, df.orig(c, x, style, draw), int(draw), {"local", "sample"}, "full", 0.6
                )

            patchit(planning, "transform", make)
            if not ppo and variant != "full":
                patchit(execution, "run", inject(set(variant.split("+"))))
            actor = learn.load_policy(int(variant[3:])) if ppo else None
            row, _ = policy.replay(part, s, k, base="df", policy=actor, audit=log, **opts)
        assert len(log) == row["admitted"] and sum(j[-1] >= 0 for j in log) == row["delivered"]
        done = Counter(j[2] for j in log if j[-1] >= 0)
        row.update(
            one=len(done),
            all=sum(v == n for v in done.values()),
            partial_s=sum(j[-2] for j in log if j[-1] < 0),
            panel=panel,
            band=band,
        )
        return df.checked(row, variant)


def matrices(c, z):
    pos, live, _, _ = df.histories(c, None)
    ds = (
        cdist(z.reshape(-1, 2), pos.reshape(-1, 2), "sqeuclidean").reshape(
            len(z), c.f, len(c.p), -1
        )
        / c.c.radius**2
    )
    now = c.eligible * ((ds <= 1.0) & live).mean(-1)
    fut = df.kernel(c, ds, live, "full") if c.left > 1 else np.zeros_like(now)
    return now, fut


@lru_cache(None)
def arrivals():
    # Distribution of first sightings that survive through a complete service slot.
    xy = []
    for s in sim.sessions("train"):
        frames = sim.obs("train", s)
        for t in range(1, 60):
            for v, p in frames[t].items():
                if v not in frames[t - 1] and v in frames[t + 1]:
                    xy.append(p)
    centers, counts = np.unique(
        np.round(np.asarray(xy) / 100.0) * 100.0, axis=0, return_counts=True
    )
    return centers, counts / counts.sum()


def arrival_value(c, y):
    centers, p = arrivals()
    ds = cdist(y.reshape(-1, 2), centers, "sqeuclidean").reshape(len(y), c.f, -1).min(1)
    return (1.0 / (1.0 + ds / (c.c.radius + STEP) ** 2)) @ p


def refine(c, x, flags):
    y = policy.safe.preview(c, c.guard.project(c.q + STEP * x))
    now, fut = matrices(c, y)
    revenue = now * c.price
    fee = 0.0125 * norms(y - c.q).sum(1) / STEP
    if c.left < 2:
        return best(revenue) - fee
    ix = np.arange(len(y))[:, None]
    p1 = np.zeros((len(y), len(c.p)))
    us, vs = map(np.asarray, zip(*(match(m, maximize=True) for m in revenue)))
    p1[ix, vs] = now[ix, us, vs]
    rem = c.price + (c.next_price - c.price) * p1
    post = rem[:, None, :]
    loc, live, _, _ = c.st
    d2 = (
        cdist(y.reshape(-1, 2), loc.reshape(-1, 2), "sqeuclidean").reshape(
            len(y), c.f, len(c.p), -1
        )
        / c.c.radius**2
    )
    transition = ((d2 <= 1) & (c.life >= 2)).mean(-1)
    nearby = (fut + transition) * 0.5
    future_value = best(nearby * post)
    val = revenue[ix, us, vs].sum(1) + 0.6 * future_value

    if "map2" in flags:
        val += 2 * arrival_value(c, y)
    return val - fee
