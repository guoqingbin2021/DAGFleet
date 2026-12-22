"""Exploratory matched-state probe. Re-evaluate the two proposal rules at each
state along the geometric control paths. End positions are checked before using
next observations for accounting. The alternative actions never steer replay.
Timing from these probes must be discarded."""

from dagfleet import sample, guided, kernel
from controllers import policy
from simulator import planning, safe
from traces import sim
from system_model.physics import STEP
from fleet.engine import norms
from scipy.spatial.distance import cdist
from collections import Counter
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, csv, sys
import numpy as np

root = Path(__file__).resolve().parent.parent


def assignment(w):
    i, j = policy.match(w, maximize=True)
    return float(w[i, j].sum())


def bids(c, z, flags):
    pos, live, _, _ = c.st
    ds = (
        cdist(z.reshape(-1, 2), pos.reshape(-1, 2), "sqeuclidean").reshape(
            len(z), c.f, len(c.p), -1
        )
        / c.c.radius**2
    )
    now = c.eligible * ((ds <= 1.0) & live).mean(-1)
    return now, kernel(c, ds, live, "full") if c.left > 1 else np.zeros_like(now)


def probe(item):
    case, s, k = item
    old = policy.score
    propose = planning.transform
    totals = Counter()
    flags = {"aim", "local", "sample"}

    def transform(c, x, style, draw):
        c.probe_draw = draw
        return propose(c, x, style, draw)

    def rank(c, x, style=None):
        ref = old(c, x, style)
        tree, delta, visible = c.library
        _, ix = tree.query(policy.feature(c.p, c.next - c.p, c.fresh), k=32)
        c.st = (c.p[:, None] + delta[ix], visible[ix], None, None)
        y = guided(c, x.copy(), int(c.probe_draw), flags, "full", 0.6)
        z = safe.preview(c, c.guard.project(c.q + STEP * y))
        now, near = bids(c, z, flags)
        gain = np.array([assignment(m) for m in np.maximum(now, 0.6 * near) * c.price])
        gain -= 0.0125 * norms(z - c.q).sum(1) / STEP
        actions = []
        for i, act in enumerate([x[ref.argmax()], y[gain.argmax()]]):
            checked = c.guard.check(c.guard.project((c.q + STEP * act)[None])[0])
            assert checked is not None
            pos = checked[0]
            p = policy.matrices(c, pos[None])[0][0] if not i else bids(c, pos[None], flags)[0][0]
            w = c.price * p
            u, v = policy.match(w, maximize=True)
            paired = {(i0, j) for i0, j in zip(u, v) if w[i0, j] > 0.0}
            actions.append((pos, paired))
        # Only after both methods have chosen and booked can the logger see actual movement.
        fut = sim.obs("blind", s)[61 - c.left]
        totals["decisions"] += 1
        totals["identical"] += int(actions[0][1] == actions[1][1] and bool(actions[0][1]))
        totals["nonempty"] += int(bool(actions[0][1] or actions[1][1]))
        totals["replacement"] += int(4 <= gain.argmax() < 44)
        for (pos, pairs), tag in zip(actions, ["old", "new"]):
            totals[tag + "_booked"] += len(pairs)
            totals[tag + "_grants"] += sum(
                c.ids[j] in fut and np.linalg.norm(pos[u] - fut[c.ids[j]]) <= c.c.radius + 1.0e-7
                for u, j in pairs
            )
            if c.left > 1:
                for j, v in enumerate(c.ids):
                    if v not in fut or c.eligible[:, j].any():
                        continue
                    totals[tag + "_outside"] += 1
                    totals[tag + "_reachable"] += int(
                        norms(pos - fut[v]).min() <= c.c.radius + 1.0e-7
                    )
        return ref

    with patch.object(planning, "transform", transform), patch.object(policy, "score", rank):
        from aligned import aligned
        from simulator import jobs
        from dagfleet import FAST, light

        with aligned(), patch.object(jobs, "batch", light):
            r, _ = policy.replay("blind", s, k, base="df", fleet=2, batch=8, radius=FAST)
    assert (
        totals["decisions"] == r["decisions"]
        and totals["old_booked"] == r["booked"]
        and totals["old_grants"] == r["grants"]
    )
    return dict(
        session=s, seed=k, case=case, delivered=r["delivered"], pair_hash=r["pair_hash"], **totals
    )
