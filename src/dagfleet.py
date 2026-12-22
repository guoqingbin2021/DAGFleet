"""DAGFleet decisions, paired counterfactuals, and comparison methods."""

from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment as match
from scipy.optimize import brentq
from traces import sim
from traces.radio import bps
from controllers import policy, learn, virtual_force
from simulator import jobs, planning, field, bounded
from simulator.safety.exact import peak
from system_model.physics import STEP
from aligned import aligned
import refinement

FAST = brentq(lambda x: bps(x) - 8e6, 0.0, 180.0)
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


def sample(item):
    panel, variant, s, k = item
    part = {"Main": "aug", "Burst": "fresh", "Mix": "blind", "Short": "blind", "Aligned": "late"}[
        panel
    ]
    lane, *opts = variant.split("-")
    random_seed = int(lane[3:]) if lane.startswith("ppo") else None
    short = panel in ("Short", "Burst")
    panel = part
    args = {}
    for flag in opts:
        if flag.startswith("b"):
            args["batch"] = int(flag[1:])
        if flag.startswith("m"):
            args["mb"] = float(flag[1:])
        if flag.startswith("f"):
            args["fleet"] = int(flag[1:])
        if flag.startswith("e"):
            args["pack"] = int(flag[1:])
        if flag.startswith("ali"):
            args["source"] = flag
    beta = float(lane[4:]) / 10 if lane.startswith("beta") else 0.6

    def make(c, x, style, draw):
        x = orig(c, x, style, draw)
        if lane == "noprop":
            return x
        return guided(c, x, int(draw), {"local", "sample"}, lane, beta)

    def matrices(c, z):
        pos, live, _, _ = histories(c, None)
        ds = (
            cdist(z.reshape(-1, 2), pos.reshape(-1, 2), "sqeuclidean").reshape(
                len(z), c.f, len(c.p), -1
            )
            / c.c.radius**2
        )
        now = c.eligible * ((ds <= 1.0) & live).mean(-1)
        fut = kernel(c, ds, live, lane) if c.left > 1 else np.zeros_like(now)
        return now, fut

    with ExitStack() as st:

        def use(obj, attr, val):
            st.enter_context(patch.object(obj, attr, val))

        if panel != "aug":
            st.enter_context(aligned())
        if short:
            args.update(batch=8, fleet=2, radius=FAST)
            use(jobs, "batch", light)
        if lane in ("weighted_kmeans", "greedy", "sca", "mbd", "dre", "vtuda"):
            if lane == "vtuda":
                replay = policy.replay

                def inject(*a, **kw):
                    return replay(*a, **kw, **args)

                with patch.object(policy, "replay", inject):
                    row = virtual_force.run_one(("VTUDA", 1.0, panel, s, k, virtual_force.OUT))
            else:
                row, _ = policy.replay(panel, s, k, base=lane, **args)
            return checked(row, variant)
        use(policy, "K", 96 if lane in ("wide", "geometry") else 32)
        use(policy, "BETA", beta)
        use(policy, "matrices", matrices)
        if lane not in ("geometry", "point", "B", "J") and not lane.startswith("P"):
            use(planning, "transform", make)
        if lane[0] in "GPHCXABZJ":
            row = refinement.replay(panel, s, k, lane, args)
        elif lane == "point":
            row, _ = bounded.run_bounded(panel, s, k, **args)
        else:
            alias = lane if lane in ("flat", "head", "waves") else "df"
            log = []
            actor = learn.load_policy(random_seed) if random_seed is not None else None
            row, _ = policy.replay(panel, s, k, base=alias, policy=actor, audit=log, **args)
            assert (
                len(log) == row["admitted"] and sum(j[-1] >= 0 for j in log) == row["delivered"]
            )
            x = Counter(j[2] for j in log if j[-1] >= 0)
            row.update(
                one=len(x),
                all=sum(v == row["batch"] for v in x.values()),
                partial_s=sum(j[-2] for j in log if j[-1] < 0),
            )
    return checked(row, variant)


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
