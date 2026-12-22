"""Matched refinements to the locked estimator. No changes to execution."""

from simulator import execution, jobs, priority, bounded, field, simple
from controllers import policy
from unittest.mock import patch
import numpy as np
from scipy.optimize import linear_sum_assignment as match
from traces.radio import bps
from contextlib import ExitStack
from math import ceil


def extra(widths):
    return sum((v + 15) // 16 - 1 for v in widths)


def service_estimate(j, mode):
    # Eq. 17: Job.widths expands EACH layer into <=16-core waves.
    # 'dag' consumes the residual waves via Job.span. Root and join
    # account for the other two stages.
    if mode == "dag" and isinstance(j, jobs.Job):
        assert len(j.widths) == 2 + len(j.layers) + extra(j.layers)
    return priority.residual(j, mode)


def price(c, groups, mode, mb):
    # All estimates computed before seeing the endpoint. Off-range pairs use
    # a boundary rate solely for prospective credit. No service off range.
    mat = np.empty((c.f, len(groups)))
    for k, g in enumerate(groups):
        costs = [service_estimate(j, mode) for j in g]
        for u in range(c.f):
            slot = 15.0
            acc = 0.0
            scale = 8e6 / bps(min(c.c.radius, c.current[u, k]))
            for j, work in zip(g, costs):
                dur = work + scale * field.packet(j, u, mb)
                acc += min(1.0, slot / dur)
                slot -= dur
                if slot <= 0:
                    break
            mat[u, k] = acc
    return mat


def replay(part, s, k, a, args):
    # X: per-link accounting, W: all waves, C: both. G/P: fixed/Point with screen.
    import re

    m = re.fullmatch(r"(X|W|C|G|P|A|B|D|H|Z|J)([a-z]+)?([0-9]+)?", a)
    if not m:
        raise ValueError(a)
    variant, screen, cap = m.groups()
    point = variant in ("P", "B", "J")
    wave = variant in ("W", "C", "H")
    air = variant in ("X", "C", "H")
    mode = "dag" if wave else "path"
    budget = int(cap or 240)
    raw = execution.run
    log = []
    if variant in ("A", "B", "Z", "J"):
        from simulator import stress_execution

        raw = stress_execution.run
        args = dict(args, radio=variant in ("A", "B"), variable=variant in ("Z", "J"))
    group = []
    mb = args.get("mb", 1.0)

    def wrap(*arg, **kw):
        orig_decide = priority.decide
        orig_order = priority.order
        orig_assoc = priority.associate

        def order(q, style):
            chosen = orig_order(q, style)
            group.append(chosen)
            return chosen

        def decide(c, *a):
            assert len(group) == len(c.p)
            c.snapshot = group[:]
            group.clear()
            if air:
                c.link = price(c, c.snapshot, mode, mb)
            return orig_decide(c, *a)

        def assoc(c, end):
            nonlocal budget
            if not budget:
                return []
            if point:
                pairs = orig_assoc(c, end)
                if not screen:
                    return pairs
                c.library = policy.model("")
                c.neighbors = policy.K
            pp = policy.matrices(c, end[None])[0][0]
            if not point:
                weights = (c.link if air else c.price) * pp
                iu, jv = match(weights, maximize=True)
                pairs = [(int(i), int(j)) for i, j in zip(iu, jv) if weights[i, j] > 0]
            if not screen:
                return pairs
            if point:
                dsq = ((end[:, None] - c.next) ** 2).sum(-1) / c.c.radius**2
                weights = c.bonus / (1 + 0.25 * dsq)
            tau = max(0.0, 1.0 - budget / (c.f * c.left)) if c.left > 1 else 0.0
            q = price(c, c.snapshot, "dag", mb)
            if screen == "off":
                v = pp * 0 + 1.0
            elif screen == "one":
                v = pp * np.minimum(q, 1.0)
            elif screen == "safe":
                v = pp * np.minimum(q, 1.0)
                tau = max(0.5, tau)
            elif screen == "two":
                v = pp * np.minimum(q, 2.0)
            elif screen == "half":
                v = pp * q * (pp >= 0.5)
            elif screen == "full":
                v = pp * q
            elif screen == "risk":
                v = pp * np.minimum(q, 1.0 + pp)
            else:
                raise ValueError(screen)
            pairs = [x for x in pairs if v[x] + 1e-12 >= tau]
            if len(pairs) > budget:
                pairs = sorted(pairs, key=lambda p: (-weights[p], p))[:budget]
            budget -= len(pairs)
            return pairs

        with (
            patch.object(priority, "order", order),
            patch.object(priority, "decide", decide),
            patch.object(priority, "associate", assoc),
        ):
            return raw(*arg, **kw)

    orig = policy.utility

    def utility(c, now, future):
        c.price = c.link
        return orig(c, now, future)

    with ExitStack() as stack:
        stack.enter_context(patch.object(execution, "run", wrap))
        stack.enter_context(patch.object(simple, "run", wrap))
        if air:
            stack.enter_context(patch.object(policy, "utility", utility))
        if variant in ("A", "B", "D", "H", "Z", "J"):
            from stress import change

            change(stack, variant)
        if point:
            r, _ = bounded.run_bounded(part, s, k, audit=log, **args)
        else:
            r, _ = policy.replay(part, s, k, audit=log, base="waves" if wave else "df", **args)
    assert not group and (not screen or r["booked"] == int(cap) - budget >= 0)
    r.update(unfinished_s=sum(i[-2] for i in log if i[-1] < 0), work_s=sum(i[-2] for i in log))
    return r
