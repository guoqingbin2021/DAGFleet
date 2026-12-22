"""A decision can be reopened at a measured wave boundary or at a forecast overrun.
Only the simulated executor steps to the next true event. Costs and decisions use prefix data."""

from . import alternatives as alt, field
from .jobs import Job
from math import inf
import bisect
from functools import lru_cache
from collections import Counter


def estimate(j, style):
    if not isinstance(j, Job):
        return j.flat if style == "blind" else j.cp if style == "cp" else j.span
    k = j.stage
    n = len(j.widths)
    d = j.pred[0 if k == 0 else 1 if k < n - 1 else 2]
    age = j.elapsed - (j.ends[k - 1] if k else 0.0)
    if style == "naive":
        return j.span
    if style == "equal":
        return j.span
    if style == "work":
        return j.volume / 16
    if style == "ready":
        return j.ready / 16
    if style == "blind":
        # Constant four-wave prediction for 64 tasks before any exit, no edges.
        if k == 0:
            return j.flat + max(0, alt.duration(j, "post") - j.span)
        if k == 1:
            b = j.pred[1]
            return j.blind + max(0, alt.duration(j, "post") - j.span) * 4 / (n - 2)
        return j.blind
    if style == "cp":
        return j.cp + (alt.duration(j, "post") - j.span) * (j.depth / (n - 2) if k == 1 else 1.0)
    return alt.duration(j, "post")


def order(queue, mode):
    return sorted(queue, key=lambda j: estimate(j, mode))


def profile(queue, mode, mb):
    tx = 8e6 * mb / field.bps(0.0)
    clock = value = 0.0
    for j in queue:
        clock += estimate(j, mode) + tx * (1.1 if j.last is None else 0.1)
        value += min(1.0, 15.0 / clock)
    return value, estimate(queue[0], mode)


def horizon(j, mode):
    if not isinstance(j, Job):
        return inf
    k = j.stage
    n = len(j.widths)
    if 2 <= k < n - 1:
        return inf
    d = j.pred[0 if k == 0 else 1 if k == 1 else 2]
    age = j.elapsed - (j.ends[k - 1] if k else 0.0)
    if mode == "boundary":
        return inf
    mult = {"early": 0.5, "late": 2.0}.get(mode, 1.0)
    return d * mult - age if age + 1e-8 < d * mult else inf


def dispatch(queue, u, t, b, mb, style, stats):
    left = 15.0
    work = 0.0
    runs = 0
    done = 0
    while queue and left > 1.0e-8:
        j = min(queue, key=lambda z: estimate(z, style))
        tx = field.packet(j, u, mb) * 8e6 / b
        if tx >= left - 1e-8:
            break
        stats["tx_s"] += tx
        stats["migrations"] += int(j.last is not None and j.last != u)
        left -= tx
        runs += 1
        entry = j.grants
        while left > 1e-8:
            h = horizon(j, style)
            # Simulate passage of time up to the alarm or a wave report, whichever happens first.
            # Only the executor knows when an intermediate wave actually reports.
            event = j.ends[j.stage] - j.elapsed if isinstance(j, Job) else inf
            used, busy = j.serve(min(left, h, event + 1e-12), u, t)
            j.grants = entry + 1
            left -= used
            work += busy
            if j.finish >= 0:
                queue.remove(j)
                done += 1
                break
            if left <= 1e-8:
                break
            others = [estimate(z, style) for z in queue if z is not j]
            if others and min(others) < estimate(j, style):
                stats["switches"] += 1
                break
        # If interrupted, the next decision pays for the next transfer.
    assert -1e-6 <= left <= 15 and -0.000001 <= work <= (15 - left) * 16 + 1.0e-5
    return work, runs, done, left
