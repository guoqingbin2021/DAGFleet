"""Hold both policies fixed and vary only execution. Late panel only."""

from unittest.mock import patch
from functools import lru_cache
import numpy as np, math, random
from system_model.workloads import seedof
from system_model.physics import OFFSET, elevation
from simulator import jobs
from traces.radio import bps


@lru_cache(None)
def ages():
    from traces.traffic import records

    return {
        ss: [{ss + ":" + r[0]: r[3] for r in frame} for frame in seq]
        for ss, seq in records("late").items()
    }


def channel(frames, ss, t, v, q, y, r):
    # No use in dispatch. Delayed observations interpolated to slot boundaries,
    # hold the last GPS point if no subsequent fix is available for interpolation.
    a = ages()[ss][t][v] / 15.0
    p0, p1 = frames[t][v], frames[t + 1][v]
    p2 = frames[t + 2].get(v, p1) if t + 2 < len(frames) else p1
    p = np.stack([p0 + a * (p1 - p0), p1, p1 + a * (p2 - p1)])
    u = np.stack([q, y - a * (y - q), y])
    d2 = ((p - u) ** 2).sum(1)
    if max(d2) > r * r + 1.0e-5:
        return "range", 0.0
    # 15 interior samples on each of three instantaneous LOS segments.
    base = elevation(np.concatenate([p, u]))
    tx = base[3:] + 140.0
    rx = base[:3] + 1.5
    f = np.arange(1, 16) / 16.0
    ground = elevation(p[:, None] + (u - p)[:, None] * f[None, :, None])
    if np.any(ground > rx[:, None] + (tx - rx)[:, None] * f):
        return "terrain", 0.0
    slant2 = max(d2 + (tx - rx) ** 2)
    loss = 20 * math.log10(4 * math.pi * 2.4e9 * math.sqrt(slant2) / 3e8) + 20
    noise = -174 + 10 * math.log10(1.25e6) + 9
    return "OK", 1.25e6 * math.log2(1 + 10 ** ((20 - loss - noise) / 10))


def jitter(batch):
    def noisy(part, session, seed, v, count, source):
        group = batch(part, session, seed, v, count, source)
        for i, j in enumerate(group):
            rng = random.Random(seedof(seed, session, v, i, "wave_sigma05"))
            times = np.diff([0.0] + j.ends)
            for k in range(1, len(times) - 1):
                times[k] *= rng.lognormvariate(-0.125, 0.5)
            j.ends = np.cumsum(times).tolist()
            j.core = [0.0] + np.cumsum(times * j.widths).tolist()
            j.length = j.ends[-1]
            j.refresh()
        return group

    return noisy


def change(stack, variant):
    if variant in ("Z", "J"):
        stack.enter_context(patch.object(jobs, "batch", jitter(jobs.batch)))
