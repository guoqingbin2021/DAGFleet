"""DAG jobs. Azure Functions 2019 timing profiles are split by owner.
Source and hashes: profiles.json. Attribution and license: traces/jobs/. Requests and stage times are private to simulated execution.
Only the history, topology and reports from completed service enter decisions."""

from . import BASE
from system_model.workloads import seedof
import numpy as np
from functools import lru_cache
from collections import Counter
import json, hashlib, math, random
from bisect import bisect_right


def split(part):
    return part if part in ("train", "val") else "test"


@lru_cache(None)
def profiles(part):
    p = BASE / (part + ".npy")
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == json.loads((BASE / "profiles.json").read_text())[part]["sha256"]
    )
    return np.load(p, allow_pickle=False).tolist()


@lru_cache(None)
def templates(part):
    # Stratify by depth; keep all graphs of each structural signature within one split.
    rng = random.Random(21749)
    groups = []
    for lo, hi in [(2, 4), (5, 8), (9, 16), (17, 32), (33, 46)]:
        st = set()
        for i in range(2600):
            k = rng.randint(lo, hi)
            cuts = [0] + sorted(rng.sample(range(1, 48), k - 1)) + [48]
            w = (8,) + tuple(b - a for a, b in zip(cuts, cuts[1:])) + (8,)
            h = int(hashlib.sha256(bytes(w)).hexdigest(), 16) % 10
            if ("train" if h < 6 else "val" if h < 8 else "test") == part:
                st.add(w)
        groups.append(tuple(sorted(st)))
    return tuple(groups)


class Job:
    def __init__(self, ref, layers, history, truth, cold):
        self.ref = ref
        self.cold = cold
        self.layers = layers
        self.depth = len(layers)
        self.pred = tuple(history)
        a, b, c = truth
        widths = [1] + [min(16, w - i) for w in layers for i in range(0, w, 16)] + [1]
        self.widths = widths
        self.lastwave = [True] + [i + 16 >= w for w in layers for i in range(0, w, 16)] + [True]
        ds = [a] + [b] * (len(widths) - 2) + [c]
        s = 0.0
        self.ends = []
        self.core = [0.0]
        self.nodes = [0]
        for w, t in zip(widths, ds):
            s += t
            self.ends.append(s)
            self.core.append(self.core[-1] + w * t)
            self.nodes.append(self.nodes[-1] + w)
        self.length = s
        self.elapsed = 0.0
        self.last = None
        self.finish = -1
        self.grants = 0
        self.first = -1
        self.stage = 0
        self.refresh()

    def refresh(self):
        # Interface: count of completed waves, their durations and age of the current wave.
        k = self.stage
        i, j, z = self.pred
        if k >= 2:
            j = self.ends[1] - self.ends[0]
        age = self.elapsed - (self.ends[k - 1] if k else 0.0)
        w = self.widths[k]
        n = len(self.widths)
        left = n - 1 - max(k, 1)
        delay = i if k == 0 else j if k < n - 1 else z
        rem = max(delay - age, delay / 2) if k < 2 or k == n - 1 else max(delay - age, 1e-9)
        tail = z if k < n - 1 else 0.0
        future = left if k == 0 else max(0, left - 1)
        self.span = rem + future * j + tail
        self.cp = rem + sum(self.lastwave[k + 1 : -1]) * j + tail
        if 0 < k < n - 1 and not self.lastwave[k]:
            self.cp -= j
        self.volume = w * rem + max(0, 65 - self.nodes[k + 1]) * j + tail
        self.blind = max(rem, j if future else 0.0, tail, self.volume / 16.0)
        self.flat = rem + (self.volume - w * rem - tail) / 16.0 + tail if k == 0 else self.blind
        self.ready = w * rem
        if 0 < k < n - 1 and not self.lastwave[k]:
            end = self.lastwave.index(True, k)
            self.ready += sum(self.widths[k + 1 : end + 1]) * j
            self.cp += max(0.0, j - rem)
        self.count = 66 - self.nodes[k]

    def serve(self, seconds, u, t):
        assert self.finish < 0 and seconds > 0
        k = self.stage
        work = self.core[k] + self.widths[k] * (self.elapsed - (self.ends[k - 1] if k else 0.0))
        used = min(self.length - self.elapsed, seconds)
        self.elapsed += used
        self.last = u
        self.grants += 1
        if self.first < 0:
            self.first = t
        if self.elapsed >= self.length - 1.0e-10:
            self.elapsed = self.length
            self.finish = t
            self.stage = len(self.widths)
            return used, self.core[-1] - work
        self.stage = bisect_right(self.ends, self.elapsed)
        self.refresh()
        k = self.stage
        return (
            used,
            self.core[k]
            + self.widths[k] * (self.elapsed - (self.ends[k - 1] if k else 0.0))
            - work,
        )


def batch(part, session, seed, v, count, source):
    pool = split(part)
    rng = random.Random(seedof(seed, session, v, "bundle10"))
    if source not in ("layer", "twin", "fork", "jitter", "cold"):
        from .external import draw

        return draw(pool, rng, count, source)
    ar = profiles(pool)
    L = templates(pool)
    out = []
    for k in range(count):
        if k == 0 or source != "twin":
            ix = tuple(rng.randrange(len(ar)) for _ in range(3))
        h, d, warm = zip(*(ar[i] for i in ix))
        layers = rng.choice(rng.choice(L)) if source != "fork" else (64,)
        if source == "jitter":
            noise = random.Random(seedof(seed, session, v, k, "noise"))
            d = tuple(y * noise.lognormvariate(-0.125, 0.5) for y in d)
        if source == "cold":
            h = (0.69,) * 3
        out.append(Job((ix, layers), layers, h, d, 3 - sum(warm)))
    return out
