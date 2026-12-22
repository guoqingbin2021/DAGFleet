from collections import Counter, defaultdict
from statistics import median
import heapq, math, re
import numpy as np

C = 16
import hashlib, json


def sha(b):
    return hashlib.sha256(b).hexdigest()


def topology(parents, children):
    # Same ID-independent, conservative structural digest as the original archive.
    fwd = []
    for ps in parents:
        fwd.append(sha("|".join(sorted(fwd[i] for i in ps)).encode()))
    rev = [""] * len(parents)
    for i in reversed(range(len(parents))):
        rev[i] = sha("|".join(sorted(rev[j] for j in children[i])).encode())
    labels = sorted(
        f"{a}:{b}:{len(p)}:{len(c)}" for a, b, p, c in zip(fwd, rev, parents, children)
    )
    return sha(json.dumps(labels, separators=(",", ":")).encode())


def children(ps):
    out = [[] for _ in ps]
    for i, pp in enumerate(ps):
        for p in pp:
            assert 0 <= p < i
            out[p].append(i)
    return out


def partition(graphs, repeat=False):
    group = defaultdict(lambda: defaultdict(list))
    for g in graphs:
        if "topology" not in g:
            g["topology"] = topology(g["parents"], children(g["parents"]))
        group[g["family"]][len(g["parents"]), g["topology"]].append(g)
    train = []
    test = []
    single = []
    for f, d in sorted(group.items()):
        if len(d) == 1 and sum(map(len, d.values())) == 1:
            single.extend(next(iter(d.values())))
            continue
        for j, key in enumerate(sorted(d)):
            part = sorted(d[key], key=lambda a: a["id"])
            if repeat:
                if len(part) > 1:
                    test.extend(part[::2])
                    train.extend(part[1::2])
            else:
                (train if j % 2 else test).extend(part)
    return train, test, single


def kind(f, t):
    return t.split("_", 1)[0] if f == "epigenomics" else t


def fit(train):
    by = defaultdict(list)
    ff = defaultdict(list)
    all_times = []
    for g in train:
        f = g["family"]
        for n, d in zip(g["types"], g["seconds"]):
            by[f, kind(f, n)].append(d)
            ff[f].append(d)
            all_times.append(d)
    return (
        {k: median(v) for k, v in by.items()},
        {k: median(v) for k, v in ff.items()},
        median(all_times),
    )


def schedule(model, duration):
    """Stable ties and simultaneous releases match system_model.workloads.profile."""
    deg = model["degree"].copy()
    kids = model["kids"]
    p = model["priority"]
    q = [(p[i], i) for i in model["roots"]]
    heapq.heapify(q)
    active = []
    t = 0.0
    start = [0.0] * len(p)
    finish = start.copy()
    while q or active:
        while q and len(active) < C:
            _, i = heapq.heappop(q)
            start[i] = t
            finish[i] = t + duration[i]
            heapq.heappush(active, (finish[i], i))
        t = active[0][0]
        while active and active[0][0] <= t:
            _, i = heapq.heappop(active)
            for j in kids[i]:
                deg[j] -= 1
                if deg[j] == 0:
                    heapq.heappush(q, (p[j], j))
    return np.asarray(start), np.asarray(finish)


def observe(start, finish, clock):
    # Only completion messages, elapsed service for running tasks, and the grant clock.
    completed = np.flatnonzero(finish <= clock)
    running = np.flatnonzero((start <= clock) & (finish > clock))
    return (
        [(int(i), float(finish[i] - start[i])) for i in completed],
        [(int(i), float(clock - start[i])) for i in running],
    )
