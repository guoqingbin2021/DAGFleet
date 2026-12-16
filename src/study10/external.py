"""Study 10 external DAG replay.

ali_native uses Alibaba stage end minus start (elapsed time, not CPU time).
ali_azure keeps exactly the same stage DAG, replacing times with one Azure
day-one/day-two pair per distinct stage prefix per workflow. Neither setting
replays cluster dispatch, instances or measured airborne compute.

Run python -B -m study10.original.check_external for pairing and causality checks.
"""
from collections import defaultdict
from copy import copy
from functools import lru_cache
from statistics import median
import random
import numpy as np
from .jobs import profiles
from contact_study.clocks import C, children, fit, observe, partition, schedule
from contact_study.cluster.input import load_graphs

SOURCES = ('ali_native', 'ali_azure')


@lru_cache(None)
def library():
    source = load_graphs()
    train0, test, single = partition(source)
    assert C == 16 and not single and len(source) == 256
    # Reuse the historical test partition. Split the historical training
    # graphs by an ID-independent structural digest, without using duration.
    groups = dict(train=[], val=[], test=test)
    for g in train0:
        groups['val' if int(g['topology'], 16) % 5 == 0 else 'train'].append(g)
    assert [len(q) for q in groups.values()] == [100, 11, 145]
    for key in ('id', 'topology'):
        assert sum(len({g[key] for g in p}) for p in groups.values()) == len({g[key] for g in source})
    by_type, _, fallback = fit(groups['train'])
    for part, pool in groups.items():
        for g in pool:
            g['native_prior'] = tuple(by_type.get((g['family'], t), fallback) for t in g['types'])
            g['kids'] = children(g['parents'])
            depth = []
            for ps in g['parents']:
                depth.append(1 + max((depth[i] for i in ps), default=0))
            g['depth'] = max(depth)
    return groups


def path_values(cost, kids):
    ds = list(cost)
    for i in reversed(range(len(ds))):
        ds[i] += max((ds[j] for j in kids[i]), default=0.)
    return ds


def estimates(public, closed, running, clock):
    """Forecast from graph, prior, completion messages and running ages only.

    Keep the public, fixed list priority used for execution. The resimulation
    replaces completed costs by observed durations and supplies running jobs
    with their observed age plus estimated residual. This preserves the past.
    """
    types, parents, order, prior, shared = public
    done = defaultdict(list)
    for j, d in closed:
        done[types[j]].append(d)
    measured = {k: median(v) for k, v in done.items()}
    rem = [measured.get(t, p) for t, p in zip(types, prior)]
    durations = rem.copy()
    complete = set()
    for j, d in closed:
        complete.add(j)
        durations[j] = d
        rem[j] = 0.
    for j, age in running:
        d = rem[j]
        # In the hybrid all occurrences of a type have identical service
        # requirements. Real Alibaba stages of the same type can differ.
        floor = 1.e-9 if shared and types[j] in measured else d / 2
        rem[j] = max(d - age, floor)
        durations[j] = age + rem[j]
    _, prediction = schedule(order, durations)
    span = max(1.e-9, float(prediction.max()) - clock)
    cp = max(path_values(rem, order['kids']))
    volume = sum(rem)
    ready = sum(d for j, d in enumerate(rem)
                if j not in complete and all(p in complete for p in parents[j]))
    flat = max(max(rem), volume / C)
    return span, cp, volume, ready, flat, len(types) - len(complete)


class Job:
    """Same observable interface as study10.jobs.Job, arbitrary precedence."""
    def __init__(self, graph, ref, prior, times, cold, shared):
        self.ref, self.depth, self.cold = ref, graph['depth'], cold
        parents, kids = graph['parents'], graph['kids']
        costs = path_values(prior, kids)
        order = dict(kids=kids, degree=list(map(len, parents)),
                     roots=[i for i, p in enumerate(parents) if not p],
                     priority=[-d for d in costs])
        self.public = (graph['types'], parents, order, prior, shared)
        # Executor-private arrays. Never read in estimates().
        self._start, self._end = schedule(order, times)
        self.length = float(self._end.max())
        self.elapsed = 0.
        self.last = None
        self.finish = self.first = -1
        self.stage = self.grants = 0
        self.refresh()

    def refresh(self):
        closed, running = observe(self._start, self._end, self.elapsed)
        self.stage = len(closed)
        (self.span, self.cp, self.volume, self.ready,
         self.flat, self.count) = estimates(self.public, closed, running, self.elapsed)
        self.blind = self.flat

    def work(self, t):
        return float(np.maximum(0., np.minimum(self._end, t) - self._start).sum())

    def serve(self, seconds, u, t):
        assert self.finish < 0 and seconds > 0
        work0 = self.work(self.elapsed)
        time0 = self.elapsed
        self.elapsed = min(self.length, time0 + seconds)
        self.last = u
        self.grants += 1
        if self.first < 0:
            self.first = t
        if self.elapsed >= self.length - 1.e-10:
            self.elapsed = self.length
            self.finish = t
            self.stage = len(self._end)
        else:
            self.refresh()
        return self.elapsed - time0, self.work(self.elapsed) - work0


@lru_cache(None)
def native(pool, index):
    graph = library()[pool][index]
    return Job(graph, graph['id'], graph['native_prior'], graph['seconds'], 0, False)


def hybrid(pool, index, seed):
    graph = library()[pool][index]
    rng = random.Random(seed)
    values = profiles(pool)
    types = graph['types']
    ids = {t: rng.randrange(len(values)) for t in sorted(set(types))}
    prior, times, warm = zip(*(values[ids[t]] for t in types))
    return Job(graph, (graph['id'], sorted(ids.items())), prior, times, len(types)-sum(warm), True)


def draw(pool, rng, count, source):
    if source not in SOURCES or pool not in ('train', 'val', 'test') or count < 1:
        raise ValueError((pool, count, source))
    candidates = library()[pool]
    # Index and independent function-draw seed in both arms. Distinct arms
    # thus have the same ordered topology sequence given the same caller RNG.
    jobs = []
    for _ in range(count):
        index, seed = rng.randrange(len(candidates)), rng.getrandbits(64)
        job = copy(native(pool, index)) if source == 'ali_native' else hybrid(pool, index, seed)
        jobs.append(job)
    return jobs

