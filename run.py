"""Shared deployment checks for the 60-second deadline."""

import os, sys, json, time, csv, hashlib

os.environ["DAGFLEET_OFFLINE"] = "1"
import trial
from trial import ROOT, sim, df, policy, patch, execution, radio, np, Counter
from system_model import physics
from run80 import run_item
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from contextlib import ExitStack
from pathlib import Path
from system_model.classic import _unit
import simple

PPO = ["ppo" + str(i) for i in range(731, 736)]
STANDARD = ["r+map2", "point", *PPO, "greedy", "weighted_kmeans"]


@lru_cache(None)
def bounds(part, s, k, n, lifetime, mb, bw):
    frames = sim.obs(part, s)
    available = {}
    for t, o in enumerate(frames[:60]):
        for v in o:
            first, _ = available.setdefault(v, (t, 0))
            if t - first < lifetime and v in frames[t + 1]:
                available[v] = (first, available[v][1] + 1)
    zero = alone = total = 0
    with patch.object(radio, "B", bw * 1.0e6):
        tx = 8.8e6 * mb / radio.bps(0.0)
    for v, (first, slots) in available.items():
        zero += int(slots == 0) * n
        costs = sorted(j.length + tx for j in df.light(part, s, k, v, n, "layer"))
        alone += sum(t <= slots * 15 + 1e-8 for t in costs)
        total += int((np.cumsum(costs) <= slots * 15 + 1e-8).sum())
    return len(available) * n, zero, alone, total


def configure(v, ttl):
    assert v == 12 and ttl == 4
    execution.MAX_AGE = 4


def run_one(task):
    scenario, v, ttl, f, n, bw, radius, part, s, k, m = task
    configure(v, ttl)
    if m in ("greedy", "weighted_kmeans", "current_match", "kmeans", "sca", "mbd"):
        kwargs = dict(fleet=f, batch=n, radius=float(radius))
        log = []
        with ExitStack() as stack:
            stack.enter_context(df.aligned())
            stack.enter_context(patch.object(df.jobs, "batch", df.light))
            stack.enter_context(patch.object(radio, "B", bw * 1.0e6))
            alias = m
            if m in ("current_match", "kmeans"):

                def select(c, draw, arm, actor):
                    return simple.layout(c, draw, m)

                stack.enter_context(patch.object(trial.field, "decide", select))
                alias = "greedy"
            row, _ = policy.replay(part, s, k, base=alias, audit=log, **kwargs)
            assert len(log) == row["admitted"]
            done = Counter(j[2] for j in log if j[-1] >= 0)
            row.update(
                one=len(done),
                all=sum(u == n for u in done.values()),
                partial_s=sum(j[-2] for j in log if j[-1] < 0),
                panel=part,
                band=bw,
                edge_mbps=radio.bps(radius) * 1e-6,
                total_mhz=bw * f,
                method=m,
            )
    else:
        row = run_item((part, part, s, k, n, f, bw, radius, m))
    N, zero, alone, upper = bounds(part, s, k, n, ttl, 1.0, bw)
    assert row["admitted"] == N and 0 <= row["delivered"] <= upper <= alone <= N - zero
    assert (
        row["timeout"] == 0
        and row["max_vz"] <= 3.000001
        and row["min_sep"] >= 179.999999
        and row["min_margin"] >= -1e-6
    )
    assert row["edge_mbps"] >= 8 - 1e-6 and row["active"] == row["decisions"] and row["off"] == 0
    assert row["by" + str(15 * ttl)] == row["delivered"]
    row.update(scenario=scenario, speed=v, ttl=ttl * 15, zero=zero, alone=alone, oracle=upper)
    return row
