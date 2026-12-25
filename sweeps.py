"""Sensitivity and robustness replays around the 60-second setting.

Every replay uses the inputs, flight checks, endpoint checks and counting of
experiment.py. One factor changes at a time: fleet size, deadline, workflows per
vehicle segment, extra runtime error (independent per stage, or one factor per
workflow), or the amount of training history. Two
grids are added: fleet size by deadline, and the two score weights of DAGFleet.
No controller parameter is retuned for any setting.
"""

from external import (
    row_for,
    PPO,
    ROOT,
    trial,
    policy,
    sim,
    df,
    patch,
    ExitStack,
    ProcessPoolExecutor,
    csv,
    os,
    time,
    Path,
)
import external, run
from experiment import PANELS
from simulator import execution, jobs
from system_model.workloads import seedof
from system_model.physics import STEP
from fleet.engine import norms
from functools import partial
import numpy as np
import random, argparse

MAIN = ["feb", "mar", "apr", "fresh", "blind"]
BASE = dict(fleet=8, ttl=4, batch=2, noise=0.0, jobnoise=0.0)
ALL = [
    "r+map2",
    "point",
    *PPO,
    "greedy",
    "weighted_kmeans",
    "current_match",
    "kmeans",
    "pso",
    "ga",
    "sca",
    "mbd",
    "vtuda",
]
CORE = ["r+map2", "point", "greedy", "weighted_kmeans"]
# DAGFleet, both in-framework controls, the four direct rules and the best search method.
LEAD = ["r+map2", "point", *PPO, "greedy", "weighted_kmeans", "kmeans", "current_match", "pso"]
SWEEPS = {
    "fleet": ([4, 6, 8, 10], ALL),
    "ttl": ([2, 3, 4, 6, 8], LEAD),
    "batch": ([1, 2, 3, 4], LEAD),
    "noise": ([0.0, 0.25, 0.5, 1.0], LEAD),
    "jobnoise": ([0.0, 0.25, 0.5, 1.0], LEAD),
    # Cells with eight UAVs or the 60 s deadline are already in the fleet and ttl sweeps.
    "grid": ([(f, d) for f in (4, 6, 10) for d in (2, 3, 6, 8)], ["r+map2", "greedy"]),
    "coef": ([(a, g) for a in (0.0, 0.3, 0.6, 0.9, 1.2) for g in (0.0, 1.0, 2.0, 3.0, 4.0)], ["r+map2"]),
    "hist": ([3, 7, 14], ["r+map2", "point", "greedy"]),
}
KEEP = (
    "part session seed method fleet batch ttl admitted delivered oracle zero alone one all partial "
    "booked grants lost absent blocked migrations shortened decisions checked calls energy_j delay "
    "policy_s max_s by15 by30 by45 by60 by90 by120"
).split()
light0 = df.light
guided0 = df.guided


def lifetime(v, ttl):
    assert v == 12 and ttl in (1, 2, 3, 4, 6, 8, 12)
    execution.MAX_AGE = ttl


def noisy(sigma, shared=False):
    """Multiply each true stage time by a mean-one lognormal factor. Estimates keep the day-one history.

    With shared, one factor scales every stage of a workflow, so the error does not average out over stages.
    """

    def light(part, session, seed, v, count, source):
        table = jobs.profiles(jobs.split(part))
        rng = random.Random(seedof(seed, session, v, "workflow-noise" if shared else "runtime-noise"))
        out = []
        for j in light0(part, session, seed, v, count, source):
            ix, layers = j.ref
            history, truth, warm = zip(*(table[i] for i in ix))
            assert tuple(history) == j.pred
            if shared:
                factor = rng.lognormvariate(-0.5 * sigma * sigma, sigma)
                truth = tuple(y * factor for y in truth)
            else:
                truth = tuple(y * rng.lognormvariate(-0.5 * sigma * sigma, sigma) for y in truth)
            out.append(jobs.Job(j.ref, layers, history, truth, j.cold))
        return out

    return light


def refine(c, x, flags, *, alpha, gamma):
    """trial.refine with the continuation weight and the arrival weight exposed."""
    y = policy.safe.preview(c, c.guard.project(c.q + STEP * x))
    now, fut = trial.matrices(c, y)
    revenue = now * c.price
    fee = 0.0125 * norms(y - c.q).sum(1) / STEP
    if c.left < 2:
        return trial.best(revenue) - fee
    ix = np.arange(len(y))[:, None]
    p1 = np.zeros((len(y), len(c.p)))
    us, vs = map(np.asarray, zip(*(trial.match(m, maximize=True) for m in revenue)))
    p1[ix, vs] = now[ix, us, vs]
    rem = c.price + (c.next_price - c.price) * p1
    post = rem[:, None, :]
    loc, live, _, _ = c.st
    d2 = (
        trial.cdist(y.reshape(-1, 2), loc.reshape(-1, 2), "sqeuclidean").reshape(
            len(y), c.f, len(c.p), -1
        )
        / c.c.radius**2
    )
    transition = ((d2 <= 1) & (c.life >= 2)).mean(-1)
    nearby = (fut + transition) * 0.5
    val = revenue[ix, us, vs].sum(1) + alpha * trial.best(nearby * post)
    if "map2" in flags:
        val += gamma * trial.arrival_value(c, y)
    return val - fee


def history(days):
    """Worker initializer: keep only the most recent training days before any history is cached."""
    if days is None:
        return
    full = sim.sessions

    def sessions(part):
        names = full(part)
        if part != "train":
            return names
        keep = sorted({s.split("_")[0] for s in names})[-days:]
        return [s for s in names if s.split("_")[0] in keep]

    sim.sessions = sessions
    assert len({s.split("_")[0] for s in sim.sessions("train")}) == days


def replay(task):
    kind, value, p, s, k, m = task
    cfg = dict(BASE)
    alpha = gamma = None
    if kind == "grid":
        cfg["fleet"], cfg["ttl"] = value
    elif kind == "coef":
        alpha, gamma = value
    elif kind != "hist":
        cfg[kind] = value
    tag = "hist" if kind == "hist" else kind
    with ExitStack() as stack:
        stack.enter_context(patch.object(run, "configure", lifetime))
        stack.enter_context(patch.object(external, "configure", lifetime))
        if cfg["noise"] > 0:
            stack.enter_context(patch.object(df, "light", noisy(cfg["noise"])))
        if cfg["jobnoise"] > 0:
            stack.enter_context(patch.object(df, "light", noisy(cfg["jobnoise"], shared=True)))
        if alpha is not None:
            stack.enter_context(patch.object(trial, "refine", partial(refine, alpha=alpha, gamma=gamma)))
            stack.enter_context(
                patch.object(
                    df, "guided", lambda c, x, draw, flags, lane, beta: guided0(c, x, draw, flags, lane, alpha)
                )
            )
        run.bounds.cache_clear()
        row = row_for((tag, 12, cfg["ttl"], cfg["fleet"], cfg["batch"], 1.5, 180, p, s, k, m))
        run.bounds.cache_clear()
    execution.MAX_AGE = 4
    assert row["ttl"] == 15 * cfg["ttl"] and row["fleet"] == cfg["fleet"] and row["batch"] == cfg["batch"]
    out = {"kind": kind, "value": "|".join(map(str, value)) if isinstance(value, tuple) else str(value)}
    out.update({c: row[c] for c in KEEP})
    out["ttl"] = cfg["ttl"]
    out["method"] = m
    return out


def work(path, kind, workers, seeds, values=None):
    values0, methods = SWEEPS[kind]
    values = values0 if values is None else [v for v in values0 if str(v) in values]
    done = set()
    if path.exists():
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["kind"], r["value"], r["part"], r["session"], int(r["seed"]), r["method"]))
    fields = ["kind", "value", *KEEP]
    for value in values:
        text = "|".join(map(str, value)) if isinstance(value, tuple) else str(value)
        tasks = [
            (kind, value, p, s, k, m)
            for p in MAIN
            for s in sim.sessions(p)
            for k in range(PANELS[p], PANELS[p] + seeds)
            for m in methods
            if (kind, text, p, s, k, m) not in done
        ]
        random.Random(171246).shuffle(tasks)
        print(kind, text, len(tasks), "replays", workers, "workers", flush=True)
        if not tasks:
            continue
        start = time.time()
        new = not path.exists()
        init = dict(initializer=history, initargs=(value,)) if kind == "hist" else {}
        with path.open("a", newline="") as f, ProcessPoolExecutor(workers, **init) as pool:
            writer = csv.DictWriter(f, fieldnames=fields)
            if new:
                writer.writeheader()
            for i, row in enumerate(pool.map(replay, tasks, chunksize=4), 1):
                writer.writerow(row)
                if i % 400 == 0 or i == len(tasks):
                    f.flush()
                    if i % 4000 == 0 or i == len(tasks):
                        print(" ", i, len(tasks), round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kinds", nargs="+", choices=list(SWEEPS))
    parser.add_argument("--workers", type=int, default=max(1, min(28, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--values", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "sweeps_raw.csv")
    opt = parser.parse_args()
    for kind in opt.kinds:
        work(opt.out, kind, opt.workers, opt.seeds, opt.values)
