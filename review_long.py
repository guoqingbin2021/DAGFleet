"""Longer workflows: raise the historical path limit of the workload filter.

dagfleet.light repeats a draw while the day-one estimate of the path length
tau_a + m tau_b + tau_c exceeds 15 s. Here the same random stream is used with
the limit set to 15 (the archived workload), 30 or 45 s, at the 60 s deadline
and at the 120 s deadline. Everything else follows sweeps.py: inputs, flight
checks, endpoint checks, counting and the hindsight bound, which reads the same
patched draws. No existing file is changed and no controller is retuned.

  py -3.13 -B -X utf8 review_long.py check          compare 15 s / 60 s with results/replays.csv
  py -3.13 -B -X utf8 review_long.py run --workers 3
  py -3.13 -B -X utf8 review_long.py report
"""

from external import row_for, ROOT, trial, sim, df, patch, ExitStack, ProcessPoolExecutor, csv, time, Path
import external, run
from experiment import PANELS
from sweeps import lifetime, MAIN
from simulator import execution, jobs
import random, argparse

RAW = ROOT.parent / "审稿补实验_原始数据" / "review_long_raw.csv"
METHODS = ["r+map2", "flat", "greedy", "weighted_kmeans"]
# (historical path limit in seconds, deadline in slots). The last cell is a reference for the 120 s rows.
CELLS = [(15, 4), (30, 4), (45, 4), (30, 8), (45, 8), (15, 8)]
KEEP = (
    "part session seed method fleet batch ttl admitted delivered oracle zero alone one all partial "
    "booked grants lost absent blocked migrations shortened decisions checked calls energy_j delay "
    "policy_s max_s by15 by30 by45 by60 by90 by120 pair_hash"
).split()
FIELDS = ["limit", "deadline", *KEEP]


def limited(limit):
    """dagfleet.light with the 15 s threshold replaced by limit; same stream, same rejection rule."""

    def light(part, session, seed, v, count, source):
        pool = jobs.split(part)
        rng = jobs.random.Random(jobs.seedof(seed, session, v, "bundle10"))
        ar = jobs.profiles(pool)
        L = jobs.templates(pool)
        group = []
        while len(group) < count:
            ix = tuple(rng.randrange(len(ar)) for _ in range(3))
            history, truth, warm = zip(*(ar[i] for i in ix))
            layers = rng.choice(rng.choice(L))
            if history[0] + history[1] * len(layers) + history[2] > limit:
                continue
            group.append(jobs.Job((ix, layers), layers, history, truth, 3 - sum(warm)))
        return group

    return light


def replay(task):
    limit, ttl, p, s, k, m = task
    tag = m
    with ExitStack() as stack:
        stack.enter_context(patch.object(run, "configure", lifetime))
        stack.enter_context(patch.object(external, "configure", lifetime))
        stack.enter_context(patch.object(df, "light", limited(float(limit))))
        if m == "flat":
            # The "No layer order" ablation of experiment.py.
            tag = "r+map2"
            fun = trial.bounded.corrected
            stack.enter_context(
                patch.object(
                    trial.bounded,
                    "corrected",
                    lambda j, mode: fun(j, "flat" if mode == "path" else mode),
                )
            )
        run.bounds.cache_clear()
        row = row_for(("long", 12, ttl, 8, 2, 1.5, 180, p, s, k, tag))
        run.bounds.cache_clear()
    execution.MAX_AGE = 4
    assert row["ttl"] == 15 * ttl and row["fleet"] == 8 and row["batch"] == 2
    out = {"limit": limit, "deadline": 15 * ttl}
    out.update({c: row[c] for c in KEEP})
    out["ttl"] = ttl
    out["method"] = m
    return out


def inputs():
    return [(p, s, k) for p in MAIN for s in sim.sessions(p) for k in range(PANELS[p], PANELS[p] + 5)]


def check(count, workers):
    """Default setting against the archived per-replay counts."""
    import pandas as pd

    a = pd.read_csv(ROOT / "results/replays.csv", float_precision="round_trip")
    a = a.set_index(["part", "session", "seed", "method"])
    pick = inputs()
    random.Random(7).shuffle(pick)
    tasks = [(15, 4, p, s, k, m) for p, s, k in pick[:count] for m in METHODS]
    bad = 0
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(replay, tasks, chunksize=2):
            b = a.loc[(r["part"], r["session"], r["seed"], r["method"])]
            same = all(r[c] == b[c] for c in ("admitted", "delivered", "oracle", "zero", "alone", "pair_hash"))
            bad += not same
            if not same:
                print("MISMATCH", r["part"], r["session"], r["seed"], r["method"], r["admitted"], r["delivered"], b.admitted, b.delivered)
    print(len(tasks), "replays compared with results/replays.csv,", bad, "mismatches", flush=True)
    assert bad == 0


def work(path, workers, cells):
    path.parent.mkdir(exist_ok=True, parents=True)
    done = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((int(r["limit"]), int(r["ttl"]), r["part"], r["session"], int(r["seed"]), r["method"]))
    for limit, ttl in cells:
        tasks = [(limit, ttl, p, s, k, m) for p, s, k in inputs() for m in METHODS]
        assert len(tasks) == 1400 * len(METHODS)
        tasks = [t for t in tasks if t not in done]
        random.Random(171246).shuffle(tasks)
        print("limit", limit, "deadline", 15 * ttl, len(tasks), "replays", workers, "workers", flush=True)
        if not tasks:
            continue
        start = time.time()
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(workers) as pool:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            for i, row in enumerate(pool.map(replay, tasks, chunksize=4), 1):
                writer.writerow(row)
                if i % 200 == 0 or i == len(tasks):
                    f.flush()
                    if i % 1000 == 0 or i == len(tasks):
                        print(" ", i, len(tasks), round(time.time() - start, 1), flush=True)


def workload(limits):
    """Every submitted workflow of the Main inputs, as report.workflow_summary counts them."""
    import pandas as pd

    rows = []
    for limit in limits:
        light = limited(float(limit))
        detail = []
        for p in MAIN:
            for s in sim.sessions(p):
                fr = sim.obs(p, s)
                for v in set().union(*(set(a) for a in fr[:60])):
                    for k in range(PANELS[p], PANELS[p] + 5):
                        for job in light(p, s, k, v, 2, "layer"):
                            hist = job.pred[0] + job.pred[1] * job.depth + job.pred[2]
                            assert hist <= limit + 1e-7
                            extra = sum((u + 15) // 16 - 1 for u in job.layers)
                            detail.append((p, job.depth, extra, job.length, hist))
        q = pd.DataFrame(detail, columns=["part", "depth", "extra", "length", "hist"])
        g = q.groupby("part")
        by = lambda col: float(g[col].mean().mean())  # equal weight per panel
        q["waves"] = q.extra.gt(0)
        for c in (15, 30, 45, 60, 120):
            q["over" + str(c)] = q.length.gt(c)
        g = q.groupby("part")
        rows.append(
            dict(
                limit=limit,
                jobs=len(q),
                mean_history_path_s=by("hist"),
                mean_actual_s=by("length"),
                median_actual_s=float(q.length.median()),
                mean_depth=by("depth"),
                share_extra_waves=100 * by("waves"),
                share_over15=100 * by("over15"),
                share_over30=100 * by("over30"),
                share_over45=100 * by("over45"),
                share_over60=100 * by("over60"),
                share_over120=100 * by("over120"),
                pooled_mean_actual_s=float(q.length.mean()),
                pooled_share_over15=100 * float(q.over15.mean()),
                pooled_share_extra_waves=100 * float(q.waves.mean()),
            )
        )
    return pd.DataFrame(rows)


def report(path, out):
    import pandas as pd
    from sweep_report import daily, table

    x = pd.read_csv(path, float_precision="round_trip")
    x = x.drop_duplicates(["limit", "deadline", "part", "session", "seed", "method"])
    key = ["limit", "part", "session", "seed"]
    # One job draw per limit, shared by the four methods and both deadlines.
    assert x.groupby(key)[["admitted", "pair_hash"]].nunique().eq(1).all().all()
    assert x.groupby([*key, "deadline"])[["oracle", "zero", "alone"]].nunique().eq(1).all().all()
    a = pd.read_csv(ROOT / "results/replays.csv", float_precision="round_trip")
    a = a[(a.part != "jan") & a.method.isin(METHODS)]
    base = x[(x.limit == 15) & (x.deadline == 60)]
    if len(base):
        m = base.merge(a, on=["part", "session", "seed", "method"], suffixes=("", "_a"))
        assert len(m) == len(base)
        same = (m.admitted == m.admitted_a) & (m.delivered == m.delivered_a) & (m.oracle == m.oracle_a) & (m.pair_hash == m.pair_hash_a)
        print("limit 15, 60 s:", len(m), "replays compared with the archive,", int((~same).sum()), "mismatches")
        assert same.all()
    rows = []
    for (limit, deadline), c in x.groupby(["limit", "deadline"]):
        if not c.groupby("method").size().eq(1400).all() or c.method.nunique() != len(METHODS):
            print("incomplete cell", limit, deadline, c.groupby("method").size().to_dict())
            continue
        d = daily(c)
        t = table(d).set_index("method")
        g = table(d, ref="greedy").set_index("method")
        f = table(d, ref="flat").set_index("method")
        grp = c.groupby("method")
        for m in METHODS:
            rows.append(
                dict(
                    limit=limit,
                    deadline=deadline,
                    method=m,
                    replays=int(grp.size()[m]),
                    rate=t.rate[m],
                    dagfleet_minus=t.gap[m],
                    lo=t.lo[m],
                    hi=t.hi[m],
                    win=t.win[m],
                    days=t.days[m],
                    minus_greedy=-g.gap[m],
                    minus_greedy_lo=-g.hi[m],
                    minus_greedy_hi=-g.lo[m],
                    minus_flat=-f.gap[m],
                    minus_flat_lo=-f.hi[m],
                    minus_flat_hi=-f.lo[m],
                    bound=100 * grp.oracle.sum()[m] / grp.admitted.sum()[m],
                    alone=100 * grp.alone.sum()[m] / grp.admitted.sum()[m],
                    partial=100 * grp.partial.sum()[m] / grp.admitted.sum()[m],
                    ms=1000 * grp.policy_s.sum()[m] / grp.checked.sum()[m],
                )
            )
    z = pd.DataFrame(rows)
    z.to_csv(out / "review_long.csv", index=False, float_format="%.9f")
    w = workload(sorted(x.limit.unique()))
    w.to_csv(out / "review_long_workload.csv", index=False, float_format="%.9f")
    pd.set_option("display.width", 250)
    print(z.round(3).to_string(index=False))
    print(w.round(3).T.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "run", "report"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--cells", nargs="*", default=None, help="limit:slots, for example 30:4")
    parser.add_argument("--out", type=Path, default=RAW)
    opt = parser.parse_args()
    if opt.mode == "check":
        check(opt.count, opt.workers)
    elif opt.mode == "run":
        cells = CELLS if opt.cells is None else [tuple(map(int, c.split(":"))) for c in opt.cells]
        work(opt.out, opt.workers, cells)
    else:
        report(opt.out, ROOT / "results")
