"""Radio range sweep on the 1,400 Main inputs (reviewer check: is the 180 m range decisive?).

The range R changes; every other setting keeps its default and no DAGFleet constant
is retuned (neighbour scales, score weights, candidate budget). The separation limit
d_min (physics.DIST = 180 m) is a separate constant and is not touched.

What R reaches, all through the `radius` argument of execution.run (Case.radius):
  footprint test before a link            fleet.engine.Context.eligible
  endpoint test after the move            simulator.execution.run
  association and every score             field / classic / policy.matrices / trial.refine
  link rate of a granted pair             radio.bps(actual distance), so far links are slower
The hindsight bound of run.bounds does not use R (it counts presence only) and stays valid.

Only one check is relaxed, and only for R > 180 m: the two asserts that the rate at
the footprint edge is at least 8 Mb/s (run80.run_item and run.run_one). For those R
the two functions below are used; they are copies with that single assert replaced by
an equality check on the reported edge rate. For R <= 180 m the archived code path
(external.row_for -> run.run_one) runs unchanged.

Usage (from the package root):
  py -3.13 -B -X utf8 review_radius.py --check 20          sanity check against results/replays.csv
  py -3.13 -B -X utf8 review_radius.py --workers 3         full run, resumable
  py -3.13 -B -X utf8 review_radius.py --report            summary table -> results/review_radius.csv
"""

from external import row_for, ROOT, trial, sim, df, patch, ExitStack, ProcessPoolExecutor, csv, time, Path
import external, run
from run import policy, radio, Counter, simple
from experiment import PANELS
from system_model import physics
import random, argparse

MAIN = ["feb", "mar", "apr", "fresh", "blind"]
RADII = [120, 150, 180, 240, 300]
METHODS = ["r+map2", "greedy", "weighted_kmeans", "point"]
DIRECT = ["greedy", "weighted_kmeans"]
RAW = ROOT.parent / "审稿补实验_原始数据" / "review_radius_raw.csv"
OUT = ROOT / "results" / "review_radius.csv"
KEEP = (
    "part session seed method fleet batch ttl radius edge_mbps admitted delivered oracle zero alone one all "
    "partial waiting inrange booked grants lost absent blocked attempts migrations tx_s shortened decisions "
    "checked calls energy_j delay policy_s max_s min_sep max_vz by15 by30 by45 by60"
).split()


def run_item_far(arg):
    """run80.run_item without the 8 Mb/s floor on the edge rate."""
    panel, part, s, k, n, f, band, radius, method = arg
    with patch.object(radio, "B", band * 1.0e6):
        edge = radio.bps(radius) * 1.0e-6
    with patch.object(df, "FAST", float(radius)):
        row = trial.one((panel, part, s, k, True, n, f, band, method))
    assert row["radius"] == radius and row["fleet"] == f and row["batch"] == n and row["band"] == band
    assert row["admitted"] > 0
    row.update(edge_mbps=edge, total_mhz=f * band)
    return row


def run_one_far(task):
    """run.run_one with the 8 Mb/s floor on the edge rate replaced by an equality check."""
    scenario, v, ttl, f, n, bw, radius, part, s, k, m = task
    assert radius > 180 and m in METHODS
    run.configure(v, ttl)
    if m in ("greedy", "weighted_kmeans"):
        kwargs = dict(fleet=f, batch=n, radius=float(radius))
        log = []
        with ExitStack() as stack:
            stack.enter_context(df.aligned())
            stack.enter_context(patch.object(df.jobs, "batch", df.light))
            stack.enter_context(patch.object(radio, "B", bw * 1.0e6))
            row, _ = policy.replay(part, s, k, base=m, audit=log, **kwargs)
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
        row = run_item_far((part, part, s, k, n, f, bw, radius, m))
    N, zero, alone, upper = run.bounds(part, s, k, n, ttl, 1.0, bw)
    assert row["admitted"] == N and 0 <= row["delivered"] <= upper <= alone <= N - zero
    assert (
        row["timeout"] == 0
        and row["max_vz"] <= 3.000001
        and row["min_sep"] >= 179.999999
        and row["min_margin"] >= -1e-6
    )
    with patch.object(radio, "B", bw * 1.0e6):
        assert abs(row["edge_mbps"] - radio.bps(radius) * 1e-6) < 1e-9  # relaxed: was >= 8
    assert row["active"] == row["decisions"] and row["off"] == 0
    assert row["by" + str(15 * ttl)] == row["delivered"]
    row.update(scenario=scenario, speed=v, ttl=ttl * 15, zero=zero, alone=alone, oracle=upper)
    return row


def replay(task):
    r, p, s, k, m = task
    assert physics.DIST == 180.0 and df.FAST == 180.0
    full = ("radius", 12, 4, 8, 2, 1.5, r, p, s, k, m)
    if r <= 180:
        row = row_for(full)
    else:
        with patch.object(external, "run_one", run_one_far):
            row = row_for(full)
    assert physics.DIST == 180.0 and df.FAST == 180.0
    assert row["radius"] == r and row["fleet"] == 8 and row["batch"] == 2 and row["ttl"] == 60
    assert row["method"] == m and row["min_sep"] >= 179.999999
    return {c: row[c] for c in KEEP}


def inputs():
    return [(p, s, k) for p in MAIN for s in sim.sessions(p) for k in range(PANELS[p], PANELS[p] + 5)]


def check(count):
    """Default range: the first replays must equal the archived admitted and delivered counts."""
    import pandas as pd

    a = pd.read_csv(ROOT / "results" / "replays.csv")
    a = a[a.method.isin(METHODS)].set_index(["part", "session", "seed", "method"])
    pool = inputs()
    random.Random(7).shuffle(pool)
    n = 0
    for p, s, k in pool[:count]:
        for m in METHODS:
            row = replay((180, p, s, k, m))
            ref = a.loc[(p, s, k, m)]
            assert (row["admitted"], row["delivered"], row["oracle"]) == (ref.admitted, ref.delivered, ref.oracle), (p, s, k, m)
            n += 1
    print("check passed:", n, "replays equal results/replays.csv (admitted, delivered, bound)")


def work(path, workers, radii):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((int(float(r["radius"])), r["part"], r["session"], int(r["seed"]), r["method"]))
    for r in radii:
        tasks = [(r, p, s, k, m) for p, s, k in inputs() for m in METHODS if (r, p, s, k, m) not in done]
        random.Random(171246).shuffle(tasks)
        print("radius", r, len(tasks), "replays", workers, "workers", flush=True)
        if not tasks:
            continue
        start = time.time()
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(workers) as pool:
            writer = csv.DictWriter(f, fieldnames=KEEP)
            if new:
                writer.writeheader()
            for i, row in enumerate(pool.map(replay, tasks, chunksize=4), 1):
                writer.writerow(row)
                if i % 100 == 0 or i == len(tasks):
                    f.flush()
                    if i % 1000 == 0 or i == len(tasks):
                        print(" ", i, len(tasks), round(time.time() - start, 1), flush=True)


def report(path, out):
    """Rates, paired leads of DAGFleet and 95% intervals, with the aggregation of sweep_report.py."""
    import pandas as pd
    from sweep_report import daily, table

    raw = pd.read_csv(path)
    raw["radius"] = raw.radius.astype(int)
    raw = raw.drop_duplicates(["radius", "part", "session", "seed", "method"])
    key = ["part", "session", "seed", "method"]
    a = pd.read_csv(ROOT / "results" / "replays.csv")
    a = a[a.method.isin(METHODS) & a.part.isin(MAIN)].set_index(key).sort_index()
    rows = []
    for r, x in raw.groupby("radius"):
        assert x.groupby("method").size().eq(1400).all() and set(x.method) == set(METHODS), r
        assert x.groupby(["part", "session", "seed"])[["admitted", "oracle"]].nunique().eq(1).all().all()
        assert x.delivered.le(x.oracle).all() and x.min_sep.min() >= 179.999999 and x.max_vz.max() <= 3.000001
        if r == 180:
            b = x.set_index(key).sort_index()
            for c in ("admitted", "delivered", "oracle", "grants", "lost", "booked"):
                assert (b[c] == a[c]).all(), c
            print("R = 180 m equals results/replays.csv on", len(b), "replays (admitted, delivered, bound, grants, lost, booked)")
        t = table(daily(x))
        g = x.groupby("method")
        t.insert(0, "edge_mbps", x.edge_mbps.iloc[0])
        t.insert(0, "radius", r)
        best = max(DIRECT, key=lambda m: float(t.loc[t.method == m, "rate"].iloc[0]))
        t["best_direct"] = (t.method == best).astype(int)
        t["replays"] = t.method.map(g.size())
        t["bound"] = t.method.map(100 * g.oracle.sum() / g.admitted.sum())
        t["inrange_share"] = t.method.map(100 * g.inrange.sum() / g.waiting.sum())
        t["grants"] = t.method.map(g.grants.mean())
        t["lost"] = t.method.map(g.lost.mean())
        t["absent"] = t.method.map(g.absent.mean())
        t["blocked"] = t.method.map(g.blocked.mean())
        t["tx_s_per_attempt"] = t.method.map(g.tx_s.sum() / g.attempts.sum())
        t["min_sep"] = t.method.map(g.min_sep.min())
        rows.append(t)
    z = pd.concat(rows, ignore_index=True)
    z.to_csv(out, index=False, float_format="%.9f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(z.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--radii", type=int, nargs="*", default=RADII)
    parser.add_argument("--check", type=int, default=0)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    opt = parser.parse_args()
    if opt.check:
        check(opt.check)
    elif opt.report:
        report(opt.raw, opt.out)
    else:
        work(opt.raw, opt.workers, opt.radii)
