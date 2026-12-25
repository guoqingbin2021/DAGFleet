"""Choose the two score weights without touching any test panel.

Only the May training sessions are used. They are split by date:
  library days    May 1-14   the history DAGFleet retrieves neighbours and the arrival map from
  selection days  May 15-21  replayed as a held-out panel named "holdout"

The 5 x 5 grid of sweeps.py (alpha x gamma, method r+map2) and Greedy are replayed on
the 14 selection sessions with five workload seeds (8101-8105, used nowhere else).
Workflows on the selection days are drawn from the Azure validation owners and the
validation templates (--pool val), which neither the residual table of the controller
(training owners) nor any test panel (test owners) uses. --pool train repeats the
selection on the training owners.

No file of the package is changed. The split is applied to each process before any
history is cached, in the same way as sweeps.history:
  sim.raw("train")   -> the library sessions only
  sim.raw("holdout") -> the selection sessions (taken from the train file)
  jobs.split("holdout") -> the chosen job pool
policy.replay then loads model("") for part "holdout", i.e. the whole (library-only) table,
so trial.persistence() stays aligned with the neighbour indices.

  py -3.13 -B -X utf8 review_holdout.py --check      # default setting against results/replays.csv
  py -3.13 -B -X utf8 review_holdout.py --workers 2  # replay (resumable)
  py -3.13 -B -X utf8 review_holdout.py --report     # tables only
"""

import sweeps
from sweeps import sim, jobs, trial, policy, csv, time, Path, ROOT, ProcessPoolExecutor, KEEP
from sweep_report import daily, paired_weights
import numpy as np
import pandas as pd, argparse, random

PART = "holdout"
SEED0 = 8101
LIBRARY = [f"porto:201405{d:02d}" for d in range(1, 15)]
SELECT = [f"porto:201405{d:02d}" for d in range(15, 22)]
ALPHAS = (0.0, 0.3, 0.6, 0.9, 1.2)
GAMMAS = (0.0, 1.0, 2.0, 3.0, 4.0)
GRID = [(a, g) for a in ALPHAS for g in GAMMAS]
DEFAULT = (0.6, 2.0)
RAW = ROOT.parent / "审稿补实验_原始数据"


def day(s):
    return s.split("_")[0]


def split(pool):
    """Process initializer. Must run before any history is cached."""
    assert sim.raw.__name__ == "raw" and hasattr(sim.raw, "cache_info"), "split applied twice"
    for f in (sim.raw, sim.obs, policy.data, policy.model, trial.persistence, trial.arrivals):
        assert f.cache_info().currsize == 0, f
    full = sim.raw
    names = sorted(full("train"))
    assert sorted({day(s) for s in names}) == sorted(LIBRARY + SELECT) and len(names) == 42
    parts = {
        "train": {s: full("train")[s] for s in names if day(s) in LIBRARY},
        PART: {s: full("train")[s] for s in names if day(s) in SELECT},
    }
    assert len(parts["train"]) == 28 and len(parts[PART]) == 14 and not set(parts["train"]) & set(parts[PART])

    def raw(part):
        return parts[part] if part in parts else full(part)

    sim.raw = raw
    split0 = jobs.split
    jobs.split = lambda part: pool if part == PART else split0(part)
    assert pool in ("train", "val", "test") and jobs.split(PART) == pool and jobs.split("feb") == "test"
    audit()


def audit():
    """Every history the controller reads must come from the library days only."""
    lib = set(LIBRARY)
    assert {day(s) for s in sim.sessions("train")} == lib
    assert {day(s) for s in sim.sessions(PART)} == set(SELECT)
    points, shift, live, dates = policy.data()
    assert set(dates) == lib
    tree, shift1, live1 = policy.model("")
    assert tree.n == len(points) == len(trial.persistence()) and shift1 is not None
    # Arrival map recomputed here from the library sessions alone.
    xy = []
    for s in sim.sessions("train"):
        assert day(s) in lib
        frames = sim.obs("train", s)
        for t in range(1, 60):
            xy += [p for v, p in frames[t].items() if v not in frames[t - 1] and v in frames[t + 1]]
    centers, counts = np.unique(np.round(np.asarray(xy) / 100.0) * 100.0, axis=0, return_counts=True)
    c0, p0 = trial.arrivals()
    assert np.array_equal(c0, centers) and np.allclose(p0, counts / counts.sum())
    # No selection vehicle segment is in the library.
    ids = {v for s in sim.sessions("train") for f in sim.obs("train", s) for v in f}
    assert not any(v in ids for s in sim.sessions(PART) for f in sim.obs(PART, s) for v in f)
    return len(points), len(centers)


def replay(task):
    value, s, k, m = task
    assert day(s) in SELECT and policy.data.cache_info().currsize == 1
    if m == "greedy":
        row = sweeps.replay(("fleet", 8, PART, s, k, m))
    else:
        row = sweeps.replay(("coef", value, PART, s, k, m))
    row["kind"], row["value"] = "holdout", "|".join(map(str, value)) if value else "greedy"
    assert row["part"] == PART and row["ttl"] == 4 and row["fleet"] == 8 and row["batch"] == 2
    return row


def work(path, workers, pool, seeds):
    split(pool)
    done = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["value"], r["session"], int(r["seed"]), r["method"]))
    tasks = [
        (v, s, k, m)
        for s in sim.sessions(PART)
        for k in range(SEED0, SEED0 + seeds)
        for v, m in [(None, "greedy")] + [(g, "r+map2") for g in GRID]
        if ("|".join(map(str, v)) if v else "greedy", s, k, m) not in done
    ]
    random.Random(171246).shuffle(tasks)
    print(pool, len(tasks), "new replays", workers, "workers", flush=True)
    if not tasks:
        return
    fields = ["kind", "value", *KEEP]
    new = not path.exists()
    start = time.time()
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(
        workers, initializer=split, initargs=(pool,)
    ) as ex:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        for i, row in enumerate(ex.map(replay, tasks, chunksize=2), 1):
            writer.writerow(row)
            if i % 50 == 0 or i == len(tasks):
                f.flush()
            if i % 200 == 0 or i == len(tasks):
                print(" ", i, len(tasks), round(time.time() - start, 1), flush=True)


def check(n):
    """Default setting through the same sweeps.replay path, no split: must equal results/replays.csv."""
    old = pd.read_csv(ROOT / "results/replays.csv")
    old = old[old.part.isin(sweeps.MAIN) & old.method.isin(["r+map2", "greedy"])]
    old = old.sample(n, random_state=20141224).sort_values(["part", "session", "seed", "method"])
    bad = 0
    for r in old.itertuples():
        task = ("coef", DEFAULT, r.part, r.session, r.seed, r.method) if r.method == "r+map2" else (
            "fleet", 8, r.part, r.session, r.seed, r.method)
        row = sweeps.replay(task)
        ok = (row["admitted"], row["delivered"], row["oracle"]) == (r.admitted, r.delivered, r.oracle)
        bad += not ok
        print(r.part, r.session, r.seed, r.method, row["admitted"], row["delivered"], "ok" if ok else "MISMATCH", flush=True)
    print(n - bad, "of", n, "replays equal the archive")
    assert bad == 0


def weights7(index):
    """Circular three-day blocks over the seven selection dates, 10,000 draws (the paper's design on one week)."""
    dates = index.get_level_values("day")
    dd = sorted(dates.unique())
    n = len(dd)
    rng = np.random.default_rng(20140131)
    choices = ((rng.integers(0, n, (10000, 3, 1)) + np.arange(3)) % n).reshape(10000, -1)[:, :n]
    count = np.zeros((10000, n))
    np.add.at(count, (np.arange(10000)[:, None], choices), 1)
    w = np.zeros((10000, len(dates)))
    for j, d in enumerate(dd):
        w[:, dates == d] = count[:, j : j + 1]
    assert np.all(w.sum(axis=1) == len(index))
    return w / len(index)


def name(v):
    return "greedy" if v == "greedy" else "a=%s g=%s" % tuple(format(float(u), "g") for u in v.split("|"))


def select(path, seeds):
    x = pd.read_csv(path, dtype={"value": str}).drop_duplicates(["value", "session", "seed", "method"])
    assert x.groupby("value").size().eq(14 * seeds).all() and x.value.nunique() == 26, x.groupby("value").size()
    assert x.groupby(["session", "seed"])[["admitted", "oracle"]].nunique().eq(1).all().all()
    x["method"] = x.value  # one arm per cell
    d = daily(x)  # rows: (part, day); columns: cells
    assert len(d) == 7 and not d.isna().any().any()
    w = weights7(d.index)
    key = "|".join(map(str, DEFAULT))
    rate = d.mean()
    order = rate.drop("greedy").sort_values(ascending=False)
    best = order.index[0]
    rows = []
    for arm in d.columns:
        out = dict(cell=name(arm), value=arm, rate=rate[arm], replays=int((x.value == arm).sum()), days=len(d))
        out["rank"] = int(list(order.index).index(arm)) + 1 if arm != "greedy" else np.nan
        for tag, ref in (("default", key), ("best", best), ("greedy", "greedy")):
            gap = d[arm] - d[ref]
            lo, hi = np.percentile(w @ gap.values, [2.5, 97.5]) if arm != ref else (0.0, 0.0)
            out.update({f"vs_{tag}": gap.mean(), f"vs_{tag}_lo": lo, f"vs_{tag}_hi": hi})
            if tag == "default":
                out["days_above_default"] = int((gap > 1e-9).sum())
        rows.append(out)
    t = pd.DataFrame(rows)
    pooled = x.groupby("value")[["delivered", "admitted", "oracle"]].sum()
    t["pooled"] = t.value.map(100 * pooled.delivered / pooled.admitted)
    t["bound"] = t.value.map(100 * pooled.oracle / pooled.admitted)
    return t, d, best, key


def main_gap(cells, ref):
    """Main rates of chosen cells against the default, from the archived per-day rates (no new replay)."""
    z = pd.read_csv(ROOT / "results/sweeps.csv", dtype={"value": str})
    days = pd.read_csv(ROOT / "results/sweeps_daily.csv", dtype={"value": str})
    base = days[(days.kind == "fleet") & (days.value == "8") & (days.arm == "r+map2")]
    cols = {ref: base.set_index(["part", "day"]).rate}
    for c in cells:
        if c != ref:
            cols[c] = days[(days.kind == "coef") & (days.value == c)].set_index(["part", "day"]).rate
    d = pd.DataFrame(cols)
    assert len(d) == 140 and not d.isna().any().any()
    w = paired_weights(d.index)
    rows = []
    for c in d.columns:
        gap = d[c] - d[ref]
        lo, hi = np.percentile(w @ gap.values, [2.5, 97.5]) if c != ref else (0.0, 0.0)
        archived = z[(z.kind == "coef") & (z.value == c)].rate.iloc[0]
        assert abs(archived - d[c].mean()) < 1e-5, (c, archived, d[c].mean())
        rows.append(dict(cell=name(c), value=c, main_rate=d[c].mean(), main_vs_default=gap.mean(), lo=lo, hi=hi,
                         days_above_default=int((gap > 1e-9).sum()), days=len(gap)))
    coef = z[z.kind == "coef"].sort_values("rate", ascending=False).reset_index(drop=True)
    for r in rows:
        r["main_rank"] = int(coef.index[coef.value == r["value"]][0]) + 1
    return pd.DataFrame(rows), coef


def report(path, pool, seeds, out):
    t, d, best, key = select(path, seeds)
    pd.set_option("display.width", 250)
    grid = t[t.value != "greedy"].copy()
    grid[["a", "g"]] = grid.value.str.split("|", expand=True).astype(float)
    print("\nSelection days May 15-21, job pool", pool, "- delivery rate (%), rows alpha, columns gamma")
    print(grid.pivot(index="a", columns="g", values="rate").round(2).to_string())
    print("\nrank on the selection days")
    print(t.sort_values("rate", ascending=False).round(3).drop(columns=["value"]).to_string(index=False))
    top = [best] + [v for v in grid.sort_values("rate", ascending=False).value[1:3]]
    m, coef = main_gap(list(dict.fromkeys([key, *top])), key)
    print("\nMain test set, archived sweeps (kind coef): chosen cells against the default")
    print(m.round(3).to_string(index=False))
    print("best Main cell in the archive:", name(coef.value[0]), round(coef.rate[0], 3))
    t = t.merge(pd.read_csv(ROOT / "results/sweeps.csv", dtype={"value": str}).query("kind == 'coef'")[["value", "rate"]]
                .rename(columns={"rate": "main_rate"}), on="value", how="left")
    t.insert(0, "pool", pool)
    t.to_csv(out, index=False, float_format="%.6f")
    d.round(6).to_csv(out.with_name(out.stem + "_daily.csv"))
    print("\nwrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--pool", choices=["val", "train", "test"], default="val")
    parser.add_argument("--check", type=int, nargs="?", const=24, default=0)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--audit", action="store_true")
    a = parser.parse_args()
    tag = "review_holdout" + ("" if a.pool == "val" else "_" + a.pool)
    raw = RAW / (tag + "_raw.csv")
    if a.check:
        check(a.check)
    elif a.audit:
        split(a.pool)
        print("library observations, arrival cells:", audit(), "sessions", len(sim.sessions("train")), len(sim.sessions(PART)))
    else:
        if not a.report:
            work(raw, a.workers, a.pool, a.seeds)
        report(raw, a.pool, a.seeds, ROOT / "results" / (tag + ".csv"))
