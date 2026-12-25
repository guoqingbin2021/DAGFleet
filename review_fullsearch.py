"""Search baselines given DAGFleet's full score.

In experiment.py and optimizers.py, PSO, GA and LRA-CMA-ES spend 64 evaluations
per decision on policy.score (matching value less travel cost). Here the same
three searches spend the same 64 evaluations on the score DAGFleet ranks with,
trial.refine (matching value, continuation, arrivals, less travel cost).

How: the replay is the unchanged DAGFleet replay (external.row_for with method
r+map2, i.e. trial.one). The only patch is dagfleet.guided, the function that
writes DAGFleet's history-guided candidates. It is replaced by a function that
lets the search propose the 64 candidates. At that point trial.prepare has
already filled the context (c.price, c.next_price, c.st, c.life with
c.neighbors = 32, as for DAGFleet), and policy.score is already bound to
trial.refine(c, x, {"r", "map2"}), so every candidate of the search is scored
by the unchanged ranking function. The 64 evaluated candidates are returned,
policy.replay takes their argmax, and execution, flight checks, association and
counting are those of DAGFleet. The values computed during the search are
handed back to the final argmax instead of being computed a second time, so a
decision costs exactly 64 evaluations.

Arms *_full use the DAGFleet context (32 neighbours). Arms *_full96 change one
more thing: policy.K stays at 96, the neighbour count the search baselines use
in the paper, for the scenario set, the continuation forecast and association.

The archived LRA-CMA-ES rows (results/optimizers.csv) were produced with
Python 3.10 and numpy 1.23.5. Under another numpy build the unmodified
optimizers.py gives different LRA-CMA-ES counts on the same inputs, while every
other arm is identical. The arm "lra" therefore reruns the unmodified
optimizers.row_for here, so that LRA-CMA-ES with either score is compared on one
interpreter. The archived rows are reported next to it as lra_archive.

  py -3.13 -B -X utf8 review_fullsearch.py check
  py -3.13 -B -X utf8 review_fullsearch.py run --workers 3
  py -3.13 -B -X utf8 review_fullsearch.py report
"""

from external import row_for, ROOT, trial, policy, sim, df, patch, ExitStack, ProcessPoolExecutor, csv, time, Path
import optimizers
from experiment import PANELS
from system_model import classic
from copy import copy
import numpy as np
import random, argparse

MAIN = ["feb", "mar", "apr", "fresh", "blind"]
RAW = ROOT.parent / "审稿补实验_原始数据" / "review_fullsearch_raw.csv"
SEARCHES = ["pso", "ga", "lra"]
FULL = [m + "_full" for m in SEARCHES]
FULL96 = [m + "_full96" for m in SEARCHES]
BUDGET = 64
KEEP = (
    "part session seed method fleet batch ttl admitted delivered oracle zero alone one all partial "
    "booked grants lost absent blocked migrations shortened decisions checked calls energy_j delay "
    "policy_s max_s by15 by30 by45 by60 by90 by120 pair_hash"
).split()
refine0 = trial.refine
replay0 = policy.replay


def cached(c, x, flags):
    """trial.refine; values already computed for exactly this candidate array are returned as they are."""
    memo = getattr(c, "searched", None)
    if memo is not None and x is memo[0]:
        return memo[1]
    return refine0(c, x, flags)


def proposer(m):
    """Replacement for dagfleet.guided: the search proposes and scores the 64 candidates."""

    def guided(c, x, draw, flags, lane, beta):
        assert x.shape == (BUDGET, c.f, 2) and c.neighbors == policy.K and hasattr(c, "life")
        xs, vs = [], []

        def full(z):
            z = np.asarray(z, dtype=float).reshape(-1, c.f, 2)
            v = np.asarray(policy.score(c, z), dtype=float)
            xs.append(z.copy())
            vs.append(v.copy())
            return v

        if m == "lra":
            best = optimizers.solver("lra").solve(lambda z: -full(z), 2 * c.f, BUDGET, draw).reshape(c.f, 2)
        else:
            z = copy(c)
            z.scores = lambda cand, info: full(cand)
            best = classic.build(m, BUDGET, "volume")(z, draw)
        X, V = np.concatenate(xs), np.concatenate(vs)
        assert X.shape == (BUDGET, c.f, 2) and V.shape == (BUDGET,)
        assert np.array_equal(X[V.argmax()], best)
        c.searched = (X, V)
        return X

    return guided


def wide(*args, **kw):
    with patch.object(policy, "K", 96):
        return replay0(*args, **kw)


def replay(task):
    p, s, k, m = task
    case = ("ttl60", 12, 4, 8, 2, 1.5, 180, p, s, k)
    if m == "lra":
        row = optimizers.row_for((*case, m))
    elif "_full" not in m:
        row = row_for((*case, m))
    else:
        with ExitStack() as stack:
            stack.enter_context(patch.object(df, "guided", proposer(m.split("_")[0])))
            stack.enter_context(patch.object(trial, "refine", cached))
            if m.endswith("96"):
                stack.enter_context(patch.object(policy, "replay", wide))
            row = row_for((*case, "r+map2"))
        assert row["calls"] == BUDGET * row["decisions"]
    assert row["by60"] == row["delivered"] and row["ttl"] == 60
    out = {c: row[c] for c in KEEP}
    out["method"] = m
    return out


def archive():
    import pandas as pd

    a = pd.read_csv(ROOT / "results/replays.csv")
    b = pd.read_csv(ROOT / "results/optimizers.csv")
    x = pd.concat([a[a.method.isin(["r+map2", "greedy", "pso", "ga"])], b[b.method == "lra"]], ignore_index=True)
    return x[x.part.isin(MAIN)].reset_index(drop=True)


def inputs():
    return [(p, s, k) for p in MAIN for s in sim.sessions(p) for k in range(PANELS[p], PANELS[p] + 5)]


def check(workers, count):
    """Unmodified arms through this script against the archived per-replay counts."""
    old = archive().set_index(["part", "session", "seed", "method"])
    pick = random.Random(20261224).sample(inputs(), count)
    tasks = [(*i, m) for i in pick for m in ["r+map2", "greedy", *SEARCHES]]
    bad = {}
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(replay, tasks, chunksize=2):
            ref = old.loc[(row["part"], row["session"], row["seed"], row["method"])]
            same = all(row[c] == ref[c] for c in ["admitted", "delivered", "pair_hash", "oracle", "calls"])
            bad[row["method"]] = bad.get(row["method"], 0) + (not same)
            assert row["admitted"] == ref["admitted"] and row["pair_hash"] == ref["pair_hash"]
            if not same:
                print("MISMATCH", row["part"], row["session"], row["seed"], row["method"], row["delivered"], ref["delivered"])
    print(count, "inputs per method; mismatching replays:", bad, flush=True)
    # LRA-CMA-ES depends on the numpy build (see the module text); every other arm must be exact.
    assert all(n == 0 for m, n in bad.items() if m != "lra")


def work(path, workers, methods):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["part"], r["session"], int(r["seed"]), r["method"]))
    tasks = [(*i, m) for m in methods for i in inputs() if (*i, m) not in done]
    assert len(inputs()) == 1400
    random.Random(171246).shuffle(tasks)
    print(len(tasks), "new replays", workers, "workers", flush=True)
    if not tasks:
        return
    start = time.time()
    new = not path.exists()
    with path.open("a", newline="") as f, ProcessPoolExecutor(workers) as pool:
        writer = csv.DictWriter(f, fieldnames=KEEP)
        if new:
            writer.writeheader()
        for i, row in enumerate(pool.map(replay, tasks, chunksize=2), 1):
            writer.writerow(row)
            if i % 50 == 0 or i == len(tasks):
                f.flush()
                if i % 500 == 0 or i == len(tasks):
                    print(" ", i, len(tasks), round(time.time() - start, 1), flush=True)


def report(path, out):
    import pandas as pd
    from sweep_report import daily, table
    from report import paired_weights

    new = pd.read_csv(path).drop_duplicates(["part", "session", "seed", "method"])
    old = archive()
    arms = [m for m in FULL + FULL96 if (new.method == m).sum() == 1400]
    assert (new.method == "lra").sum() == 1400
    old = old.assign(method=old.method.replace({"lra": "lra_archive"}))
    both = pd.concat([old[KEEP], new[new.method.isin(["lra", *arms])][KEEP]], ignore_index=True)
    key = ["part", "session", "seed"]
    assert both.groupby("method").size().eq(1400).all()
    assert both.groupby(key)[["admitted", "pair_hash", "oracle"]].nunique().eq(1).all().all()
    d = daily(both)
    t = table(d).set_index("method")
    w = paired_weights(d.index)
    g = both.groupby("method")
    rows = []
    for m in ["r+map2", "greedy", *SEARCHES, "lra_archive", *arms]:
        r = dict(
            method=m,
            objective="eq. (13)" if "_full" in m or m == "r+map2" else "rule" if m == "greedy" else "eq. (12)",
            neighbours=32 if m == "r+map2" or m.endswith("_full") else 96,
            rate=t.rate[m],
            gap_to_dagfleet=t.gap[m],
            gap_lo=t.lo[m],
            gap_hi=t.hi[m],
            days_dagfleet_ahead=t.win[m],
            days=t.days[m],
        )
        base = m.split("_")[0]
        if "_full" in m:
            gain = d[m] - d[base]
            lo, hi = np.percentile(w @ gain.values, [2.5, 97.5])
            r.update(gain_over_original=gain.mean(), gain_lo=lo, gain_hi=hi)
        for p in MAIN:
            r[p] = d[m].xs(p, level="part").mean()
        r.update(
            replays=int(g.size()[m]),
            delivered=int(g.delivered.sum()[m]),
            admitted=int(g.admitted.sum()[m]),
            calls_per_decision=g.calls.sum()[m] / g.decisions.sum()[m],
            ms_per_slot=1000 * g.policy_s.sum()[m] / g.checked.sum()[m],
        )
        rows.append(r)
    z = pd.DataFrame(rows)
    z.to_csv(out, index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(z.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["check", "run", "report"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--methods", nargs="*", default=["lra", *FULL, *FULL96], choices=["lra", *FULL, *FULL96])
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=ROOT / "results/review_fullsearch.csv")
    opt = parser.parse_args()
    if opt.step == "check":
        check(opt.workers, opt.count)
    elif opt.step == "run":
        work(opt.raw, opt.workers, opt.methods)
    else:
        report(opt.raw, opt.out)
