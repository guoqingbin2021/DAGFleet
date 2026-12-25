"""VTUDA with every step length its adaptation defines (reviewer check: is the baseline handicapped?).

The archived VTUDA rows ask every aircraft for a full 180 m move per slot (step 1.0).
virtual_force.STEPS also defines 0.25 and 0.5. This script replays those two on the
1,400 Main inputs; forecasts, forces, layout choice, flight checks and counting are unchanged.

  py -3.13 -B -X utf8 review_vtuda.py check             step 1.0 against results/replays.csv
  py -3.13 -B -X utf8 review_vtuda.py run --workers 3   resumable
  py -3.13 -B -X utf8 review_vtuda.py report            -> results/review_vtuda.csv
"""

from external import row_for, ROOT, sim, patch, ProcessPoolExecutor, csv, Path
from controllers import virtual_force
from experiment import PANELS
import random, argparse

MAIN = ["feb", "mar", "apr", "fresh", "blind"]
RAW = ROOT.parent / "审稿补实验_原始数据" / "review_vtuda_raw.csv"
KEEP = "part session seed method admitted delivered oracle booked grants lost absent migrations calls decisions pair_hash".split()
original = virtual_force.run_one


def replay(task):
    step, p, s, k = task

    def stepped(args):
        return original((args[0], step, *args[2:]))

    with patch.object(virtual_force, "run_one", stepped):
        row = row_for(("ttl60", 12, 4, 8, 2, 1.5, 180, p, s, k, "vtuda"))
    return {"step": step, **{c: row[c] for c in KEEP}}


def inputs():
    return [(p, s, k) for p in MAIN for s in sim.sessions(p) for k in range(PANELS[p], PANELS[p] + 5)]


def archive():
    import pandas as pd

    a = pd.read_csv(ROOT / "results/replays.csv")
    return a[a.part.isin(MAIN)]


def check(workers, count=24):
    a = archive()
    a = a[a.method == "vtuda"].set_index(["part", "session", "seed"])
    tasks = [(1.0, *i) for i in random.Random(3).sample(inputs(), count)]
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(replay, tasks):
            b = a.loc[(r["part"], r["session"], r["seed"])]
            assert all(r[c] == b[c] for c in ("admitted", "delivered", "grants", "pair_hash")), r
    print(count, "replays at step 1.0 equal the archive")


def work(workers):
    done = set()
    if RAW.exists():
        with RAW.open(newline="") as f:
            done = {(float(r["step"]), r["part"], r["session"], int(r["seed"])) for r in csv.DictReader(f)}
    tasks = [(x, *i) for x in (0.25, 0.5) for i in inputs() if (x, *i) not in done]
    random.Random(171246).shuffle(tasks)
    print(len(tasks), "replays", flush=True)
    if not tasks:
        return
    new = not RAW.exists()
    with RAW.open("a", newline="") as f, ProcessPoolExecutor(workers) as pool:
        w = csv.DictWriter(f, fieldnames=["step", *KEEP])
        if new:
            w.writeheader()
        for row in pool.map(replay, tasks, chunksize=4):
            w.writerow(row)


def report():
    import pandas as pd
    from sweep_report import daily, table

    x = pd.read_csv(RAW)
    x["method"] = "vtuda_" + x.step.astype(str)
    a = archive()
    a = a[a.method.isin(["r+map2", "greedy", "vtuda"])]
    both = pd.concat([a[KEEP], x[KEEP]], ignore_index=True)
    assert both.groupby("method").size().eq(1400).all()
    assert both.groupby(["part", "session", "seed"])[["admitted", "pair_hash", "oracle"]].nunique().eq(1).all().all()
    t = table(daily(both))
    g = both.groupby("method")
    t["granted_pct"] = t.method.map(100 * g.grants.sum() / g.booked.sum())
    t.to_csv(ROOT / "results/review_vtuda.csv", index=False, float_format="%.6f")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "run", "report"])
    p.add_argument("--workers", type=int, default=3)
    o = p.parse_args()
    {"check": lambda: check(o.workers), "run": lambda: work(o.workers), "report": report}[o.mode]()
