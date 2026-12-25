"""Further road windows in the same 5 km terrain site (reviewer check: does the result hold on other roads?).

review_window_data.py picks windows B, C and D from the May traffic only and writes review_windows/.
Everything else keeps its default: the pads sit around the new window centre as they do around
the shipped one, the terrain raster is unchanged, workload seeds, panels, dates and hours are the
same, and no DAGFleet constant is retuned. The displacement library and the arrival map are read
from the May sessions of the same window, as the design prescribes.

PPO-C is run twice: with the shipped actors, trained in window A, and with actors retrained on the
May sessions of the new window by the reconstructed loop of review_ppo.py.
Window A is run as well (--tags A) as a control for the reconstructed loop at 60 s.
VTUDA is left out: its predictors were trained on window A positions and their training code is
not in the package.

  py -3.13 -B -X utf8 review_window.py check                 window A through this path = archive
  py -3.13 -B -X utf8 review_window.py train --workers 5     PPO-C actors for B, C, D
  py -3.13 -B -X utf8 review_window.py run   --workers 10    1,400 replays per window and method (resumable)
  py -3.13 -B -X utf8 review_window.py report
"""

import argparse, csv, gzip, json, random, time
import sweeps
from sweeps import MAIN, KEEP, PANELS, PPO, ROOT, sim, policy, trial, patch, ProcessPoolExecutor
from system_model import physics
from traces import traffic
from controllers import learn
import numpy as np

DATA = ROOT / "review_windows"
RAW = ROOT.parent / "审稿补实验_原始数据" / "review_window_raw.csv"
ACTORS = ROOT / "review_ppo_actors"
TAGS = ["B", "C", "D"]
RETRAINED = ["re" + m for m in PPO]
METHODS = ["r+map2", "greedy", "weighted_kmeans", "kmeans", "current_match", "point", *PPO, "flat", "instant", "pso"]
CURRENT = None


def source(tag, part):
    return ROOT / f"src/traces/traffic/{part}.json.gz" if tag == "A" else DATA / f"{tag}_{part}.json.gz"


def window(tag):
    """Worker initializer. Must run before any trace or history is cached."""
    global CURRENT
    if tag == CURRENT:
        return
    assert CURRENT is None, "one window per process"
    for f in (sim.raw, sim.obs, policy.data, policy.model, trial.persistence, trial.arrivals, traffic.records):
        assert f.cache_info().currsize == 0, f
    CURRENT = tag
    if tag == "A":
        return
    centre = json.loads((DATA / "windows.json").read_text(encoding="utf-8"))[tag]["centre_m"]
    # Shared array: pads, features and trace coordinates all read this object.
    physics.OFFSET += np.array(centre, float)
    assert sim.OFFSET is physics.OFFSET and policy.OFFSET is physics.OFFSET
    traffic.records = lambda part: json.loads(gzip.decompress((DATA / f"{tag}_{part}.json.gz").read_bytes()))
    # Whole window and all pads lie inside the terrain raster.
    pads = physics.docks(10)
    assert pads.min() > 180 and pads.max() < 4820
    for s in sim.sessions("train")[:3]:
        for f in sim.obs("train", s):
            for p in f.values():
                assert 0 <= p.min() and p.max() <= 5000


def replay(task):
    p, s, k, m = task
    if m in ("flat", "instant"):
        import experiment

        row = experiment.replay((p, s, k, m))
        row = {"kind": "window", "value": CURRENT, **{c: row[c] for c in KEEP}}
        row["ttl"] = 4
    elif m in RETRAINED:
        load = learn.load_policy
        folder = ACTORS / ("window" + CURRENT)
        with patch.object(learn, "load_policy", lambda seed, tag="selected": load(seed, tag, folder)):
            row = sweeps.replay(("fleet", 8, p, s, k, m[2:]))
    else:
        row = sweeps.replay(("fleet", 8, p, s, k, m))
    row.update(kind="window", value=CURRENT, method=m)
    return row


def run(tag, methods, workers):
    done = set()
    if RAW.exists():
        with RAW.open(newline="", encoding="utf-8") as f:
            done = {(r["value"], r["part"], r["session"], int(r["seed"]), r["method"]) for r in csv.DictReader(f)}
    # Session names are the same in every window.
    tasks = [
        (p, s, k, m)
        for p in MAIN
        for s in sorted(json.loads(gzip.decompress(source(tag, p).read_bytes())))
        for k in range(PANELS[p], PANELS[p] + 5)
        for m in methods
        if (tag, p, s, k, m) not in done
    ]
    random.Random(171246).shuffle(tasks)
    print(tag, len(tasks), "replays", workers, "workers", flush=True)
    if not tasks:
        return
    new, start = not RAW.exists(), time.time()
    with RAW.open("a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(
        workers, initializer=window, initargs=(tag,)
    ) as pool:
        w = csv.DictWriter(f, fieldnames=["kind", "value", *KEEP])
        if new:
            w.writeheader()
        for i, row in enumerate(pool.map(replay, tasks, chunksize=4), 1):
            w.writerow(row)
            if i % 100 == 0 or i == len(tasks):
                f.flush()
            if i % 2000 == 0 or i == len(tasks):
                print(" ", tag, i, len(tasks), round(time.time() - start), "s", flush=True)


def train_one(task):
    tag, seed, updates = task
    window(tag)
    import review_ppo

    # review_ppo.train writes to ACTORS/ttl4/<seed>; give each window its own root, then flatten.
    review_ppo.ACTORS = ACTORS / ("window" + tag)
    out = review_ppo.train((4, seed, updates))
    folder = review_ppo.ACTORS
    (folder / str(seed)).mkdir(parents=True, exist_ok=True)
    for n in ("selected.npz", "terminal.npz", "log.json"):
        (folder / "ttl4" / str(seed) / n).replace(folder / str(seed) / n)
    return tag, seed, out["selected_update"], out["selected_val"]


def train(tags, workers, updates):
    # A fresh process per actor, since a process can hold one window only.
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        for r in pool.map(train_one, [(t, s, updates) for t in tags for s in learn.SEEDS]):
            print(*r, flush=True)


def check(n=6):
    """Window A through this module must give the archived counts."""
    import pandas as pd

    window("A")
    ref = pd.read_csv(ROOT / "results/replays.csv").set_index(["part", "session", "seed", "method"])
    rng, bad = random.Random(9), 0
    for m in ["r+map2", "greedy", "ppo733", "flat", "instant", "pso"]:
        for _ in range(n):
            p = rng.choice(MAIN)
            s, k = rng.choice(sim.sessions(p)), PANELS[p] + rng.randrange(5)
            row, a = replay((p, s, k, m)), ref.loc[(p, s, k, m)]
            bad += (row["admitted"], row["delivered"], row["grants"]) != (a.admitted, a.delivered, a.grants)
    print("mismatches", bad, "of", 6 * n)
    assert bad == 0


def report():
    import pandas as pd
    from sweep_report import daily, paired_weights

    raw = pd.read_csv(RAW, dtype={"value": str})
    assert not raw.duplicated(["value", "part", "session", "seed", "method"]).any()
    meta = json.loads((DATA / "windows.json").read_text(encoding="utf-8"))
    meta["A"] = dict(centre_m=(0.0, 0.0))
    rows = []
    for tag, x in raw.groupby("value"):
        assert x.groupby("method").size().eq(1400).all(), x.groupby("method").size()
        assert x.groupby(["part", "session", "seed"])[["admitted", "oracle"]].nunique().eq(1).all().all()
        main = x[~x.method.isin(RETRAINED)]
        d = daily(main)
        re = x[x.method.isin(RETRAINED)].copy()
        if len(re):
            re["method"] = re.method.str[2:]
            d["ppo retrained"] = daily(re)["ppo"]
        d = d.rename(columns={"ppo": "ppo frozen"})
        assert len(d) == 140 and not d.isna().any().any()
        w = paired_weights(d.index)
        direct = d[["greedy", "weighted_kmeans", "kmeans", "current_match"]].mean().idxmax()
        for m in d.columns:
            gap = d["r+map2"] - d[m]
            lo, hi = np.percentile(w @ gap.values, [2.5, 97.5]) if m != "r+map2" else (0.0, 0.0)
            y = x[x.method == m]
            rows.append(
                dict(window=tag, east_m=meta[tag]["centre_m"][0], north_m=meta[tag]["centre_m"][1], method=m,
                     rate=d[m].mean(), gap=gap.mean(), lo=lo, hi=hi, win=int((gap > 1e-9).sum()), days=len(d),
                     best_direct=int(m == direct), admitted=int(x[x.method == "r+map2"].admitted.sum()),
                     bound=100 * (x[x.method == "r+map2"].assign(b=lambda z: z.oracle / z.admitted)
                                  .assign(day=lambda z: z.session.str.split("_").str[0]).groupby(["part", "day"]).b.mean().mean()),
                     shortened=int(y.shortened.sum()) if len(y) else "")
            )
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results/review_window.csv", index=False, float_format="%.6f")
    print(t.to_string(index=False, float_format=lambda v: "%.3f" % v))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["check", "train", "run", "report"])
    a.add_argument("--workers", type=int, default=5)
    a.add_argument("--tags", nargs="*", default=TAGS)
    a.add_argument("--methods", nargs="*", default=METHODS)
    a.add_argument("--updates", type=int, default=320)
    o = a.parse_args()
    if o.mode == "check":
        check()
    elif o.mode == "train":
        train(o.tags, o.workers, o.updates)
    elif o.mode == "run":
        for t in o.tags:
            run(t, o.methods, o.workers)
    else:
        report()
