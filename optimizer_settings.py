"""Choose the settings of the two added optimizers on the 21 training days only.

No test panel is replayed here. The chosen values are the defaults in
src/system_model/sota_c/lra.py and src/system_model/sota_d/diffevo.py.
"""

import optimizers as o  # Sets up the package paths.
from multiprocessing import Pool
from pathlib import Path
from traces import sim
import pandas as pd, argparse, time
from system_model.sota_c import lra
from system_model.sota_d import diffevo

SEEDS = [9101, 9102]
GRID = [("lra", dict(SIGMA=s)) for s in (0.125, 0.25, 0.5, 1.0)] + [
    ("diffevo", dict(ROUNDS=r, TEMPERATURE=t)) for r in (2, 4, 8, 16) for t in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
]


def label(i):
    return GRID[i][0] + " " + " ".join(f"{k}={v:g}" for k, v in GRID[i][1].items())


def one(task):
    i, s, k = task
    m, conf = GRID[i]
    for key, value in conf.items():
        setattr(lra if m == "lra" else diffevo, key, value)
    r = o.replay(("train", s, k, m))
    return dict(setting=label(i), method=m, session=s, seed=k, admitted=r["admitted"], delivered=r["delivered"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results/optimizer_settings.csv")
    a = parser.parse_args()
    old = pd.read_csv(a.out) if a.out.exists() else pd.DataFrame(columns=["setting", "session", "seed"])
    done = set(zip(old.setting, old.session, old.seed))
    tasks = [
        (i, s, k)
        for i in range(len(GRID))
        for s in sim.sessions("train")
        for k in SEEDS
        if (label(i), s, k) not in done
    ]
    start = time.time()
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(one, tasks, chunksize=4))
    x = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values(["setting", "session", "seed"])
    a.out.parent.mkdir(exist_ok=True, parents=True)
    x.to_csv(a.out, index=False)
    x["rate"] = 100 * x.delivered / x.admitted
    x["day"] = x.session.str.split("_").str[0]
    g = x.groupby(["method", "setting", "day"]).rate.mean().groupby(["method", "setting"]).mean()
    print(g.sort_values(ascending=False).round(2).to_string())
    print(len(tasks), "new replays", round(time.time() - start), "s")


if __name__ == "__main__":
    main()
