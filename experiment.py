"""Reproduce the six Porto panels using one 60-second hard deadline."""

from external import (
    row_for,
    PPO,
    BASE4,
    SEARCH,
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
from functools import partial
import random, argparse

PANELS = {"feb": 5101, "mar": 4101, "apr": 3101, "fresh": 2061, "blind": 2161, "jan": 7101}
CONTROLS = ["point", *PPO, *BASE4, *SEARCH, "dre"]
ABLATIONS = ["instant", "arrival_only", "r", "flat", "geometric"]
METHODS = ["r+map2", *CONTROLS, *ABLATIONS]


def immediate(c, x, flags, *, arrival):
    y = policy.safe.preview(c, c.guard.project(c.q + trial.STEP * x))
    now, _ = trial.matrices(c, y)
    fee = 0.0125 * trial.norms(y - c.q).sum(1) / trial.STEP
    score = trial.best(now * c.price)
    if arrival and c.left > 1:
        score += 2 * trial.arrival_value(c, y)
    return score - fee


def replay(task):
    p, s, k, m = task
    tag = m
    with ExitStack() as stack:
        if m in ["instant", "arrival_only"]:
            tag = "r+map2"
            stack.enter_context(
                patch.object(trial, "refine", partial(immediate, arrival=m == "arrival_only"))
            )
        if m == "geometric":
            tag = "r+map2"
            stack.enter_context(patch.object(df, "guided", lambda c, x, *args: x))
        if m == "flat":
            tag = "r+map2"
            fun = trial.bounded.corrected
            stack.enter_context(
                patch.object(
                    trial.bounded,
                    "corrected",
                    lambda j, mode: fun(j, "flat" if mode == "path" else mode),
                )
            )
        row = row_for(("ttl60", 12, 4, 8, 2, 1.5, 180, p, s, k, tag))
    row["method"] = m
    assert row["by60"] == row["delivered"] and row["ttl"] == 60
    return row


def work(path, workers):
    done = set()
    if path.exists():
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            for r in reader:
                key = (r["part"], r["session"], int(r["seed"]), r["method"])
                assert key not in done and int(r["ttl"]) == 60
                done.add(key)
    tasks = [
        (p, s, k, m)
        for p, k0 in PANELS.items()
        for s in sim.sessions(p)
        for k in range(k0, k0 + 5)
        for m in METHODS
    ]
    assert len(tasks) == 1680 * len(METHODS) and done.issubset(set(tasks))
    todo = [t for t in tasks if t not in done]
    random.Random(171246).shuffle(todo)
    print(len(todo), "new replays", workers, "workers", flush=True)
    start = time.time()
    with path.open("a", newline="") as f, ProcessPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(replay, todo, chunksize=2), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=fields if done else row.keys())
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            if i % 100 == 0 or i == len(todo):
                f.flush()
                if i % 500 == 0 or i == len(todo):
                    print(i, len(todo), round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(28, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--out", type=Path, default=ROOT / "replayed.csv")
    opt = parser.parse_args()
    work(opt.out, opt.workers)
