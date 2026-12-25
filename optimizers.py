"""Two further fixed-budget optimizers under the 60-second protocol.

LRA-CMA-ES and Diffusion Evolution spend the same 64 evaluations per slot on
the same matching score as SCA, MBD and DRE-BO-SSL. Queue order, association,
flight checks and execution are those of every other baseline.
"""

from external import (
    run_one,
    trial,
    policy,
    sim,
    df,
    radio,
    patch,
    ExitStack,
    ProcessPoolExecutor,
    Counter,
    np,
    csv,
    os,
    time,
    Path,
    ROOT,
)
import run
from experiment import PANELS
import random, argparse

NEW = ["lra", "diffevo"]
LABELS = {"lra": "LRA-CMA-ES", "diffevo": "Diffusion Evolution"}
BUDGET = 64


def solver(m):
    if m == "lra":
        from system_model.sota_c import lra as ext
    else:
        from system_model.sota_d import diffevo as ext
    return ext


def layout(c, draw, m):
    calls = 0

    def cost(x):
        nonlocal calls
        x = np.asarray(x, dtype=float).reshape(-1, c.f, 2)
        calls += len(x)
        assert calls <= BUDGET
        return -policy.score(c, x)

    action = solver(m).solve(cost, 2 * c.f, BUDGET, draw).reshape(c.f, 2)
    assert calls == BUDGET
    return action, calls


def row_for(task):
    case, v, life, f, n, bw, r, p, s, k, m = task
    assert m in NEW and policy.K == 96

    def extra(args):
        log = []
        with ExitStack() as stack:
            stack.enter_context(df.aligned())
            stack.enter_context(patch.object(df.jobs, "batch", df.light))
            stack.enter_context(patch.object(radio, "B", bw * 1.0e6))
            stack.enter_context(
                patch.object(trial.field, "decide", lambda c, draw, arm, actor: layout(c, draw, m))
            )
            row, _ = policy.replay(p, s, k, base="greedy", audit=log, batch=n, fleet=f, radius=float(r))
            assert row["calls"] == BUDGET * row["decisions"]
            assert len(log) == row["admitted"] and sum(j[-1] >= 0 for j in log) == row["delivered"]
            done = Counter(j[2] for j in log if j[-1] >= 0)
            row.update(
                one=len(done),
                all=sum(u == n for u in done.values()),
                partial_s=sum(j[-2] for j in log if j[-1] < 0),
                panel=p,
                band=bw,
                total_mhz=f * bw,
                edge_mbps=radio.bps(r) * 1e-6,
                method=m,
            )
            return row

    with patch.object(run, "run_item", extra):
        return run_one(task)


def replay(task):
    p, s, k, m = task
    row = row_for(("ttl60", 12, 4, 8, 2, 1.5, 180, p, s, k, m))
    row["method"] = m
    assert row["by60"] == row["delivered"] and row["ttl"] == 60
    return row


def work(path, workers):
    done = set()
    fields = None
    if path.exists():
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            for r in reader:
                done.add((r["part"], r["session"], int(r["seed"]), r["method"]))
    tasks = [
        (p, s, k, m)
        for p, k0 in PANELS.items()
        for s in sim.sessions(p)
        for k in range(k0, k0 + 5)
        for m in NEW
    ]
    assert len(tasks) == 1680 * len(NEW) and done.issubset(set(tasks))
    todo = [t for t in tasks if t not in done]
    random.Random(171246).shuffle(todo)
    print(len(todo), "new replays", workers, "workers", flush=True)
    start = time.time()
    with path.open("a", newline="") as f, ProcessPoolExecutor(workers) as pool:
        writer = None
        for i, row in enumerate(pool.map(replay, todo, chunksize=2), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=fields or list(row.keys()))
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            if i % 100 == 0 or i == len(todo):
                f.flush()
                if i % 500 == 0 or i == len(todo):
                    print(i, len(todo), round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=max(1, min(28, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--out", type=Path, default=ROOT / "results/optimizers.csv")
    opt = parser.parse_args()
    work(opt.out, opt.workers)
