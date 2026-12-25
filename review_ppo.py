"""Reviewer check: PPO-C retrained for another deadline (new file; nothing else in the package is changed).

The package ships the frozen PPO-C actors, the feature code (src/controllers/learn.py), the
PPO loss (src/traces/learn/ppo.py: tensor_update) and the constants N, DIM, SLOTS, BATCH,
PERIOD, UPDATES.  It does NOT ship the training driver, src/system_model/rl.py (model class
and the optimizer step `_update`) or the validation trace behind "selected.npz".  This script
therefore RECONSTRUCTS a training loop.  Everything taken from the package is used unchanged;
every choice that had to be made here is listed in CHOICES below and written to the summary.

  train    : py -3.13 -B -X utf8 review_ppo.py train --ttl 2 --workers 3
  evaluate : py -3.13 -B -X utf8 review_ppo.py eval  --ttl 2 --workers 3
  report   : py -3.13 -B -X utf8 review_ppo.py report
  check    : py -3.13 -B -X utf8 review_ppo.py check
"""

import sys, types, argparse, csv, json, time, random
from functools import partial
from pathlib import Path

import sweeps  # imports external/trial and puts src/ on the path
from sweeps import MAIN, KEEP, PANELS, sim, df, patch, ExitStack, ProcessPoolExecutor, trial, policy
from simulator import execution
from traces import radio
from traces.learn import ppo
from controllers import learn
import numpy as np

ROOT = Path(__file__).resolve().parent
ACTORS = ROOT / "review_ppo_actors"  # new folder; src/controllers/actors is never written
RAWDIR = ROOT.parent / "审稿补实验_原始数据"
RAW = RAWDIR / "review_ppo_raw.csv"
TRAINLOG = RAWDIR / "review_ppo_train_log.csv"
SUMMARY = ROOT / "results" / "review_ppo.csv"
VAL_SEED = learn.VAL_DRAW  # 6061, the constant left in learn.py
LR, CLIP_NORM = 3.0e-4, 0.5
CHOICES = (
    "optimizer Adam lr 3e-4 for actor and critic together; gradient norm clipped at 0.5; "
    "PyTorch default layer initialisation, torch.manual_seed(actor seed); "
    "critic 14-64-64-1 SiLU on the proposal-mean raw features; "
    "each update: 8 May windows drawn without replacement by default_rng(actor seed), workload seed 10000+8u+i; "
    "training environment: policy.replay(base='ppo') = geometric proposals, 96 neighbours, leave-one-day-out history, "
    "8 UAVs, 2 workflows, 180 m, 1.5 MHz, deadline under test; reward = deliveries + 0.02 per grant (execution.run); "
    "320 updates; checkpoint every 32 updates; selected = checkpoint with the highest mean delivery rate of the "
    "deterministic actor on all 42 May windows, workload seed 6061, in the deployment environment (trial.one), ties to the earlier one"
)


# ---------------------------------------------------------------- training (reconstructed)
def _update(opt, loss):
    import torch

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], CLIP_NORM)
    opt.step()


def _install_rl():
    """ppo.tensor_update imports _update from system_model.rl, which the package does not contain."""
    if "system_model.rl" not in sys.modules:
        mod = types.ModuleType("system_model.rl")
        mod._update = _update
        sys.modules["system_model.rl"] = mod


class Model:
    def __init__(self, seed):
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.device = torch.device("cpu")
        self.actor = nn.Sequential(
            nn.Linear(2 * ppo.DIM - 1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.critic = nn.Sequential(nn.Linear(ppo.DIM, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=LR)
        self.shuffle = torch.Generator().manual_seed(seed)


def rollout(weights, session, k, draw, ttl):
    pol = learn.Policy(weights, draw)
    with df.aligned(), patch.object(df.jobs, "batch", df.light), patch.object(radio, "B", 1.5e6):
        execution.MAX_AGE = ttl
        try:
            row, rew = policy.replay("train", session, k, policy=pol, fleet=8, batch=2, radius=180.0)
        finally:
            execution.MAX_AGE = 4
    if not pol.data:
        return row, rew, None
    t, o, a, lp = zip(*pol.data)
    part = (list(t), np.stack(o), np.asarray(a, dtype=np.int64), np.asarray(lp, dtype=np.float32))
    return row, rew, part


def validate(weights, ttl, seed):
    """Deterministic actor, deployment environment of trial.one, all May windows, workload seed 6061."""
    rates = []
    with patch.object(learn, "load_policy", lambda *a, **k: learn.Policy(weights)), patch.object(df, "FAST", 180.0):
        execution.MAX_AGE = ttl
        try:
            for s in sim.sessions("train"):
                row = trial.one(("train", "train", s, VAL_SEED, True, 2, 8, 1.5, "ppo%d" % seed))
                rates.append(row["delivered"] / row["admitted"])
        finally:
            execution.MAX_AGE = 4
    return 100.0 * float(np.mean(rates))


def save(folder, tag, weights):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (tag + ".tmp.npz")
    np.savez(tmp, **{"w%d" % i: w for i, w in enumerate(weights)})
    tmp.replace(folder / (tag + ".npz"))


def train(task):
    ttl, seed, updates = task
    _install_rl()
    folder = ACTORS / ("ttl%d" % ttl) / str(seed)
    if (folder / "selected.npz").exists() and (folder / "log.json").exists():
        return json.loads((folder / "log.json").read_text())
    model = Model(seed)
    rng = np.random.default_rng(seed)
    sessions = sim.sessions("train")
    log, best, start = [], (-1.0, None, None), time.time()
    for u in range(updates):
        weights = ppo.snapshot(model.actor)
        picks = rng.choice(len(sessions), ppo.BATCH, replace=False)
        results = [
            rollout(weights, sessions[int(j)], 10000 + ppo.BATCH * u + i, int(rng.integers(2**31)), ttl)
            for i, j in enumerate(picks)
        ]
        info = ppo.tensor_update(model, results)
        info.update(
            ttl=ttl,
            seed=seed,
            update=u + 1,
            train_rate=100.0 * float(np.mean([r["delivered"] / r["admitted"] for r, _, _ in results])),
            val_rate="",
            seconds=round(time.time() - start, 1),
        )
        if (u + 1) % ppo.PERIOD == 0 or u + 1 == updates:
            w = ppo.snapshot(model.actor)
            info["val_rate"] = validate(w, ttl, seed)
            if info["val_rate"] > best[0]:
                best = (info["val_rate"], u + 1, w)
            print(ttl, seed, u + 1, round(info["train_rate"], 2), round(info["val_rate"], 3), info["seconds"], flush=True)
        log.append(info)
    save(folder, "terminal", ppo.snapshot(model.actor))
    save(folder, "selected", best[2])
    out = dict(ttl=ttl, seed=seed, selected_update=best[1], selected_val=best[0], rows=log)
    (folder / "log.json").write_text(json.dumps(out))
    return out


def train_all(ttl, workers, updates):
    RAWDIR.mkdir(exist_ok=True)
    tasks = [(ttl, s, updates) for s in ppo.SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        outs = list(pool.map(train, tasks))
    new = not TRAINLOG.exists()
    done = set()
    if not new:
        with TRAINLOG.open(newline="") as f:
            done = {(int(r["ttl"]), int(r["seed"])) for r in csv.DictReader(f)}
    with TRAINLOG.open("a", newline="") as f:
        fields = "ttl seed update train_rate val_rate actor_loss value_mse entropy decisions seconds".split()
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for o in outs:
            if (o["ttl"], o["seed"]) not in done:
                w.writerows(o["rows"])
            print("ttl", o["ttl"], "seed", o["seed"], "selected update", o["selected_update"], "val", round(o["selected_val"], 3))


# ---------------------------------------------------------------- evaluation (as sweeps.py)
def replay(task):
    """One Main replay through sweeps.replay. tag 'frozen' = shipped actors, 'retrained' = review_ppo_actors."""
    tag, ttl, p, s, k, m = task
    with ExitStack() as stack:
        if tag == "retrained":
            load = learn.load_policy
            stack.enter_context(
                patch.object(learn, "load_policy", lambda seed, tag="selected": load(seed, tag, ACTORS / ("ttl%d" % ttl)))
            )
        row = sweeps.replay(("ttl", ttl, p, s, k, m))
    row["kind"] = tag
    return row


def evaluate(tag, ttl, methods, workers, limit=None):
    RAWDIR.mkdir(exist_ok=True)
    done = set()
    if RAW.exists():
        with RAW.open(newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["kind"], int(r["value"]), r["part"], r["session"], int(r["seed"]), r["method"]))
    tasks = [
        (tag, ttl, p, s, k, m)
        for p in MAIN
        for s in sim.sessions(p)
        for k in range(PANELS[p], PANELS[p] + 5)
        for m in methods
        if (tag, ttl, p, s, k, m) not in done
    ]
    random.Random(171246).shuffle(tasks)
    tasks = tasks[:limit]
    print(tag, ttl, len(tasks), "replays", workers, "workers", flush=True)
    if not tasks:
        return
    start, new = time.time(), not RAW.exists()
    with RAW.open("a", newline="") as f, ProcessPoolExecutor(workers) as pool:
        writer = csv.DictWriter(f, fieldnames=["kind", "value", *KEEP])
        if new:
            writer.writeheader()
        for i, row in enumerate(pool.map(replay, tasks, chunksize=4), 1):
            writer.writerow(row)
            if i % 200 == 0 or i == len(tasks):
                f.flush()
                if i % 1000 == 0 or i == len(tasks):
                    print(" ", i, len(tasks), round(time.time() - start, 1), flush=True)


def check(n=24):
    """Default setting must give the archived counts of results/replays.csv."""
    import pandas as pd

    ref = pd.read_csv(ROOT / "results" / "replays.csv").set_index(["part", "session", "seed", "method"])
    rng = random.Random(5)
    pool = [(p, s, k) for p in MAIN for s in sim.sessions(p) for k in range(PANELS[p], PANELS[p] + 5)]
    bad = 0
    for p, s, k in rng.sample(pool, n):
        for m in ("r+map2", "greedy", "ppo731"):
            if m == "ppo731" and rng.random() > 0.25:
                continue
            row = replay(("frozen", 4, p, s, k, m))
            a = ref.loc[(p, s, k, m)]
            ok = (row["admitted"], row["delivered"]) == (int(a.admitted), int(a.delivered))
            bad += not ok
            print(p, s, k, m, row["admitted"], row["delivered"], "ok" if ok else "MISMATCH", flush=True)
    print("mismatches", bad)
    assert bad == 0


def report():
    import pandas as pd
    from sweep_report import daily, paired_weights

    raw = pd.read_csv(RAW).drop_duplicates(["kind", "value", "part", "session", "seed", "method"])
    arch = pd.read_csv(ROOT / "results" / "sweeps_daily.csv", dtype={"value": str})
    rows = []
    for ttl, x in raw.groupby("value"):
        cols = {}
        for tag, y in x.groupby("kind"):
            for m, z in y.groupby("method"):
                assert len(z) == 1400, (ttl, tag, m, len(z))
            d = daily(y)
            for arm in d.columns:
                cols[("PPO-C " + tag) if arm == "ppo" else arm] = d[arm]
            for m in sorted(set(y.method) - {"r+map2", "greedy"}):  # single actors
                cols[tag + " " + m] = daily(y[y.method == m])["ppo"]
        a = arch[(arch.kind == "ttl") & (arch.value == str(ttl))].set_index(["part", "day", "arm"]).rate.unstack("arm")
        for arm, name in (("r+map2", "DAGFleet archived"), ("ppo", "PPO-C frozen archived"), ("greedy", "Greedy archived")):
            if arm in a:
                cols[name] = a[arm]
        d = pd.DataFrame(cols)
        ref = "r+map2" if "r+map2" in d else "DAGFleet archived"
        assert len(d) == 140 and not d[ref].isna().any()
        w = paired_weights(d.index)
        for name in d.columns:
            if d[name].isna().any():
                continue
            gap = d[ref] - d[name]
            lo, hi = np.percentile(w @ gap.values, [2.5, 97.5]) if name != ref else (0.0, 0.0)
            n = len(x[(x.kind + " " + x.method) == name]) if " ppo7" in name else ""
            rows.append(
                dict(deadline_s=15 * ttl, ttl=ttl, method=name, reference=ref, rate=d[name].mean(), gap=gap.mean(), lo=lo, hi=hi,
                     win=int((gap > 1e-9).sum()), days=len(gap), replays=n)
            )
        if "PPO-C retrained" in d and "PPO-C frozen" in d:
            gap = d["PPO-C retrained"] - d["PPO-C frozen"]
            lo, hi = np.percentile(w @ gap.values, [2.5, 97.5])
            rows.append(
                dict(deadline_s=15 * ttl, ttl=ttl, method="PPO-C retrained minus frozen", reference="PPO-C frozen", rate=np.nan,
                     gap=gap.mean(), lo=lo, hi=hi, win=int((gap > 1e-9).sum()), days=len(gap), replays="")
            )
    out = pd.DataFrame(rows)
    out["recipe"] = CHOICES
    out.to_csv(SUMMARY, index=False, float_format="%.6f")
    print(out.drop(columns="recipe").to_string(index=False, float_format=lambda v: "%.3f" % v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["check", "train", "eval", "report", "time"])
    parser.add_argument("--ttl", type=int, default=2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--updates", type=int, default=ppo.UPDATES)
    parser.add_argument("--tag", default="retrained", choices=["retrained", "frozen"])
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    opt = parser.parse_args()
    if opt.mode == "check":
        check()
    elif opt.mode == "time":
        _install_rl()
        m = Model(731)
        t0 = time.time()
        res = [rollout(ppo.snapshot(m.actor), s, 10000 + i, 7 + i, opt.ttl) for i, s in enumerate(sim.sessions("train")[:8])]
        t1 = time.time()
        print("8 rollouts", round(t1 - t0, 2), "s", [r[0]["delivered"] for r in res], ppo.tensor_update(m, res), round(time.time() - t1, 2))
        t1 = time.time()
        print("val", validate(ppo.snapshot(m.actor), opt.ttl, 731), round(time.time() - t1, 2))
    elif opt.mode == "train":
        train_all(opt.ttl, opt.workers, opt.updates)
    elif opt.mode == "eval":
        evaluate(opt.tag, opt.ttl, opt.methods or sweeps.PPO, opt.workers, opt.limit)
    else:
        report()
