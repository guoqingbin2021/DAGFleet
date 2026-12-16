"""Five independent from-scratch PPO policies for the main DAG experiment.

Run python -B -m study11.learn --workers 20. Each learner owns one CUDA
context and a private CPU rollout pool. Every episode uses the engine defaults.
No evaluation dates are loaded by this driver.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from . import BASE
import numpy as np
from finish_study.engine import norms
from revision.physics import STEP
from study8.learn.ppo import (SEEDS, N, DIM, SLOTS, BATCH, PERIOD, UPDATES,
                              snapshot, logits, tensor_update, write)

OUT = BASE / "actors"
VAL_DRAW = 6061
TAGS = ("selected", "terminal")
assert (N, DIM, SLOTS, BATCH, PERIOD, UPDATES) == (64, 14, 60, 8, 32, 320)


def features(c):
    """14 proposal attributes and 13 within-slot contrasts for the common action set."""
    from study10.safe import preview
    from .policy import matrices, utility

    z = preview(c, c.guard.project(c.q + STEP * c.proposals))
    move = norms(z - c.q) / STEP
    now, future = matrices(c, z)
    assert now.shape == future.shape == (N, c.f, len(c.ids))
    price = np.asarray(c.price, dtype=float).reshape(-1)
    assert price.shape == (len(c.ids),)
    current, nearby = now.max(1), future.max(1)
    matched = utility(c, now, future)
    assert matched.shape == (N,)
    raw = np.column_stack([
        move.mean(1), move.max(1),
        current.sum(1), now.max(2).sum(1),
        (current * price).sum(1), (now * price).max(2).sum(1),
        nearby.sum(1), future.max(2).sum(1),
        (nearby * price).sum(1), (future * price).max(2).sum(1),
        (current * (c.granted > 0)).sum(1), (nearby * c.bonus).sum(1),
        matched, np.full(N, c.left / c.c.slots)])
    rel = (raw - raw.mean(0)) / np.maximum(raw.std(0), .05)
    o = np.column_stack([rel[:, :-1].clip(-4, 4), raw / 4]).astype(np.float32)
    assert o.shape == (N, 2 * DIM - 1) and np.isfinite(o).all()
    return o


class Policy:
    """Use the engine's candidate set unchanged. Draw actions only for PPO learning."""

    def __init__(self, weights, draw=None):
        self.weights = weights
        self.rng = None if draw is None else np.random.default_rng(draw)
        self.calls = 0
        self.data = []

    def __call__(self, c, draw):
        x = c.proposals
        assert x.shape == (N, c.f, 2)
        if not len(c.ids):
            return x[0]
        c.calls += N
        o = features(c)
        score = logits(o, self.weights)
        assert np.isfinite(score).all()
        self.calls += 1
        if self.rng is None:
            return x[int(score.argmax())]
        score -= score.max()
        probs = np.exp(score)
        denom = probs.sum()
        idx = int(self.rng.choice(N, p=probs / denom))
        self.data.append((c.c.slots - c.left, o, idx, score[idx] - np.log(denom)))
        return x[idx]


@lru_cache(maxsize=16)
def _weights(path, mtime_ns):
    with np.load(path, allow_pickle=False) as data:
        weights = tuple(data[f"w{i}"] for i in range(6))
    assert [w.shape for w in weights] == [(27, 64), (64,), (64, 64), (64,), (64, 1), (1,)]
    assert all(np.isfinite(w).all() for w in weights)
    for w in weights:
        w.setflags(write=False)
    return weights


def load_policy(seed, tag="selected", out=OUT):
    """Load a deterministic actor without a PyTorch or CUDA dependency."""
    if tag not in TAGS or int(seed) not in SEEDS:
        raise ValueError((seed, tag))
    path = Path(out) / str(int(seed)) / (tag + ".npz")
    return Policy(_weights(path, path.stat().st_mtime_ns))


def save_actor(m, tag):
    weights = snapshot(m.actor)
    path = m.path / (tag + ".npz")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **{f"w{i}": w for i, w in enumerate(weights)})
    tmp.replace(path)
    for x, y in zip(weights, load_policy(m.seed, tag, m.path.parent).weights):
        np.testing.assert_array_equal(x, y)


def episode(part, session, seed, weights, draw):
    from .policy import replay
    assert part in ("train", "val") and (part == "train") == (draw is not None)
    policy = Policy(weights, draw)
    row, r = replay(part,session,seed,policy=policy)
    r = np.asarray(r, dtype=float)
    assert r.shape == (SLOTS,) and np.isfinite(r).all()
    assert (row["part"], row["session"], row["seed"]) == (part, session, seed)
    assert row["method"] == "ppo" and row["decisions"] == policy.calls
    assert row["calls"] == policy.calls * N and not row["timeout"]
    assert abs(row["rate"] - row["delivered"] / max(1, row["admitted"])) < 1.e-10
    assert abs(r.sum() - row["delivered"] - .02 * row["grants"]) < 1.e-7
    assert row["pair_hash"] and 0 <= row["delivered"] <= row["admitted"]
    meta = dict(row, policy_decisions=policy.calls, reward=float(r.sum()), policy_draw=draw)
    if draw is None or not policy.data:
        return meta, r, None
    ticks, o, idx, lp = zip(*policy.data)
    assert list(ticks) == sorted(set(ticks)) and min(ticks) >= 0 and max(ticks) < SLOTS
    return meta, r, (ticks, np.stack(o), idx, lp)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_seed(out, seed, gpu, workers, sessions, val):
    # A separate process per seed avoids sharing the optimizer, RNG or CUDA context.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    from revision.rl import _network
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    device = "cuda:0"
    torch.manual_seed(seed)
    actor = _network(2 * DIM - 1).to(device)
    critic = _network(DIM).to(device)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=.001)
    m = SimpleNamespace(actor=actor, critic=critic, opt=opt, device=device, seed=seed,
                        shuffle=torch.Generator().manual_seed(seed), path=out / str(seed))
    m.path.mkdir()
    start = time.perf_counter()

    def log(*args):
        line = " ".join(map(str, (round(time.perf_counter() - start, 3), seed, *args)))
        print(line, flush=True)
        with (m.path / "run.log").open("a", encoding="utf-8") as f:
            print(line, file=f)

    log("from scratch", "GPU", gpu, torch.cuda.get_device_name(0), "CPU workers", workers)
    rng = np.random.default_rng(seed)
    # Cycle through all training sessions before sampling the next permutation.
    count = UPDATES * BATCH
    order = np.concatenate([rng.permutation(sessions) for _ in
                            range((count + len(sessions) - 1) // len(sessions))])[:count]
    o = np.random.default_rng(seed).normal(size=(N, 2 * DIM - 1)).astype(np.float32)
    with torch.no_grad():
        np.testing.assert_allclose(logits(o, snapshot(actor)),
                                   actor(torch.from_numpy(o).to(device)).flatten().cpu().numpy(),
                                   atol=1.e-5)
    best, selected = -1., None
    train, validation, curve, losses = [], [], [], []
    references = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for epoch in range(1, UPDATES + 1):
            weights = snapshot(actor)
            batch = [pool.submit(episode, "train", str(s), int(rng.integers(1, 10**8)),
                                 weights, int(rng.integers(1, 2**61)))
                     for s in order[BATCH * (epoch - 1):BATCH * epoch]]
            results = [f.result() for f in batch]
            train.extend(dict(row, training_seed=seed, epoch=epoch) for row, _, _ in results)
            losses.append(dict(epoch=epoch, **tensor_update(m, results)))
            if epoch in (1, 4, 8) or epoch % 16 == 0:
                log("training", epoch, "of", UPDATES)
            if epoch % PERIOD:
                continue
            weights = snapshot(actor)
            tasks = [pool.submit(episode, "val", s, VAL_DRAW, weights, None) for s in val]
            rows = [dict(f.result()[0], training_seed=seed, epoch=epoch) for f in tasks]
            for row in rows:
                key = (row["pair_hash"], row["admitted"])
                assert references.setdefault(row["session"], key) == key
            score = float(np.mean([r["rate"] for r in rows]))
            if score > best + 1.e-12:
                best, selected = score, epoch
                save_actor(m, "selected")
            if epoch == UPDATES:
                save_actor(m, "terminal")
            last = train[-PERIOD * BATCH:]
            curve.append(dict(epoch=epoch, slots=epoch * SLOTS * BATCH,
                              train_rate=np.mean([r["rate"] for r in last]),
                              val_rate=score, best_score=best, chosen=selected,
                              fallbacks=sum(r["fallbacks"] for r in last)))
            validation.extend(rows)
            for name, data in (("train", train), ("validation", validation),
                               ("curve", curve), ("losses", losses)):
                write(m.path, name + ".csv", data)
            log("validation", epoch, score, "selected", selected)
    assert len(train) == count and len(validation) == UPDATES // PERIOD * len(val)
    assert len(losses) == UPDATES and len(references) == len(val)
    return dict(training_seed=seed, device=gpu, workers=workers, selected_epoch=selected,
                selected_val=best, terminal_val=score, train_episodes=len(train),
                validation_episodes=len(validation), decisions=sum(v["decisions"] for v in losses),
                train_fallbacks=sum(r["fallbacks"] for r in train),
                validation_fallbacks=sum(r["fallbacks"] for r in validation),
                **{tag + "_sha256": sha(m.path / (tag + ".npz")) for tag in TAGS})


def sources():
    names = ("study10/__init__.py", "study11/__init__.py", "study11/learn.py", "study11/policy.py",
             "study10/bounded.py", "study10/simple.py", "study10/planning.py", "study10/execution.py", "study10/safety/exact.py", "study10/priority.py", "study10/safe.py", "study10/alternatives.py", "study10/profiles.py",
             "study10/field.py", "study10/jobs.py", "study10/profiles.json", "study10/holdout.py",
             "study8/controls.py", "revision/classic.py",
             "study10/train.npy", "study10/val.npy", "study8/learn/ppo.py", "study8/sim.py",
             "study8/radio.py", "study8/traffic/meta.json", "revision/rl.py", "revision/physics.py",
             "revision/workloads.py", "opportunity/policy.py", "finish_study/engine.py")
    return {k: sha(BASE.parent / k) for k in names}


def study(out, workers):
    from study8.sim import sessions
    import torch
    if not __debug__ or not len(SEEDS) <= workers <= len(SEEDS) * BATCH:
        raise ValueError("Use 5 to 40 workers and enable Python assertions")
    n = min(4, torch.cuda.device_count())
    if not n:
        raise RuntimeError("CUDA devices required")
    devices = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(n)))).split(",")[:n]
    train, val = sessions("train"), sessions("val")
    assert len(train) == 42 and len(val) == 14 and not set(train).intersection(val)
    assignments = [(seed, devices[i % n], workers // len(SEEDS) + int(i < workers % len(SEEDS)))
                   for i, seed in enumerate(SEEDS)]
    protocol = dict(training=SEEDS, assignments=assignments, slots=SLOTS, iterations=UPDATES,
                    episodes_per_iter=BATCH, ppo_passes=4, minibatch=64, lr=.001, discount=.95,
                    gae=.95, clip=.2, entropy=.005, value=.5, max_norm=1.,
                    network="Two 64-unit SiLU layers. Actor 27 inputs, critic 14 inputs.",
                    inputs="64 common proposals. Mean and maximum displacement, current and future "
                           "link maxima aggregated by vehicle and UAV with and without queue prices, "
                           "current credit for previously granted vehicles, future credit weighted "
                           "by head bonus, common maximum-weight matching utility before travel "
                           "penalty and remaining time. Add 13 within-slot contrasts.",
                    engine="study11.policy.replay with shared candidate generation, contact scenarios, "
                           "terrain checks, preview contraction and reservation matching.",
                    train=train, validation=val, validation_draw=VAL_DRAW, validation_period=PERIOD,
                    selection="Highest mean validation delivery across 14 windows. Earliest tie within 1e-12.",
                    reward="delivered + 0.02 * grants", torch=torch.__version__, numpy=np.__version__,
                    python=sys.version, sha256=sources())
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        jobs = [pool.submit(train_seed, out, seed, gpu, count, train, val)
                for seed, gpu, count in assignments]
        summary = [j.result() for j in jobs]
    assert sources() == protocol["sha256"], "Training source changed during run"
    ref = {}
    for r in summary:
        seed = r["training_seed"]
        with (out / str(seed) / "validation.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = (row["pair_hash"], row["admitted"])
                assert ref.setdefault(row["session"], key) == key
    assert len(ref) == len(val)
    write(out, "summary.csv", summary)
    print("PASS", len(summary), "independent PPO runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    study(args.out, args.workers)
