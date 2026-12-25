"""PPO-C feature extraction and frozen actor inference."""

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
from fleet.engine import norms
from system_model.physics import STEP
from traces.learn.ppo import (
    SEEDS,
    N,
    DIM,
    SLOTS,
    BATCH,
    PERIOD,
    UPDATES,
    snapshot,
    logits,
    tensor_update,
    write,
)

OUT = BASE / "actors"
VAL_DRAW = 6061
TAGS = ("selected", "terminal")
assert (N, DIM, SLOTS, BATCH, PERIOD, UPDATES) == (64, 14, 60, 8, 32, 320)


def features(c):
    """14 proposal attributes and 13 within-slot contrasts for the common action set."""
    from simulator.safe import preview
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
    raw = np.column_stack(
        [
            move.mean(1),
            move.max(1),
            current.sum(1),
            now.max(2).sum(1),
            (current * price).sum(1),
            (now * price).max(2).sum(1),
            nearby.sum(1),
            future.max(2).sum(1),
            (nearby * price).sum(1),
            (future * price).max(2).sum(1),
            (current * (c.granted > 0)).sum(1),
            (nearby * c.bonus).sum(1),
            matched,
            np.full(N, c.left / c.c.slots),
        ]
    )
    rel = (raw - raw.mean(0)) / np.maximum(raw.std(0), 0.05)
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
