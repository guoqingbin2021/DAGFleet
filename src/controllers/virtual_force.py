"""Controlled VTUDA deployment adaptations, not full-system reproductions.

Reference: Liang et al., ICCCN 2023, doi:10.1109/ICCCN58024.2023.10230178.
Public version: doi:10.17605/OSF.IO/GYFDX, Sec. IV, pp. 9--13.
The paper describes the force terms and direction but does not supply a
numerical step in the archived manuscript. We choose it on validation.
Uses five frozen GRU checkpoints for one-step prediction.
"""

from __future__ import annotations
from . import BASE, policy
from traces import sim
from simulator import safe
from system_model.physics import STEP, OFFSET, DIST, RESERVE
from fleet.engine import norms
from scipy.special import expit
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, json, time, hashlib
import numpy as np

OUT = BASE / "virtual"
HISTORY = 5
HIDDEN = 32
LAYERS = 3
SEEDS = (841, 842, 843, 844, 845)
STEPS = (0.25, 0.5, 1.0)
BATCH = 256
EPOCHS = 50
LR = 0.002
ARMS = ("VTUDA",)


def feature(past, ids):
    """Position, clipped displacement, change in displacement, valid-observation bit.

    The caller only passes up to five observations ending at the current slot.
    Differences are zero on the first observation. Older padding is all zero.
    """
    assert 1 <= len(past) <= HISTORY
    out = np.zeros((len(ids), HISTORY, 7), dtype=np.float32)
    for i, v in enumerate(ids):
        pos = delta = None
        for n, frame in enumerate(past, HISTORY - len(past)):
            if v not in frame:
                pos = delta = None
                continue
            p = frame[v]
            d = np.zeros(2) if pos is None else p - pos
            d = d / max(1.0, np.linalg.norm(d) / 400.0)
            out[i, n, :2] = (p - OFFSET) / 600.0
            out[i, n, 2:4] = d / 90.0
            if delta is not None:
                out[i, n, 4:6] = (d - delta) / 90.0
            out[i, n, 6] = 1.0
            pos = p
            delta = d
    assert np.all(out[:, -1, -1] == 1)
    return out


@lru_cache(None)
def path(folder, seed):
    return folder / ("gru_" + str(seed) + ".npz")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def predict(x, w):
    """NumPy evaluation of the three-layer encoder and one decoder step."""

    def step(name, z, h):
        for i in range(LAYERS):

            def get(n):
                return w[name + "." + n + "_l" + str(i)]

            a = z @ get("weight_ih").T + get("bias_ih")
            b = h[i] @ get("weight_hh").T + get("bias_hh")
            r, g = np.split(expit(a[:, : 2 * HIDDEN] + b[:, : 2 * HIDDEN]), 2, axis=1)
            q = np.tanh(a[:, 2 * HIDDEN :] + r * b[:, 2 * HIDDEN :])
            z = h[i] = q + g * (h[i] - q)
        return z

    h = np.zeros((LAYERS, len(x), HIDDEN), dtype=np.float32)
    for v in x.transpose(1, 0, 2):
        step("enc", v, h)
    z = step("dec", x[:, -1], h)
    return z @ w["readout.weight"].T + w["readout.bias"]


def models(folder):
    def model(seed):
        with np.load(path(folder, seed), allow_pickle=False) as a:
            return dict(a)

    return [model(seed) for seed in SEEDS]


def loss(dist):
    # Same path-loss convention as traces.radio: 2.4 GHz, 20 dB excess.
    return 20.0 * np.log10(4.0 * np.pi * 2.4e9 * dist / 3.0e8) + 20.0


def forces(c, pos, live):
    """Eqs. (12)--(15), adapted to one-link aircraft and common radio physics.

    Connected load uses current closest in-range association capped at one.
    An occupied or battery-constrained aircraft attracts its peers. The
    incoming force on i uses the state of the peer emitting the pull.
    Distances are metres, logs in forces are natural. We use horizontal
    separation between aircraft and slant range for car links. Zero-length
    vectors contribute zero. The mean vehicle path loss uses reachable
    forecasts within one step plus a radio radius. Aircraft with none use
    every live forecast to avoid a dead zone. Scenario weights include exits.
    """
    links = c.eligible
    served = np.zeros(c.f)
    for j in np.flatnonzero(links.any(axis=0)):
        served[c.current[:, j].argmin()] = 1.0
    # Peer attraction and repulsion. Diagonal entries contribute zero.
    delta = c.q[None, :, :] - c.q[:, None, :]
    d = norms(delta)
    np.fill_diagonal(d, 2.0)
    l = loss(d)
    np.fill_diagonal(l, 0.0)
    charge = np.exp(served) * (RESERVE / c.guard.battery) * (l.sum(axis=1) / (c.f - 1))
    pairs = charge[None, :] / np.log(d) - 10.0 * np.exp(-d / DIST)
    ff = (pairs[..., None] * delta / d[..., None]).sum(axis=1)
    # Attraction to predicted cars. The vehicle loss is averaged for each
    # aircraft across cars and live draws, then weighted by inverse log range.
    rel = pos[None] - c.q[:, None, None, :]
    dist = norms(rel)
    slant = np.hypot(140.0, dist)
    weight = live[None] * (dist <= STEP + c.c.radius)
    weight = np.where((weight.sum(axis=(1, 2)) == 0)[:, None, None], live[None], weight)
    avg = (loss(slant) * weight).sum(axis=(1, 2)) / np.maximum(weight.sum(axis=(1, 2)), 1.0e-12)
    pull = avg[:, None, None] * weight / np.log(slant) / pos.shape[1]
    ff += ((pull / np.maximum(dist, 1.0e-8))[..., None] * rel).sum(axis=(1, 2))
    return ff


def run_one(args):
    arm, step, part, s, k, folder = args
    assert arm in ARMS and step in STEPS
    predictors = models(folder)

    def choose(c, draw):
        policy.matrices(c, c.q[None])
        pos, live = c.scenarios
        if predictors:
            t = 60 - c.left
            frames = sim.obs(part, s)[max(0, t - HISTORY + 1) : t + 1]
            assert np.array_equal(c.p, np.asarray([frames[-1][v] for v in c.ids]))
            x = feature(frames, c.ids)
            delta = 90.0 * np.mean([predict(x, w) for w in predictors], axis=0)
            pos = (c.p + delta)[:, None]
            live = live.mean(axis=1, keepdims=True)
        f = forces(c, pos, live)
        target = step * STEP * f / np.maximum(norms(f)[:, None], 1.0e-10)
        y = safe.preview(c, c.guard.project(c.q + STEP * c.proposals))
        err = ((y - c.q - target) ** 2).sum(axis=(1, 2))
        assert err.shape == (64,) and np.isfinite(err).all()
        return c.proposals[err.argmin()]

    r, _ = policy.replay(part, s, k, policy=choose, base=arm)
    assert r["calls"] == 64 * r["decisions"] and r["timeout"] == r["fallbacks"] == 0
    assert r["min_margin"] >= -1e-6 and r["min_sep"] >= DIST - 1e-6 and r["max_vz"] <= 3.000001
    r.update(arm=arm, step=step)
    return r
