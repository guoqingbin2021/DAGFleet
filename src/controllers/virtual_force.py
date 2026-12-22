"""Controlled VTUDA deployment adaptations, not full-system reproductions.

Reference: Liang et al., ICCCN 2023, doi:10.1109/ICCCN58024.2023.10230178.
Public version: doi:10.17605/OSF.IO/GYFDX, Sec. IV, pp. 9--13.
The paper describes the force terms and direction but does not supply a
numerical step in the archived manuscript. We choose it on validation.
Use run.py --train-gru for centralized one-step predictors. Replaying saved predictors requires no torch.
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
def dataset(part):
    assert part in ("train", "val")
    xx = []
    yy = []
    ss = sim.sessions(part)
    assert len(ss) == (42 if part == "train" else 14)
    for s in ss:
        frames = sim.obs(part, s)
        for k in range(59):
            now = frames[k]
            future = frames[k + 1]
            ids = [v for v in now if v in future]
            if ids:
                xx.append(feature(frames[max(0, k - HISTORY + 1) : k + 1], ids))
                yy.extend((future[v] - now[v]) / 90.0 for v in ids)
    return np.concatenate(xx), np.asarray(yy, dtype=np.float32)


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


def options():
    return dict(
        training_seeds=list(SEEDS),
        history=HISTORY,
        width=HIDDEN,
        layers=LAYERS,
        input="Five (position, clipped displacement, change in clipped displacement, present) samples through the current boundary. Leading padding. Output is the next displacement, in 90 m units.",
        epochs=EPOCHS,
        batch=BATCH,
        loss="mean squared displacement per coordinate",
        optimizer="Adam",
        lr=LR,
        clip=1.0,
        encoder="Three GRU layers. All encoder states initialize their decoder counterparts. One decoder step consumes the last input. Linear readout.",
        train=sim.sessions("train"),
        validation=sim.sessions("val"),
        selection="Minimum validation displacement MSE, earliest tie. Only visible consecutive pairs of the first 59 transitions in each May window enter displacement fitting and validation. No test observations used for fitting or selection.",
    )


def train(out, device):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(device)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.GRU(7, HIDDEN, LAYERS, batch_first=True)
            self.dec = nn.GRU(7, HIDDEN, LAYERS, batch_first=True)
            self.readout = nn.Linear(HIDDEN, 2)

        def forward(self, x):
            _, h = self.enc(x)
            a, _ = self.dec(x[:, -1:], h)
            return self.readout(a[:, 0])

    out.mkdir(parents=True, exist_ok=True)
    assert not set(sim.sessions("train")).intersection(sim.sessions("val"))
    train_x, train_y = dataset("train")
    val_x, val_y = dataset("val")
    print("Samples", len(train_x), len(val_x), device, flush=True)
    x, y, v, z = (torch.from_numpy(q).to(dev) for q in (train_x, train_y, val_x, val_y))
    spec = options() | dict(
        torch=str(torch.__version__),
        device=device,
        training_rows=len(x),
        validation_rows=len(v),
        data_sha256=[
            hashlib.sha256(q.tobytes()).hexdigest() for q in (train_x, train_y, val_x, val_y)
        ],
    )
    (out / "training.json").write_text(json.dumps(spec, indent=2), encoding="utf8")
    for seed in SEEDS:
        p = path(out, seed)
        f = p.with_suffix(".csv")
        if p.exists() and f.exists():
            continue
        assert not p.exists() and not f.exists()
        torch.manual_seed(seed)
        net = Network().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        rows = []
        best = float("inf")
        for ep in range(1, EPOCHS + 1):
            net.train()
            total = torch.zeros((), device=dev)
            for ids in torch.randperm(len(x), device=dev).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss = (net(x[ids]) - y[ids]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                total += loss.detach() * len(ids)
            net.eval()
            with torch.no_grad():
                pred = net(v)
                val = (pred - z).square().mean().item()
                rows.append(
                    dict(
                        seed=seed,
                        epoch=ep,
                        train_mse=total.item() / len(x),
                        val_mse=val,
                        val_rmse_m=90.0 * np.sqrt(val * 2),
                    )
                )
                if val < best:
                    best = val
                    weights = {
                        k: e.detach().cpu().numpy().copy() for k, e in net.state_dict().items()
                    }
                    ref = pred.cpu().numpy().copy()
                    epoch = ep
        err = np.max(np.abs(predict(val_x, weights) - ref))
        assert err < 2.0e-5, err
        np.savez_compressed(p, **weights)
        from traces.learn.ppo import write

        write(f.parent, f.name, rows)
        print("Training", seed, epoch, 90.0 * np.sqrt(best * 2), flush=True)
    check_fit(out)


@lru_cache(None)
def models(folder):
    def model(seed):
        with np.load(path(folder, seed), allow_pickle=False) as a:
            return dict(a)

    return [model(seed) for seed in SEEDS]


def check_fit(folder):
    x, y = dataset("val")
    stats = json.loads((folder / "training.json").read_bytes())
    assert all(stats[k] == v for k, v in options().items())
    assert stats["data_sha256"] == [
        hashlib.sha256(z.tobytes()).hexdigest() for z in (*dataset("train"), x, y)
    ]
    outputs = []
    selected = {}
    for seed, w in zip(SEEDS, models(folder)):
        q = path(folder, seed)
        import csv

        with q.with_suffix(".csv").open() as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == EPOCHS
        best = min(rows, key=lambda z: float(z["val_mse"]))
        out = predict(x, w)
        assert abs(((out - y) ** 2).mean() - float(best["val_mse"])) < 2.0e-5
        outputs.append(out)
        selected[str(seed)] = dict(
            epoch=int(best["epoch"]),
            validation_rmse_m=float(best["val_rmse_m"]),
            weights_sha256=sha(q),
        )
    err = (np.mean(outputs, axis=0) - y) * 90.0
    return dict(
        selected=selected,
        validation_pairs=len(x),
        rmse_m=float(np.sqrt((err**2).sum(1).mean())),
        mean_euclidean_m=float(norms(err).mean()),
        persistence_rmse_m=float(np.sqrt((y**2).sum(1).mean()) * 90.0),
    )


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
