"""One-slot, fixed-budget use of Diffusion Evolution (Zhang et al., ICLR 2025).

The authors' DDIM scheduler, Bayesian generator and energy mapping run
unchanged. They call a handful of torch functions; a NumPy stand-in supplies
those, so the release keeps no PyTorch dependency. check() compares the
stand-in with PyTorch on the upstream package.
Upstream license: Apache-2.0 with the Tufts academic-use rider, kept in upstream/.
"""

from __future__ import annotations

import builtins
import hashlib
import operator
import os
from pathlib import Path
import tempfile
import time
from types import ModuleType, SimpleNamespace
from urllib.request import urlopen

import numpy as np

NAME = "diffusion_evolution"
COMMIT = "41ac6ca3ecd3d9b30c1c8cfdfe5a379bd914dfe7"
REPOSITORY = "https://github.com/Zhangyanbo/diffusion-evolution"
PAPER = "https://openreview.net/forum?id=xVefsBbG2O"
BASE = "https://raw.githubusercontent.com/Zhangyanbo/diffusion-evolution/" + COMMIT + "/"
FOLDER = Path(__file__).resolve().parent / "upstream" / ("diffevo-" + COMMIT[:10])
HASHES = {
    "LICENSE": "9e50333d41b4abec0331dfe28ea51cbf49a0b5a95a5d121ca2d428d8e62b2853",
    "diffevo/ddim.py": "e9c1741ee6221182dceab3863335a94dff24c6f4b6980a51455beaf1fa88f871",
    "diffevo/generator.py": "486c4f282b9fc3b8c2b8931f47f5b49cc1cf2b440dc278a2ba5929a7cd0bf460",
    "diffevo/fitnessmapping.py": "e42c4556be58eb1a265cfceb2263a4cdc1e904b5b644ff17c47d76c6ca577de3",
}
ROUNDS = 4  # Evaluation rounds; the population is budget / ROUNDS.
TEMPERATURE = 0.03  # With ROUNDS, chosen on the training days by optimizer_settings.py.
NOISE = 1.0  # Upstream default.
SCALING = 1.0  # Upstream default; actions are clipped to the unit box.
_MODULES = {}
_STATE = {"rng": None}


class _Array(np.ndarray):
    def unsqueeze(self, axis):
        return np.expand_dims(self, axis)


def _tensor(x):
    return np.array(x, dtype=float).view(_Array)


def _vmap(function, in_dims):
    if in_dims != (0, 0):
        raise ValueError("Unexpected batch axes")
    return lambda a, b: np.stack([function(u, v) for u, v in zip(a, b)]).view(_Array)


def _unavailable(*args, **kwargs):
    raise NotImplementedError("Only the uniform density of the upstream default is used")


_BACKEND = SimpleNamespace(
    tensor=_tensor,
    nn=SimpleNamespace(),
    pi=np.pi,
    linspace=lambda a, b, n: np.linspace(a, b, n).view(_Array),
    ones=lambda n: np.ones(n).view(_Array),
    cat=lambda parts, dim=0: np.concatenate(parts, axis=dim).view(_Array),
    any=np.any,
    abs=np.abs,
    exp=np.exp,
    cos=np.cos,
    pow=np.power,
    sum=lambda x, dim=None: np.sum(x, axis=dim),
    norm=lambda x, dim=-1: np.linalg.norm(x, axis=dim),
    randn_like=lambda x: _STATE["rng"].standard_normal(np.shape(x)).view(_Array),
    vmap=_vmap,
)


def _verified(path, data):
    data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != HASHES[path]:
        raise ValueError("Unexpected SHA-256 for Diffusion Evolution " + path)
    return data


def _read(path):
    f = FOLDER / path
    if f.exists():
        return _verified(path, f.read_bytes())
    f.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(BASE + path, timeout=25) as response:
                data = _verified(path, response.read(1 << 20))
            break
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    with tempfile.NamedTemporaryFile(dir=f.parent, delete=False) as fp:
        fp.write(data)
    tmp = Path(fp.name)
    try:
        if not f.exists():
            os.replace(tmp, f)
        return _verified(path, f.read_bytes())
    finally:
        tmp.unlink(missing_ok=True)


def prepare():
    """Hash-check the pinned source and compile it against the NumPy stand-in."""
    source = {path: _read(path) for path in HASHES}
    if not _MODULES:

        def local_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "torch" or name.startswith("torch."):
                return _BACKEND
            if level == 1 and name == "kde":
                return SimpleNamespace(KDE=_unavailable)
            return builtins.__import__(name, globals, locals, fromlist, level)

        local = {}
        for rel, data in source.items():
            if not rel.endswith(".py"):
                continue
            stem = Path(rel).stem
            mod = ModuleType("dagfleet_diffevo_" + stem)
            mod.__file__ = str(FOLDER / rel)
            mod.__package__ = "diffevo"
            mod.__dict__["__builtins__"] = dict(vars(builtins), __import__=local_import)
            exec(compile(data, mod.__file__, "exec"), mod.__dict__)
            local[stem] = mod
        _MODULES.update(local)
    return dict(
        name=NAME,
        commit=COMMIT,
        source=REPOSITORY,
        paper=PAPER,
        sha256=HASHES.copy(),
        license="Apache-2.0 with Tufts academic-use rider",
        venue="ICLR 2025",
        rounds=ROUNDS,
        temperature=TEMPERATURE,
        noise=NOISE,
        scaling=SCALING,
        backend="NumPy/CPU",
    )


def step(x, cost_values, alpha, rng, noise=NOISE):
    """One upstream generator step from a population and its costs."""
    if not _MODULES:
        prepare()
    _STATE["rng"] = rng
    mapping = _MODULES["fitnessmapping"].Energy(temperature=TEMPERATURE)
    generator = _MODULES["generator"].BayesianGenerator(
        _tensor(x), mapping(_tensor(cost_values)), alpha
    )
    return np.asarray(generator(noise=noise))


def solve(cost, dim, budget, seed):
    """Minimize a batched one-slot cost. Every evaluated individual consumes one query."""
    dim, budget, seed = map(operator.index, (dim, budget, seed))
    if dim <= 0 or budget <= 0 or budget % ROUNDS or budget // ROUNDS < 2:
        raise ValueError("budget must be a multiple of the number of rounds")
    if not _MODULES:
        prepare()
    rng = np.random.default_rng(seed)
    best, minimum, used = None, np.inf, 0

    def evaluate(x):
        nonlocal best, minimum, used
        a = np.clip(np.asarray(x, dtype=float) * SCALING, -1.0, 1.0)
        if used + len(a) > budget:
            raise RuntimeError("Diffusion Evolution query budget exceeded")
        used += len(a)
        v = np.asarray(cost(a.copy()), dtype=float)
        if v.shape != (len(a),) or not np.isfinite(v).all():
            raise ValueError("Expected one finite cost per Diffusion Evolution individual")
        j = int(v.argmin())
        if v[j] < minimum:
            minimum, best = v[j], a[j].copy()
        return v

    x = rng.standard_normal((budget // ROUNDS, dim))
    x[0] = 0.0  # The hold is part of the first population.
    for _, alpha in _MODULES["ddim"].DDIMScheduler(num_step=ROUNDS):
        x = step(x, evaluate(x), alpha, rng)
    evaluate(x)
    if used != budget or best is None:
        raise RuntimeError("Diffusion Evolution candidate accounting failed")
    return best


def check(seed=0, population=8, dim=16, steps=8):
    """Largest gap between the stand-in and PyTorch on the installed upstream package.

    Needs torch and diffevo. Both sides receive the same schedule values and
    the same normal draws; the gap was below 1e-10 on ten seeds. Upstream
    builds its schedule in float32, which differs from ours by under 1e-7.
    """
    import torch
    from diffevo import DDIMScheduler, BayesianGenerator
    from diffevo.fitnessmapping import Energy

    prepare()
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((population, dim))
    gap = 0.0
    for _, beta in DDIMScheduler(num_step=steps):
        alpha = float(beta[0]), float(beta[1])
        values = rng.standard_normal(population)
        draw = rng.standard_normal((population, dim))
        ours = step(x, values, alpha, SimpleNamespace(standard_normal=lambda shape: draw.copy()))
        original = torch.randn_like
        torch.randn_like = lambda t: torch.as_tensor(draw, dtype=t.dtype)
        try:
            fitness = Energy(temperature=TEMPERATURE)(torch.as_tensor(values, dtype=torch.float64))
            pair = tuple(torch.tensor(v, dtype=torch.float64) for v in alpha)
            theirs = BayesianGenerator(torch.as_tensor(x, dtype=torch.float64), fitness, pair)(
                noise=NOISE
            ).numpy()
        finally:
            torch.randn_like = original
        gap = max(gap, float(np.abs(ours - theirs).max()))
        x = ours
    return gap
