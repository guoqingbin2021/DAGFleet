"""Budgeted one-slot adaptation of Pan et al., NeurIPS 2024, MBD.
The pinned reverse step is executed on a NumPy backend.
"""

from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace
from tempfile import NamedTemporaryFile
import time
from urllib.request import urlopen

import numpy as np
from scipy.special import softmax

NAME = "MBD"
PAPER = "https://papers.nips.cc/paper_files/paper/2024/hash/6a5c38a730b17f3827c09cf6b192be04-Abstract-Conference.html"
COMMIT = "c1eb913783f1713f7a1ebb657b34e0188d52cd8b"
REPOSITORY = "https://github.com/LeCAR-Lab/model-based-diffusion"
_ROOT = Path(__file__).resolve().parent / "upstream"
_PLANNER = "mbd/planners/mbd_planner.py"
_HASHES = {
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    _PLANNER: "ce08825dc0715c0a06bb02f5dfddb07fa1047f01c39e0a23afaa131df9bf8829",
}
_BASE = "https://raw.githubusercontent.com/LeCAR-Lab/model-based-diffusion/" + COMMIT + "/"


def _verified(name, data):
    data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != _HASHES[name]:
        raise ValueError(f"MBD SHA256 mismatch for {name} at {COMMIT}")
    return data


def _source(name):
    path = _ROOT / name
    if path.is_file():
        return _verified(name, path.read_bytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urlopen(_BASE + name, timeout=20) as response:
                data = _verified(name, response.read(100_000))
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return data


@lru_cache(maxsize=1)
def _reverse_code(source):
    """Compile only the verified nested step. The Brax/CLI setup never runs."""
    filename = str(_ROOT / _PLANNER)
    tree = ast.parse(source, filename)
    (run,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_diffusion"
    ]
    (step,) = [n for n in run.body if isinstance(n, ast.FunctionDef) and n.name == "reverse_once"]
    step.decorator_list = []  # No JAX JIT, NumPy CPU backend.
    module = compile(ast.Module(body=[step], type_ignores=[]), filename, "exec")
    (code,) = [c for c in module.co_consts if getattr(c, "co_name", None) == "reverse_once"]
    return code


_CODE = None


def prepare():
    """Check the official source and its license. Only missing files are fetched."""
    _source("LICENSE")
    global _CODE
    _CODE = _reverse_code(_source(_PLANNER))
    return dict(
        name=NAME,
        paper=PAPER,
        doi="10.52202/079017-1846",
        repository=REPOSITORY,
        commit=COMMIT,
        sha256=dict(_HASHES),
        license="Apache-2.0",
        venue="NeurIPS 2024",
        horizon=1,
        backend="NumPy/CPU",
        temperature=0.1,
        max_reverse_calls=8,
    )


# The upstream inner planner takes a batch of actions. The project cost is
# already vectorized across that dimension, so a second map is unnecessary.
def _batched_rollout(function, in_axes):
    if in_axes != (None, 0):
        raise ValueError("Unexpected MBD batch axes")
    return function


_NUMPY_API = SimpleNamespace(
    random=SimpleNamespace(
        split=lambda rng: (rng, rng), normal=lambda rng, shape: rng.standard_normal(shape)
    ),
    nn=SimpleNamespace(softmax=softmax),
    vmap=_batched_rollout,
)
_ALPHA = 1.0 - np.linspace(1e-4, 1e-2, 100)
_ABAR = _ALPHA.cumprod()
_SIGMA = np.sqrt(1.0 - _ABAR)


def solve(cost, dim, budget, seed):
    """Minimize a batched one-slot cost. Each evaluated row consumes one query."""
    if any(
        isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x <= 0
        for x in (dim, budget)
    ):
        raise ValueError("dim and budget must be positive integers")
    if _CODE is None:
        prepare()
    code = _CODE
    dim, budget = int(dim), int(budget)
    rng = np.random.default_rng(seed)
    best, minimum, used = None, np.inf, 0

    def rollout(_state, actions):
        nonlocal best, minimum, used
        x = actions[:, 0, :]
        if used + len(x) > budget or not np.all(np.abs(x) <= 1.0):
            raise RuntimeError("MBD action or query budget exceeded")
        used += len(x)
        v = np.asarray(cost(x.copy()), dtype=np.float64)
        if v.shape != (len(x),) or not np.isfinite(v).all():
            raise ValueError("MBD requires one finite cost per candidate")
        j = int(v.argmin())
        if v[j] < minimum:
            minimum, best = v[j], x[j].copy()
        return -v[:, None], None

    args = SimpleNamespace(Hsample=1, Nsample=1, temp_sample=0.1, enable_demo=False)
    reverse_once = FunctionType(
        code,
        dict(
            __builtins__={"__import__": __import__},
            args=args,
            Nu=dim,
            jnp=np,
            jax=_NUMPY_API,
            alphas=_ALPHA,
            alphas_bar=_ABAR,
            sigmas=_SIGMA,
            rollout_us=rollout,
            state_init=None,
        ),
    )
    center = np.zeros((1, dim))
    rollout(None, center[None])
    terminal = budget >= 4
    particles = budget - 1 - int(terminal)
    if particles:
        rounds = min(8, max(1, particles // 4))
        count, extra = divmod(particles, rounds)
        times = np.rint(np.linspace(99, 1, rounds)).astype(int)
        for j, t in enumerate(times):
            args.Nsample = count + (j < extra)
            (_, rng, center), _ = reverse_once((int(t), rng, center), None)
        if terminal:
            rollout(None, np.clip(center[None], -1, 1))
    if used != budget or best is None:
        raise RuntimeError("MBD candidate accounting failed")
    return best
