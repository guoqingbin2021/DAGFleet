"""One-step, finite-pool use of the authors' DRE-BO-SSL (ICML 2025) code."""

from __future__ import annotations

import builtins
import hashlib
import operator
import os
from pathlib import Path
import tempfile
from threading import RLock
import time
from types import ModuleType
from urllib.request import urlopen

import numpy as np

NAME = "dre_bo_ssl"
COMMIT = "8857d0c0430580b411ca1ee78c010ba8d5e9d67a"
REPOSITORY = "https://github.com/jungtaekkim/DRE-BO-SSL"
PAPER = "https://proceedings.mlr.press/v267/kim25c.html"
BASE = "https://raw.githubusercontent.com/jungtaekkim/DRE-BO-SSL/" + COMMIT + "/"
FOLDER = Path(__file__).resolve().parent / "upstream" / ("DRE-" + COMMIT[:10])
HASHES = {
    "LICENSE": "29a70e7461db1ac0112c99883f93a6be8551403afab575e06afb54b5490dd57d",
    "src/models.py": "394a2f1c02edd9d5a8ddcef4c622c25987989326aff607b0bc8b95864972c964",
    "src/datasets.py": "5fa96c9939f06eea1bc5e97df1e90d2c5878d09aa0b519f23d55a12aed76a83b",
    "src/utils_ssl.py": "33a7cd826e1c3cf85afe474af424afe28bd493dd5f9c5566059e3a7588a8a098",
    "src/compute_entropy.py": "3f4038a0db719cce54560ea800d53440901a74ecba1f8e08013f3e0926f48686",
    "src/ssl_pool.py": "794f55f5fad035cc548c47dc0086900288b515b716e4bafbda4dfec97a8b892c",
}
_LOCK = RLock()
_MODULES = {}


def _verified(path, data):
    if hashlib.sha256(data).hexdigest() != HASHES[path]:
        raise ValueError("Unexpected SHA-256 for DRE-BO-SSL " + path)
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
    """Hash-check original source, isolating its absolute local module imports."""
    with _LOCK:
        source = {path: _read(path) for path in HASHES}
        if not _MODULES:
            local = {}

            def sibling_import(name, globals=None, locals=None, fromlist=(), level=0):
                if not level and name in local:
                    return local[name]
                return builtins.__import__(name, globals, locals, fromlist, level)

            for rel, data in source.items():
                if not rel.endswith(".py"):
                    continue
                stem = Path(rel).stem
                mod = ModuleType("dagfleet_dre_" + stem)
                mod.__file__ = str(FOLDER / rel)
                mod.__dict__["__builtins__"] = dict(vars(builtins), __import__=sibling_import)
                exec(compile(data, mod.__file__, "exec"), mod.__dict__)
                local[stem] = mod
            _MODULES.update(local)
        return dict(
            name=NAME,
            commit=COMMIT,
            source=REPOSITORY,
            paper=PAPER,
            sha256=HASHES.copy(),
            license="MIT",
        )


def solve(cost, dim, budget, seed):
    """Sequential pool acquisition with a charged hold and fixed online RBF width."""
    dim, budget, seed = map(operator.index, (dim, budget, seed))
    if dim <= 0 or budget <= 0:
        raise ValueError("dim and budget must be positive")
    if not _MODULES:
        prepare()
    rng = np.random.default_rng(seed)
    n_init = min(budget, max(4, min(16, budget // 4)))
    pool = rng.uniform(-1.0, 1.0, (budget + 128, dim))
    pool[0] = 0
    x = np.empty((budget, dim), dtype=float)
    y = np.empty(budget, dtype=float)
    x[:n_init] = pool[:n_init]
    available = np.ones(len(pool), dtype=bool)
    available[:n_init] = False

    def evaluate(start, end):
        z = np.asarray(cost(x[start:end].copy()), dtype=float)
        if z.shape != (end - start,) or not np.isfinite(z).all():
            raise ValueError("Expected one finite cost per DRE-BO-SSL proposal")
        y[start:end] = z

    evaluate(0, n_init)
    for i in range(n_init, budget):
        labels = _MODULES["datasets"].get_dataset(x[:i], y[:i])[0]
        if np.all(labels == labels[0]):
            # No binary target exists yet. Draw uniformly without replacement.
            j = rng.choice(np.flatnonzero(available))
        else:
            point, _, _, _ = _MODULES["ssl_pool"].bo_ssl_pool(
                "label_spreading",
                "dagfleet",
                x[:i],
                y[:i],
                pool,
                seed % (2**32 - 1002),
                gamma=0.5,
                num_subset=128,
            )
            match = np.flatnonzero(np.all(pool == point, axis=1) & available)
            if match.size != 1:
                raise RuntimeError("DRE-BO-SSL produced a nonunique or repeated point")
            j = match[0]
        available[j] = False
        x[i] = pool[j]
        evaluate(i, i + 1)
    return x[y.argmin()].copy()
