"""One-slot, fixed-budget use of CMA-ES with learning rate adaptation.

Nomura, Akimoto and Ono, ACM Trans. Evol. Learn. Optim. 5(1), 2025,
doi:10.1145/3698203 (first presented at GECCO 2023). The authors' CMA class
runs unchanged with lr_adapt=True and its default population size.
"""

from __future__ import annotations

import hashlib
import operator
import os
from pathlib import Path
import tempfile
import time
from types import ModuleType
from urllib.request import urlopen

import numpy as np

NAME = "lra_cma_es"
VERSION = "0.13.1"
COMMIT = "f86f8b4b2eef8499ddd72ec749d4a4cdfbb37e19"
REPOSITORY = "https://github.com/CyberAgentAILab/cmaes"
PAPER = "https://doi.org/10.1145/3698203"
BASE = "https://raw.githubusercontent.com/CyberAgentAILab/cmaes/" + COMMIT + "/"
FOLDER = Path(__file__).resolve().parent / "upstream" / ("cmaes-" + COMMIT[:10])
HASHES = {
    "LICENSE": "f37ff0eaa67cd538d2fac0e5868e412bd17973d3261ec8ff7e8116dc69eab695",
    "cmaes/_cma.py": "a0f27c93e7a6b1dffd1097fa4adcc2026b396adcc50d21b8121edb01228a5be5",
}
SIGMA = 0.25  # Initial step, chosen on the training days by optimizer_settings.py.
_MODULE = None


def _verified(path, data):
    data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != HASHES[path]:
        raise ValueError("Unexpected SHA-256 for cmaes " + path)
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
    """Hash-check the pinned source and its license. Only missing files are fetched."""
    global _MODULE
    source = {path: _read(path) for path in HASHES}
    if _MODULE is None:
        mod = ModuleType("dagfleet_lra_cma")
        mod.__file__ = str(FOLDER / "cmaes/_cma.py")
        exec(compile(source["cmaes/_cma.py"], mod.__file__, "exec"), mod.__dict__)
        _MODULE = mod
    return dict(
        name=NAME,
        version=VERSION,
        commit=COMMIT,
        source=REPOSITORY,
        paper=PAPER,
        sha256=HASHES.copy(),
        license="MIT",
        lr_adapt=True,
        sigma0=SIGMA,
    )


def solve(cost, dim, budget, seed):
    """Minimize a batched one-slot cost. The hold and every sampled row consume one query."""
    dim, budget, seed = map(operator.index, (dim, budget, seed))
    if dim <= 0 or budget <= 0:
        raise ValueError("dim and budget must be positive")
    if _MODULE is None:
        prepare()
    best, minimum, used = None, np.inf, 0

    def evaluate(x):
        nonlocal best, minimum, used
        if used + len(x) > budget or not np.all(np.abs(x) <= 1.0):
            raise RuntimeError("LRA-CMA-ES action or query budget exceeded")
        used += len(x)
        v = np.asarray(cost(x.copy()), dtype=float)
        if v.shape != (len(x),) or not np.isfinite(v).all():
            raise ValueError("Expected one finite cost per LRA-CMA-ES candidate")
        j = int(v.argmin())
        if v[j] < minimum:
            minimum, best = v[j], x[j].copy()
        return v

    evaluate(np.zeros((1, dim)))
    es = _MODULE.CMA(
        mean=np.zeros(dim),
        sigma=SIGMA,
        bounds=np.tile([-1.0, 1.0], (dim, 1)),
        seed=seed % (2**32),
        lr_adapt=True,
    )
    while used + es.population_size <= budget:
        x = np.stack([es.ask() for _ in range(es.population_size)])
        v = evaluate(x)
        es.tell(list(zip(x, v.tolist())))
    left = budget - used
    if left:
        # Spend the remainder on the distribution mean and fresh samples.
        tail = [np.clip(es.mean, -1.0, 1.0)] + [es.ask() for _ in range(left - 1)]
        evaluate(np.stack(tail))
    if used != budget or best is None:
        raise RuntimeError("LRA-CMA-ES candidate accounting failed")
    return best
