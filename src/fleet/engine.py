"""Placement, admission and execution with separated prediction and measured outcomes."""

from __future__ import annotations
import hashlib, json, math, time
from collections import Counter
from dataclasses import dataclass, asdict
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment
from system_model.workloads import seedof, T
from system_model.physics import Guard, STEP, OFFSET, CAP


@dataclass(frozen=True)
class Case:
    split: str
    session: str
    seed: int
    scenario: str = "main"
    fleet: int = 4
    vehicles: int = 20
    cores: int = 16
    slots: int = 24
    start: int = 6
    radius: float = 180.0
    family: str = "all"
    velocity: bool = True


def norms(a):
    return np.sqrt((a * a).sum(axis=-1))


class Context:
    """The only object passed to placement policies. Contains no next observation."""

    def __init__(self, guard, case, ids, p, future, values):
        self.guard = guard
        self.c = case
        self.ids = ids
        self.p = p
        self.next = future
        self.q = guard.pos.copy()
        self.calls = 0
        self.f = len(self.q)
        self.remaining, self.ready, self.seconds, self.gain, self.total = values.T
        self.current = norms(self.q[:, None] - p)
        self.eligible = self.current <= case.radius + 1e-7
        self.scale = case.cores * T
        self._u = {}
        self._allocator = 1.0 / np.maximum(1.0, self.remaining / self.scale)
        self.rules = None

    def utility(self, info="volume"):
        if info != "volume":
            raise ValueError(info)
        if info not in self._u:
            z = self.remaining / self.scale
            self._u[info] = (
                (z <= 1.0 + 1e-9).astype(float)
                + 0.35 / np.maximum(z, 1.0)
                + 0.1 * np.minimum(z, 1.0)
            )
        return self._u[info]

    def bids(self, dist):
        r = self.c.radius
        return np.where(
            self.eligible & (dist <= r + 1e-7), 1.0 + self._allocator + 0.25 * (1 - dist / r), 0.0
        )

    def match(self, new):
        return self.rules.match(new)

    def scores(self, x, info="volume"):
        return self.rules.scores(x)
