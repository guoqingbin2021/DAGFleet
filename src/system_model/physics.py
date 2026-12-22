"""Common physical feasibility layer, including a replayable return certificate."""

from __future__ import annotations
import numpy as np
from functools import lru_cache
from .data_prepare import site_path
from .workloads import T

STEP = 12.0 * T
DIST = 180.0
RESERVE = 71928.0
CAP = 359640.0
STATIC = (CAP / 1020.0 + 6.0) * T
MOVE = (420.0 - CAP / 1020.0) / 12.0
COMPUTE = 15.0 * T
OFFSET = np.array([2500.0, 2200.0])


# World coordinates use the measured DEM. The road placement is modeled.
@lru_cache(None)
def terrain():
    with np.load(site_path(), allow_pickle=False) as f:
        if tuple(float(f[k]) for k in ("x_min", "y_min", "x_max", "y_max")) != (
            0.0,
            0.0,
            5000.0,
            5000.0,
        ):
            raise ValueError("unexpected DEM extent")
        z = f["heights"].astype(np.float64)
        if not np.isfinite(z).all():
            raise ValueError("nonfinite DEM")
        return z


def elevation(xy):
    z = terrain()
    t = np.clip(xy / 5000.0, 0.0, 1.0) * np.array([z.shape[1] - 1, z.shape[0] - 1])
    a, b = t[..., 0], t[..., 1]
    i = np.minimum(a.astype(int), z.shape[1] - 2)
    j = np.minimum(b.astype(int), z.shape[0] - 2)
    dx, dy = a - i, b - j
    return (1 - dy) * ((1 - dx) * z[j, i] + dx * z[j, i + 1]) + dy * (
        (1 - dx) * z[j + 1, i] + dx * z[j + 1, i + 1]
    )


def docks(f):
    # Nested dock coordinates; adding a server never displaces an existing one.
    stations = np.array(
        [
            [-135, 150],
            [135, 450],
            [135, 150],
            [-135, 450],
            [-135, -100],
            [135, 700],
            [135, -100],
            [-135, 700],
            [-375, 150],
            [375, 450],
        ],
        dtype=float,
    )
    if not 2 <= f <= len(stations):
        raise ValueError("fleet size")
    return stations[:f] + OFFSET


class Guard:
    def __init__(self, f):
        self.home = docks(f)
        self.i, self.j = np.triu_indices(f, 1)
        d = self.home[self.i] - self.home[self.j]
        self.axes = d / np.linalg.norm(d, axis=1)[:, None]
        self.battery = np.full(f, CAP)
        self.pos = self.home.copy()
        self.reserve_plan = self.return_plan(self.pos)
        self.energy = 0.0
        self.returning = False
        self.grounded = False
        self.left = 0
        self.shortened = 0
        self.residual_min = float("inf")
        self.min_sep = float("inf")
        self.audits = 0
        self.failures = 0
        self.max_vz = 0.0

    def project(self, raw):
        """Finite convex half-space/ball projection, followed by exact segment contraction.
        A normal fixed by each dock pair certifies the entire simultaneous return segment.
        """
        if not np.isfinite(raw).all():
            raise FloatingPointError("nonfinite action")
        q = self.pos

        def clip(x):
            d = x - q
            return np.clip(
                q + d / np.maximum(1, np.linalg.norm(d, axis=-1, keepdims=True) / STEP), 0, 5000
            )

        x = clip(raw)
        for _ in range(3):
            gap = DIST + 2.0 - np.sum((x[:, self.i] - x[:, self.j]) * self.axes, axis=-1)
            changed = np.flatnonzero((gap > 1e-8).any(axis=0))
            if not len(changed):
                break
            for k in changed:
                a, b = self.i[k], self.j[k]
                n = self.axes[k]
                shift = 0.5 * np.maximum(0, DIST + 2.0 - (x[:, a] - x[:, b]) @ n)[:, None] * n
                x[:, a] += shift
                x[:, b] -= shift
            x = clip(x)
        # Rank terrain-reachable candidates. A cheap check cannot replace
        # the 101-point audit or the joint return check on the winner.
        for _ in range(2):
            path = q + np.linspace(0.0, 1.0, 17)[:, None, None, None] * (x - q)
            rise = np.abs(np.diff(elevation(path), axis=0)).max(axis=0) * 16.0
            x = (
                q
                + (x - q) * np.minimum(1.0, 0.96 * 3.0 * T / np.maximum(1.0e-10, rise))[..., None]
            )
        start = ((q[self.i] - q[self.j]) * self.axes).sum(axis=1)
        end = ((x[:, self.i] - x[:, self.j]) * self.axes).sum(axis=-1)
        step = np.where(end < DIST + 1e-5, (start - DIST) / np.maximum(start - end, 1e-10), 1.0)
        factor = np.clip(step.min(axis=1), 0.0, 1.0)
        factor = np.where(factor < 1.0, 0.999 * factor, factor)
        return q + factor[:, None, None] * (x - q)

    def motion(self, a, b, slots=1):
        """101 samples per slot and exact horizontal separation for linear segments."""
        if not np.isfinite(b).all() or np.any((b < 0) | (b > 5000)):
            raise ValueError("invalid path endpoint")
        if slots < 1:
            raise ValueError("invalid duration")
        ax = np.sum((b[self.i] - b[self.j]) * self.axes, axis=1)
        if np.min(ax) < DIST - 1e-6:
            raise ValueError("dock-normal violation")
        xy = a + np.linspace(0.0, 1.0, 100 * slots + 1)[:, None, None] * (b - a)
        dz = np.diff(elevation(xy), axis=0)  # constant 140 m above terrain
        rise = np.abs(dz).max() * 100.0 / T
        jump = np.linalg.norm(b - a, axis=1) / slots
        distance = np.sqrt((jump / 100.0) ** 2 + dz**2).sum(axis=0)
        return rise, jump.max(), distance

    def return_plan(self, pos):
        # Return to each aircraft's own pad, then a four-slot 140 m descent.
        if np.allclose(pos, self.home, rtol=0, atol=1e-8):
            return 0, np.full(len(pos), 4 * STATIC + 140 * MOVE)
        steps = max(1, int(np.ceil(np.max(np.linalg.norm(pos - self.home, axis=1)) / STEP)))
        while steps <= 32:
            vz, s, dist = self.motion(pos, self.home, steps)
            if vz <= 3.0 + 1e-7 and s <= STEP + 1e-7:
                return steps, (steps + 4) * STATIC + MOVE * (dist + 140)
            steps = max(steps + 1, int(np.ceil(steps * vz / 3.0)))
        raise ValueError("cannot certify return")

    def check(self, goal):
        """Prepare only, no writes to the flight state."""
        q = self.pos
        for level in range(14):
            new = q + (goal - q) * (2.0**-level if level < 13 else 0.0)
            vz, s, d = self.motion(q, new)
            if vz > 3.0 + 1e-7 or s > STEP + 1e-7:
                continue
            try:
                plan = self.return_plan(new)
            except ValueError:
                continue
            cost = STATIC + MOVE * d
            if np.min(self.battery - cost - COMPUTE - plan[1]) >= RESERVE:
                return new, cost, plan, level, vz
        return None

    def commit(self, checked, load):
        new, cost, plan, level, vz = checked
        n, ret = plan
        if (
            self.returning
            or self.grounded
            or new.shape != self.pos.shape
            or not np.isfinite(self.battery).all()
            or any(
                a.shape != self.battery.shape or not np.isfinite(a).all()
                for a in (cost, ret, load)
            )
            or not np.isfinite(new).all()
            or not np.isfinite(vz)
            or not 0 <= vz <= 3.0 + 1e-6
            or np.any(cost < STATIC - 1e-8)
            or np.any(ret < 4 * STATIC + 140 * MOVE - 1e-8)
            or not isinstance(n, int)
            or not 0 <= n <= 32
        ):
            raise ValueError("malformed motion certificate")
        # Validate a detached certificate before the state transition.
        expected = self.return_plan(new)
        rise, _, distance = self.motion(self.pos, new)
        if (
            n != expected[0]
            or not np.allclose(ret, expected[1], atol=1e-6, rtol=0)
            or abs(vz - rise) > 1e-6
            or not np.allclose(cost, STATIC + MOVE * distance, atol=1e-6, rtol=0)
        ):
            raise ValueError("certificate does not match transition")
        self.audits += 1
        if (
            vz > 3.0 + 1.0e-6
            or np.max(np.linalg.norm(new - self.pos, axis=1)) > STEP + 1.0e-6
            or np.min(((new[self.i] - new[self.j]) * self.axes).sum(axis=1)) < DIST - 1.0e-6
        ):
            self.failures += 1
            raise ArithmeticError("unsafe transition at commit")
        if not np.isfinite(load).all() or np.min(load) < 0 or np.max(load) > 1 + 1e-7:
            raise ValueError("invalid service load")
        charge = cost + COMPUTE * load**3
        margin = self.battery - charge - plan[1] - RESERVE
        if margin.min() < -1e-6:
            raise ArithmeticError("energy certificate failed")
        self.residual_min = min(self.residual_min, float(margin.min()))
        self.min_sep = min(
            self.min_sep, float(np.min(((new[self.i] - new[self.j]) * self.axes).sum(axis=1)))
        )
        self.max_vz = max(self.max_vz, float(vz))
        self.battery -= charge
        self.energy += float(charge.sum())
        self.pos = new.copy()
        self.reserve_plan = n, ret.copy()
        self.shortened += int(level > 0)

    def begin_return(self):
        """Execute the stored, jointly checked plan. No credit during return or on ground."""
        if self.returning or self.grounded:
            return
        if not np.isfinite(self.battery).all():
            raise ArithmeticError("invalid return battery")
        self.max_vz = max(self.max_vz, 140.0 / (4 * T))
        n, cost = self.reserve_plan
        expected = self.return_plan(self.pos)
        if (
            n != expected[0]
            or cost.shape != self.battery.shape
            or not np.allclose(cost, expected[1], atol=1e-6, rtol=0)
        ):
            raise ArithmeticError("invalid return certificate")
        if np.any(self.battery - cost < RESERVE - 1e-6):
            raise ArithmeticError("lost reserve")
        if n:
            vz, step, dist = self.motion(self.pos, self.home, n)
            if vz > 3.0 + 1e-6 or step > STEP + 1e-6:
                raise ArithmeticError("invalid return")
            if not np.allclose(cost, (n + 4) * STATIC + MOVE * (dist + 140), atol=1e-6, rtol=0):
                raise ArithmeticError("return energy mismatch")
            self.max_vz = max(self.max_vz, float(vz))
        self.route = np.linspace(self.pos, self.home, n + 1)[1:]
        self.left = n + 4
        self.returning = True
        self.battery -= cost
        self.energy += float(cost.sum())

    def idle_step(self):
        if not self.returning:
            return
        if self.left > 4:
            self.pos = self.route[len(self.route) + 4 - self.left].copy()
        self.left -= 1
        if self.left == 0:
            self.returning = False
            self.grounded = True
            self.pos = self.home.copy()
