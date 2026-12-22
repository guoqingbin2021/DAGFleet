"""Check one-sided vertical speeds on every traversed bilinear DEM cell.

The airborne horizontal path is affine in time. On each cell the terrain
elevation on that line is quadratic, so its derivative is affine. Both
one-sided derivatives at a grid crossing are included. The trapezoid rule
on each cell bounds the integral of the convex speed norm from above.
"""

import numpy as np
from system_model.physics import Guard, DIST, T, terrain

ORIGINAL = Guard.motion


def _segments(q, y, need_distance):
    height = terrain()
    ny, nx = height.shape
    # Flatten arbitrary candidate and fleet axes. Use the same coordinate
    # convention as system_model.physics.elevation on the 5 km square.
    q, y = np.broadcast_arrays(q, y)
    shape = y.shape[:-1]
    scale = np.array([nx - 1, ny - 1]) / 5000.0
    a = q.reshape(-1, 2) * scale
    delta = (y - q).reshape(-1, 2)
    d = delta * scale
    n = len(a)
    # The extra crossing covers an exact grid start on a negative direction.
    size = int(np.ceil(np.abs(d).max())) + 1
    pos = d > 0
    grid = (np.floor(a) + pos)[:, :, None] + np.where(pos, 1.0, -1.0)[:, :, None] * np.arange(
        size
    )
    cuts = np.empty((n, 2 * size + 2))
    cuts[:, 0], cuts[:, -1] = 0.0, 1.0
    t = (grid - a[:, :, None]) / np.where(d == 0.0, 1.0, d)[:, :, None]
    t[d == 0.0] = 1.0
    cuts[:, 1:-1] = t.reshape(n, -1).clip(0.0, 1.0)
    cuts.sort(axis=1)
    # Skip zero-width intervals, including coincident x/y grid crossings.
    row, col = np.nonzero(cuts[:, 1:] > cuts[:, :-1])
    left = cuts[row, col]
    right = cuts[row, col + 1]
    mid = (left + right) * 0.5
    u, v = d[row].T
    x = a[row, 0] + mid * u
    z = a[row, 1] + mid * v
    ix = np.clip(x.astype(np.intp), 0, nx - 2)
    iy = np.clip(z.astype(np.intp), 0, ny - 2)
    h00 = height[iy, ix]
    h10 = height[iy, ix + 1]
    h01 = height[iy + 1, ix]
    cross = height[iy + 1, ix + 1] - h10 - h01 + h00
    slope = (h10 - h00) * u + (h01 - h00) * v + cross * (u * (z - iy) + v * (x - ix))
    half_range = cross * u * v * (right - left)
    # Every trajectory has at least one interval, indexed contiguously by row.
    offsets = np.r_[0, 1 + np.flatnonzero(row[1:] != row[:-1])]
    bounds = np.maximum.reduceat(np.abs(slope) + np.abs(half_range), offsets).reshape(shape)
    if not need_distance:
        return bounds
    horizontal_sq = (delta * delta).sum(1)[row]
    lo = np.sqrt(horizontal_sq + (slope - half_range) ** 2)
    hi = np.sqrt(horizontal_sq + (slope + half_range) ** 2)
    distance = np.add.reduceat(0.5 * (lo + hi) * (right - left), offsets).reshape(shape)
    return bounds, distance


def peak(q, y):
    """Exact bilinear peak in m/s, shape (candidates, fleet), one time slot."""
    return _segments(q, y, False) / T


def motion(self, a, b, slots=1):
    if slots < 1:
        raise ValueError("invalid duration")
    if not np.isfinite(b).all() or np.any((b < 0) | (b > 5000)):
        raise ValueError("invalid path endpoint")
    ax = np.sum((b[self.i] - b[self.j]) * self.axes, axis=1)
    if np.min(ax) < DIST - 1.0e-6:
        raise ValueError("dock-normal violation")
    bounds, distance = _segments(a, b, True)
    return (
        float(bounds.max() / (slots * T)),
        float(np.linalg.norm(b - a, axis=1).max() / slots),
        distance,
    )


def install():
    """Activate on every Guard instance, including return and commit rechecks."""
    Guard.motion = motion
