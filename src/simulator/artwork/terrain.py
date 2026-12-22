from pathlib import Path
import csv, gzip
import numpy as np
from system_model.physics import T, elevation, terrain

DATA = Path(__file__).resolve().parents[1] / "flightcompare"


def worst_segment():
    with gzip.open(DATA / "violations.csv.gz", "rt", encoding="utf8", newline="") as f:
        row = max(csv.DictReader(f), key=lambda r: float(r["v_exact"]))
    assert row["arm"] == "legacy" and row["stage"] == "flight"
    assert (row["session"], row["seed"], row["t"], row["aircraft"]) == (
        "porto:20130928_0830",
        "946",
        "56",
        "3",
    )
    a, b = [np.array([float(row["x" + i]), float(row["y" + i])]) for i in ("0", "1")]
    # Determine every DEM cell boundary over the first 1/100 of this 15 s slot.
    crossings = []
    for lo, hi, n in zip(a, b, terrain().shape[::-1]):
        t = (np.linspace(0.0, 5000.0, n) - lo) / (hi - lo)
        crossings.extend(t[(t > 0) & (t < 0.01)])
    assert len(crossings) == 1
    ts = 1000 * T * np.array([0.0, crossings[0], 0.01])

    def drop(milliseconds):
        p = a + np.asarray(milliseconds)[..., None] * (b - a) / (1000 * T)
        return 100 * (elevation(a) - elevation(p))

    # Derive exact one-sided speeds from the quadratic heights within each cell.
    v0, vm, v1 = [drop(x) for x in (ts[:-1], 0.5 * (ts[:-1] + ts[1:]), ts[1:])]
    left = (4 * vm - v1 - 3 * v0) * 10 / np.diff(ts)
    right = (3 * v1 - 4 * vm + v0) * 10 / np.diff(ts)
    np.testing.assert_allclose(left, right, atol=1.0e-7)
    assert abs(right[0] - float(row["v_exact"])) < 1.0e-7
    assert abs(left[1]) < 1.0e-7
    mean = 10 * float(drop(ts[-1])) / ts[-1]
    assert mean < 3 < right[0]
    print(
        "Worst archived motion",
        row["session"],
        "seed",
        row["seed"],
        "slot and UAV (zero-based)",
        row["t"],
        row["aircraft"],
        "crossing ms",
        ts[1],
        "drop cm",
        drop(ts[-1]),
        "mean m/s",
        mean,
        "limits m/s",
        right[0],
        left[1],
    )
    return ts, drop(ts), mean, right[0], abs(left[1])


def dates():
    with (DATA / "date.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "all"]
    with (DATA / "summary.csv").open(encoding="utf8", newline="") as f:
        summary = {r["arm"]: r for r in csv.DictReader(f) if r["scope"] == "all"}
    out = {}
    for arm in ("legacy", "current"):
        data = sorted([r for r in rows if r["arm"] == arm], key=lambda r: r["date"])
        assert [r["date"] for r in data] == [
            f"2013{m:02d}{d:02d}" for m in (9, 11) for d in range(1, 29)
        ]
        hits, total = [sum(int(r[k]) for r in data) for k in ("over", "slots")]
        assert hits == int(summary[arm]["over"]) and total == int(summary[arm]["slots"])
        assert all(int(r["episodes"]) == 10 for r in data)
        out[arm] = np.array([float(r["over_pct"]) for r in data]), hits, total
    return out
