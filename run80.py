"""DAGFleet deployment parameters. Absolute returns over ALL submitted requests."""

from trial import ROOT, one, sim, radio, df, patch
from pathlib import Path
import sys, csv, time, hashlib, json, itertools
from concurrent.futures import ProcessPoolExecutor


def run_item(arg):
    panel, part, s, k, n, f, band, radius, method = arg
    with patch.object(radio, "B", band * 1.0e6):
        edge = radio.bps(radius) * 1.0e-6
        assert edge >= 8.0 - 1.0e-9
    with patch.object(df, "FAST", float(radius)):
        row = one((panel, part, s, k, True, n, f, band, method))
    assert (
        row["radius"] == radius and row["fleet"] == f and row["batch"] == n and row["band"] == band
    )
    assert row["admitted"] > 0
    row.update(edge_mbps=edge, total_mhz=f * band)
    return row
