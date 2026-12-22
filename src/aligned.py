"""SRTM3 Eurasia, N41W009, 3 arcseconds. Resampling does not improve source resolution."""

from pathlib import Path
import math, hashlib, zipfile, sys
from scipy.ndimage import map_coordinates
import numpy as np
from traces.traffic.scan import ORIGIN
from system_model import physics
from simulator.safety import exact
from functools import lru_cache
from contextlib import contextmanager
from unittest.mock import patch

PATH = Path(__file__).with_name("porto.npy")
URL = "https://srtm.kurviger.de/SRTM3/Eurasia/N41W009.hgt.zip"


def make(p):
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == "6f56bf81e4a62a37725924859790142c726cd651594d69b09c361861da906f70"
    )
    with zipfile.ZipFile(p) as z:
        h = np.frombuffer(z.read("N41W009.hgt"), dtype=">i2").reshape(1201, 1201).astype(float)
    sx = math.pi * 6371000 / 180
    # inverse of the taxi projection. Traffic y carries an additional 300 m.
    x, y = np.meshgrid(*([np.linspace(0, 5000, 256)] * 2))
    lat = ORIGIN[1] + (y - physics.OFFSET[1] - 300) / sx
    lon = ORIGIN[0] + (x - physics.OFFSET[0]) / (sx * math.cos(math.radians(ORIGIN[1])))
    row, col = (42 - lat) * 1200, (lon + 9) * 1200
    assert (
        h[int(row.min()) : int(row.max()) + 2, int(col.min()) : int(col.max()) + 2].min() > -32768
    )
    heights = map_coordinates(h, [row, col], order=1, mode="constant", cval=np.nan)
    assert np.all(np.isfinite(heights))
    np.save(PATH, heights, allow_pickle=False)
    print(heights.min(), heights.max(), hashlib.sha256(PATH.read_bytes()).hexdigest())


@lru_cache(None)
def raster():
    return np.load(PATH, allow_pickle=False)


@contextmanager
def aligned():
    with patch.object(physics, "terrain", raster), patch.object(exact, "terrain", raster):
        assert physics.terrain() is exact.terrain()
        assert 80 < physics.elevation(np.array([2500.0, 2500.0])) < 120
        yield


if __name__ == "__main__":
    make(Path(sys.argv[1]))
