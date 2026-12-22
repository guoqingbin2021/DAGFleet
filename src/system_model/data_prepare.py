"""SRTM3 N29E117 for the terrain stress test. The local N41W009 tile is loaded in aligned.py.
Farr et al., The Shuttle Radar Topography Mission, doi:10.1029/2005RG000183.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


def site_path():
    return Path(__file__).resolve().parents[1] / "data/dem_terrain.npz"


@dataclass(frozen=True)
class Frame:
    """One observed boundary. Locations and speeds retain their original scale."""

    time: float
    ids: list[str]
    positions: np.ndarray
    speeds: np.ndarray
