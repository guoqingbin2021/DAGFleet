"""Porto taxi observations at a slot boundary."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Frame:
    """One observed boundary. Locations and speeds retain their original scale."""

    time: float
    ids: list[str]
    positions: np.ndarray
    speeds: np.ndarray
