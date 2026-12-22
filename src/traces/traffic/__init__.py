"""Porto 15-second fixes in local coordinates, UCI repository, DOI 10.24432/C55W25.
Moreira-Matias et al., Taxi Service Trajectory, ECML PKDD 2015. Segments are cropped and projected to local metres.
Source: https://doi.org/10.24432/C55W25 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
Each row contains the trip-segment index, x and y in metres, and observation age.
"""

from pathlib import Path
import json, gzip
from functools import lru_cache

T, N = 15, 60


@lru_cache(None)
def records(part):
    p = Path(__file__).with_name(part + ".json.gz")
    return json.loads(gzip.decompress(p.read_bytes()))


def load_tracks(part, slots=N):
    """Return a fresh dict of Frame lists at [0,slots], with no lookahead filter."""
    import numpy as np
    from system_model.data_prepare import Frame

    if not isinstance(slots, int) or isinstance(slots, bool) or not 1 <= slots <= N:
        raise ValueError(f"slots must be an integer in [1,{N}]")
    groups = records(part)
    result = {}
    for session, seq in groups.items():
        frames = []
        for i, sample in enumerate(seq[: slots + 1]):
            ids = [session + ":" + row[0] for row in sample]
            pos = np.asarray([row[1:3] for row in sample], float).reshape(-1, 2)
            frames.append(Frame(float(i * T), ids, pos, np.zeros(len(ids))))
        result[session] = frames
    return result
