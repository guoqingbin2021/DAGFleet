from .traffic import load_tracks
import numpy as np
from functools import lru_cache
from system_model.physics import Guard, OFFSET, RESERVE, STATIC, MOVE


@lru_cache(None)
def raw(part):
    return load_tracks(part)


def sessions(part):
    return sorted(raw(part))


@lru_cache(maxsize=256)
def obs(part, session):
    frames = raw(part)[session]
    return [dict(zip(f.ids, f.positions + OFFSET)) for f in frames]


def new_guard(fleet, pack):
    g = Guard(fleet)
    # Offset the state by the new reserve so all original flight tests are unchanged.
    # g.battery - RESERVE is usable energy. Climb and descent use the same power model.
    ascent = 4 * STATIC + 140 * MOVE
    g.battery[:] = RESERVE + pack * 3600 * 0.8 - ascent
    g.energy = fleet * ascent
    return g
