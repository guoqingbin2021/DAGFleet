"""Serial air interface for checkpointed workflows."""

import math

B = 1.25e6


def bps(d):
    slant = math.hypot(140.0, d)
    loss = 20 * math.log10(4 * math.pi * 2.4e9 * slant / 3e8) + 20
    noise = -174 + 10 * math.log10(B) + 9
    return B * math.log2(1 + 10 ** ((20 - loss - noise) / 10))
