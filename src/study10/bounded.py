"""Capacity correction for the residual path on wide, shallow layered workflows."""
from math import ceil
from unittest.mock import patch
from . import jobs, priority, simple

old = priority.residual


def corrected(j, mode):
    if (mode == 'path' and isinstance(j, jobs.Job)
            and len(j.layers) < ceil(sum(j.layers) / 16)):
        return old(j, 'dag')
    return old(j, mode)


def run_bounded(part, session, seed, audit=None, **config):
    with patch.object(priority, 'residual', corrected):
        row, reward = simple.run_simple(part, session, seed, 'simple', audit=audit, **config)
    row['method'] = 'bounded'
    return row, reward

