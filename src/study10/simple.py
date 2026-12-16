"""Independent December confirmation. Keep only the critical path, head job, and terrain-aware proposals."""
from . import priority, field
from .execution import run
from study8.radio import bps
from unittest.mock import patch

VARIANTS=('simple','simple_flat','simple_v8','simple_geo','simple_noover','simple_plain','simple_uni','simple_headall','simple_ready','simple_nostage')
def run_simple(part,session,seed,variant='simple',audit=None,**config):
    assert variant in VARIANTS
    def delay(j):
        if variant=='simple_noover':return j.cp
        if variant=='simple_flat':return priority.residual(j,'flat')
        if variant=='simple_ready':return j.ready/16.
        return priority.residual(j,'path')
    def oq(queue,mode):return sorted(queue,key=delay)
    def prof(queue,mode,mb):
        tx=8.e6*mb/bps(0.)
        elapsed=w=0.
        for j in queue:
            elapsed+=delay(j)+tx*(1.1 if j.last is None else .1)
            w+=min(1.,15./elapsed)
            if variant!='simple_headall':break
        return (1. if variant=='simple_uni' else w),delay(queue[0])
    arm={'simple_v8':'risk_path_std_v8','simple_geo':'risk_path_safe','simple_plain':'risk_path_std',
         'simple_nostage':'risk_path_safeoff'}.get(variant,'risk_path_movehalf')
    with patch.object(priority,'order',oq),patch.object(priority,'profile',prof):
        row,r=run(part,session,seed,arm=arm,audit=audit,**config)
    row['method']=variant
    return row,r
