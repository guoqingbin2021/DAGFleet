"""Adapt the independent PPO optimizer to the compact policy. Equal information and candidate budget."""
from . import simple,priority,planning,field,safe
from .execution import run
from unittest.mock import patch

def replay(part,session,seed,policy=None,base='ppo',audit=None):
    def prof(queue,mode,mb):
        j=queue[0]
        delay=priority.residual(j,'path')
        tx=8.e6*mb/field.bps(0.)*(1.1 if j.last is None else .1)
        return min(1.,15./(delay+tx)),delay
    def decide(c,draw,arm,p):
        if base in ('mbd','sca','dre'):return safe.solve(c,draw,'safe',base,None)
        assert base=='ppo'
        c.proposals=planning.transform(c,field.proposals(c,draw),'movehalf',draw)
        return policy(c,draw),64
    with patch.object(priority,'profile',prof),patch.object(priority,'decide',decide):
        r,y=run(part,session,seed,'risk_path_safe',audit=audit)
    r['method']=base
    return r,y
