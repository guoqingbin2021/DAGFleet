"""Alternative scoring rules, all use the same proposals and final reservations.
Only May training traffic informs movement / entry priors. No future observations at prediction.
"""
from study8 import sim
from functools import lru_cache
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from study8.controls import _Blocks
from opportunity.policy import Choice
from revision.physics import STEP,OFFSET
from finish_study.engine import norms
import numpy as np

# (discount for repeated grants, empirical motion blend, marginal coverage, incoming mass)
TRIALS={
    'age':(.65,0,0,0),
    'motion':(0,.6,0,0),
    'links':(0,0,.32,0),
    'entry':(0,0,0,1),
    'access':(0,0,.32,1),
    'timely':(.65,0,.32,1),
    'reach':(0,.6,.32,1),
    'both':(.65,.6,.32,1),
    'entry_hi':(0,0,0,2),
    'links_hi':(0,0,.8,0),
    'reach_hi':(0,.6,.32,2)
}
def feats(p,d,fresh):
    return np.column_stack(((p-OFFSET)/180,d/90,2*fresh))
@lru_cache(None)
def prior():
    X=[]; D=[]; live=[]; entrants=[]
    ss=sim.sessions('train')
    for session in ss:
        fr=sim.obs('train',session)
        for t,cur in enumerate(fr[:60]):
            old=fr[t-1] if t else {}
            for v,p in cur.items():
                delta=p-old.get(v,p)
                dx=delta/max(1.,np.linalg.norm(delta)/400.)
                X.append(feats(p[None],dx[None],np.array([v not in old]))[0])
                alive=v in fr[t+1]
                live.append(alive)
                D.append(fr[t+1].get(v,p)-p)
                if t and alive and v not in old:entrants.append(p)
    # Coalesce entry points on a 30 m grid. Each cell counts once if any UAV covers it.
    bins,counts=np.unique(np.round((np.array(entrants)-OFFSET)/30),axis=0,return_counts=True)
    return cKDTree(np.array(X)),np.array(D),np.array(live),bins*30+OFFSET,counts/(len(ss)*59)
def score(c,rule,x,h):
    decay,mix,cover,entry=TRIALS[h]
    r=c.c.radius
    y=c.guard.project(c.q+STEP*x)
    travel=norms(y-c.q).sum(1)/STEP
    dist=norms(y[...,None,:]-c.next)
    valid=c.eligible & (dist<=r+1.e-7)
    score=-.0125*travel
    w=rule.w/(1+c.granted)**decay
    now=1./(1.+.25*(dist/r)**2)
    standby=1./(1.+(dist/r)**2)
    if mix or entry:tree,D,alive,bins,mass=prior()
    if mix:
        _,ix=tree.query(feats(c.p,c.next-c.p,c.fresh),k=24)
        positions=c.p[:,None,:]+D[ix]
        dd=cdist(y.reshape(-1,2),positions.reshape(-1,2),'sqeuclidean').reshape(*dist.shape,-1)/r**2
        good=alive[ix]
        # Expected chance of a valid endpoint, blended with the original spatial priority.
        survival=((dd<=1)&good).mean(-1)
        now=(1-mix)*now+mix*survival
        standby=(1-mix)*standby+mix*(good/(1.+dd)).mean(-1)
    mat=w*np.where(valid,now,.6*standby if c.left>1 else 0.)
    for j,m in enumerate(mat):
        a,b=linear_sum_assignment(m,maximize=True)
        score[j]+=m[a,b].sum()
    if c.left>1:
        if cover:
            # Count additional ways to start service at the next boundary, at most once per client.
            near=(dist<=r+1e-7).any(1)
            score+=cover*(near*w).sum(1)
        if entry:
            dd=cdist(y.reshape(-1,2),bins,'sqeuclidean').reshape(len(y),c.f,-1)
            score+=entry*((dd.min(1)<=r*r)@mass)
    return score

class Plan:
    def __init__(self,arm,stats):
        self.arm=arm;self.stats=stats
    def __call__(self,c,seed):
        h=self.arm
        rule=Choice(c,None,'probe')
        if h.startswith(('mbd__','dre__')):
            alg,h=h.split('__')
            if alg=='mbd':
                from revision.sota_a import adapter as external
            else:
                from revision.sota_b import dre as external
            def cost(x):
                c.calls+=len(x)
                return -score(c,rule,np.asarray(x,float).reshape(-1,c.f,2),h)
            x=external.solve(cost,2*c.f,64,seed).reshape(c.f,2)
            assert c.calls==64
            return x if rule.w.any() else np.zeros((c.f,2))
        if h.startswith('sca__'):
            h=h[5:]
            search=_Blocks(c,'volume',64,np.random.default_rng(seed))
            search.blocks=[];search.sca()
            x=np.concatenate(search.blocks)
        else:x=rule.generate(seed)
        assert len(x)==64
        c.calls+=len(x)
        if not rule.w.any():return np.zeros((c.f,2))
        val=score(c,rule,x,h)
        assert np.all(np.isfinite(val))
        return x[val.argmax()]

