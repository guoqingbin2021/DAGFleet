"""Development layouts: rank projected candidates with contact information."""
from . import alternatives,field
from study9.policy import prior,feats
from finish_study.engine import norms
from revision.physics import STEP,elevation
from scipy.spatial.distance import cdist
import numpy as np

def estimate(c,x,y,style):
    if style in ('repair','fast','audit','check'):
        # One contraction mirrors the first reject in the common verifier.
        q=c.q
        path=q+np.linspace(0.,1.,101)[:,None,None,None]*(y-q)
        bad=(np.abs(np.diff(elevation(path),axis=0)).max(axis=(0,2))*100.>45.000001)
        y[bad]=q+(y[bad]-q)/2
    d=norms(y[:,:,None]-c.next)/c.c.radius
    hit=(d<=1+1.e-7/c.c.radius)&c.eligible
    w=c.bonus
    if style in ('cap','cap2','cap3','fast'):
        p={'cap':.25,'cap2':.5,'cap3':1.5,'fast':.5}[style]
        w=w**p
    if style in ('velo','speed','stop','check','two','slow'):
        delta=norms(c.next-c.p)/c.c.radius
        w=w/(1.+delta**2)
    now=1/(1+.25*d*d)
    setup=1/(1+d*d)
    if style in ('prior','mixed','learn','static','slow','audit','two','fwd','k32','bound'):
        tree,D,alive,_,_=prior()
        _,ix=tree.query(feats(c.p,c.next-c.p,c.fresh),k=32 if style=='k32' else 16)
        pp=c.p[:,None]+D[ix]
        e=cdist(y.reshape(-1,2),pp.reshape(-1,2),'sqeuclidean').reshape(*d.shape,-1)/c.c.radius**2
        adm=alive[ix]
        h=((e<=1)&adm).mean(-1)
        future=(adm/(1+e)).mean(-1)
        blend={'mixed':.5,'static':.75,'learn':.9}.get(style,1.)
        if style not in ('static','fwd'):now=(1-blend)*now+blend*h
        if style!='bound':setup=(1-blend)*setup+blend*future
    if style in ('two','stop'):
        return alternatives.total(hit*now*w)+.5*(c.left>1)*alternatives.total(setup*w)
    if style=='speed':
        k=norms(c.next-c.p)/c.c.radius
        setup=setup/(1.+k*k)
    v=np.where(hit,now,.6*setup if c.left>1 else 0.)*w
    return alternatives.total(v)-.0125*norms(y-c.q).sum(1)/STEP
