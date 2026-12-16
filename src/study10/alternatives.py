"""Development controllers. All optimizers see the same convex projections and final checks."""
from . import field,jobs
from .field import match,proposals,associate
from study8.radio import bps
from revision.physics import STEP
from finish_study.engine import norms
import numpy as np
import math,bisect
from functools import lru_cache

@lru_cache(None)
def table():
    from collections import defaultdict
    h=defaultdict(list)
    for pred,actual,warm in jobs.profiles('train'):
        ix=round(math.log2(pred))
        h[ix].append(actual)
        h[None].append(actual)
    return {i:sorted(a) for i,a in h.items()}

def duration(j,mode):
    if mode in ('plain','simple','two','close','flat','split','crowd','spare','slope','cross','near','speed','tight','lead','geo','disk','prim','long'):
        return j.span
    if not hasattr(j,'ends'):return j.span
    k=j.stage;n=len(j.widths)
    if 2<=k<n-1:return j.span
    p=j.pred[0 if k==0 else 1 if k==1 else 2]
    age=j.elapsed-(j.ends[k-1] if k else 0.)
    if age==0 or age<=p:return j.span
    H=table();arr=H.get(round(math.log2(p)),H[None])
    i=bisect.bisect_right(arr,age)
    if len(arr)-i<5:
        arr=H[None];i=bisect.bisect_right(arr,age)
    q=arr[(i+len(arr))//2] if i<len(arr) else 2*age
    return max(1.e-6,j.span-p/2+q-age+((q-p)*(n-3) if k==1 else 0))

def order(queue,mode):
    return sorted(queue,key=lambda j:duration(j,mode))

def profile(queue,mode,mb):
    l=[duration(j,mode) for j in queue]
    tx=8e6*mb/bps(0.)
    times=[];s=0.
    for t,j in zip(l,queue):
        s+=t+tx*(1.1 if j.last is None else .1);times.append(s)
    p={'p15':1.5,'p2':2.,'p05':.5,'p3':3.}.get(mode,1.)
    val=sum((15/max(15.,t))**p for t in times)
    if mode=='exp':val=sum(math.exp(-t/30) for t in times)
    if mode=='lead':val=sum(15/(15+t) for t in times)
    if mode=='peak':val=max((i+1.)*15/max(15.,t) for i,t in enumerate(times))
    if mode=='window':val=sum(1./math.ceil(t/15) for t in times)
    return val,l[0]

def total(mat):
    a=np.empty(len(mat))
    for k,m in enumerate(mat):
        i,j=match(m,maximize=True);a[k]=m[i,j].sum()
    return a

def value(c,y,mode):
    d=norms(y[:,:,None,:]-c.next)/c.c.radius
    hit=(d<=1+1.e-7/c.c.radius)&c.eligible
    w=c.bonus
    now=w/(1+.25*d*d)
    future=w/(1.+d*d)
    s=-.0125*norms(y-c.q).sum(1)/STEP
    if c.left==1:return s+total(hit*now)
    if mode in ('cross','split','spare','two','crowd','speed','both','tight'):
        k={'cross':.5,'split':1.,'spare':.25,'two':.75,'crowd':.5,'speed':.5,'both':.5,'tight':.5}[mode]
        if mode=='speed':
            d=norms(y[:,:,None,:]-(2*c.next-c.p))/c.c.radius
            future=w/(1.+d*d)
        if mode=='crowd':return s+total(hit*now)+k*np.max(future,axis=1).sum(1)
        if mode=='tight':future=w*np.where(d<1.,1.-.25*d*d,.75/(d*d+1.e-9))
        return s+total(hit*now)+k*total(future)
    if mode=='close':future=w/(1.+d**4)
    if mode in ('slope','near'):future=w*np.exp(-d)
    if mode=='disk':future=w*np.where(d<=1,1/(1+.25*d*d),.8/(d*d+1e-9))
    if mode=='flat':now=w/(1+.05*d*d)
    f={'prim':.3,'long':.8,'near':.9}.get(mode,.6)
    return s+total(np.where(hit,now,f*future))

def decide(c,draw,arm,policy):
    mode=arm[4:]
    x=proposals(c,draw)
    y=c.guard.project(c.q+STEP*x)
    s=value(c,y,mode)
    return x[s.argmax()],64
