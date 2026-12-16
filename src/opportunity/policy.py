"""Separate trial of an uncertain job from renewal. One match per projected formation."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from revision.physics import OFFSET,STEP
from revision.classic import _unit
from finish_study.engine import norms
from .motion import features
N=64
def assign(b):
    i,j=linear_sum_assignment(b,maximize=True)
    keep=b[i,j]>0.
    return i[keep],j[keep]
class Choice:
    def __init__(self,c,hist,mode):
        self.c=c;self.mode=mode;self.r=c.c.radius
        self.need=np.maximum(1,np.ceil((c.remaining-1.e-9)/c.scale)).astype(int)
        n=self.need
        possible=n<=c.left
        trial=(~possible)&(c.granted==0)&(c.left>=2)
        # If the remaining window looks too short, we still permit one calibration grant.
        # Once measured, a job may use spare local coverage within the full-window limit.
        self.allow=(n<=c.c.slots)|(c.granted==0)
        if mode=='no_trial':
            trial[:]=False
            self.allow &= (n<=c.left)|(c.granted>0)
        if mode=='strict':
            self.allow=possible|trial
        if mode=='unlimited':
            self.allow[:]=True
        self.trial=trial
        priority=np.where(possible,1./np.sqrt(n),np.where(trial,.30,0.))
        if mode=='repeat_trial':
            priority=np.where(~possible,.30,priority)
            self.allow[:]=True
        if mode=='unscreened':
            priority=1./np.sqrt(n)
            self.allow[:]=True
        if mode=='window':
            priority=np.where(n<=c.c.slots,1./np.sqrt(n),np.where(trial,.30,0.))
        self.w=priority
        h=np.where(possible,n,np.minimum(2,c.left))
        self.span=np.minimum(n,c.left).astype(float)
        self.prob=possible.astype(float)
        self.target=c.next
        self.key=priority
        self.points=None
        if mode in ('learned','one_step'):
            if mode=='one_step':h=np.ones_like(n)
            obs=features(c.p-OFFSET,c.next-c.p,c.fresh)
            offsets,life=hist.predict(obs,h)
            self.alive=life>=h[:,None]
            self.prob=self.alive.mean(axis=1)
            self.points=c.p[:,None]+offsets
            ok=life>=1
            d=(offsets*ok[:,:,None]).sum(axis=1)/np.maximum(1.,ok.sum(axis=1,keepdims=True))
            self.target=c.p+.8*d+.2*(c.next-c.p)
            self.key=self.w*(.1+.9*self.prob)

    def scores(self,y):
        c=self.c
        forecast=norms(y[...,None,:]-c.next)
        valid=c.eligible & (forecast<=self.r+1.e-7)
        which=forecast
        weight=self.w
        if self.points is not None:
            which=norms(y[...,None,:]-self.target)
            dd=cdist(y.reshape(-1,2),self.points.reshape(-1,2),'sqeuclidean')
            in_range=(dd<=self.r**2).reshape(*which.shape,-1)
            weight=weight*(.1+.9*(in_range & self.alive).mean(-1))
        now=weight/(1.+.25*(which/self.r)**2)
        # Staging competes one-to-one with immediate matches. No future service is booked.
        if self.mode=='no_approach' or c.left==1:return np.where(valid,now,0.)
        arrival=.6*self.key/(1.+(which/self.r)**2)
        return np.where(valid,now,arrival)

    def match(self,new):
        if not len(self.need):return []
        c=self.c
        m=c.bids(norms(new[:,None]-c.next))
        a,b=assign(m*self.allow)
        return [(int(i),int(j)) for i,j in zip(a,b)]

    def generate(self,seed):
        c=self.c
        rng=np.random.default_rng(seed)
        x=rng.uniform(-1.,1.,(N,c.f,2))
        x[0]=0.
        if len(c.ids):
            delta=(self.target[None]-c.q[:,None])/STEP
            dist=norms(delta)
            base=self.key*(1.+c.eligible)/(1.+dist**2)
            # Target assignment and its perturbations. Holding is always a candidate.
            a,b=assign(base)
            anchor=np.zeros_like(c.q)
            anchor[a]=_unit(delta[a,b])
            x[1]=anchor;x[2]=.5*anchor
            x[3:24]=anchor+x[3:24]*.4
            for j in range(24,48):
                a,b=assign(base*rng.exponential(size=base.shape))
                x[j]*=.2
                x[j,a]+=_unit(delta[a,b])
            # Geometry-only proposals independent of the assigned job.
            a,b=assign(1./(1.+dist))
            x[48]=0.;x[48,a]=_unit(delta[a,b])
        return _unit(x)
    def choose(self,seed):
        c=self.c
        x=self.generate(seed)
        c.calls+=len(x)
        if not len(self.need) or not self.w.any():return x[0]
        y=c.guard.project(c.q+STEP*x)
        score=-.0125*norms(y-c.q).sum(1)/STEP
        for j,m in enumerate(self.scores(y)):
            a,b=linear_sum_assignment(m,maximize=True)
            score[j]+=m[a,b].sum()
        return x[score.argmax()]
