"""Before observing the next frame, value service and match vehicles to aircraft."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from revision.physics import STEP
from revision.workloads import T
from revision import classic
from .engine import norms

def horizons(p,future,seen,need,left,r):
    """Traffic extent along each vehicle's current extrapolation direction."""
    delta=future-p
    length=norms(delta)
    unit=delta/np.maximum(length[:,None],1.e-12)
    extent=np.maximum(0,(unit@seen.T).max(axis=1)-(unit*p).sum(1)) if len(p) else np.zeros(0)
    stationary=length<1.e-6
    span=np.minimum(float(left),extent/np.maximum(length,1.e-6))
    span[stationary]=left
    def support(n):
        return np.where(n>left,0.,np.where(stationary,1.,np.clip(.5+(extent-n*length)/r,0.,1.)))
    return span,support(need),support(need+1),support(1)

def prefix_filter(need,span,f):
    # Aggregate capacity relaxation, not a multi-UAV feasibility certificate.
    select=np.zeros(len(need),bool)
    for i in np.argsort(span,kind='stable'):
        if need[i]>span[i]:continue
        select[i]=True
        if need[select].sum()>f*np.floor(span[i]):
            select[np.argmax(need*select)]=False
    return select

class Rule:
    def __init__(self,ctx,mode):
        self.ctx=ctx
        self.mode=mode
        self.r=ctx.c.radius
        self.q=ctx.q
        self.need=np.maximum(1,np.ceil((ctx.seconds-1e-9)/T))
        n=self.need
        if mode=='volume_bound':
            n=np.maximum(1,np.ceil((ctx.remaining-1.e-9)/ctx.scale))
        if mode in ('overestimate','underestimate'):
            n=np.maximum(1,np.ceil((ctx.seconds*(1.25 if mode=='overestimate' else .75)-1e-9)/T))
        width={'narrow':.5,'wide':2.}.get(mode,1.)*self.r
        self.span,self.prob,later,first=horizons(ctx.p,ctx.next,ctx.seen,n,ctx.left,width)
        if len(n):
            m=np.minimum(ctx.next[:,1]-ctx.p[:,1].min(),ctx.p[:,1].max()-ctx.next[:,1])
            self.rho=np.clip(.5+m/self.r,0,1)
        else:self.rho=np.ones_like(n)
        self.old=(.25+ctx.utility('volume'))*self.rho
        self.old_match=mode in ('legacy','aligned','volume','place_only','fixed','greedy','kmeans','weighted_kmeans')
        self.old_rank=mode in ('legacy','aligned','volume','match_only')
        if mode=='volume':self.old=.25+ctx.utility()
        if mode=='aligned':self.old=(.25+ctx.utility())*first
        # One unit of work at a time. A constant positive fallback values partial service.
        self.travel=.05
        floor=.1
        bonus=1.
        if mode=='no_delay':bonus=0.
        if mode=='double_delay':bonus=2.
        if mode=='no_floor':floor=0.
        if mode=='more_floor':floor=.25
        if mode=='srpt':credit=1/n
        elif mode=='contact_srpt':credit=first/n
        elif mode=='edf':credit=1./np.maximum(1.,self.span)
        elif mode=='laxity':credit=np.where(self.span>=n,1./(1.+np.maximum(0.,self.span-n)),0.)
        elif mode=='gate':credit=(self.span>=n)/n
        elif mode=='prefix':credit=prefix_filter(n,self.span,ctx.f)/n
        elif mode=='one':credit=(n==1).astype(float)
        elif mode=='rho_srpt':credit=self.rho/n
        elif mode=='window':credit=(n<=ctx.left)/n
        else:credit=(self.prob+bonus*(self.prob-later))/n
        self.samples=None
        self.floor=floor
        self.amount=n
        if mode.startswith('hist'):
            from .history import analogues
            if 'bound' in mode:n=np.maximum(1,np.ceil((ctx.remaining-1.e-9)/ctx.scale))
            if 'over' in mode or 'under' in mode:
                n=np.maximum(1,np.ceil((ctx.seconds*(1.25 if 'over' in mode else .75)-1e-9)/T))
            self.amount=n
            self.samples=analogues(ctx,np.ones_like(n) if 'first' in mode else n,
                                   8 if 'k8' in mode else 32 if 'k32' in mode else 16,
                                   4 if 'd4' in mode else 8)
            credit=1./n
            if 'low' in mode:floor=.025
            if 'high' in mode:floor=.25
            self.old_match='place' in mode
            self.old_rank='match' in mode
            self.floor=floor
        self.forward=mode.startswith('roll')
        if self.forward:
            self.amount=n
            if 'over' in mode or 'under' in mode:n=np.maximum(1,np.ceil((ctx.seconds*(1.25 if 'over' in mode else .75)-1e-9)/T))
            if 'bound' in mode:n=np.maximum(1,np.ceil((ctx.remaining-1.e-9)/ctx.scale))
            self.amount=n
            self.prob=horizons(ctx.p,ctx.next,ctx.seen,n,ctx.left,self.r)[1]
            self.gamma=0. if 'myopic' in mode else .5 if 'half' in mode else 1.5 if 'large' in mode else 1.
            floor=.025 if 'low' in mode else .25 if 'high' in mode else .1
            self.floor=floor
            self.p1=first
            self.p2=horizons(ctx.p,ctx.next,ctx.seen,np.full_like(n,2),ctx.left,self.r)[1]
            if 'axis' in mode and len(n):
                self.p1=self.rho
                y=2*ctx.next[:,1]-ctx.p[:,1]
                self.p2=np.clip(.5+np.minimum(y-ctx.p[:,1].min(),ctx.p[:,1].max()-y)/self.r,0,1)
            if 'blind' in mode:
                self.p1=self.p2=np.ones_like(n)
            self.p2=np.minimum(self.p1,self.p2)
            self.old_match='fixed' in mode
            credit=self.p1*(n<=ctx.left)/n
            if 'full' in mode:credit=self.prob/n
            if 'exact' in mode:credit=self.p1*(n<=2)/n
        self.value=floor+credit
        if mode=='normalized' and len(n):
            self.value*=(floor+1./n).sum()/self.value.sum()
        if mode=='no_motion': self.travel=0.

    def matrix(self,d,y=None):
        c=self.ctx
        valid=c.eligible & (d<=self.r+1.e-7)
        att=1.-.25*(d/self.r)**2
        vals=att*self.value
        if self.samples is not None:
            pts,live,seen1,count=self.samples
            den=np.maximum(count,1.)
            alive=live.sum(1)/den
            if y is not None and 'scalar' not in self.mode:
                sh=d.shape
                yy=y.reshape(-1,2)
                from scipy.spatial.distance import cdist
                close=cdist(yy,pts.reshape(-1,2),'sqeuclidean').reshape(*sh,-1)<=self.r**2
                q=(close & live).sum(-1)/den
                delivered=(close & seen1).sum(-1)/den
            else:
                q=alive
                delivered=seen1.sum(1)/den
            base=self.floor if 'const' in self.mode else self.floor*delivered
            vals=att*(base+q/self.amount)
        bids=c.bids(d) if self.old_match else np.where(valid,vals,0.)
        utility=att*self.old if self.old_rank else vals
        return bids,utility

    def match(self,new):
        bids,_=self.matrix(norms(new[:,None]-self.ctx.next),new)
        a,b=linear_sum_assignment(bids,maximize=True)
        return [(int(i),int(j)) for i,j in zip(a,b) if bids[i,j]>0.]

    def scores(self,actions):
        c=self.ctx
        x=np.asarray(actions,float).reshape(-1,c.f,2)
        if np.any(np.abs(x)>1.00001) or not np.isfinite(x).all():raise ValueError('proposal')
        c.calls+=len(x)
        y=c.guard.project(self.q+STEP*x)
        score=-self.travel*norms(y-self.q).sum(1)/STEP
        if len(self.need):
            bids,util=self.matrix(norms(y[:,:,None]-c.next),y)
            if not self.old_match and not self.old_rank:
                for i,mat in enumerate(bids):
                    a,b=linear_sum_assignment(mat,maximize=True)
                    score[i]+=mat[a,b].sum()
            else:
                for i,mat in enumerate(bids):
                    a,b=linear_sum_assignment(mat,maximize=True)
                    valid=mat[a,b]>0.
                    score[i]+=util[i,a[valid],b[valid]].sum()
            if self.forward and self.gamma and c.left>=2:
                # Simulate successful first service. Never credit a completed client twice.
                rem=np.broadcast_to(self.amount,(len(y),len(c.ids))).copy()
                if 'stale' not in self.mode:
                    for i,mat in enumerate(bids):
                        u,v=linear_sum_assignment(mat,maximize=True)
                        rem[i,v[mat[u,v]>0]]-=1.
                y2=2*c.next-c.p
                d1=norms(y[:,:,None]-c.next)
                d2=norms(y[:,:,None]-y2)
                future_ok=(d1<=self.r+1e-7)&(d2<=self.r+1e-7)&(rem[:,None,:]>0)
                nxt=self.p2*(rem<=c.left-1)/np.maximum(1.,rem)
                if 'exact' in self.mode:nxt=self.p2*(rem==1)
                if 'full' in self.mode:
                    nxt=np.where(rem==self.amount,
                        horizons(c.p,c.next,c.seen,self.amount+1,c.left,self.r)[1],self.prob)/np.maximum(1.,rem)
                future=np.where(future_ok,(self.floor+nxt[:,None,:])*(1.-.25*(d2/self.r)**2),0.)
                for i,mat in enumerate(future):
                    u,v=linear_sum_assignment(mat,maximize=True)
                    score[i]+=self.gamma*mat[u,v].sum()
                if 'scaled' in self.mode:
                    cost=self.travel*norms(y-self.q).sum(1)/STEP
                    score=(score+cost)/(1+self.gamma)-cost
        return score

    def intercept(self,budget,seed):
        """Motion proposals from the assignment of individually reachable targets."""
        c=self.ctx
        rng=np.random.default_rng(seed)
        x=rng.uniform(-1.,1.,(budget,c.f,2));x[0]=0.
        delta=(c.next[None]-c.q[:,None])/STEP
        d=norms(delta)
        bids,_=self.matrix(np.maximum(0.,d-1.)*STEP)
        a,b=linear_sum_assignment(bids,maximize=True)
        keep=bids[a,b]>0.
        a,b=a[keep],b[keep]
        anchor=np.zeros((c.f,2))
        anchor[a]=delta[a,b]/np.maximum(1.,d[a,b,None])
        h=budget//2
        x[1]=anchor
        x[2:h]=np.clip(anchor+.35*x[2:h],-1,1)
        return x[np.argmax(self.scores(x))]

def make_policy(method,budget):
    name,_,search=method.partition('__')
    if name=='twice':name='roll_full_myopic';budget=2*budget
    direct=name in ('fixed','greedy','kmeans','weighted_kmeans')
    if direct: search='stationary' if name=='fixed' else name
    if not search:search='random_search'
    if search=='mbd':
        from revision.sota_a import adapter as ext
        ext.prepare()
    elif search=='dre':
        from revision.sota_b import dre as ext
        ext.prepare()
    elif search!='intercept':
        plain=classic.build(search,budget,'volume')
    def fn(c,seed):
        c.rules=Rule(c,name)
        if search in ('mbd','dre'):
            def cost(x):
                v=-c.rules.scores(x)
                return float(v[0]) if np.ndim(x)==1 else v
            out=np.asarray(ext.solve(cost,2*c.f,budget,seed)).reshape(c.f,2)
        elif search=='intercept':out=c.rules.intercept(budget,seed)
        else:out=plain(c,seed)
        if c.calls!=(0 if direct else budget):raise ValueError('budget mismatch')
        return out
    return fn
