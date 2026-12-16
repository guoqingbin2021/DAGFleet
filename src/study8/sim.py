"""Continuous trace replay. The policy receives the current Context only."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
os.environ['DAGFLEET_OFFLINE']='1'
import numpy as np, json, hashlib, math, time
from collections import Counter
from functools import lru_cache
from revision.workloads import seedof,T
from revision.physics import Guard,OFFSET,STEP,STATIC,MOVE,RESERVE
from finish_study.engine import Case,Context,norms
from opportunity.policy import Choice
from .controls import act, METHODS
from .traffic import load_tracks
from .jobs import load
from .radio import bps

@lru_cache(None)
def raw(part):return load_tracks(part)
def sessions(part):return sorted(raw(part))
@lru_cache(None)
def library(part):
    pool=load(part)
    return np.array([x['seconds'] for x in pool]),[x['id'] for x in pool]
@lru_cache(None)
def prior():
    return float(np.median(library('train')[0]))

class Batch:
    """One input, width map tasks at full 16-core waves, then a join."""
    def __init__(self,ds,ref,width):
        self.a,self.b,self.c=map(float,ds)
        self.width=width
        self.waves=width//16
        self.stop=self.a+self.waves*self.b
        self.makespan=self.stop+self.c
        self.ref=ref
        self.family='azure'
        self.initial=(width+2)*prior()
    def work(self,t):
        return min(t,self.a)+16*max(0.,min(t,self.stop)-self.a)+max(0.,min(t,self.makespan)-self.stop)
    def estimate(self,t):
        # A type-specific observation is available only after that type finishes.
        m=prior()
        if t<self.a:return max(m-t,m/2)+(self.width+1)*m
        if t<self.stop:
            count=min(self.waves-1,int((t-self.a)/self.b))
            elapsed=max(0.,t-(self.a+count*self.b))
            pred=self.b if count else m
            return m+16*((self.waves-count-1)*pred+max(pred-elapsed,pred/2))
        return max(m-(t-self.stop),m/2)

@lru_cache(maxsize=256)
def obs(part,session):
    frames=raw(part)[session]
    return [dict(zip(f.ids,f.positions+OFFSET)) for f in frames]

def job_for(part,session,seed,v,width,source):
    rng=np.random.default_rng(seedof(seed,session,v,'wf8'))
    if source=='azure':
        s,ids=library(part if part in ('train','val') else 'test')
        ix=rng.integers(len(s),size=3)
        return Batch(s[ix],tuple(ids[k] for k in ix),width)
    from .extra import select_job
    return select_job(rng,source)

def new_guard(fleet,pack):
    g=Guard(fleet)
    # Offset the state by the new reserve so all original flight tests are unchanged.
    # g.battery - RESERVE is usable energy. Climb and descent use the same power model.
    ascent=4*STATIC+140*MOVE
    g.battery[:]=RESERVE+pack*3600*.8-ascent
    g.energy=fleet*ascent
    return g

def run(part,session,seed,method='ppo',width=64,slots=60,mb=1,policy=None,*,fleet=4,radius=180,pack=200,source='azure',audit=None):
    assert width>0 and width%16==0 and 1<=slots<=240 and mb>=0 and pack>=90 and __debug__
    c=Case('test',session,int(seed),'network',fleet=fleet,slots=slots,start=0,radius=radius,cores=16)
    frames=obs(part,session)
    jobs={}; received=Counter(); time_used=Counter(); finished=set()
    estimates={}; last={}; visible=Counter(); serving=Counter()
    guard=new_guard(fleet,pack)
    rewards=np.zeros(slots)
    stats=Counter()
    first={};deliver={};age=0;expenses=0.;margin=math.inf;max_vz=0.;minsep=math.inf
    def close_sortie():
        nonlocal expenses,margin,max_vz,minsep
        guard.begin_return()
        assert guard.failures==0 and min(guard.battery)>=RESERVE-1.e-6
        expenses+=guard.energy
        margin=min(margin,float(min(guard.battery))-RESERVE)
        max_vz=max(max_vz,float(guard.max_vz));minsep=min(minsep,float(guard.min_sep))
    for t in range(slots):
        now=frames[t]
        for v in now:
            if v not in jobs:
                j=job_for(part,session,seed,v,width,source)
                jobs[v]=j;estimates[v]=j.initial;first[v]=t
        ids=[v for v in now if v not in finished]
        if guard.grounded and age==8:
            guard=new_guard(fleet,pack);age=0;stats['swaps']+=1
            last={v:-1 for v in last}
        unavailable=guard.returning or guard.grounded
        if unavailable:
            if guard.grounded:age+=1
            else:guard.idle_step()
            stats['off']+=1
        else:
            tick=time.perf_counter()
            prev=frames[t-1] if t else {}
            p=np.asarray([now[v] for v in ids],dtype='float64').reshape(-1,2)
            d=np.asarray([now[v]-prev.get(v,now[v]) for v in ids],dtype='float64').reshape(-1,2)
            pred=p+d/np.maximum(1.,norms(d)[:,None]/400.)
            work=np.array([estimates[v] for v in ids])
            zero=np.zeros_like(work)
            ctx=Context(guard,c,ids,p,pred,np.column_stack([work,zero,work/c.cores,zero,work]))
            ctx.left=slots-t;ctx.granted=np.array([received[v] for v in ids],dtype=int)
            ctx.fresh=np.array([v not in prev for v in ids],dtype=bool)
            ctx.seen=np.asarray(list(now.values())).reshape(-1,2)
            mode=method if method in ('no_approach','no_trial','strict','unlimited','unscreened','window') else 'probe'
            rule=Choice(ctx,None,mode)
            draw=seedof(seed,session,0,t,'draw')
            if not ids:
                x=np.zeros((fleet,2));calls=0
            elif method=='ppo':
                x=policy(ctx,draw);calls=64
            elif method in METHODS:
                x,calls=act(method,ctx,draw)
            else:
                assert method in ('probe','no_approach','no_trial','strict','unlimited','unscreened','window','count','two')
                x=rule.choose(draw);calls=64
            assert x.shape==(fleet,2) and np.isfinite(x).all() and np.max(np.abs(x))<=1+1e-7
            stats['calls']+=calls
            if ids:stats['decisions']+=1
            if method not in ('count','no_trial','strict','unscreened','unlimited'):
                spare=np.array([received[v]<2 if method=='two' else time_used[v]<T for v in ids],dtype=bool)
                rule.allow=(rule.need<=slots)|spare
            proposed=guard.project((guard.pos+STEP*x)[None])[0]
            checked=guard.check(proposed)
            if checked is not None:
                approved=checked[0]
                pairs=rule.match(approved)
                assert len({i for i,k in pairs})==len(pairs)==len({k for i,k in pairs})
                budgets=[]
                for i,k in pairs:
                    v=ids[k]
                    assert ctx.current[i,k]<=radius+1.e-7
                    changed=v in last and i!=last[v]
                    up=mb if v not in last else .1*mb*changed
                    tx=8e6*(up+.1*mb)/bps(ctx.current[i,k])
                    budgets.append((i,v,changed,tx))
            elapsed=time.perf_counter()-tick
            stats['policy_s']+=elapsed;stats['max_s']=max(stats['max_s'],elapsed)
            if checked is None or elapsed>=T:
                if elapsed>=T:stats['timeout']+=1
                close_sortie();guard.idle_step();stats['fallbacks']+=1;stats['off']+=1
            else:
                # Open the measurement only after scheduling and reserving channel time.
                future=frames[t+1]
                use=np.zeros(fleet)
                for i,v,changed,tx in budgets:
                    stats['booked']+=1
                    if tx>=T:stats['blocked']+=1;continue
                    if v not in future:stats['absent']+=1;continue
                    if np.linalg.norm(future[v]-approved[i])>radius+1.e-7:
                        stats['lost']+=1;continue
                    stats['grants']+=1;stats['tx_s']+=tx;stats['migrations']+=int(changed)
                    received[v]+=1;last[v]=i
                    j=jobs[v];left=time_used[v];right=left+T-tx;time_used[v]=right
                    used=j.work(right)-j.work(left);use[i]=min(1.,max(0.,used/(16*T)))
                    assert -.00001<=used<=(T-tx)*16+1e-5
                    rewards[t]+=.02
                    if right>=j.makespan-1.e-9:
                        finished.add(v);rewards[t]+=1;deliver[v]=t
                    else:estimates[v]=j.estimate(right)
                guard.commit(checked,use);stats['checked']+=1
                stats['shortened']+=int(checked[3]>0)
        for v in now.keys()&frames[t+1].keys():visible[v]+=1
    if not guard.grounded and not guard.returning:close_sortie()
    while guard.returning:guard.idle_step()
    assert guard.grounded and stats['off']+stats['checked']==slots
    assert stats['booked']==sum(stats[k] for k in ('blocked','absent','lost','grants'))
    assert abs(rewards.sum()-(len(finished)+.02*stats['grants']))<1.e-6
    n=len(jobs);nd=len(finished);possible=0;long=0;partial=0;delay=0.
    for v,j in jobs.items():
        # Necessary screen ignores airtime, flight and competition.
        feasible=visible[v]*T>=j.makespan-1.e-9
        possible+=int(feasible);long+=int(j.makespan>slots*T+1.e-9)
        partial+=int(v not in finished and received[v]>0)
        assert received[v]<=visible[v] and (v not in finished or feasible)
        if v in finished:delay+=T*(1+deliver[v]-first[v])
        if audit is not None:
            audit.append((v,j.family,first[v],visible[v],j.makespan,received[v],time_used[v],deliver.get(v,-1)))
    h=hashlib.sha256(json.dumps((session,seed,slots,width,source,mb,pack,radius,fleet,[(v,j.ref) for v,j in jobs.items()]),sort_keys=True).encode()).hexdigest()
    row=dict(part=part,session=session,seed=seed,method=method,width=width,slots=slots,mb=mb,fleet=fleet,radius=radius,pack=pack,source=source,admitted=n,delivered=nd,rate=nd/n if n else 0.,pair_hash=h,possible=possible,long=long,partial=partial,delay=delay,energy_j=expenses,min_margin=margin,max_vz=max_vz,min_sep=minsep)
    row.update({k:stats[k] for k in 'booked blocked absent lost grants migrations tx_s checked shortened off swaps fallbacks timeout calls decisions policy_s max_s'.split()})
    return row,rewards

