"""Placement, admission and execution with separated prediction and measured outcomes."""
from __future__ import annotations
import hashlib, json, math, time
from collections import Counter
from dataclasses import dataclass,asdict
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment
from revision.workloads import select,seedof,FAMILIES,T
from revision.physics import Guard,STEP,OFFSET,CAP

@dataclass(frozen=True)
class Case:
    split:str
    session:str
    seed:int
    scenario:str='main'
    fleet:int=4
    vehicles:int=20
    cores:int=16
    slots:int=24
    start:int=6
    radius:float=180.
    family:str='all'
    velocity:bool=True

def norms(a):
    return np.sqrt((a*a).sum(axis=-1))

class World:
    def __init__(self,case,profiles,frames):
        self.c=case
        self.frames=frames
        self.rows=list(select(self.frames,case.start,case.slots,case.vehicles,case.seed,case.session))
        self.guard=Guard(case.fleet)
        self.jobs={}
        self.service=Counter()
        self.t=0
        self.steps=[]
        self.family_done=Counter()
        pool=profiles[str(case.cores)][case.split]
        by={name:[w for w in pool if w['family']==name] for name in FAMILIES}
        for group in self.rows:
            for v in group:
                if v in self.jobs: continue
                rng=np.random.default_rng(seedof(case.seed,case.session,v,'workflow'))
                name=case.family if case.family!='all' else FAMILIES[int(rng.integers(len(FAMILIES)))]
                self.jobs[v]=by[name][int(rng.integers(len(by[name])))]
        s=sorted((k,v['id']) for k,v in self.jobs.items())
        pair=hashlib.sha256(json.dumps([self.rows,s,asdict(case)]).encode())
        for fr in self.frames[case.start:case.start+case.slots+1]:
            pair.update(json.dumps([fr.time,fr.ids]).encode())
            pair.update(fr.positions.tobytes())
            pair.update(fr.speeds.tobytes())
        pair.update(json.dumps(sorted({w['id']:w for w in self.jobs.values()}.items())).encode())
        self.pair=pair.hexdigest()
        self._ctx=None

    def context(self):
        if self._ctx is not None: return self._ctx
        c=self.c
        f=self.frames[c.start+self.t]
        ids=[v for v in self.rows[self.t] if self.service[v]*T+1e-9 < self.jobs[v]['makespan']]
        ix={v:i for i,v in enumerate(f.ids)}
        take=[ix[v] for v in ids]
        p=f.positions[take]+OFFSET
        if c.split=='test' and not c.session.startswith(('peachtree:', 'lankershim:')):
            # External city data have no designated traffic axis. Use the last visible vector.
            future=p.copy()
            if c.velocity and self.t and len(p):
                prev=self.frames[c.start+self.t-1]
                lookup=dict(zip(prev.ids,prev.positions))
                delta=np.array([pos-(lookup.get(k,pos-OFFSET)+OFFSET) for pos,k in zip(p,ids)])
                future+=delta/np.maximum(1.,norms(delta)[:,None]/400.)
        elif c.velocity:
            dy=np.maximum(f.speeds[take],0)*T
            if self.t:
                prev=self.frames[c.start+self.t-1]
                y={k:x[1] for k,x in zip(prev.ids,prev.positions)}
                for i,k in enumerate(ids):
                    if k in y:
                        delta=p[i,1]-OFFSET[1]-y[k]
                        dy[i]=.5*delta+.5*np.sign(delta)*dy[i] if abs(delta)>1 else .5*dy[i]
            dy=np.clip(dy,-400,400)
            future=p.copy()
            future[:,1]+=dy
        else: future=p.copy()
        values=[]
        for k in ids:
            w=self.jobs[k]
            j=self.service[k]
            values.append((w['total']-w['cum'][j],w['ready'][j],w['makespan']-j*T,
                           w['cum'][j+1]-w['cum'][j],w['total']))
        self._ctx=Context(self.guard,c,ids,p,future,np.array(values).reshape(-1,5))
        self._ctx.left=c.slots-self.t
        self._ctx.seen=f.positions+OFFSET
        self._ctx.past=self.frames[c.start:c.start+self.t+1]
        return self._ctx

    def advance(self,checked,ctx,reservation=None):
        """Reserve with the causal data before opening the next boundary."""
        new=checked[0]
        if ctx is not self._ctx or not np.array_equal(ctx.q,self.guard.pos):
            raise ValueError('stale placement context')
        expected=ctx.match(new)
        if reservation is None: reservation=expected
        if reservation!=expected:
            raise ValueError('invalid or duplicate reservation')
        later=self.frames[self.c.start+self.t+1]
        if abs(later.time-self.frames[self.c.start+self.t].time-T)>1e-4: raise ValueError('clock')
        actual=dict(zip(later.ids,later.positions))
        load=np.zeros(self.c.fleet)
        served=[]
        work=0.
        tasks=0
        complete=0
        for i,j in reservation:
            v=ctx.ids[j]
            if v not in actual or np.linalg.norm(actual[v]+OFFSET-new[i])>self.c.radius+1e-7: continue
            k=self.service[v]
            w=self.jobs[v]
            grant=w['cum'][k+1]-w['cum'][k]
            load[i]=grant/(T*self.c.cores)
            work+=grant
            tasks+=w['tasks'][k+1]-w['tasks'][k]
            done=int((k+1)*T>=w['makespan']-1e-9)
            complete+=done
            served.append((v,str(w['family']),i,grant,done))
        self.guard.commit(checked,load)
        for v,fam,i,g,d in served:
            self.service[v]+=1
            self.family_done[fam]+=d
        self._ctx=None
        return work,tasks,complete,served,len(reservation)

    def evaluate(self,policy,method,deadline=T):
        c=self.c
        g=self.guard
        for t in range(c.slots):
            start=time.perf_counter()
            self.t=t
            self._ctx=None
            ctx=self.context()
            t0=time.perf_counter()
            service=[]
            status='service'
            work=tasks=complete=chosen=0
            departed=0
            queries=changed=0
            timing=0.
            links=[]; shortens=0; switches=0
            if not(g.returning or g.grounded):
                command=policy(ctx,seedof(c.seed,c.session,c.start,t,'draw'))
                proposal=np.asarray(command,float)
                if proposal.shape!=(c.fleet,2) or not np.isfinite(proposal).all() or np.any(np.abs(proposal)>1.+1.e-6):
                    raise ValueError('invalid proposal')
                timing=time.perf_counter()-t0
                queries=ctx.calls
                raw=g.pos+STEP*proposal
                goal=g.project(raw[None])[0]
                changed=int(np.max(norms(goal-raw))>1e-5)
                check=g.check(goal)
                if check is not None:
                    reservation=ctx.match(check[0])
                    shortens=check[3]
                    switches=int(shortens>0 and reservation!=ctx.match(goal))
                    links=[(i,ctx.ids[j],int(ctx.rules.need[j]),float(ctx.rules.span[j]),float(ctx.rules.prob[j])) for i,j in reservation]
                if time.perf_counter()-start>deadline:
                    status='timeout'
                    check=None
                if check is None:
                    if status!='timeout': status='reserve'
                    links=[]
                    g.begin_return()
                else:
                    work,tasks,complete,service,chosen=self.advance(check,ctx,reservation)
                    live=set(self.frames[c.start+t+1].ids)
                    departed=sum(ctx.ids[j] not in live for _,j in reservation)
            if g.returning or g.grounded:
                if status=='service': status='return' if g.returning else 'ground'
                g.idle_step()
            self.steps.append(dict(slot=t,state=status,queries=queries,projected=changed,links=links,halvings=shortens,rematched=switches,
                proposal_s=timing,elapsed_s=time.perf_counter()-start,work_s=work,tasks=tasks,
                completed=complete,grants=service,reservations=chosen,departures=departed,
                out_of_range=chosen-departed-len(service),positions=g.pos.tolist(),
                min_battery=float(g.battery.min())))
        terminal=g.energy
        # Account for terminal return and descent even when it is outside the service window.
        g.begin_return()
        while g.returning: g.idle_step()
        counts=Counter(w['family'] for w in self.jobs.values())
        admitted=len(self.jobs)
        if not admitted: raise ValueError('empty cohort')
        def total(k): return sum(row[k] for row in self.steps)
        work=total('work_s')
        done=total('completed')
        demand=sum(w['total'] for w in self.jobs.values())
        assert done==sum(self.family_done.values()) and work<=demand+1e-6 and g.grounded
        assert abs(g.energy-(c.fleet*CAP-g.battery.sum()))<1e-5 and g.battery.min()>=.2*CAP-1e-6
        row=dict(**asdict(c),method=method,pair_hash=self.pair,admitted=admitted,
            completed=done,completion=done/admitted,work_s=work,scheduled_work_s=demand,
            tasks=total('tasks'),work_ratio=work/demand,utilization=work/(c.fleet*c.cores*c.slots*T),
            energy_j=g.energy,terminal_return_j=g.energy-terminal,p95_s=float(np.percentile([x['elapsed_s'] for x in self.steps],95)),
            p95_proposal_s=float(np.percentile([x['proposal_s'] for x in self.steps],95)),
            timeouts=sum(x['state']=='timeout' for x in self.steps),
            fallbacks=sum(x['state'] in ('timeout','reserve') for x in self.steps),
            inactive_slots=sum(x['state']!='service' for x in self.steps),
            late_slots=sum(x['elapsed_s']>deadline for x in self.steps),
            violations=g.failures,checked=g.audits,zero_slots=sum(x['work_s']<=1e-9 for x in self.steps),
            min_sep_bound=g.min_sep if np.isfinite(g.min_sep) else 180., max_vz=g.max_vz,
            projected=total('projected'),backtracks=g.shortened,queries=total('queries'),
            reserved=total('reservations'),successful=sum(len(x['grants']) for x in self.steps),
            departures=total('departures'),out_of_range=total('out_of_range'))
        assert row['reserved']==row['successful']+row['departures']+row['out_of_range']
        for fam in FAMILIES:
            row['admit_'+fam]=counts[fam]
            row['finish_'+fam]=self.family_done[fam]
        # Post-hoc upper bound, never passed to the policy. It ignores travel and competition.
        visible=Counter()
        for t,group in enumerate(self.rows):
            visible.update(set(group).intersection(self.frames[c.start+t+1].ids))
        feasible=Counter(w['family'] for v,w in self.jobs.items() if visible[v]*T>=w['makespan']-1.e-9)
        row['visible_feasible']=sum(feasible.values())
        row['mean_progress']=float(np.mean([w['cum'][self.service[v]]/w['total'] for v,w in self.jobs.items()]))
        for fam in FAMILIES:
            assert self.family_done[fam]<=feasible[fam]
            row['feasible_'+fam]=feasible[fam]
            row['progress_sum_'+fam]=sum(w['cum'][self.service[v]]/w['total'] for v,w in self.jobs.items() if w['family']==fam)
        self.assignments=[(v,w['family'],int(math.ceil((w['makespan']-1.e-9)/T)),visible[v],self.service[v],w['id']) for v,w in self.jobs.items()]
        row['short']=sum(k for _,_,n,o,k,_ in self.assignments if n>o)
        row['done_grants']=sum(k for _,_,n,o,k,_ in self.assignments if k==n)
        row['partial']=row['successful']-row['short']-row['done_grants']
        row['rematched']=total('rematched')
        assert sum(int(n==k) for _,_,n,o,k,_ in self.assignments)==done and all(k<=min(n,o) for _,_,n,o,k,_ in self.assignments)
        return row

class Context:
    """The only object passed to placement policies. Contains no next observation."""
    def __init__(self,guard,case,ids,p,future,values):
        self.guard=guard
        self.c=case
        self.ids=ids
        self.p=p
        self.next=future
        self.q=guard.pos.copy()
        self.calls=0
        self.f=len(self.q)
        self.remaining,self.ready,self.seconds,self.gain,self.total=values.T
        self.current=norms(self.q[:,None]-p)
        self.eligible=self.current<=case.radius+1e-7
        self.scale=case.cores*T
        self._u={}
        self._allocator=1./np.maximum(1.,self.remaining/self.scale)
        self.rules=None

    def utility(self,info='volume'):
        if info!='volume': raise ValueError(info)
        if info not in self._u:
            z=self.remaining/self.scale
            self._u[info]=(z<=1.+1e-9).astype(float)+.35/np.maximum(z,1.)+.1*np.minimum(z,1.)
        return self._u[info]

    def bids(self,dist):
        r=self.c.radius
        return np.where(self.eligible & (dist<=r+1e-7),
                        1.+self._allocator+.25*(1-dist/r),0.)

    def match(self,new):
        return self.rules.match(new)

    def scores(self,x,info='volume'):
        return self.rules.scores(x)
