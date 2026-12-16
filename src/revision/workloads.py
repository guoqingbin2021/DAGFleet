"""Event-driven replay of measured WfCommons DAGs. No workflow is rescaled."""
from __future__ import annotations
import hashlib, heapq, json, os
from collections import Counter
from pathlib import Path
import numpy as np

T=15.0
FAMILIES=('cycles','montage','seismology')

def seedof(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).digest()[:4],"little")

def atomic(path,data):
    p=Path(path)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    os.replace(tmp,p)

def profile(w,cores,limit=64):
    """Parallel nonpreemptive list scheduling; the service clock pauses on disconnection."""
    if type(cores)!=int or cores<1: raise ValueError('cores')
    durations=w.runtime_seconds
    n=len(durations)
    waiting=np.array(list(map(len,w.parents)),dtype=int)
    ready=[(-float(w.downstream_seconds[i]),i) for i in np.flatnonzero(waiting==0)]
    heapq.heapify(ready)
    run=[]
    start=np.full(n,np.inf)
    finish=np.full(n,np.inf)
    release=np.zeros(n)
    clock=0.
    while ready or run:
        while ready and len(run)<cores:
            _,j=heapq.heappop(ready)
            start[j]=clock
            finish[j]=clock+durations[j]
            heapq.heappush(run,(finish[j],j))
        clock=run[0][0]
        while run and run[0][0]<=clock:
            _,j=heapq.heappop(run)
            for child in w.children[j]:
                waiting[child]-=1
                if waiting[child]==0:
                    release[child]=clock
                    heapq.heappush(ready,(-float(w.downstream_seconds[child]),child))
    total=float(durations.sum())
    if not np.isfinite(finish).all() or np.any(start<release) or total>cores*clock+1e-6:
        raise AssertionError('invalid list schedule')
    # Integrate each task's busy interval exactly at slot boundaries.
    t=np.arange(limit+1)*T
    def ramp(events):
        events=np.sort(events)
        k=np.searchsorted(events,t,side='right')
        return k*t-np.r_[0.,np.cumsum(events)][k]
    cum=ramp(start)-ramp(finish)
    cum[t>=clock-1e-9]=total
    released=np.argsort(release)
    available=np.r_[0.,np.cumsum(durations[released])][np.searchsorted(release[released],t,side='right')]
    completed=np.searchsorted(np.sort(finish),t+1e-9,side='right')
    delta=np.diff(cum)
    if delta.min() < -1e-6 or delta.max()>cores*T+1e-6 or np.any(available+1e-6<cum):
        raise ValueError('service capacity or precedence error')
    return dict(id=w.workflow_id, family=w.family, topology=w.topology_id,
        n=n, total=total, makespan=clock, cp=float(w.finish_seconds.max()),
        cum=cum.tolist(), ready=np.maximum(available-cum,0).tolist(), tasks=completed.tolist())

def compile_profiles(path,core_counts):
    from .data_prepare import workflow_archive
    archive=workflow_archive()
    profiles={}
    for c in sorted(set(core_counts)):
        profiles[str(c)]={split:[profile(w,int(c)) for w in ws] for split,ws in archive.splits.items()}
    for split in ('train','val','test'):
        ss=[set(w['topology'] for w in profiles[str(c)][k]) for k in ('train','val','test')]
        assert sum(map(len,ss))==len(set.union(*ss))
    atomic(path,profiles)
    return profiles

def select(frames,start,n,cap,seed,session):
    """Retain visible IDs; fill vacancies causally. No future-length selection."""
    if start<0 or start+n>=len(frames): raise ValueError((session,start,n,len(frames)))
    keep=[]
    for i in range(start,start+n):
        f=frames[i]
        if i>start and not np.isclose(f.time-frames[i-1].time,T,atol=.001,rtol=0):
            raise ValueError('discontinuous road clock')
        current=set(f.ids)
        keep=[v for v in keep if v in current]
        extras=sorted(current.difference(keep))
        rng=np.random.default_rng(seedof(seed,session,i,'vehicle'))
        rng.shuffle(extras)
        keep.extend(extras[:max(0,cap-len(keep))])
        yield tuple(sorted(keep))

def audit_previous(path):
    """Read previously committed pilot logs. No training or use of new test data."""
    from statistics import fmean
    root=Path(path)
    results={}
    for mode in ('mobile_controls','mobile_pilot'):
        for p in sorted((root/mode/'cases').glob('*.json')):
            j=json.loads(p.read_bytes())
            for arm in j['methods']:
                group=results.setdefault(arm['name'],[])
                for step in arm['report']['steps']:
                    a=np.asarray(step['dag']['allocation_seconds'])
                    group.append(dict(scheduled=len(a), work=a.sum(), busy=(a.sum(axis=0)>1.e-8).sum(),
                                      used=a.sum()/(a.shape[1]*T)))
    return {name:dict(slots=len(group),zero_work=sum(int(x['work']==0) for x in group),
                partial_core_slots=sum(int(abs(x['work']-x['busy']*T)>1e-6) for x in group),
                mean_utilization=fmean(x['used'] for x in group)) for name,group in results.items()}
