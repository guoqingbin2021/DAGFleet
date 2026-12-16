"""Public profiles, execution observations and remaining-service estimates."""
from collections import Counter, defaultdict
from statistics import median
from types import SimpleNamespace
import heapq, re, math
import numpy as np
from revision.workloads import profile,T
from .work.input import topology,load_graphs

C=16
def children(ps):
    out=[[] for _ in ps]
    for i,pp in enumerate(ps):
        for p in pp:
            assert 0<=p<i
            out[p].append(i)
    return out

def old_graphs():
    from revision.data_prepare import workflow_archive
    def item(w):
        return dict(family=w.family,parents=[list(map(int,x)) for x in w.parents],
                    id=w.workflow_id,topology=w.topology_id,seconds=w.runtime_seconds.tolist(),
                    types=[re.sub(r'_ID[0-9]+$','',s) for s in w.task_ids])
    a=workflow_archive()
    return [[item(w) for w in a.splits[sp]] for sp in ('train','test')]

def partition(graphs,repeat=False):
    group=defaultdict(lambda:defaultdict(list))
    for g in graphs:
        if 'topology' not in g:g['topology']=topology(g['parents'],children(g['parents']))
        group[g['family']][len(g['parents']),g['topology']].append(g)
    train=[];test=[];single=[]
    for f,d in sorted(group.items()):
        if len(d)==1 and sum(map(len,d.values()))==1:
            single.extend(next(iter(d.values())))
            continue
        for j,key in enumerate(sorted(d)):
            part=sorted(d[key],key=lambda a:a['id'])
            if repeat:
                if len(part)>1:
                    test.extend(part[::2]);train.extend(part[1::2])
            else:
                (train if j%2 else test).extend(part)
    return train,test,single

def split_all():
    from .cluster.input import load_graphs as cluster
    g=load_graphs()
    tr,te,single=partition(g)
    assert len(tr)+len(te)==113 and len(single)==15
    return dict(new=(tr,te),old=old_graphs(),repeat=partition(g,True)[:2],
                cold=(tr,single),cluster=partition(cluster())[:2])

def kind(f,t):
    return t.split('_',1)[0] if f=='epigenomics' else t

def fit(train):
    by=defaultdict(list);ff=defaultdict(list);all_times=[]
    for g in train:
        f=g['family']
        for n,d in zip(g['types'],g['seconds']):
            by[f,kind(f,n)].append(d);ff[f].append(d);all_times.append(d)
    return ({k:median(v) for k,v in by.items()},{k:median(v) for k,v in ff.items()},median(all_times))

def schedule(model,duration):
    """Stable ties and simultaneous releases match revision.workloads.profile."""
    deg=model['degree'].copy();kids=model['kids'];p=model['priority']
    q=[(p[i],i) for i in model['roots']]
    heapq.heapify(q)
    active=[];t=0.;start=[0.]*len(p);finish=start.copy()
    while q or active:
        while q and len(active)<C:
            _,i=heapq.heappop(q)
            start[i]=t;finish[i]=t+duration[i]
            heapq.heappush(active,(finish[i],i))
        t=active[0][0]
        while active and active[0][0]<=t:
            _,i=heapq.heappop(active)
            for j in kids[i]:
                deg[j]-=1
                if deg[j]==0:heapq.heappush(q,(p[j],j))
    return np.asarray(start),np.asarray(finish)

def observe(start,finish,clock):
    # Only completion messages, elapsed service for running tasks, and the grant clock.
    completed=np.flatnonzero(finish<=clock)
    running=np.flatnonzero((start<=clock)&(finish>clock))
    return ([(int(i),float(finish[i]-start[i])) for i in completed],
            [(int(i),float(clock-start[i])) for i in running])

def estimate(model,clock,obs):
    """No execution profile, ID, true job duration, or future event list in this API."""
    closed,running=obs
    done=defaultdict(list)
    types=model['types']
    for j,d in closed:done[types[j]].append(d)
    mu={k:max(1e-7,median(v)) for k,v in done.items()}
    durations=[mu.get(t,b) for t,b in zip(types,model['prior'])]
    rem=sum(durations)
    for j,d in closed:
        rem-=durations[j]
        durations[j]=d
    for j,age in running:
        d=durations[j]
        residual=max(d-age,.5*d)
        durations[j]=age+residual
        rem+=residual-d
    _,pred=schedule(model,durations)
    return max(1e-7,float(pred.max())-clock),max(1e-7,float(rem))

def compile_one(g,table):
    tt,ff,base=table
    f=g['family'];types=[kind(f,t) for t in g['types']]
    prior=[max(1e-7,tt.get((f,t),ff.get(f,base))) for t in types]
    ps=g['parents'];kids=children(ps)
    ds=prior.copy()
    for j in reversed(range(len(ps))):ds[j]+=max((ds[x] for x in kids[j]),default=0.)
    model=dict(kids=kids,degree=list(map(len,ps)),types=types,prior=prior,
               priority=[-x for x in ds],roots=[i for i,x in enumerate(ps) if not x])
    w=SimpleNamespace(runtime_seconds=np.array(g['seconds']),parents=ps,children=kids,
                      downstream_seconds=np.array(ds),family=f,workflow_id=g['id'],
                      topology_id=g['topology'],finish_seconds=np.zeros(len(ps)))
    actual=profile(w,C,limit=24);actual.pop('cp')
    start,end=schedule(model,g['seconds'])
    assert abs(end.max()-actual['makespan'])<1e-6
    w.runtime_seconds=np.array(prior)
    init=profile(w,C,limit=24)
    model['static']=(init['makespan'],init['total'],init['cum'])
    n=min(24,math.ceil((actual['makespan']-1e-9)/T))
    observed=[]
    for k in range(n):
        clock=k*T
        busy=np.maximum(0,np.minimum(end,clock)-start).sum()
        assert abs(busy-actual['cum'][k])<1e-5
        ob=observe(start,end,clock)
        observed.append(ob)
        # Double the unseen suffix, keep the observed prefix. No observation may change.
        if k in (0,1,n-1):
            mutated=[d+(max(0.,b-max(a,clock))) for d,a,b in zip(g['seconds'],start,end)]
            ss,ee=schedule(model,mutated)
            assert observe(ss,ee,clock)==ob
    return actual,model,observed

def get_prediction(model,k,obs,static=False):
    initial,total,cum=model['static']
    if not k or static:return max(1e-7,initial-T*k),max(1e-7,total-cum[k])
    return estimate(model,k*T,obs)

def compile_all():
    archive={};listing=[];diagnostics=[]
    split=split_all()
    for name,(train,test) in split.items():
        assert not set(x['id'] for x in train)&set(x['id'] for x in test)
        common=set(x['topology'] for x in train)&set(x['topology'] for x in test)
        if name!='repeat':assert not common,(name,len(common))
        table=fit(train)
        for part,group in [('train',train),('test',test)]:
            for g in group:
                listing.append(dict(pool=name,part=part,id=g['id'],family=g['family'],topology=g['topology'],
                    tasks=len(g['parents']),edges=sum(map(len,g['parents'])),unseen=sum((g['family'],kind(g['family'],t)) not in table[0] for t in g['types'])))
        profiles=[];models={};events={}
        for g in test:
            w,model,obs=compile_one(g,table)
            key=w['id']
            profiles.append(w);models[key]=model;events[key]=obs
            for k,ob in enumerate(obs):
                t,v=get_prediction(model,k,ob)
                a,b=get_prediction(model,k,ob,True)
                diagnostics.append(dict(pool=name,id=key,family=w['family'],grants=k,closed=len(ob[0]),running=len(ob[1]),
                        real=w['makespan']-k*T,online=t,capacity=v/C,static=a,work=v,static_work=b))
        print(name,'train/test/overlap',len(train),len(test),len(common),'test <=360',sum(w['makespan']<=360 for w in profiles),flush=True)
        archive[name]=({'16':{'test':profiles}},models,events)
    return archive,listing,diagnostics
