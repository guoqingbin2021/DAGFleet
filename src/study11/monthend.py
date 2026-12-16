"""Fixed follow-up on eight additional month-end dates, with new workload seeds.
Use --extract with the original train.csv only to verify the included data.
"""
from . import BASE, fusion, policy, learn
from .august import traffic as aug
from .evaluate import lock, protocol
from study8 import sim
from study10 import holdout as h
from study10.noon import traffic as noon
from study10.confirm import traffic as dec
from study8.traffic import scan
import json,gzip,argparse,hashlib,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from types import FunctionType
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
EXTRA=BASE/'monthend'
MONTHS=[(1,29,31),(5,29,31),(6,29,30)]
SEEDS=list(range(1561,1566))
CONTROLS=['df','nostage','reach','flat','v10','inner','outer','flatnow','flatreach']
ACTORS=['C'+str(j) for j in range(731,736)]
def windows(part='end'):
    if part!='end':return aug.windows(part)
    z=ZoneInfo('Europe/Lisbon')
    times={}
    for m,l,r in MONTHS:
        for day in range(l,r+1):
            for hr in (8,12,16,18):
                dt=datetime(2014,m,day,hr,30,tzinfo=z)
                times[int(dt.timestamp())]=dt.strftime('porto:%Y%m%d_%H%M')
    assert len(times)==32
    return times
def extract():
    periods=scan.PERIODS|h.PRIOR|h.PARTS|dec.DATES|noon.DATES|{'aug':aug.RANGES,'end':MONTHS}
    raw=FunctionType(scan.extract.__code__,dict(vars(scan),windows=windows,PERIODS=periods))()
    refs={str(k):v for k,v in raw['refs'].items()}
    old=aug.prior_groups(raw,refs)
    old['v11_aug']=aug.measure(aug._groups()['aug'],refs)[1]
    union={k:set.union(*(x[k] for x in old.values())) for k in next(iter(old.values()))}
    with scan.RAW.open('rb') as stream:
        next(stream)
        prefix={next(stream).split(b',',1)[0].strip(b'"').decode('ascii') for _ in range(aug.PREFIX)}
    rawset=h.subset(raw['records'],('end',),60)
    data,rejected=aug.disjoint(rawset,refs,union,prefix)
    stats,ids=aug.measure(data,refs)
    overlap=noon.intersect(ids,union)
    repeats,_=noon.repeats(data,refs)
    assert stats['days']==8 and stats['windows']==32 and not stats['empty_windows'],stats
    assert not(ids['trip_id']&prefix)
    for k in ['trip_id','source_row']:assert overlap[k]==0 and repeats[k]==0
    body=scan.encode({'end':data})
    m=dict(source='Porto UCI 10.24432/C55W25',csv_sha256=raw['csv_sha256'],body_sha256=scan.sha(body),
           dates=sorted(windows().values()),counts=stats,shared_prior=overlap,repeats=repeats,removed=rejected,
           scope='Same city, earlier months partly precede development. Excludes prior panels by source row and trip ID. Taxis may recur.')
    EXTRA.mkdir(exist_ok=True)
    lock(EXTRA/'meta.json',m)
    path=EXTRA/'tracks.json.gz'
    if not path.exists():path.write_bytes(gzip.compress(body,mtime=0))
    assert gzip.decompress(path.read_bytes())==body
    print(stats,overlap)
@lru_cache(None)
def groups():
    m=json.loads((EXTRA/'meta.json').read_bytes())
    body=gzip.decompress((EXTRA/'tracks.json.gz').read_bytes())
    assert scan.sha(body)==m['body_sha256'] and m['csv_sha256']==scan.SOURCE_SHA
    assert not m['shared_prior']['source_row'] and not m['shared_prior']['trip_id']
    x=json.loads(body)
    assert sorted(x['end'])==sorted(windows().values())
    return x
def install():
    if getattr(sim.raw,'_end_dates',False):return
    aug.install()
    prev=sim.raw
    dataset=FunctionType(h.tracks.__code__,dict(vars(h),_groups=groups))('end')
    def loader(part):
        return dataset if part=='aug' else prev(part)
    loader._end_dates=True
    sim.raw=loader
    sim.obs.cache_clear()
def one(q):
    a,s,k,actors=q
    if a in ACTORS:
        r,_=policy.replay('aug',s,k,policy=learn.load_policy(int(a[1:]),out=actors))
        r.update(arm=a,cap=240)
    else:r=fusion.replay((a,240,s,k))
    assert r['timeout']==0 and r['min_sep']>=179.999999 and r['min_margin']>=-1e-6 and r['max_vz']<=3.000001
    assert r['calls']==64*r['decisions']
    r['part']='end'
    return r
def summarize(out):
    rows={};means={};result=[]
    for a in CONTROLS+ACTORS:
        x=sorted(fusion.read(out/(a+'.csv')),key=lambda r:(r['session'],int(r['seed'])))
        keys=[(r['session'],int(r['seed']),r['pair_hash'],r['admitted']) for r in x]
        if not rows:
            ref=keys
            assert [(v[0],v[1]) for v in keys]==[(s,k) for s in sorted(windows().values()) for k in SEEDS]
        assert ref==keys and all(int(q['admitted'])>0 for q in x)
        assert all(int(q['timeout'])==0 and abs(int(q['delivered'])/int(q['admitted'])-float(q['rate']))<1e-10 for q in x)
        rows[a]=x
        means[a]=100*np.array([float(q['rate']) for q in x]).reshape(8,20).mean(1)
    means['PPO-C']=np.mean([means[a] for a in ACTORS],0)
    for a,d in means.items():
        delta=means['df']-d
        half=t.ppf(.975,7)*np.std(delta,ddof=1)/np.sqrt(8)
        r=dict(arm=a,rate=d.mean(),diff=delta.mean(),lo=delta.mean()-half,hi=delta.mean()+half,wins=int(sum(delta>1e-10)))
        for n in ('admitted','delivered','booked','grants','absent','lost','timeout','fallbacks'):
            r[n]=np.mean([sum(int(v[n]) for v in rows[b]) for b in (ACTORS if a=='PPO-C' else [a])])
        result.append(r)
    return result
def run(out,workers,actors):
    assert __debug__
    install()
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(scope='New 8-day follow-up. Not pooled with 28-date study. No fitting or selection.',dates=sorted(windows().values()),
              seeds=SEEDS,arms=CONTROLS+ACTORS,controller=protocol()['sha256'],data=scan.sha((EXTRA/'tracks.json.gz').read_bytes()),
              sources={f:scan.sha((BASE/f).read_bytes()) for f in ['fusion.py','monthend.py']},
              actors={i:learn.sha(actors/str(i)/'selected.npz') for i in range(731,736)})
    spec=json.loads(json.dumps(spec))
    lock(out/'protocol.json',spec)
    start=time.monotonic()
    with ProcessPoolExecutor(workers,initializer=install) as pool:
        for a in CONTROLS+ACTORS:
            p=out/(a+'.csv')
            if not p.exists():
                rows=list(pool.map(one,[(a,s,k,actors) for s in sorted(windows().values()) for k in SEEDS]))
                fusion.save(p,rows)
                print(round(time.monotonic()-start),a,len(rows),flush=True)
    results=summarize(out)
    if not (out/'summary.csv').exists():fusion.save(out/'summary.csv',results)
    for r in results:print(r['arm'],r['rate'],r['diff'],r['lo'],r['hi'],r['wins'])
    print('PASS',160*(len(ACTORS)+len(CONTROLS)),'additional replays')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--extract',action='store_true')
    p.add_argument('--actors',type=Path,default=learn.OUT)
    p.add_argument('--out',type=Path,default=EXTRA)
    p.add_argument('--workers',type=int,default=26)
    a=p.parse_args()
    if a.extract:extract()
    else:run(a.out,a.workers,a.actors)
