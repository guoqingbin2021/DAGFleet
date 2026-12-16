"""Extra window test of frozen reservation rule, June 1-14, 2014.
The four times differ from all earlier study windows. Taxis and dates may repeat.
The optional --extract requires the original UCI train.csv.
"""
from . import BASE, booking, fusion, monthend
from .evaluate import protocol, lock
from .august import traffic as aug
from study10 import holdout as h
from study10.noon import traffic as noon
from study10.confirm import traffic as dec
from study8.traffic import scan
from study8 import sim
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from types import FunctionType
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t
import gzip, json, argparse, numpy as np
HERE=BASE/'junecheck'
SEEDS=list(range(1661,1666))
CASES=[(a,b,g) for b in booking.CAPS for a in ['df','point'] for g in ['none','value']]
def windows(part='check'):
    if part!='check':return monthend.windows(part)
    z=ZoneInfo('Europe/Lisbon')
    days=[datetime(2014,6,d,hr,30,tzinfo=z) for d in range(1,15) for hr in [10,14,17,20]]
    return {int(d.timestamp()):d.strftime('porto:%Y%m%d_%H%M') for d in days}
def extract():
    periods=scan.PERIODS|h.PRIOR|h.PARTS|dec.DATES|noon.DATES|{'aug':aug.RANGES,'end':monthend.MONTHS,'check':(6,1,14)}
    raw=FunctionType(scan.extract.__code__,dict(vars(scan),windows=windows,PERIODS=periods))()
    refs={str(k):v for k,v in raw['refs'].items()}
    prior=aug.prior_groups(raw,refs)
    for p in ('aug','end'):
        prior[p]=aug.measure(h.subset(raw['records'],(p,),60),refs)[1]
    union={k:set.union(*(x[k] for x in prior.values())) for k in next(iter(prior.values()))}
    with scan.RAW.open('rb') as stream:
        next(stream)
        prefix={next(stream).split(b',',1)[0].strip(b'"').decode('ascii') for _ in range(aug.PREFIX)}
    data,removed=aug.disjoint(h.subset(raw['records'],('check',),60),refs,union,prefix)
    counts,ids=aug.measure(data,refs)
    overlap=noon.intersect(ids,union)
    repeats,_=noon.repeats(data,refs)
    assert counts['days']==14 and counts['windows']==56 and not counts['empty_windows']
    for k in ['trip_id','source_row']:assert overlap[k]==0 and repeats[k]==0
    body=scan.encode({'check':data})
    HERE.mkdir(exist_ok=True)
    m=dict(source='UCI Porto 10.24432/C55W25',raw=raw['csv_sha256'],body=scan.sha(body),counts=counts,
           prior=overlap,repeats=repeats,excluded=removed,windows=sorted(windows().values()))
    lock(HERE/'meta.json',m)
    if not (HERE/'tracks.json.gz').exists():(HERE/'tracks.json.gz').write_bytes(gzip.compress(body,mtime=0))
    print(counts,overlap,len(removed),flush=True)
def groups():
    meta=json.loads((HERE/'meta.json').read_bytes())
    b=gzip.decompress((HERE/'tracks.json.gz').read_bytes())
    assert meta['raw']==scan.SOURCE_SHA and meta['body']==scan.sha(b)
    assert meta['prior']['trip_id']==meta['prior']['source_row']==0
    d=json.loads(b)
    assert sorted(d['check'])==sorted(windows().values())
    return d
def install():
    aug.install()
    old=sim.raw
    data=FunctionType(h.tracks.__code__,dict(vars(h),_groups=groups))('check')
    sim.raw=lambda p:data if p=='aug' else old(p)
    sim.obs.cache_clear()
def summarize(out):
    ref=None;rows={};d={};summary=[]
    for v in CASES:
        x=fusion.read(out/(booking.iden(*v)+'.csv'))
        keys=[(r['session'],int(r['seed']),r['pair_hash'],int(r['admitted'])) for r in x]
        if ref is None:ref=keys
        assert keys==ref and [(s,k) for s,k,_,_ in keys]==[(s,k) for s in sorted(windows().values()) for k in SEEDS]
        assert all(int(r['booked'])<=v[1] and int(r['calls'])==64*int(r['decisions']) and int(r['timeout'])==int(r['fallbacks'])==0 and abs(float(r['rate'])-int(r['delivered'])/int(r['admitted']))<1e-9 for r in x)
        rows[v]=x
        d[v]=100*np.array([float(r['rate']) for r in x]).reshape(14,20).mean(1)
    for v,q in d.items():
        delta=d['df',v[1],'value']-q
        half=t.ppf(.975,13)*delta.std(ddof=1)/np.sqrt(14)
        summary.append(dict(name=booking.iden(*v),rate=q.mean(),diff=delta.mean(),lo=delta.mean()-half,hi=delta.mean()+half,wins=int(sum(delta>1e-10)),
            **{z:sum(int(r[z]) for r in rows[v]) for z in ['admitted','delivered','booked','grants','absent','lost','partial']}))
    return summary
def run(out,workers):
    out.mkdir(exist_ok=True,parents=True)
    assert booking.select(booking.HOME)['selected']=='value'
    spec=dict(scope='June 1-14 new hours. Same city, repeated dates, no trip overlap with prior panels. All three caps, no fitting. 95% paired intervals by date.',
              source=protocol()['sha256'],checks={k:scan.sha((BASE/k).read_bytes()) for k in ['booking.py','junecheck.py','junecheck/tracks.json.gz']},
              windows=sorted(windows().values()),seeds=SEEDS,cases=[list(c) for c in CASES])
    lock(out/'protocol.json',spec)
    with ProcessPoolExecutor(workers,initializer=install) as pool:
        for v in CASES:
            path=out/(booking.iden(*v)+'.csv')
            if not path.exists():
                batch=list(pool.map(booking.task,[('check',s,k,*v) for s in spec['windows'] for k in SEEDS],chunksize=2))
                fusion.save(path,batch)
                print(v,len(batch),flush=True)
    rows=summarize(out)
    if not (out/'summary.csv').exists():fusion.save(out/'summary.csv',rows)
    for x in rows:print(x,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--extract',action='store_true')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--workers',type=int,default=24)
    a=p.parse_args()
    if a.extract:extract()
    else:run(a.out,a.workers)