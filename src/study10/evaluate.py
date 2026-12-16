"""Run paired design sets. Every arm uses the same demand draw and physical layer."""
from . import BASE
from .execution import run,sim
import argparse,csv,io,gzip,sys,hashlib,json,time,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict
import numpy as np
from functools import lru_cache
from pathlib import Path
AUDIT='session seed vehicle job arrived depth cold seconds grants service finish'.split()
RUNS=BASE/'runs'
SEEDS=(942,943,944,945,946)
def record(path,fields,data,compressed=False):
    f=io.StringIO(newline='')
    w=csv.writer(f,lineterminator='\n')
    w.writerow(fields);w.writerows(data)
    b=f.getvalue().encode()
    temp=path.with_suffix('.tmp')
    temp.write_bytes(gzip.compress(b,compresslevel=4,mtime=0) if compressed else b);temp.replace(path)
def task(job):
    part,s,k,arm,config=job;method=arm
    policy=None
    if arm.startswith('ppo'):
        from .finallearn import load_policy
        policy=load_policy(int(arm[-3:]),'terminal' if 'end' in arm else 'selected')
        method='risk_dag_safe_ppo'
    a=[]
    if arm in ('queue_only','flight_only'):
        from . import priority
        oq,op=priority.order,priority.profile
        q,f=('dag','flat') if arm=='queue_only' else ('flat','dag')
        priority.order=lambda queue,mode: oq(queue,q)
        priority.profile=lambda queue,mode,mb: op(oq(queue,f),f,mb)
        try:r,_=run(part,s,k,'risk_dag_safe',audit=a,**config)
        finally:priority.order,priority.profile=oq,op
    else:
        r,_=run(part,s,k,method,policy,audit=a,**config)
    r['arm']=arm
    assert (r['min_margin']>=-1e-6 and r['max_vz']<=3.000001 and r['min_sep']>=179.999999
            and r['timeout']==0 and r['admitted']==len(a) and sum(j[-1]>=0 for j in a)==r['delivered'])
    return r,a

def main(panel,arms,workers=20,*,part='val',seeds=SEEDS,config=None,limit=None):
    assert len(arms)==len(set(arms)) and __debug__
    start=time.monotonic();sessions=sim.sessions(part)[:limit]
    cfg=config or {};out=RUNS/panel
    out.mkdir(parents=True,exist_ok=True)
    expected=[(s,k) for s in sessions for k in seeds]
    jobs=[(part,s,k,arm,cfg) for arm in arms for s,k in expected]
    print('run',panel,part,arms,len(jobs),workers,flush=True)
    bank=defaultdict(dict);ref={}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pending={ex.submit(task,j):j for j in jobs}
        for i,f in enumerate(as_completed(pending),1):
            r,a=f.result()
            arm=r['arm'];k=r['session'],r['seed']
            assert ref.setdefault(k,r['pair_hash'])==r['pair_hash']
            bank[arm][k]=(r,a)
            if len(bank[arm])==len(expected):
                d,aa=zip(*(bank[arm][k] for k in expected))
                record(out/(arm+'.csv'),list(d[0]),[list(y.values()) for y in d])
                record(out/(arm+'.csv.gz'),AUDIT,(j for group in aa for j in group),True)
                print(round(time.monotonic()-start,1),arm,round(100*np.mean([y['rate'] for y in d]),4),sum(y['delivered'] for y in d),sum(y['admitted'] for y in d),flush=True)
                del bank[arm]
            if i%400==0:print(round(time.monotonic()-start,1),i,'of',len(jobs),flush=True)
    assert not bank
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('part')
    p.add_argument('workers',type=int)
    p.add_argument('arms',nargs='+')
    p.add_argument('--draw',type=int,default=942)
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--limit',type=int)
    p.add_argument('--config',default='{}')
    z=p.parse_args()
    main(z.panel,z.arms,z.workers,part=z.part,seeds=range(z.draw,z.draw+z.count),config=json.loads(z.config),limit=z.limit)
