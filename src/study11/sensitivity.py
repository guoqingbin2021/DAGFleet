"""Post-hoc replay on the same dates. Vary one input at a time without retuning."""
from . import BASE,policy
from .august.traffic import install
from .evaluate import SEEDS,protocol,lock
from study8 import sim
from study10 import bounded
from study10.evaluate import record
from concurrent.futures import ProcessPoolExecutor
import argparse,csv,time,hashlib,json
from pathlib import Path
import numpy as np
from scipy.stats import t

cases=[(1,1.),(2,1.),(8,1.),(4,.5),(4,2.),(4,4.),(4,8.)]
arms=['df','flat','v10']
def replay(q):
    b,m,a,s,k=q
    if a=='v10':r,_=bounded.run_bounded('aug',s,k,batch=b,mb=m)
    else:r,_=policy.replay('aug',s,k,base=a,batch=b,mb=m)
    r['arm']=a
    assert r['min_margin']>=-1e-6 and r['min_sep']>=179.999999 and r['max_vz']<=3.000001 and r['timeout']==0
    assert r['calls']==64*r['decisions'] and r['admitted']>0 and r['batch']==b and r['mb']==m
    return r
def load(p):
    with p.open(newline='',encoding='utf8') as stream:return list(csv.DictReader(stream))
def run(out,workers,main):
    assert __debug__
    install()
    start=time.monotonic()
    ref=json.loads((main/'protocol.json').read_text())
    assert ref==protocol()
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(cases=[list(x) for x in cases],arms=arms,workload_seeds=SEEDS,controller=ref['sha256'],
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Descriptive follow-up on existing 28 dates. Reuse the 4 jobs, 1 MB base point.')
    lock(out/'protocol.json',spec)
    keys=[(s,k) for s in sim.sessions('aug') for k in SEEDS]
    assert len(keys)==560 and len({s.split('_')[0] for s,k in keys})==28
    summary=[]
    with ProcessPoolExecutor(workers,initializer=install) as pool:
        for b,m in [(4,1.)]+cases:
            hashes=None;rates={}
            for a in arms:
                file=(main/(a+'.csv') if (b,m)==(4,1.) else out/f'b{b}_m{m:g}_{a}.csv')
                if not file.exists():
                    rows=list(pool.map(replay,[(b,m,a,s,k) for s,k in keys],chunksize=2))
                    record(file,list(rows[0]),[list(r.values()) for r in rows])
                rows=sorted(load(file),key=lambda r:(r['session'],int(r['seed'])))
                assert [(r['session'],int(r['seed'])) for r in rows]==sorted(keys)
                pairs=[r['pair_hash'] for r in rows]
                assert hashes is None or hashes==pairs
                hashes=pairs
                n=sum(int(r['admitted']) for r in rows)
                assert n==b*3085*5 and all(abs(float(r['rate'])-int(r['delivered'])/int(r['admitted']))<1e-11 for r in rows)
                d=100*np.array([float(r['rate']) for r in rows]).reshape(28,20).mean(1)
                rates[a]=d
                delta=rates['df']-d
                z=t.ppf(.975,27)*delta.std(ddof=1)/np.sqrt(28)
                entry=dict(batch=b,mb=m,arm=a,rate=d.mean(),admitted=n,delta=delta.mean(),lo=delta.mean()-z,hi=delta.mean()+z,wins=sum(delta>1e-10),
                           **{k:sum(int(r[k]) for r in rows) for k in ['delivered','grants','booked','lost','absent','partial','blocked','timeout','fallbacks']})
                summary.append(entry)
                print(round(time.monotonic()-start,1),b,m,a,round(d.mean(),4),entry['delivered'],flush=True)
            record(out/'summary.csv',list(summary[0]),[list(r.values()) for r in summary])
    assert len(summary)==24
    print('PASS additional episodes',len(cases)*len(arms)*560)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'sensitivity')
    p.add_argument('--main',type=Path,default=BASE/'test')
    p.add_argument('--workers',type=int,default=26)
    args=p.parse_args()
    run(args.out,args.workers,args.main)
