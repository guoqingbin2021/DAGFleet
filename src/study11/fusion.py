"""Post-hoc approach, structural and reservation-budget comparisons on the 28 existing dates.
Only the flight ranking term or the online booking cap changes. No actor is trained.
"""
from . import BASE, policy
from .august.traffic import install
from .evaluate import SEEDS, lock, protocol
from study10 import bounded, simple, execution, priority
from study8 import sim
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import csv, json, hashlib, argparse, time
import numpy as np
from scipy.stats import t

BASES = ('df','nostage','v10','flat')
MAIN = ('df','nostage','v10','reach')
CASES = [(k,240) for k in ('outer','inner','reach','flatnow','flatreach')] + [
        (k,cap) for cap in (60,90,120) for k in MAIN]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def replay(q):
    a,cap,s,k=q
    orig=policy.matrices
    def matrices(c,z):
        now,future=orig(c,z)
        if a=='outer':future=future*(~c.eligible)
        if a=='inner':future=future*c.eligible
        if a=='flatnow':future=np.zeros_like(future)
        if a in ('reach','flatreach') and c.left>1:
            pos,live=c.scenarios
            r=policy.cdist(z.reshape(-1,2),pos.reshape(-1,2),'sqeuclidean').reshape(len(z),c.f,len(c.p),-1)
            future=(live & (r<=c.c.radius**2)).mean(-1)
        return now,future
    remaining=cap
    raw=execution.run
    def constrained(*args,**kwargs):
        assoc=priority.associate
        def book(c,end):
            nonlocal remaining
            if not remaining:return []
            pairs=assoc(c,end)
            if len(pairs)>remaining:
                if a=='v10':
                    d2=((end[:,None]-c.next)**2).sum(-1)/c.c.radius**2
                    bids=c.bonus/(1+.25*d2)
                else:
                    now,_=orig(c,end[None])
                    bids=c.price*now[0]
                pairs=sorted(pairs,key=lambda p:(-bids[p],p))[:remaining]
            remaining-=len(pairs)
            return pairs
        with patch.object(priority,'associate',book):
            return raw(*args,**kwargs)
    with patch.object(execution,'run',constrained),patch.object(simple,'run',constrained),patch.object(policy,'matrices',matrices):
        if a=='v10':r,_=bounded.run_bounded('aug',s,k)
        else:
            mode='flat' if a.startswith('flat') else 'nostage' if a=='nostage' else 'df'
            r,_=policy.replay('aug',s,k,base=mode)
    assert 0<=remaining<=cap and r['booked']==cap-remaining
    assert r['timeout']==0 and r['calls']==64*r['decisions']
    assert r['min_sep']>=179.999999 and r['min_margin']>=-1e-6 and r['max_vz']<=3.000001
    r.update(arm=a,cap=cap)
    return r

def save(p,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def summarize(out,main):
    rows={}; daily={};summary=[]
    for a,cap in [(x,240) for x in BASES]+CASES:
        p=main/(a+'.csv') if a in BASES and cap==240 else out/f'{a}_{cap}.csv'
        x=sorted(read(p),key=lambda r:(r['session'],int(r['seed'])))
        assert len(x)==560
        keys=[(r['session'],r['seed'],r['pair_hash'],r['admitted']) for r in x]
        if not rows:
            ref=keys
            assert len(set(keys))==560 and len({k[0].split('_')[0] for k in keys})==28
        assert ref==keys
        assert all(int(r['booked'])<=cap and int(r['booked'])==sum(int(r[n]) for n in ('absent','lost','grants','blocked')) for r in x)
        assert all(abs(float(r['rate'])-int(r['delivered'])/int(r['admitted']))<1e-10 for r in x)
        assert sum(int(r['admitted']) for r in x)==61700
        rows[a,cap]=x
        d=100*np.array([float(r['rate']) for r in x]).reshape(28,20).mean(1)
        daily[a,cap]=d
        diff=daily['df',cap]-d
        w=t.ppf(.975,27)*diff.std(ddof=1)/np.sqrt(28)
        r=dict(arm=a,cap=cap,rate=d.mean(),diff=diff.mean(),lo=diff.mean()-w,hi=diff.mean()+w,
               wins=int(sum(diff>1e-10)),binding=sum(int(r['booked'])==cap for r in x))
        r.update({n:sum(int(r[n]) for r in x) for n in ('delivered','booked','grants','lost','absent','blocked','timeout','fallbacks')})
        summary.append(r)
    return summary,daily

def run(out,main,workers):
    install()
    assert __debug__ and protocol()==json.loads((main/'protocol.json').read_bytes())
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(scope='Descriptive follow-up on 28 reused dates. No retuning. Four UAVs, 60 slots. No trial/renewal.',
              cases=[list(c) for c in CASES],seeds=SEEDS,source=protocol()['sha256'],
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              design='Flight term: outer only currently ineligible links, inner only eligible, reach empirical next-boundary coverage without eligibility, flatnow no future credit and flat values. Positive current bids alone book. Fixed budget charged before outcomes; largest surviving bid first at cutoff. 240 is unrestricted.')
    lock(out/'protocol.json',spec)
    keys=[(s,k) for s in sim.sessions('aug') for k in SEEDS]
    assert len(keys)==560
    start=time.monotonic()
    with ProcessPoolExecutor(workers,initializer=install) as pool:
        for a,cap in CASES:
            path=out/f'{a}_{cap}.csv'
            if not path.exists():
                batch=list(pool.map(replay,[(a,cap,s,k) for s,k in keys],chunksize=2))
                save(path,batch)
                print(round(time.monotonic()-start),a,cap,sum(x['delivered'] for x in batch),flush=True)
    summary,daily=summarize(out,main)
    path=out/'summary.csv'
    if not path.exists():save(path,summary)
    for r in summary:print(r['arm'],r['cap'],*[round(r[k],4) for k in ('rate','diff','lo','hi','booked','binding')])
    print('PASS',len(CASES)*len(keys),'additional episodes')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--main',type=Path,default=BASE/'test')
    p.add_argument('--out',type=Path,default=BASE/'fusion')
    p.add_argument('--workers',type=int,default=26)
    arg=p.parse_args()
    run(arg.out,arg.main,arg.workers)
