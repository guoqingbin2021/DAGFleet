"""Booking follow-up. Post-hoc on the two existing Porto panels.
Select a screen using May validation only. No changes to the original policies.
"""
from . import BASE, policy, fusion, monthend
from .evaluate import lock, protocol
from study10 import bounded, simple, execution, priority, field
from study8 import sim
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.stats import t
import numpy as np
import json,time,hashlib,argparse
HOME=BASE/'booking'
CAPS=(60,90,120)
SCREENS=('none','prob','value')
def task(z):
    panel,s,k,arm,B,screen=z
    part='val' if panel=='val' else 'aug'
    orig_run=execution.run
    track=arm=='point'
    rem=B
    skipped=0
    def run(*args,**kwargs):
        fn=priority.associate
        profile=priority.profile
        queue=[]
        def keep(group,mode,mb):
            # The two flight policies see identical Q and P at the screen.
            time_left=15.;price=0.
            for j in group:
                if time_left<=0:break
                t=bounded.corrected(j,'path')+8e6*mb/field.bps(0.)*(1.1 if j.last is None else .1)
                price+=min(1.,time_left/t)
                time_left-=t
            queue.append(price)
            return profile(group,mode,mb)
        def reserve(c,end):
            nonlocal rem,skipped
            q=np.array(queue[-len(c.p):])
            queue.clear()
            if not rem:return []
            if track:
                c.library=policy.model('')
                c.neighbors=policy.K
            elif arm=='df':
                assert np.allclose(q,c.price,atol=1e-9)
            else:assert arm=='access'
            pairs=fn(c,end)
            pp=policy.matrices(c,end[None])[0][0]
            threshold=max(0.,1.-rem/(c.f*c.left)) if c.left>1 else 0.
            if screen!='none':
                score=pp if screen=='prob' else pp*q
                before=len(pairs)
                pairs=[p for p in pairs if score[p]+1e-12>=threshold]
                skipped+=before-len(pairs)
            if len(pairs)>rem:
                if track:
                    dsq=((end[:,None]-c.next)**2).sum(-1)/c.c.radius**2
                    bids=c.bonus/(1+.25*dsq)
                else:bids=c.price*pp
                pairs=sorted(pairs,key=lambda p:(-bids[p],p))[:rem]
            rem-=len(pairs)
            return pairs
        with patch.object(priority,'associate',reserve),patch.object(priority,'profile',keep):
            return orig_run(*args,**kwargs)
    orig_matrices=policy.matrices
    def matrices(c,y):
        # Access: change only the weight in flight scoring and rematching.
        # Leave proposal generation, service order and the motion library intact.
        if arm=='access':c.price=np.ones_like(c.price)
        return orig_matrices(c,y)
    with patch.object(execution,'run',run),patch.object(simple,'run',run),patch.object(policy,'matrices',matrices):
        if track:r,_=bounded.run_bounded(part,s,k)
        else:r,_=policy.replay(part,s,k,base='df')
    assert 0<=rem<=B and r['booked']==B-rem and r['booked']==sum(r[key] for key in ('lost','absent','blocked','grants'))
    assert r['calls']==64*r['decisions'] and r['timeout']==0 and r['fallbacks']==0
    assert r['min_margin']>=-1e-6 and r['min_sep']>=179.999999 and r['max_vz']<=3.000001
    if B==240:assert skipped==0
    r.update(panel=panel,cap=B,arm=arm,screen=screen,skipped=skipped)
    return r
def iden(arm,b,g):
    return f'{arm}_{b}_{g}'
def panelkeys(panel):
    if panel=='end':return [(s,k) for s in sorted(monthend.windows().values()) for k in monthend.SEEDS]
    return [(s,k) for s in sorted(sim.sessions(panel)) for k in (range(1361,1366) if panel=='val' else fusion.SEEDS)]
def setup(panel):
    if panel=='end':monthend.install()
    else:fusion.install()
def cases(panel,pick):
    if panel=='val':return [(a,b,g) for b in CAPS for g in SCREENS for a in ('df','point')]
    return [('access',240,'none')]+[(a,b,g) for b in CAPS for g in ('none',pick) for a in ('df','point') if g!='none' or panel=='end']
def readset(out,panel,pick,primary=BASE):
    p=out/panel
    files={iden(*v):p/(iden(*v)+'.csv') for v in cases(panel,pick)}
    if panel!='val':
        files['df_240_none']=primary/('monthend' if panel=='end' else 'test')/'df.csv'
        if panel=='aug':
            for b in CAPS:
                for k,arm in [('df','df'),('v10','point')]:files[iden(arm,b,'none')]=primary/'fusion'/f'{k}_{b}.csv'
    rows={};ref=None
    for name,f in files.items():
        x=sorted(fusion.read(f),key=lambda r:(r['session'],int(r['seed'])))
        keys=[(r['session'],int(r['seed']),r['pair_hash'],int(r['admitted'])) for r in x]
        assert len(keys)==len(set(keys))=={'aug':560,'end':160,'val':70}[panel]
        if ref is None:ref=keys
        assert ref==keys and all(int(r['booked'])<=int(name.split('_')[1]) and int(r['timeout'])==0 and int(r['calls'])==64*int(r['decisions']) and abs(int(r['delivered'])/int(r['admitted'])-float(r['rate']))<1e-9 for r in x)
        rows[name]=x
    return rows
def rates(rows,panel):
    n={'val':7,'aug':28,'end':8}[panel]
    return {a:np.array([float(r['rate']) for r in x]).reshape(n,-1).mean(1)*100 for a,x in rows.items()}
def select(out):
    daily=rates(readset(out,'val',None),'val')
    scores={g:float(np.mean([daily[iden(a,b,g)] for a in ('df','point') for b in CAPS])) for g in SCREENS}
    chosen=max(scores,key=scores.get)
    return dict(means=scores,selected=chosen)
def report(out,panel,g,primary=BASE):
    x=readset(out,panel,g,primary)
    d=rates(x,panel)
    pairs=[];totals=[]
    for a,ds in d.items():
        totals.append(dict(panel=panel,name=a,rate=ds.mean(),**{k:sum(int(row[k]) for row in x[a]) for k in ('admitted','delivered','booked','lost','absent','grants','fallbacks','timeout')}))
    if panel!='val':
        for a,b in [('df_240_none','access_240_none')]+[(iden('df',cap,g),iden(arm,cap,test)) for cap in CAPS for arm,test in [('df','none'),('point','none'),('point',g)]]:
            dif=d[a]-d[b];n=len(dif)
            half=t.ppf(.975,n-1)*dif.std(ddof=1)/np.sqrt(n)
            pairs.append(dict(panel=panel,a=a,b=b,rate_a=d[a].mean(),rate_b=d[b].mean(),gap=dif.mean(),lo=dif.mean()-half,hi=dif.mean()+half,wins=int(sum(dif>0))))
    return totals,pairs
def run(out,workers,panels,primary=BASE):
    out.mkdir(exist_ok=True,parents=True)
    spec={'scope':'Descriptive follow-up on existing panels. Select only on 7 May validation dates. Equal-weight mean delivery across both rules and caps 60, 90 and 120. First in list breaks ties.',
          'screens':list(SCREENS),'gate':'after matching, accept if P or Q*P >= max(0,1-B/(fL)). Always admit on last slot, then truncate by native bid.',
          'Access':'unit weight on all vehicles for flight ranking and reservation only. Does not reproduce VTUDA.',
          'caps':list(CAPS),'controller':protocol()['sha256'],'script':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    lock(out/'protocol.json',spec)
    for panel in panels:
        setup(panel)
        picked=None if panel=='val' else select(out)['selected']
        if picked is not None:assert picked!='none'
        path=out/panel
        path.mkdir(exist_ok=True)
        keys=panelkeys(panel)
        lock(path/'design.json',json.loads(json.dumps(dict(arms=cases(panel,picked),keys=keys))))
        start=time.monotonic()
        with ProcessPoolExecutor(workers,initializer=setup,initargs=(panel,)) as pool:
            for case in cases(panel,picked):
                target=path/(iden(*case)+'.csv')
                if not target.exists():
                    result=list(pool.map(task,[(panel,s,k,*case) for s,k in keys],chunksize=2))
                    fusion.save(target,result)
                data=fusion.read(target)
                print(panel,round(time.monotonic()-start,1),case,len(data),round(100*np.mean([float(q['rate']) for q in data]),4),flush=True)
        if panel=='val':
            picked=select(out)
            print('Validation',picked,flush=True);lock(out/'selection.json',picked)
            picked=picked['selected']
        totals,pairs=report(out,panel,picked,primary)
        for n,rr in [('results',totals),('pairs',pairs)]:
            if rr and not (path/(n+'.csv')).exists():fusion.save(path/(n+'.csv'),rr)
        for row in pairs:print(row,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=HOME)
    p.add_argument('--panels',nargs='+',choices=['val','aug','end'],default=['val','aug','end'])
    p.add_argument('--workers',type=int,default=26)
    p.add_argument('--primary',type=Path,default=BASE)
    a=p.parse_args();run(a.out,a.workers,a.panels,a.primary)
