"""Frozen protocol. Always compare complete matched date/window/draw panels."""
from . import BASE, policy, learn
from .august.traffic import install
from study10 import bounded,simple,execution,compactlearn,matched
from study10.evaluate import AUDIT,record
from study8 import sim
from pathlib import Path
import csv, argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
SEEDS=list(range(1461,1466))
MODELS=list(range(731,736))
FAMILY=['v10','full10','waves10','flat','PPO-P','PPO-C']
PHASES={'first':['df','v10','full10','waves10','flat','head','prefix','waves','reserve','rank','queue']+['P'+str(i) for i in MODELS],
        'aux':['nostage','k24','k48','b04','b08','weighted_kmeans','greedy','sca','mbd'],
        'learned':['C'+str(i) for i in MODELS], 'dre':['dre']}
def protocol():
    files=['study11/evaluate.py','study11/august/traffic.py','study11/august/tracks.json.gz','study11/august/meta.json',
           'study10/compactlearn.py','study10/matched.py','study10/test.npy','revision/sota_b/dre.py','revision/sota_a/adapter.py']
    files+=['study10/compactactors/'+str(i)+'/selected.npz' for i in MODELS]
    return dict(training=MODELS,workloads=SEEDS,phases=PHASES,primary='df',family=FAMILY,
                selection='basic:max:96:0.6:one, highest validation mean, dev3 grid. No further tuning.',
                learning='All five selected new actors, one per training run. Highest validation mean, earliest tie within 1e-12. Fixed update budget and training seeds. Weights hashed before test inference.',
                inference='Two-sided paired date t intervals. Four windows per date, five seeds each. PPO averaged over actors within date. Six two-sided tests with Holm adjustment. Other comparisons descriptive.',
                sha256=learn.sources()|{name:learn.sha(BASE.parent/name) for name in files})
def init():
    install()
    from revision.sota_b import dre
    dre.prepare()
def task(job):
    arm,s,k,folder=job
    a=[];args=('aug',s,k)
    if arm=='v10':r,_=bounded.run_bounded(*args,audit=a)
    elif arm=='full10':r,_=simple.run_simple(*args,'simple_headall',audit=a)
    elif arm=='waves10':r,_=execution.run(*args,'risk_dag_movehalf',audit=a)
    elif arm.startswith('P'):r,_=matched.replay(*args,policy=compactlearn.load_policy(int(arm[1:])),audit=a)
    elif arm.startswith('C'):r,_=policy.replay(*args,policy=learn.load_policy(int(arm[1:]),out=folder),audit=a)
    else:r,_=policy.replay(*args,base=arm,audit=a)
    assert r['admitted']==len(a)>0 and r['delivered']==sum(x[-1]>=0 for x in a)
    assert not r['timeout'] and r['min_margin']>=-1.e-6 and r['min_sep']>=179.999999 and r['max_vz']<=3.000001
    if arm not in ('weighted_kmeans','greedy'):assert r['calls']==64*r['decisions']
    r['arm']=arm
    return r,a
def lock(file,obj):
    if file.exists():assert json.loads(file.read_text(encoding='utf-8'))==obj
    else:
        with file.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2)
def main(out,workers,phases,actors):
    start=time.time()
    assert __debug__
    out.mkdir(parents=True,exist_ok=True)
    spec=protocol()
    lock(out/'protocol.json',spec)
    print('LOCK',learn.sha(out/'protocol.json'),flush=True)
    if 'learned' in phases:
        with (actors/'summary.csv').open(encoding='utf-8') as f:
            sha={int(r['training_seed']):r['selected_sha256'] for r in csv.DictReader(f)}
        assert list(sha)==MODELS and all(sha[i]==learn.sha(actors/str(i)/'selected.npz') for i in sha)
        lock(out/'actor_sha256.json',{str(k):v for k,v in sha.items()})
    install()
    part='aug'
    rows=[(s,k) for s in sim.sessions(part) for k in SEEDS]
    assert len(rows)==560
    ref=None
    with ProcessPoolExecutor(workers,initializer=init) as pool:
        for phase in phases:
            for arm in PHASES[phase]:
                f=out/(arm+'.csv');g=out/(arm+'.csv.gz')
                if f.exists() and g.exists():
                    with f.open() as stream:batch=list(csv.DictReader(stream))
                    assert [(r['session'],int(r['seed'])) for r in batch]==rows
                else:
                    batch=[];audits=[]
                    for r,a in pool.map(task,[(arm,s,k,actors) for s,k in rows]):
                        batch.append(r);audits.extend(a)
                        if arm=='dre' and len(batch)%50==0:print('DRE',len(batch),round(time.time()-start),flush=True)
                    assert len(audits)==61700
                    record(g,AUDIT,audits,True)
                    record(f,list(batch[0]),[r.values() for r in batch])
                pairs=[r['pair_hash'] for r in batch]
                assert ref is None or pairs==ref
                ref=pairs
                print(round(time.time()-start,1),arm,round(100*sum(float(r['rate']) for r in batch)/len(batch),5),sum(int(r['delivered']) for r in batch),flush=True)
    assert protocol()==spec
    if all((out/(a+'.csv')).exists() for arms in PHASES.values() for a in arms):
        from .report import summarize
        summarize(out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--out',type=Path,default=BASE/'test')
    p.add_argument('--actors',type=Path,default=learn.OUT)
    p.add_argument('--phase',nargs='+',choices=list(PHASES),default=list(PHASES))
    arg=p.parse_args()
    main(arg.out,arg.workers,arg.phase,arg.actors)
