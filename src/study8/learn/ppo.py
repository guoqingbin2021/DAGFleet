"""Matched candidate-ranking PPO. From the project directory:
python -B -m study8.learn.ppo --out study8/learn/results --workers 10
Training uses all four widths, validation only width 64, evaluation both checkpoints.
Run with --mock for a synthetic end-to-end smoke test in a temporary directory.
"""
from __future__ import annotations
import os
for name in 'MKL_NUM_THREADS OPENBLAS_NUM_THREADS OMP_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS'.split():
    os.environ[name]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, csv, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from scipy.special import expit
from opportunity.policy import Choice, N, norms
from revision.physics import STEP

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SEEDS=tuple(range(731,736))
DRAWS=tuple(range(42,47))
WIDTHS=(16,64,256,1024)
SLOTS=60
DIM=14
BATCH=8
UPDATES=320
PERIOD=32
assert N==64

def features(c,r,x):
    """The 14 original proposal descriptors and 13 within-slot contrasts."""
    z=c.guard.project(c.q+STEP*x)
    move=norms(z-c.q)/STEP
    d=norms(z[:,:,None]-c.next)/c.c.radius
    both=c.eligible & (d<=1+1.e-7/c.c.radius)
    near=d.min(1)
    reach=both.any(1)
    soon=near<=1
    can_finish=r.need<=c.left
    cont=(c.granted>0)
    w=1/np.maximum(1,r.need)
    closeness=1/(1+near)
    raw=np.column_stack([move.mean(1),move.max(1),reach.sum(1),
        both.any(2).sum(1), (reach*r.allow).sum(1),
        (reach*w).sum(1),(reach*cont).sum(1),
        soon.sum(1), (soon*can_finish).sum(1),
        closeness.sum(1), (closeness*w).sum(1),
        (closeness*r.trial).sum(1), (closeness*can_finish).sum(1),
        np.full(len(x),c.left/c.c.slots)])
    rel=(raw-raw.mean(0))/np.maximum(raw.std(0),.05)
    return np.column_stack([rel[:,:-1].clip(-4,4),raw/4]).astype(np.float32)

def snapshot(net):
    return tuple(p.detach().cpu().numpy().T.copy() for p in net.parameters())

def logits(o,weights):
    a,b,c,d,e,f=weights
    x=o@a+b
    y=(x*expit(x))@c+d
    return ((y*expit(y))@e+f).ravel().astype(np.float64)

class Policy:
    def __init__(self,weights,draw=None):
        self.weights=weights
        self.rng=None if draw is None else np.random.default_rng(draw)
        self.calls=0
        self.data=[]
    def __call__(self,c,seed):
        r=c.rules=Choice(c,None,'probe')
        x=r.generate(seed)
        c.calls+=len(x)
        if not len(r.need) or not r.w.any():
            return x[0]
        o=features(c,r,x)
        l=logits(o,self.weights)
        self.calls+=1
        if self.rng is None:
            return x[int(l.argmax())]
        l-=l.max()
        p=np.exp(l)
        z=p.sum()
        i=int(self.rng.choice(N,p=p/z))
        self.data.append((c.c.slots-c.left,o,i,l[i]-np.log(z)))
        return x[i]

def fake(part,session,seed,width,policy):
    """Exercise real proposals and features without reading any traffic or test data."""
    from finish_study.engine import Context, Case
    rng=np.random.default_rng(seed)
    case=Case(part,session,seed,slots=SLOTS)
    guard=SimpleNamespace(pos=np.zeros((4,2)),project=lambda x:x)
    rewards=np.zeros(SLOTS)
    for t in range(0,SLOTS,5):
        p=rng.normal(size=(8,2))*140.
        ctx=Context(guard,case,np.arange(len(p)),p,p+1.,rng.uniform(100,1000,(len(p),5)))
        ctx.left=SLOTS-t
        ctx.granted=np.zeros(len(p))
        x=policy(ctx,t)
        assert x.shape==(4,2) and ctx.calls==N
        rewards[t]=float(x[1,0]>0)+.02
    d=int(rewards.sum())
    return dict(session=session,seed=seed,width=width,slots=SLOTS,mb=1,method='ppo',pair_hash=str(seed),
         admitted=12,delivered=d,rate=d/12,fallbacks=0,grants=12),rewards

def episode(part,session,seed,width,weights,draw,mock):
    policy=Policy(weights,draw)
    if mock:
        row,r=fake(part,session,seed,width,policy)
    else:
        from study8.sim import run
        row,r=run(part,session,seed,method='ppo',width=width,slots=SLOTS,mb=1,policy=policy)
    assert r.shape==(SLOTS,) and np.isfinite(r).all()
    assert row['method']=='ppo' and row['width']==width and row['seed']==seed and row['session']==session
    assert abs(row['rate']-row['delivered']/max(1,row['admitted']))<1e-10
    assert abs(r.sum()-row['delivered']-.02*row['grants'])<1e-7
    meta=dict(row,policy_decisions=policy.calls,reward=float(r.sum()),policy_draw=draw)
    if draw is None or not policy.data:
        return meta,r,None
    ticks,o,i,lp=zip(*policy.data)
    assert list(ticks)==sorted(set(ticks)) and min(ticks)>=0 and max(ticks)<SLOTS
    return meta,r,(ticks,np.stack(o),i,lp)

def write(folder,file,rows):
    path=folder/file
    part=path.with_suffix('.tmp')
    with part.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)

def tensor_update(model,results):
    import torch
    from revision.rl import _update
    parts=[(i,p) for i,(_,_,p) in enumerate(results) if p is not None]
    if not parts: raise ValueError('No active decisions in entire rollout batch')
    idx=np.concatenate([i*SLOTS+np.array(p[0]) for i,p in parts])
    obs,act,old=[torch.from_numpy(np.concatenate([p[k] for _,p in parts])).to(model.device) for k in (1,2,3)]
    value_obs=obs[:,:,-DIM:].mean(1)
    # Terminal values and values in slots without an action remain zero.
    # The recurrence still visits every slot, including gaps with no proposal.
    v=np.zeros((len(results),SLOTS+1))
    with torch.no_grad():
        v[:,:-1].flat[idx]=model.critic(value_obs).ravel().cpu().numpy()
    delta=np.stack([r for _,r,_ in results])+.95*v[:,1:]-v[:,:-1]
    for t in range(SLOTS-2,-1,-1):
        delta[:,t]+=.95*.95*delta[:,t+1]
    gae=delta.ravel()[idx]
    returns=torch.as_tensor(gae+v[:,:-1].ravel()[idx],device=model.device,dtype=torch.float32)
    a=torch.as_tensor(gae,device=model.device,dtype=torch.float32)
    a=(a-a.mean())/(a.std(unbiased=False)+1.e-8)
    act=act.long(); old=old.float()
    losses=[]
    for _ in range(4):
        perm=torch.randperm(len(obs),generator=model.shuffle).to(model.device)
        for j in perm.split(64):
            lp=model.actor(obs[j]).squeeze(-1).log_softmax(1)
            ratio=(lp.gather(1,act[j,None]).ravel()-old[j]).exp()
            value=model.critic(value_obs[j]).ravel()
            pg=-torch.minimum(ratio*a[j],ratio.clamp(.8,1.2)*a[j]).mean()
            vf=(value-returns[j]).square().mean()
            entropy=-(lp.exp()*lp).sum(1).mean()
            _update(model.opt,pg+.5*vf-.005*entropy)
            losses.append(torch.stack((pg,vf,entropy)).detach())
    pg,vf,entropy=torch.stack(losses).mean(0).cpu().tolist()
    return dict(actor_loss=pg,value_mse=vf,entropy=entropy,decisions=len(obs))

def init(seed,device,out,sessions,updates):
    import torch
    from revision.rl import _network
    torch.manual_seed(seed)
    actor=_network(2*DIM-1).to(device)
    critic=_network(DIM).to(device)
    opt=torch.optim.Adam(list(actor.parameters())+list(critic.parameters()),lr=.001)
    shuffle=torch.Generator().manual_seed(seed)
    rng=np.random.default_rng(seed)
    # For each width separately, visit every training session before resampling.
    schedules={w:np.concatenate([rng.permutation(sessions) for _ in range((updates*2+len(sessions)-1)//len(sessions))]) for w in WIDTHS}
    path=out/str(seed)
    path.mkdir()
    o=rng.normal(size=(64,27)).astype(np.float32)
    with torch.no_grad():
        np.testing.assert_allclose(logits(o,snapshot(actor)),actor(torch.from_numpy(o).to(device)).ravel().cpu().numpy(),atol=1e-5)
    return SimpleNamespace(actor=actor,critic=critic,opt=opt,device=device,shuffle=shuffle,seed=seed,
        rng=rng,schedules=schedules,path=path,best=-1.,chosen=None,epoch=0,train=[],losses=[],val=[],curve=[])

def queue_train(pool,m,mock):
    frozen=snapshot(m.actor)
    m.batch=[pool.submit(episode,'train',str(m.schedules[w][2*m.epoch+i]),int(m.rng.integers(1,10**8)),
                         w,frozen,int(m.rng.integers(1,2**61)),mock) for i in range(2) for w in WIDTHS]

def validate(m,panel):
    import torch
    rows=[dict(f.result()[0],training_seed=m.seed,epoch=m.epoch) for f in panel]
    score=float(np.mean([r['rate'] for r in rows]))
    if score>m.best+1e-12:
        m.best=score
        m.chosen=m.epoch
        torch.save(m.actor.state_dict(),m.path/'best.pt')
    torch.save(dict(epoch=m.epoch,actor=m.actor.state_dict(),critic=m.critic.state_dict(),optimizer=m.opt.state_dict(),
                    shuffle=m.shuffle.get_state(),rng=m.rng.bit_generator.state,schedules=m.schedules,
                    best=m.best,best_epoch=m.chosen),m.path/f'step_{m.epoch}.pt')
    batch=m.train[-PERIOD*BATCH:]
    m.curve.append(dict(epoch=m.epoch,slots=m.epoch*SLOTS*BATCH,train_rate=np.mean([r['rate'] for r in batch]),
                        val_rate=score,best_score=m.best,chosen=m.chosen,fallbacks=sum(r['fallbacks'] for r in batch)))
    m.val.extend(rows)
    for name,data in [('curve',m.curve),('validation',m.val),('train',m.train),('losses',m.losses)]:
        write(m.path,name+'.csv',data)
    return score

def hash_sources():
    sources=['study8/learn/ppo.py','study8/sim.py','study8/radio.py','study8/jobs/manifest.json','study8/traffic/meta.json',
             'study8/design.json','revision/physics.py','revision/rl.py','revision/workloads.py','opportunity/policy.py','finish_study/engine.py']
    return {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in sources}

def study(out,workers,mock,bench,force_cpu):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    n=0 if force_cpu else torch.cuda.device_count()
    def device(i):
        return f'cuda:{i%n}' if n else 'cpu'
    if mock:
        sessions=lambda p:[p+'0',p+'1']
        seeds,draws,updates,interval=SEEDS[:2],DRAWS[:1],2,1
    else:
        from study8.sim import sessions
        seeds,draws,updates,interval=SEEDS,DRAWS,UPDATES,PERIOD
    train=sorted(sessions('train'))
    val=sorted(sessions('val'))
    assert mock or (len(train)==42 and len(val)==14 and not set(train).intersection(val))
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(training=seeds,widths=WIDTHS,per_width=2,inputs_MB=1,iterations=updates,slots=SLOTS,
        episodes_per_iter=BATCH,ppo_passes=4,minibatch=64,lr=.001,discount=.95,gae=.95,
        clip=.2,entropy=.005,value=.5,max_norm=1.,architecture='MLP SiLU 64x64, actor 27 critic 14',
        train=train,validation=val,validation_width=64,validation_draw=6061,evaluation_draws=draws,
        selection='max mean validation delivery rate every 32 updates; earliest among ties within 1e-12',
        test='January 2014 Porto, 56 sessions; frozen greedy actors at selected and final checkpoints',
        reward='delivered + 0.02 * grants',workers=workers,devices=[device(i) for i in range(len(seeds))],
        torch=torch.__version__,numpy=np.__version__,python=sys.version,sha256={} if mock else hash_sources())
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    t0=time.perf_counter()
    def log(*args):
        line=' '.join(str(a) for a in (round(time.perf_counter()-t0,2),*args))
        print(line,flush=True)
        with (out/'run.log').open('a',encoding='utf-8') as f:
            print(line,file=f)
    log('start',workers,'workers, training devices',protocol['devices'])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        models=[]
        for i,seed in enumerate(seeds):
            m=init(seed,device(i),out,train,updates)
            queue_train(pool,m,mock)
            models.append(m)
            if bench: break
        if bench:
            log('warm-up including import, model and optimizer setup')
            for u in range(4):
                results=[f.result() for f in m.batch]
                a=time.perf_counter()
                stats=tensor_update(m,results)
                m.epoch+=1
                log('bench',u+1,'decisions',stats['decisions'],'update_ms',round((time.perf_counter()-a)*1000,2))
                if u<3: queue_train(pool,m,mock)
            return
        for epoch in range(1,updates+1):
            panels=[]
            for m in models:
                results=[f.result() for f in m.batch]
                m.train.extend(dict(row,training_seed=m.seed,epoch=epoch) for row,_,_ in results)
                m.losses.append(dict(epoch=epoch,**tensor_update(m,results)))
                m.epoch=epoch
                if epoch%interval==0:
                    frozen=snapshot(m.actor)
                    panels.append((m,[pool.submit(episode,'val',s,6061,64,frozen,None,mock) for s in val]))
                elif epoch<updates:
                    queue_train(pool,m,mock)
            for m,panel in panels:
                score=validate(m,panel)
                log('validation',m.seed,epoch,'score',round(score,6),'best',m.chosen)
                if epoch<updates: queue_train(pool,m,mock)
            if epoch in (1,4,8) or epoch%16==0:
                log('training',epoch,'of',updates,'across all seeds')
        log('training complete')
        test=sorted(sessions('test'))
        assert mock or (len(test)==56 and not set(train+val).intersection(test))
        ref={}
        summary=[]
        for m in models:
            for tag in ('selected','terminal'):
                if tag=='selected':
                    state=torch.load(m.path/'best.pt',map_location=m.device,weights_only=True)
                    epoch=m.chosen
                else:
                    state=torch.load(m.path/f'step_{updates}.pt',map_location=m.device,weights_only=False)['actor']
                    epoch=updates
                m.actor.load_state_dict(state)
                frozen=snapshot(m.actor)
                allrows=[]
                for w in WIDTHS:
                    futures=[pool.submit(episode,'test',s,d,w,frozen,None,mock) for s in test for d in draws]
                    rows=[dict(f.result()[0],training_seed=m.seed,checkpoint=tag,epoch=epoch) for f in futures]
                    for row in rows:
                        key=(w,row['session'],row['seed'])
                        val=(row['pair_hash'],row['admitted'])
                        assert ref.setdefault(key,val)==val
                    allrows.extend(rows)
                    summary.append(dict(training_seed=m.seed,checkpoint=tag,epoch=epoch,width=w,
                        windows=len(rows),delivered=sum(r['delivered'] for r in rows),
                        admitted=sum(r['admitted'] for r in rows),rate=np.mean([r['rate'] for r in rows]),
                        fallbacks=sum(r['fallbacks'] for r in rows)))
                    log('test',m.seed,tag,epoch,'width',w,'mean',round(summary[-1]['rate'],6))
                    write(m.path,tag+'.csv',allrows)
                    write(out,'summary.csv',summary)
        if not mock:
            current=hash_sources()
            changed=[k for k,v in current.items() if protocol['sha256'][k]!=v]
            if changed: log('REVIEW source hashes changed during run',changed)
        log('all evaluation complete',len(summary),'seed/checkpoint/width groups')
    grouped=[]
    for tag in ('selected','terminal'):
        for w in WIDTHS:
            rows=[r for r in summary if r['checkpoint']==tag and r['width']==w]
            rates=[r['rate'] for r in rows]
            grouped.append(dict(checkpoint=tag,width=w,mean_rate=np.mean(rates),std_rate=np.std(rates,ddof=1),
                    min_rate=min(rates),max_rate=max(rates),mean_delivered=np.mean([r['delivered'] for r in rows]),
                    admitted=rows[0]['admitted'],fallbacks=sum(r['fallbacks'] for r in rows)))
    write(out,'aggregate.csv',grouped)
    log('finished')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--cpu',action='store_true')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--mock',action='store_true')
    mode.add_argument('--bench',action='store_true')
    args=parser.parse_args()
    if args.mock or args.bench:
        with TemporaryDirectory(dir=HERE) as tmp:
            study(Path(tmp)/'smoke',args.workers,args.mock,args.bench,args.cpu)
    else:
        study(args.out,args.workers,False,False,args.cpu)

if __name__=='__main__':
    main()



