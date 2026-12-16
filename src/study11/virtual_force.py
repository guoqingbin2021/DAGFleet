"""Controlled VTUDA deployment adaptations, not full-system reproductions.

Reference: Liang et al., ICCCN 2023, doi:10.1109/ICCCN58024.2023.10230178.
Public version: doi:10.17605/OSF.IO/GYFDX, Sec. IV, pp. 9--13.
The paper describes the force terms and direction but does not supply a
numerical step in the archived manuscript. We choose it on validation.
Run with -B -m study11.virtual_force from the evidence root. --train trains
centralized one-step predictors. Replaying saved predictors requires no torch.
"""
from __future__ import annotations
from . import BASE, policy, fusion, monthend, evaluate, learn
from study8 import sim
from study10 import safe
from revision.physics import STEP, OFFSET, DIST, RESERVE
from finish_study.engine import norms
from scipy.special import expit
from scipy.stats import t
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, json, time, hashlib
import numpy as np

OUT = BASE/'virtual'
HISTORY=5
HIDDEN=32
LAYERS=3
SEEDS=(841,842,843,844,845)
STEPS=(.25,.5,1.)
BATCH=256
EPOCHS=50
LR=.002
ARMS=('VTUDA-F','VTUDA-G')

def feature(past, ids):
    """Position, clipped displacement, change in displacement, valid-observation bit.

    The caller only passes up to five observations ending at the current slot.
    Differences are zero on the first observation. Older padding is all zero.
    """
    assert 1<=len(past)<=HISTORY
    out=np.zeros((len(ids),HISTORY,7),dtype=np.float32)
    for i,v in enumerate(ids):
        pos=delta=None
        for n,frame in enumerate(past,HISTORY-len(past)):
            if v not in frame:
                pos=delta=None
                continue
            p=frame[v]
            d=np.zeros(2) if pos is None else p-pos
            d=d/max(1.,np.linalg.norm(d)/400.)
            out[i,n,:2]=(p-OFFSET)/600.
            out[i,n,2:4]=d/90.
            if delta is not None:out[i,n,4:6]=(d-delta)/90.
            out[i,n,6]=1.
            pos=p
            delta=d
    assert np.all(out[:,-1,-1]==1)
    return out

@lru_cache(None)
def dataset(part):
    assert part in ('train','val')
    xx=[];yy=[]
    ss=sim.sessions(part)
    assert len(ss)==(42 if part=='train' else 14)
    for s in ss:
        frames=sim.obs(part,s)
        for k in range(59):
            now=frames[k]; future=frames[k+1]
            ids=[v for v in now if v in future]
            if ids:
                xx.append(feature(frames[max(0,k-HISTORY+1):k+1],ids))
                yy.extend((future[v]-now[v])/90. for v in ids)
    return np.concatenate(xx),np.asarray(yy,dtype=np.float32)

def path(folder,seed):
    return folder/('gru_'+str(seed)+'.npz')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def predict(x,w):
    """NumPy evaluation of the three-layer encoder and one decoder step."""
    def step(name,z,h):
        for i in range(LAYERS):
            def get(n):return w[name+'.'+n+'_l'+str(i)]
            a=z@get('weight_ih').T+get('bias_ih')
            b=h[i]@get('weight_hh').T+get('bias_hh')
            r,g=np.split(expit(a[:,:2*HIDDEN]+b[:,:2*HIDDEN]),2,axis=1)
            q=np.tanh(a[:,2*HIDDEN:]+r*b[:,2*HIDDEN:])
            z=h[i]=q+g*(h[i]-q)
        return z
    h=np.zeros((LAYERS,len(x),HIDDEN),dtype=np.float32)
    for v in x.transpose(1,0,2):step('enc',v,h)
    z=step('dec',x[:,-1],h)
    return z@w['readout.weight'].T+w['readout.bias']

def options():
    return dict(training_seeds=list(SEEDS),history=HISTORY,width=HIDDEN,layers=LAYERS,
                input='Five (position, clipped displacement, change in clipped displacement, present) samples through the current boundary. Leading padding. Output is the next displacement, in 90 m units.',
                epochs=EPOCHS,batch=BATCH,loss='mean squared displacement per coordinate',optimizer='Adam',lr=LR,clip=1.,
                encoder='Three GRU layers. All encoder states initialize their decoder counterparts. One decoder step consumes the last input. Linear readout.',
                train=sim.sessions('train'),validation=sim.sessions('val'),
                selection='Minimum validation displacement MSE, earliest tie. Only visible consecutive pairs of the first 59 transitions in each May window enter displacement fitting and validation. No test observations used for fitting or selection.')

def train(out,device):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    dev=torch.device(device)
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc=nn.GRU(7,HIDDEN,LAYERS,batch_first=True)
            self.dec=nn.GRU(7,HIDDEN,LAYERS,batch_first=True)
            self.readout=nn.Linear(HIDDEN,2)
        def forward(self,x):
            _,h=self.enc(x)
            a,_=self.dec(x[:,-1:],h)
            return self.readout(a[:,0])
    out.mkdir(parents=True,exist_ok=True)
    assert not set(sim.sessions('train')).intersection(sim.sessions('val'))
    train_x,train_y=dataset('train')
    val_x,val_y=dataset('val')
    print('Samples',len(train_x),len(val_x),device,flush=True)
    x,y,v,z=(torch.from_numpy(q).to(dev) for q in (train_x,train_y,val_x,val_y))
    spec=options()|dict(torch=str(torch.__version__),device=device,
                        training_rows=len(x),validation_rows=len(v),
                        data_sha256=[hashlib.sha256(q.tobytes()).hexdigest() for q in (train_x,train_y,val_x,val_y)])
    evaluate.lock(out/'training.json',spec)
    for seed in SEEDS:
        p=path(out,seed)
        f=p.with_suffix('.csv')
        if p.exists() and f.exists():continue
        assert not p.exists() and not f.exists()
        torch.manual_seed(seed)
        net=Network().to(dev)
        opt=torch.optim.Adam(net.parameters(),lr=LR)
        rows=[]; best=float('inf')
        for ep in range(1,EPOCHS+1):
            net.train()
            total=torch.zeros((),device=dev)
            for ids in torch.randperm(len(x),device=dev).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss=(net(x[ids])-y[ids]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                total+=loss.detach()*len(ids)
            net.eval()
            with torch.no_grad():
                pred=net(v)
                val=(pred-z).square().mean().item()
                rows.append(dict(seed=seed,epoch=ep,train_mse=total.item()/len(x),val_mse=val,
                                 val_rmse_m=90.*np.sqrt(val*2)))
                if val<best:
                    best=val
                    weights={k:e.detach().cpu().numpy().copy() for k,e in net.state_dict().items()}
                    ref=pred.cpu().numpy().copy()
                    epoch=ep
        err=np.max(np.abs(predict(val_x,weights)-ref))
        assert err<2.e-5,err
        np.savez_compressed(p,**weights)
        fusion.save(f,rows)
        print('Training',seed,epoch,90.*np.sqrt(best*2),flush=True)
    check_fit(out)

@lru_cache(None)
def models(folder):
    def model(seed):
        with np.load(path(folder,seed),allow_pickle=False) as a:return dict(a)
    return [model(seed) for seed in SEEDS]

def check_fit(folder):
    x,y=dataset('val')
    stats=json.loads((folder/'training.json').read_bytes())
    assert all(stats[k]==v for k,v in options().items())
    assert stats['data_sha256']==[hashlib.sha256(z.tobytes()).hexdigest() for z in (*dataset('train'),x,y)]
    outputs=[]
    selected={}
    for seed,w in zip(SEEDS,models(folder)):
        q=path(folder,seed)
        rows=fusion.read(q.with_suffix('.csv'))
        assert len(rows)==EPOCHS
        best=min(rows,key=lambda z:float(z['val_mse']))
        out=predict(x,w)
        assert abs(((out-y)**2).mean()-float(best['val_mse']))<2.e-5
        outputs.append(out)
        selected[str(seed)]=dict(epoch=int(best['epoch']),validation_rmse_m=float(best['val_rmse_m']),weights_sha256=sha(q))
    err=(np.mean(outputs,axis=0)-y)*90.
    return dict(selected=selected,validation_pairs=len(x),rmse_m=float(np.sqrt((err**2).sum(1).mean())),
                mean_euclidean_m=float(norms(err).mean()),persistence_rmse_m=float(np.sqrt((y**2).sum(1).mean())*90.))

def loss(dist):
    # Same path-loss convention as study8.radio: 2.4 GHz, 20 dB excess.
    return 20.*np.log10(4.*np.pi*2.4e9*dist/3.e8)+20.

def forces(c,pos,live):
    """Eqs. (12)--(15), adapted to one-link aircraft and common radio physics.

    Connected load uses current closest in-range association capped at one.
    An occupied or battery-constrained aircraft attracts its peers. The
    incoming force on i uses the state of the peer emitting the pull.
    Distances are metres, logs in forces are natural. We use horizontal
    separation between aircraft and slant range for car links. Zero-length
    vectors contribute zero. The mean vehicle path loss uses reachable
    forecasts within one step plus a radio radius. Aircraft with none use
    every live forecast to avoid a dead zone. Scenario weights include exits.
    """
    links=c.eligible
    served=np.zeros(c.f)
    for j in np.flatnonzero(links.any(axis=0)):served[c.current[:,j].argmin()]=1.
    # Peer attraction and repulsion. Diagonal entries contribute zero.
    delta=c.q[None,:,:]-c.q[:,None,:]
    d=norms(delta)
    np.fill_diagonal(d,2.)
    l=loss(d)
    np.fill_diagonal(l,0.)
    charge=np.exp(served)*(RESERVE/c.guard.battery)*(l.sum(axis=1)/(c.f-1))
    pairs=charge[None,:]/np.log(d)-10.*np.exp(-d/DIST)
    ff=(pairs[...,None]*delta/d[...,None]).sum(axis=1)
    # Attraction to predicted cars. The vehicle loss is averaged for each
    # aircraft across cars and live draws, then weighted by inverse log range.
    rel=pos[None]-c.q[:,None,None,:]
    dist=norms(rel)
    slant=np.hypot(140.,dist)
    weight=live[None]*(dist<=STEP+c.c.radius)
    weight=np.where((weight.sum(axis=(1,2))==0)[:,None,None],live[None],weight)
    avg=(loss(slant)*weight).sum(axis=(1,2))/np.maximum(weight.sum(axis=(1,2)),1.e-12)
    pull=avg[:,None,None]*weight/np.log(slant)/pos.shape[1]
    ff+=((pull/np.maximum(dist,1.e-8))[...,None]*rel).sum(axis=(1,2))
    return ff

def run_one(args):
    arm,step,part,s,k,folder=args
    assert arm in ARMS and step in STEPS
    if arm=='VTUDA-G':
        predictors=models(folder)
    def choose(c,draw):
        policy.matrices(c,c.q[None])
        pos,live=c.scenarios
        if arm=='VTUDA-G':
            t=60-c.left
            frames=sim.obs(part,s)[max(0,t-HISTORY+1):t+1]
            assert np.array_equal(c.p,np.asarray([frames[-1][v] for v in c.ids]))
            x=feature(frames,c.ids)
            delta=90.*np.mean([predict(x,w) for w in predictors],axis=0)
            pos=(c.p+delta)[:,None]
            live=live.mean(axis=1,keepdims=True)
        f=forces(c,pos,live)
        target=step*STEP*f/np.maximum(norms(f)[:,None],1.e-10)
        y=safe.preview(c,c.guard.project(c.q+STEP*c.proposals))
        err=((y-c.q-target)**2).sum(axis=(1,2))
        assert err.shape==(64,) and np.isfinite(err).all()
        return c.proposals[err.argmin()]
    r,_=policy.replay(part,s,k,policy=choose,base=arm)
    assert r['calls']==64*r['decisions'] and r['timeout']==r['fallbacks']==0
    assert r['min_margin']>=-1e-6 and r['min_sep']>=DIST-1e-6 and r['max_vz']<=3.000001
    r.update(arm=arm,step=step)
    return r

def select(out):
    best={}
    for arm in ARMS:
        rates=[]
        for frac in STEPS:
            rows=fusion.read(out/f'val_{arm}_{frac}.csv')
            assert [(r['session'],int(r['seed'])) for r in rows]==[(s,k) for s in sim.sessions('val') for k in range(1361,1366)]
            assert all(r['arm']==arm and float(r['step'])==frac for r in rows)
            rates.append(float(np.mean([float(r['rate']) for r in rows])))
        best[arm]=dict(step=STEPS[int(np.argmax(rates))],validation_rates=rates)
    return best

def summary(out,primary=BASE/'test',secondary=BASE/'monthend'):
    best=select(out)
    stats=[]
    def key(r):return r['session'],int(r['seed'])
    for name,n,path_ref in [('main',28,primary),('extra',8,secondary)]:
        ref=sorted(fusion.read(path_ref/'df.csv'),key=key)
        assert len(set(key(r) for r in ref))==len(ref)==n*20
        def daily(rs):
            date=[r['session'].split('_')[0] for r in rs]
            ds=sorted(set(date))
            assert len(ds)==n and all(date.count(i)==20 for i in ds)
            assert all(abs(float(r['rate'])-int(r['delivered'])/int(r['admitted']))<1.e-10 for r in rs)
            return 100.*np.asarray([float(r['rate']) for r in rs]).reshape(n,20).mean(1)
        df=daily(ref)
        for arm in ARMS:
            rows=sorted(fusion.read(out/f'{name}_{arm}.csv'),key=key)
            assert [(key(r),r['pair_hash'],r['admitted']) for r in rows]==[(key(r),r['pair_hash'],r['admitted']) for r in ref]
            for r in rows:
                assert r['arm']==arm and float(r['step'])==best[arm]['step']
                assert int(r['calls'])==64*int(r['decisions']) and int(r['fallbacks'])==int(r['timeout'])==0
                assert float(r['min_margin'])>=-1e-6 and float(r['max_vz'])<=3.000001 and float(r['min_sep'])>=DIST-1e-6
                assert int(r['booked'])==sum(int(r[k]) for k in ('absent','lost','grants','blocked'))
            rate=daily(rows)
            delta=df-rate
            half=t.ppf(.975,n-1)*delta.std(ddof=1)/np.sqrt(n)
            z=dict(panel=name,dates=n,arm=arm,step=best[arm]['step'],rate=rate.mean(),df=df.mean(),gap=delta.mean(),lo=delta.mean()-half,hi=delta.mean()+half,wins=int(sum(delta>1.e-10)))
            z.update({k:sum(int(r[k]) for r in rows) for k in ('admitted','delivered','booked','grants','lost','absent','fallbacks','timeout')})
            stats.append(z)
    return stats

def protocol(folder):
    return dict(scope='Post hoc adaptations of virtual forces only. Sec. IV.B in doi:10.17605/OSF.IO/GYFDX and doi:10.1109/ICCCN58024.2023.10230178. No author code, no distributed training, original association replaced by common QP.',
                validation_steps=list(STEPS),selection='Maximize mean delivery on 14 May validation windows times five workload draws. Smallest step breaks ties. Reuse both 28 and 8 date panels without re-selection.',
                main_draws=evaluate.SEEDS,extra_draws=monthend.SEEDS,
                shared='Candidate generator, queue and scheduling rule, 64 projected actions, QP reservations, endpoint test, budgets and flight guard identical to DAGFleet. Only the preview rank changes.',
                motion='F averages the force across 96 local scenarios. G uses the mean of five one-step GRU forecasts. Both account for exits via the common historical scenarios.',
                fit=check_fit(folder),controller=evaluate.protocol()['sha256'],
                code={p.name:sha(p) for p in [Path(__file__),BASE/'fusion.py',BASE/'monthend.py',BASE/'monthend/tracks.json.gz']})

def verify(out=OUT,folder=OUT,primary=BASE/'test',secondary=BASE/'monthend'):
    prot=json.loads((out/'protocol.json').read_bytes())
    expected=protocol(folder)
    fit=expected.pop('fit')
    ref=prot.pop('fit')
    assert prot==expected
    for k,v in fit.items():
        if k=='selected':assert ref[k]==v
        else:assert abs(ref[k]-v)<1.e-4
    assert select(out)==json.loads((out/'selection.json').read_bytes())
    rows=summary(out,primary,secondary)
    saved=fusion.read(out/'summary.csv')
    assert len(saved)==len(rows)==4
    for r,q in zip(rows,saved):
        for k,v in r.items():
            if isinstance(v,str):assert v==q[k]
            else:assert abs(v-float(q[k]))<1.e-7
    return rows

def run(out,folder,workers,primary,secondary):
    start=time.time()
    evaluate.install()
    out.mkdir(parents=True,exist_ok=True)
    evaluate.lock(out/'protocol.json',protocol(folder))
    print('LOCK',sha(out/'protocol.json'),flush=True)
    def batch(pool,file,arm,step,part,seeds):
        if file.exists():return
        work=[(arm,step,part,s,k,folder) for s in sim.sessions(part) for k in seeds]
        rows=list(pool.map(run_one,work,chunksize=2))
        fusion.save(file,rows)
        print('Done',file.name,len(rows),round(time.time()-start,1),flush=True)
    with ProcessPoolExecutor(workers,initializer=evaluate.install) as pool:
        for arm in ARMS:
            for step in STEPS:
                batch(pool,out/f'val_{arm}_{step}.csv',arm,step,'val',range(1361,1366))
        picked=select(out)
        evaluate.lock(out/'selection.json',picked)
        print('LOCK',picked,flush=True)
        for arm in ARMS:batch(pool,out/f'main_{arm}.csv',arm,picked[arm]['step'],'aug',evaluate.SEEDS)
    monthend.install()
    with ProcessPoolExecutor(workers,initializer=monthend.install) as pool:
        for arm in ARMS:batch(pool,out/f'extra_{arm}.csv',arm,picked[arm]['step'],'aug',monthend.SEEDS)
    rows=summary(out,primary,secondary)
    if not (out/'summary.csv').exists():fusion.save(out/'summary.csv',rows)
    for r in verify(out,folder,primary,secondary):print(r,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--models',type=Path)
    parser.add_argument('--primary',type=Path,default=BASE/'test')
    parser.add_argument('--secondary',type=Path,default=BASE/'monthend')
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--train',action='store_true',help='Fit five centralized predictors before evaluation')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    assert __debug__ and not(args.train and args.verify)
    folder=args.models or (args.out if args.train else OUT)
    if args.verify:
        for r in verify(args.out,folder,args.primary,args.secondary):print(r)
    else:
        if args.train:train(folder,args.device)
        run(args.out,folder,args.workers,args.primary,args.secondary)

