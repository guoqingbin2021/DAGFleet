"""Historical offsets and probability of staying visible. Time is discrete (15 s).
Training rows whose requested outcome extends past the observed window never vote.
"""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from .dates import load_tracks
K=48
def features(p,delta,fresh):
    # Position in the local study area; velocity absent and observed zero are different cases.
    return np.column_stack((p/180.,delta/90.,fresh.astype(float)*2.))
def samples(tracks):
    for s,frames in sorted(tracks.items()):
        xy=[dict(zip(f.ids,f.positions)) for f in frames]
        for i,fr in enumerate(frames[:-1]):
            prior=xy[i-1] if i else {}
            p=fr.positions
            fresh=np.array([v not in prior for v in fr.ids],bool)
            delta=np.asarray([x-prior.get(v,x) for v,x in zip(fr.ids,p)]).reshape(-1,2)
            x=features(p,delta,fresh)
            for j,v in enumerate(fr.ids):
                horizon=0
                for nxt in xy[i+1:]:
                    if v not in nxt:break
                    horizon+=1
                yield s,i,x[j],xy[i+1].get(v,p[j])-p[j],horizon,len(xy)-i-1

class Model:
    def __init__(self):
        rows=list(samples(load_tracks('train')))
        assert all(s.startswith(('porto:201403','porto:201404')) for s,*_ in rows)
        _,_,x,d,l,h=zip(*rows)
        self.x=np.array(x);self.offset=np.array(d);self.life=np.array(l)
        self.tree={};self.rate=np.zeros(25);self.n=len(rows)
        h=np.asarray(h)
        for n in range(1,25):
            idx=np.flatnonzero(h>=n)
            assert len(idx)>=K
            self.tree[n]=(idx,cKDTree(self.x[idx]))
            self.rate[n]=np.mean(self.life[idx]>=n)

    def predict(self,x,horizon):
        horizon=np.asarray(horizon,int)
        assert len(horizon)==len(x) and np.all((1<=horizon)&(horizon<=24))
        closest=np.empty((len(x),K),int)
        for n in np.unique(horizon):
            sel=horizon==n
            idx,tree=self.tree[n]
            closest[sel]=idx[tree.query(x[sel],k=K)[1]]
        return self.offset[closest],self.life[closest]

    def eval(self,tracks,horizons=(1,2,4,8)):
        out=[]
        rows=list(samples(tracks))
        for n in horizons:
            eligible=[r for r in rows if r[-1]>=n]
            x=np.array([r[2] for r in eligible])
            diff,l=self.predict(x,np.full(len(x),n))
            y=(l>=n).mean(axis=1)
            table=defaultdict(list)
            for r,p in zip(eligible,y):
                table[r[0].split(':')[1][:8]].append((int(r[4]>=n),p))
            for day,vals in sorted(table.items()):
                a,b=np.array(vals).T
                out.append(dict(date=day,horizon=n,rows=len(vals),actual=a.mean(),historical=self.rate[n],
                                predicted=b.mean(),brier=((a-b)**2).mean(),base=((a-self.rate[n])**2).mean()))
        return out
