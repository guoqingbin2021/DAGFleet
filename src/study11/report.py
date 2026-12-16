"""Reconstruct paired estimates from all episode and per-workflow records."""
from pathlib import Path
from . import BASE
from .evaluate import FAMILY, PHASES, MODELS, SEEDS, protocol
import numpy as np
import pandas as pd
from scipy.stats import t
import json

def summarize(out,partial=False):
    out=Path(out)
    assert protocol()==json.loads((out/'protocol.json').read_text())
    ref=None;taskref=None;frame=None;sub=[];daily={};stats={};flows={}
    for a in sum(PHASES.values(),[]):
        f=out/(a+'.csv')
        if not f.exists() and partial:continue
        r=pd.read_csv(f)
        assert len(r)==560 and (r.arm==a).all() and r.admitted.sum()==61700 and (r.timeout==0).all()
        assert set(r.seed)==set(SEEDS) and not r.duplicated(['session','seed']).any()
        col=['session','seed','pair_hash','admitted']
        if ref is None:ref=r[col]
        pd.testing.assert_frame_equal(ref,r[col])
        assert np.allclose(r.rate,r.delivered/r.admitted,atol=1e-12,rtol=0)
        assert (r.booked==r.lost+r.absent+r.grants+r.blocked).all()
        assert r.max_vz.max()<=3.000001 and r.min_sep.min()>=179.999999 and r.min_margin.min()>=-1e-6
        days=r.session.str.split('_').str[0]
        assert (days.value_counts()==20).all() and days.nunique()==28
        d=100*r.rate.groupby(days).mean()
        daily[a]=d
        fields='admitted delivered partial booked grants lost absent blocked shortened off fallbacks timeout checked attempts migrations delay energy_j tx_s policy_s calls decisions'.split()
        stats[a]=r[fields].sum()
        if not partial:
            j=pd.read_csv(out/(a+'.csv.gz'))
            assert len(j)==61700 and not j.duplicated(['session','seed','vehicle','job']).any()
            identity=['session','seed','vehicle','job','arrived','depth','cold','seconds']
            if taskref is None:taskref=j[identity]
            pd.testing.assert_frame_equal(j[identity],taskref)
            done=(j.finish>=0).astype(int)
            assert (j.finish.lt(60)&((done==0)|(j.finish>=j.arrived))).all()
            assert int(done.sum())==int(r.delivered.sum())
            assert np.allclose(done.groupby([j.session,j.seed]).sum().sort_index(),r.set_index(['session','seed']).delivered.sort_index())
            assert (j.grants.gt(0)&done.eq(0)).sum()==r.partial.sum()
            flows[a]=done
    for code in ['C','P']:
        keys=[code+str(i) for i in MODELS]
        if not all(k in daily for k in keys):continue
        key='PPO-'+code
        daily[key]=sum(daily[k] for k in keys)/5
        stats[key]=sum(stats[k] for k in keys)/5
    table=pd.DataFrame(daily)
    rows=[]
    for a,v in daily.items():
        s=stats[a];x=daily['df']-v;delta=x.mean()
        se=x.std(ddof=1)/np.sqrt(len(x))
        err=t.ppf(.975,len(x)-1)*se
        p=2*t.sf(abs(delta/se),len(x)-1) if se>0 else 1.
        rows.append(dict(arm=a,rate=v.mean(),pp=delta,lo=delta-err,hi=delta+err,wins=(x>1e-10).sum(),ties=(x.abs()<=1e-10).sum(),p=p,pooled=s.delivered*100/s.admitted,unstarted=s.admitted-s.delivered-s.partial,success=s.grants*100/s.booked,per_grant=s.delivered/s.grants,service_delay_s=s.delay/s.delivered,host_ms=s.policy_s*1000/33600,**s.to_dict()))
    summary=pd.DataFrame(rows).set_index('arm').sort_values('rate',ascending=False)
    if all(x in summary.index for x in FAMILY):
        tests=summary.loc[FAMILY].p.sort_values()
        summary.loc[tests.index,'holm']=np.minimum(1.,np.maximum.accumulate(tests*np.arange(len(tests),0,-1)))
    print(summary[[k for k in 'rate delivered pp lo hi wins holm success per_grant'.split() if k in summary]].to_string(float_format=lambda x:f'{x:.5g}'))
    if not partial:
        table.to_csv(out/'daily.csv')
        summary.to_csv(out/'results.csv')
        for a in ('v10','full10','waves10','flat','head','prefix','waves'):
            for group in ['depth','seed','hour']:
                bins={'depth':pd.cut(j.depth,[3,6,10,18,34,48],labels=['4-6','7-10','11-18','19-34','35-48']),
                      'seed':j.seed,'hour':j.session.str.split('_').str[-1]}[group]
                for k,g in bins.groupby(bins,observed=True):
                    change=(flows['df']-flows[a]).loc[g.index]
                    sub.append(dict(control=a,group=group,level=k,n=len(g),gain=(change>0).sum(),loss=(change<0).sum(),net=change.sum()))
        pd.DataFrame(sub).to_csv(out/'groups.csv',index=False)
        assert set(summary.holm.dropna().index)==set(FAMILY)
        assert len(flows)==sum(map(len,PHASES.values()))
        print('Matched task records',len(flows)*61700)
    return summary
if __name__=='__main__':
    import sys
    summarize(BASE/'test','--partial' in sys.argv)
