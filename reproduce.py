"""Regenerate the paper from archived results, audit sampled inputs, or rerun the 60 s evaluation."""
import argparse, csv, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def execute(*args):
    subprocess.run([sys.executable,'-B','-X','utf8',*map(str,args)],cwd=ROOT,check=True)
def check(sample):
    from experiment import replay, METHODS
    import pandas as pd
    fixed=pd.read_csv(ROOT/'results/replays.csv',float_precision='round_trip')
    indices=['part','session','seed','method']
    if sample:
        data=fixed.groupby(['part','method']).head(1)
        for m in METHODS:
            a=data[data.method==m]
            for r in a.itertuples(index=False):
                new=replay((r.part,r.session,r.seed,m))
                for k in ['pair_hash','admitted','delivered','by60','partial','grants','booked','migrations','one','all','timeout','oracle','shortened']:
                    assert new[k]==getattr(r,k),(m,k,new[k],getattr(r,k))
            print(m,len(a),'samples passed',flush=True)
        return
    observed=pd.read_csv(ROOT/'replayed.csv',float_precision='round_trip')
    frozen=['pair_hash','admitted','delivered','by60','partial','grants','booked','migrations','one','all','timeout','oracle','shortened']
    pd.testing.assert_frame_equal(fixed.set_index(indices)[frozen].sort_index(),observed.set_index(indices)[frozen].sort_index(),check_exact=True)
    print('All inputs and non-timing outcomes match.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',action='store_true',help='Recompute every arm. An interrupted replay resumes from replayed.csv.')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--sample',action='store_true',help='Replay one input per method per panel and compare counts with the archive.')
    args=p.parse_args()
    assert 1<=args.workers<=60
    if args.replay:
        execute('experiment.py','--workers',args.workers,'--out',ROOT/'replayed.csv')
        execute('report.py','--input',ROOT/'replayed.csv','--out',ROOT/'replayed')
        check(False)
    else:
        execute('report.py','--out',ROOT/'regenerated')
    if args.sample:check(True)
    execute('scene.py')
if __name__=='__main__':main()
