"""Public day-one profile; private day-two duration. Keep all valid day-two keys, including cold starts."""
from . import BASE
from study8.jobs.prepare import SOURCE_SHA,digest,partition,SOURCE
from study8.jobs import load
import tarfile,gzip,hashlib,json,csv,io
from collections import Counter
import numpy as np
def prepare():
    arch=BASE.parent/'study8/jobs/trace.tar.xz'
    assert digest(arch)==SOURCE_SHA
    day='function_durations_percentiles.anon.d02.csv'
    with tarfile.open(arch,'r|xz') as tar:
        for item in tar:
            if item.name==day:
                b=tar.extractfile(item).read();break
        else: raise ValueError(day)
    D={};bad=[]
    for i,r in enumerate(csv.DictReader(io.StringIO(b.decode('ascii'))),2):
        k,o,a=r['HashFunction'],r['HashOwner'],r['HashApp']
        n,t=int(r['Count']),int(r['Average'])
        if t<0 or n<=0:bad.append(i);continue
        owner,app,total,N=D.get(k,(o,a,0,0))
        assert (owner,app)==(o,a)
        D[k]=o,a,total+t*n,N+n
    md=dict(url=SOURCE,archive_sha=SOURCE_SHA,day=day,day_sha=hashlib.sha256(b).hexdigest(),bad_rows=bad,split="Owner modulo 100, V8",cold_start="training day 1 median")
    grouped=[]
    median=float(np.median([x['seconds'] for x in load('train')]))
    for p in ('train','val','test'):
        prior={x['id']:x for x in load(p)}
        inds=[];arr=[];hits=0
        for k,(o,a,ms,n) in sorted(D.items()):
            if partition(o)!=p:continue
            inds.append((k,o,a))
            if k in prior:assert (o,a)==(prior[k]['owner'],prior[k]['app']);hits+=1
            arr.append([prior[k]['seconds'] if k in prior else median,max(.001,ms/n/1000.),int(k in prior)])
        grouped.append(inds)
        blob=io.BytesIO();np.save(blob,np.asarray(arr,dtype='<f8'),allow_pickle=False)
        raw=blob.getvalue();(BASE/(p+'.npy')).write_bytes(raw)
        md[p]=dict(n=len(arr),warm=hits,cold=len(arr)-hits,sha256=hashlib.sha256(raw).hexdigest(),ordered_IDs=hashlib.sha256(json.dumps(inds).encode()).hexdigest())
    for col in range(3):
        assert sum(len(set(x[col] for x in g)) for g in grouped)==len(set(x[col] for g in grouped for x in g))
    (BASE/'profiles.json').write_text(json.dumps(md,indent=2))
    print(md)
if __name__=='__main__':prepare()
