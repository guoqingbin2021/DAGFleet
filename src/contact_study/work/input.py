"""Offline WfFormat 1.5 reader. No duration, size or outcome filters."""
import csv,hashlib,heapq,json,math,re,zipfile
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
MANIFEST_SHA256="713f75d9755c76957b3ac8949854fa5f5afce0e960b685701dc652d15d1ee64f"
REV="c777f8ecee2b189ca16b00145109de926c9e53e9"
def sha(b):
    return hashlib.sha256(b).hexdigest()

def topology(parents,children):
    # Same ID-independent, conservative structural digest as the original archive.
    fwd=[]
    for ps in parents:fwd.append(sha("|".join(sorted(fwd[i] for i in ps)).encode()))
    rev=[""]*len(parents)
    for i in reversed(range(len(parents))):
        rev[i]=sha("|".join(sorted(rev[j] for j in children[i])).encode())
    labels=sorted(f"{a}:{b}:{len(p)}:{len(c)}" for a,b,p,c in zip(fwd,rev,parents,children))
    return sha(json.dumps(labels,separators=(",",":")).encode())

def parse(path,b):
    payload=json.loads(b)
    if str(payload["schemaVersion"])!="1.5":raise ValueError("Unrecognized WfFormat")
    w=payload["workflow"]
    s,e=w["specification"]["tasks"],w["execution"]["tasks"]
    spec={str(t["id"]):t for t in s}
    duration={str(t["id"]):float(t["runtimeInSeconds"]) for t in e}
    if spec.keys()!=duration.keys() or len(spec)!=len(s) or len(s)!=len(e) or not s:
        raise ValueError("Missing or duplicate task identities")
    if any(not math.isfinite(t) or t<0 for t in duration.values()) or sum(duration.values())<=0:
        raise ValueError("Non-finite, negative, or wholly empty duration trace")
    parents={k:set(map(str,row["parents"])) for k,row in spec.items()}
    children={k:set(map(str,row["children"])) for k,row in spec.items()}
    if {(i,j) for j,v in parents.items() for i in v}!={(i,j) for i,v in children.items() for j in v}:
        raise ValueError("Conflicting parent and child edges")
    indeg={k:len(p) for k,p in parents.items()}
    ready=[k for k,v in indeg.items() if not v]
    heapq.heapify(ready)
    order=[]
    while ready:
        k=heapq.heappop(ready)
        order.append(k)
        for child in sorted(children[k]):
            indeg[child]-=1
            if not indeg[child]:heapq.heappush(ready,child)
    if len(order)!=len(s):raise ValueError("Cyclic graph")
    loc={k:i for i,k in enumerate(order)}
    pars=[sorted(loc[j] for j in parents[i]) for i in order]
    kids=[sorted(loc[j] for j in children[i]) for i in order]
    seconds=[duration[k] for k in order]
    types=[re.sub(r"_ID[0-9]+$","",spec[k]["name"]) for k in order]
    file=Path(path)
    app=file.stem.split("-")[0] if path.startswith("nextflow/") else file.parent.name
    return dict(id=sha(b),family=app,system=path.split("/")[0],source=path,parents=pars,
                seconds=seconds,types=types,topology=topology(pars,kids))

def load_graphs():
    mb=(HERE/"manifest.json").read_bytes()
    if sha(mb)!=MANIFEST_SHA256:raise ValueError("Source checksums changed")
    meta=json.loads(mb)
    if meta["revision"]!=REV:raise ValueError("Wrong source version")
    out=[]
    with zipfile.ZipFile(HERE/"wfinstances.zip") as z:
        if sorted(z.namelist())!=sorted(meta["files"]):raise ValueError("Archive has extra or missing records")
        for key,check in sorted(meta["files"].items()):
            b=z.read(key)
            if sha(b)!=check["sha256"] or len(b)!=check["bytes"]:raise ValueError("Invalid "+key)
            if key.endswith(".json"):out.append(parse(key,b))
    if len(out)!=128 or len({g['id'] for g in out})!=128:raise ValueError("Missing or duplicate graphs")
    return out

def describe(g,cores=16):
    """Static reference duration using downstream-first nonpreemptive list scheduling."""
    parents=g["parents"]
    seconds=g["seconds"]
    n=len(seconds)
    children=[[] for _ in range(n)]
    degree=list(map(len,parents))
    for child,ps in enumerate(parents):
        for p in ps:
            assert 0<=p<child
            children[p].append(child)
    downstream=[0.]*n
    for j in reversed(range(n)):
        downstream[j]=seconds[j]+max((downstream[k] for k in children[j]),default=0.)
    q=[(-downstream[i],i) for i,d in enumerate(degree) if not d]
    heapq.heapify(q)
    run=[]
    t=0.
    completed=0
    while q or run:
        while q and len(run)<cores:
            _,i=heapq.heappop(q)
            heapq.heappush(run,(t+seconds[i],i))
        t=run[0][0]
        while run and run[0][0]<=t:
            _,i=heapq.heappop(run)
            completed+=1
            for k in children[i]:
                degree[k]-=1
                if not degree[k]:heapq.heappush(q,(-downstream[k],k))
    assert completed==n and t>=max(downstream)-1.e-6 and cores*t>=sum(seconds)-1.e-6
    return dict(**{k:g[k] for k in ("id","family","system","source","topology")},nodes=n,
                edges=sum(map(len,parents)),zero_nodes=seconds.count(0.),types=len(set(g["types"])),
                forks=sum(len(v)>1 for v in children),joins=sum(len(v)>1 for v in parents),
                critical_path_s=max(downstream),work_s=sum(seconds),makespan_16_s=t,
                grants_16=math.ceil((t-1.e-9)/15),capacity_grants_16=math.ceil((sum(seconds)-1.e-9)/240))

def write(name,rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":
    rows=[describe(g) for g in load_graphs()]
    write("durations.csv",rows)
    counts=[]
    for app in sorted({r["family"] for r in rows})+["all"]:
        sub=[r for r in rows if r["family"]==app or app=="all"]
        time=[r['makespan_16_s'] for r in sub]
        report=dict(family=app,graphs=len(sub),topologies=len({r["topology"] for r in sub}),
            fork_or_join=sum(bool(r['forks']+r['joins']) for r in sub),with_zero=sum(r['zero_nodes']>0 for r in sub),
            min_s=min(time),max_s=max(time),up_to_180=sum(t<=180 for t in time),
            over_180_to_360=sum(180<t<=360 for t in time),over_360=sum(t>360 for t in time),
            up_to_360_not_capacity=sum(r['grants_16']!=r['capacity_grants_16'] and r['grants_16']<=24 for r in sub))
        counts.append(report)
        print(app,len(sub),report['topologies'],round(min(time),2),round(max(time),2),*[report[k] for k in ['up_to_180','over_180_to_360','over_360','up_to_360_not_capacity']])
    write("families.csv",counts)
