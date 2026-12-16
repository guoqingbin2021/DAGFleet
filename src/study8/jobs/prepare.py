"""Prepare compact, owner-disjoint Day 1 function profiles from Microsoft Azure.

Run from any directory with python -B <path>/prepare.py [--offline].
Inputs: official CC BY 4.0 trace. Only one archive member is read.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import tempfile

DIR=Path(__file__).resolve().parent
SOURCE="https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"
SOURCE_SHA="aff8b3ca7240a41a109e4ee598e0a96e45fcb92e7b8395ac19cb3748cd260d89"
MEMBER="function_durations_percentiles.anon.d01.csv"
MEMBER_SHA="6bb4e9a918dff8bf021158cbb9470107b47f0a2003412f789d03cb23dce3a5d2"
PARTS=['train','val','test']
HEADER=['id','owner','app','count','ms_count_sum']

def sha(b):return hashlib.sha256(b).hexdigest()

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def atomic(path,blob):
    with tempfile.NamedTemporaryFile(dir=DIR,delete=False) as f:
        f.write(blob)
    Path(f.name).replace(path)

def fetch(offline):
    local=DIR/'d01.csv'
    if local.exists():
        raw=local.read_bytes()
    else:
        archive=DIR/'trace.tar.xz'
        if not archive.exists():
            if offline:raise FileNotFoundError(archive)
            import requests
            with requests.get(SOURCE,stream=True,timeout=(15,90)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=DIR,delete=False) as f:
                    for b in response.iter_content(1024*1024):f.write(b)
            part=Path(f.name)
            if digest(part)!=SOURCE_SHA:raise ValueError("Unexpected Azure archive SHA-256")
            part.replace(archive)
        if digest(archive)!=SOURCE_SHA:raise ValueError("Unexpected Azure archive SHA-256")
        with tarfile.open(archive,'r|xz') as source:
            for m in source:
                if m.name==MEMBER and m.isfile():
                    raw=source.extractfile(m).read()
                    break
            else:raise ValueError("Missing Day 1 duration table")
    if sha(raw)!=MEMBER_SHA:raise ValueError("Unexpected Azure Day 1 SHA-256")
    if not local.exists():atomic(local,raw)
    return raw

def partition(owner):
    n=int(owner,16)%100
    return 'train' if n<60 else 'val' if n<80 else 'test'

def quantile(values,p):
    n=(len(values)-1)*p
    a=int(math.floor(n))
    return (values[a]+(values[int(math.ceil(n))]-values[a])*(n-a))

def prepare(raw,write=True):
    profiles={}
    invalid=[]
    nrows=0
    for line,row in enumerate(csv.DictReader(io.StringIO(raw.decode('ascii'))),2):
        nrows+=1
        key,owner,app=row['HashFunction'],row['HashOwner'],row['HashApp']
        avg,n=int(row['Average']),int(row['Count'])
        if avg<0:
            invalid.append(line)
            continue
        if n<=0:raise ValueError('Nonpositive count')
        if key in profiles:
            f,o,a,n0,m0=profiles[key]
            if (o,a)!=(owner,app):raise ValueError('Inconsistent owner/app ID')
            profiles[key]=(key,owner,app,n+n0,n*avg+m0)
        else: profiles[key]=(key,owner,app,n,n*avg)
    by_part={p:[] for p in PARTS}
    for key,record in sorted(profiles.items()):by_part[partition(record[1])].append(record)
    if (nrows,len(invalid),len(profiles))!=(49728,5,49707): raise ValueError("Unexpected profile count")
    overlaps={}
    for col in range(3):
        sets=[set(row[col] for row in by_part[p]) for p in PARTS]
        overlaps[HEADER[col]]=sum(len(x) for x in sets)-len(set.union(*sets))
    if any(overlaps.values()):raise ValueError('ID overlaps between partitions')
    report=dict(
      source=SOURCE,source_sha256=SOURCE_SHA,member=MEMBER,member_sha256=MEMBER_SHA,
      schema='https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md',
      license='Microsoft Azure Functions 2019. CC BY 4.0. See LICENSE and README.md.',
      citation='Shahrad et al., Serverless in the Wild: Characterizing and Optimizing the Serverless Workload at a Large Cloud Provider, USENIX ATC, 2020',
      day=1,source_rows=nrows,negative_average_excluded_csv_lines=invalid,
      duplicate_rows_merged=nrows-len(invalid)-len(profiles),total_profiles=len(profiles),
      schema_notes='One profile per function. Avg_ms=sum(Average*Count)/sum(Count), exact original millisecond units. Duration seconds=max(1,Avg_ms)/1000. No cold starts.',
      split='int(HashOwner,16)%100 <60 train, [60,80) val, otherwise test. No duration stratification.',
      intersections=overlaps,partitions={}
    )
    for p,records in by_part.items():
        text=io.StringIO()
        w=csv.writer(text,lineterminator='\n')
        w.writerow(HEADER)
        w.writerows(records)
        blob=text.getvalue().encode("ascii")
        if write:
            path=DIR/(p+'.csv.gz')
            buffer=io.BytesIO()
            with gzip.GzipFile(fileobj=buffer,mode='wb',mtime=0,compresslevel=6) as fh:fh.write(blob)
            atomic(path,buffer.getvalue())
        apps=Counter(row[2] for row in records)
        values=sorted(r[4]/r[3] for r in records)
        report['partitions'][p]=dict(
            raw_csv_sha256=sha(blob),functions=len(values),
            owners=len(set(r[1] for r in records)),applications=len(apps),
            apps_ge3=sum(n>=3 for n in apps.values()),apps_ge8=sum(n>=8 for n in apps.values()),
            avg_ms_quantiles={'p'+str(i):round(quantile(values,i/100),6)for i in [0,10,25,50,75,90,95,99,100]},
            zero_ms=values.count(0),over_15_s=sum(x>15000 for x in values),over_360_s=sum(x>360000 for x in values))
    if write:atomic(DIR/'manifest.json',(json.dumps(report,indent=2)+'\n').encode('utf8'))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--check',action='store_true',help='Recompute the result in memory and check archives without replacing them.')
    args=p.parse_args()
    report=prepare(fetch(args.offline),not args.check)
    if args.check:
        if report!=json.loads((DIR/'manifest.json').read_text('utf8')): raise ValueError('manifest differs')
        for key,spec in report['partitions'].items():
            if sha(gzip.decompress((DIR/(key+'.csv.gz')).read_bytes()))!=spec['raw_csv_sha256']:raise ValueError(key)
    print(json.dumps(report['partitions'],indent=2))

