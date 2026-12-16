"""Single-pass Porto UCI CSV extraction, equivalent geometry and segmentation to opportunity.dates."""
from bisect import bisect_left
from collections import Counter
import csv
from datetime import datetime,timedelta,timezone
import gzip,hashlib,json,math,os
from pathlib import Path
from zoneinfo import ZoneInfo,ZoneInfoNotFoundError

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RAW=ROOT/'data/raw/porto/train.csv'
SOURCE_SHA='2891d03ea99ce0fc203daedd434848a1a8baa7a8fb6da10f8d7ff26559efff6d'
ORIGIN=(-8.611,41.15)
T=15
N=240
PERIODS={'train':(2014,5,1,21),'val':(2014,5,22,28),'june':(2014,6,1,28),
         'jul14':(2014,7,1,28),'jan14':(2014,1,1,28),'jul13':(2013,7,1,28)}
CACHE=HERE/'source_windows.tmp.gz'
def sha(body):return hashlib.sha256(body).hexdigest()
def write(path,data):
    temp=path.with_suffix('.tmp.%d'%os.getpid())
    temp.write_bytes(data);temp.replace(path)
def encode(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def windows(part):
    try:zone=ZoneInfo('Europe/Lisbon')
    except ZoneInfoNotFoundError:zone=None
    year,month,first,last=PERIODS[part]
    offset=timezone(timedelta(hours=int(month in (5,6,7))))
    times={}
    for day in range(first,last+1):
        for h in (8,18):
            wall=datetime(year,month,day,h,30)
            stamp=int(wall.replace(tzinfo=offset).timestamp())
            if zone is not None and int(wall.replace(tzinfo=zone).timestamp())!=stamp:
                raise ValueError('WEST/WET offset mismatch')
            times[stamp]=wall.strftime('porto:%Y%m%d_%H%M')
    return times
def extract():
    periods={part:windows(part) for part in PERIODS}
    splits={k:p for p,m in periods.items() for k in m}
    keys=sorted(splits)
    assert len(keys)==sum(map(len,periods.values()))
    buffers={k:[{} for _ in range(N+1)] for k in keys}
    refs={}
    sy=math.pi*6371000/180
    sx=sy*math.cos(math.radians(ORIGIN[1]))
    conflicts=Counter()
    digest=hashlib.sha256()
    flagged=0
    earliest,latest=10**11,0
    with RAW.open('rb')as f:
        digest.update(next(f))
        for line,raw in enumerate(f,1):
            digest.update(raw)
            cells=raw.split(b',',8)
            if cells[7]!=b'"False"':
                flagged+=1
                continue
            tm=int(cells[5].strip(b'"'))
            earliest=min(earliest,tm);latest=max(latest,tm)
            if tm>keys[-1]+N*T:continue
            end=tm+T*(cells[8].count(b'[')-1)
            if end<=keys[0]:continue
            lo=bisect_left(keys,tm-N*T)
            hi=bisect_left(keys,end)
            if lo>=hi:continue
            tid,_,_,_,taxi,_,_,_,series=next(csv.reader([raw.decode('utf-8')]))
            path=json.loads(series)
            if tm+len(path)*T!=end:raise ValueError('Bad timestamp extent')
            for start in keys[lo:hi]:
                j0,age=divmod(start-tm,T)
                for i in range(max(0,-j0),min(N+1,len(path)-j0)):
                    lon,lat=path[i+j0]
                    x=(lon-ORIGIN[0])*sx
                    y=(lat-ORIGIN[1])*sy
                    if abs(x)>600 or abs(y)>600:continue
                    frame=buffers[start][i]
                    old=frame.get(taxi)
                    if old:conflicts[splits[start]]+=1
                    if not old or (tm,line)>old[:2]:
                        frame[taxi]=tm,line,round(x,5),round(y+300,5),age
                        refs[line]=(tid,taxi)
    if digest.hexdigest()!=SOURCE_SHA:raise ValueError('Wrong Porto raw CSV checksum')
    records={}
    for part,starts in periods.items():
        records[part]={}
        for start,key in starts.items():
            seen={};seq=[]
            for i,frame in enumerate(buffers[start]):
                obs=[]
                for _,trip,x,y,age in sorted(frame.values()):
                    a=seen[trip][1] if trip in seen and seen[trip][0]==i-1 else i
                    seen[trip]=(i,a)
                    obs.append([f'{trip}-{a}',x,y,age])
                seq.append(obs)
            records[part][key]=seq
        print(part,len(starts),sum(len(o) for seq in records[part].values() for o in seq),flush=True)
    extent=[datetime.fromtimestamp(t,timezone.utc).isoformat() for t in [earliest,latest]]
    print('source extent (unflagged trip starts)',extent,flush=True)
    return dict(records=records,refs=refs,conflicts=dict(conflicts),csv_sha256=SOURCE_SHA,
                total_rows=line,excluded_missing_flag=flagged,trip_starts_utc=extent)
if __name__=='__main__':
    write(CACHE,gzip.compress(encode(extract()),compresslevel=4,mtime=0))

