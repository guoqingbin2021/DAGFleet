"""Verified UCI Porto taxi inputs. Run python -B -m opportunity.dates --build from DAGFleet.

Rebuild requires data/raw/porto/train.csv and contact_study/porto_15s.json.gz.
The March/April and June caches do not contain May observations.
"""
from bisect import bisect_left
from collections import Counter
import csv
from datetime import date, datetime, timedelta, timezone
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from revision.data_prepare import Frame

HERE = Path(__file__).resolve().parent
DATA = HERE / 'dates.json.gz'
META = HERE / 'dates_meta.json'
RAW = HERE.parent / 'data/raw/porto/train.csv'
MAY = HERE.parent / 'contact_study/porto_15s.json.gz'
SOURCE_SHA = '2891d03ea99ce0fc203daedd434848a1a8baa7a8fb6da10f8d7ff26559efff6d'
MAY_SHA = '0e02b4fe8f399894c27aafff255e9916bb9d93514c2a18f205df03ff6481c3c9'
ORIGIN = (-8.611, 41.15)
PERIODS = {'train': (date(2014,3,1),61), 'may': (date(2014,5,1),28), 'test': (date(2014,6,1),28)}
N = 24
T = 15


def sha(x):
    return hashlib.sha256(x).hexdigest()


def windows(part):
    # Both sampled hours fall strictly after the transition on 30 March 2014.
    try:
        zone = ZoneInfo('Europe/Lisbon')
    except ZoneInfoNotFoundError:
        zone = None
    first, length = PERIODS[part]
    times = {}
    for offset in range(length):
        d = first + timedelta(days=offset)
        hour_offset = int(d >= date(2014,3,30))
        for hour in (8,18):
            wall = datetime(d.year,d.month,d.day,hour,30)
            stamp = int(wall.replace(tzinfo=timezone(timedelta(hours=hour_offset))).timestamp())
            if zone is not None and int(wall.replace(tzinfo=zone).timestamp()) != stamp:
                raise ValueError('UTC offset mismatch')
            times[stamp] = wall.strftime('porto:%Y%m%d_%H%M')
    return times


def extract():
    periods = {part: windows(part) for part in PERIODS}
    splits = {k:p for p,m in periods.items() for k in m}
    keys = sorted(splits)
    buffers = {k:[{} for _ in range(N+1)] for k in keys}
    refs = {}
    sy = math.pi * 6371000 / 180
    sx = sy * math.cos(math.radians(ORIGIN[1]))
    conflicts = Counter()
    digest = hashlib.sha256()
    flagged = 0
    with RAW.open('rb') as f:
        digest.update(next(f))
        for line,raw in enumerate(f,1):
            digest.update(raw)
            cells = raw.split(b',',8)
            if cells[7] != b'"False"':
                flagged += 1
                continue
            tm = int(cells[5].strip(b'"'))
            if tm > keys[-1] + N*T:
                continue
            # A point can be the latest observation until just before the next 15 s grid tick.
            end = tm + T*cells[8].count(b'[') - T
            if end <= keys[0]:
                continue
            start_index = bisect_left(keys, tm - N*T)
            stop_index = bisect_left(keys, end)
            if start_index >= stop_index:
                continue
            tid,_,_,_,taxi,_,_,_,series = next(csv.reader([raw.decode('utf-8')]))
            path = json.loads(series)
            if tm + len(path)*T != end:
                raise ValueError('Trip length mismatch')
            for start in keys[start_index:stop_index]:
                for i,frame in enumerate(buffers[start]):
                    j,age = divmod(start + i*T - tm,T)
                    if j<0 or j>=len(path):
                        continue
                    lon,lat = path[j]
                    x = (lon-ORIGIN[0])*sx
                    y = (lat-ORIGIN[1])*sy
                    if abs(x)>600 or abs(y)>600:
                        continue
                    old = frame.get(taxi)
                    if old:
                        conflicts[splits[start]] += 1
                    if not old or (tm,line)>old[:2]:
                        frame[taxi] = tm,line,round(x,5),round(y+300,5),age
                        refs[line] = (tid,taxi)
    if digest.hexdigest() != SOURCE_SHA:
        raise ValueError('Wrong Porto train.csv checksum')
    records,stats,identities = {},{},{}
    for part,starts in periods.items():
        records[part] = {}
        lengths,ages,empty,segments = [],[],[],[]
        trips = set()
        for start,key in starts.items():
            seen = {}
            seq = []
            for i,frame in enumerate(buffers[start]):
                sample = []
                for _,trip,x,y,age in sorted(frame.values()):
                    if trip not in seen or seen[trip][0] != i-1:
                        seen[trip] = i,i
                    else:
                        seen[trip] = i,seen[trip][1]
                    sample.append([f'{trip}-{seen[trip][1]}',x,y,age])
                    ages.append(age)
                    trips.add(trip)
                lengths.append(len(sample))
                seq.append(sample)
            records[part][key] = seq
            segments.append(len({r[0] for obs in seq[:-1] for r in obs}))
            if not segments[-1]:
                empty.append(key)
        tids = {refs[k][0] for k in trips}
        taxis = {refs[k][1] for k in trips}
        identities[part] = dict(source_row=trips,trip_id=tids,taxi_id=taxis)
        stats[part] = dict(windows=len(starts),days=len(starts)//2,empty_windows=empty,
                           total_boundaries=len(lengths),empty_boundaries=lengths.count(0),
                           positions=sum(lengths),mean_vehicles=sum(lengths)/len(lengths),
                           max_vehicles=max(lengths),eligible_segments=sum(segments),
                           source_rows=len(trips),trip_ids=len(tids),taxis=len(taxis),
                           first_row=min(trips),last_row=max(trips),duplicate_taxi_at_boundary=conflicts[part],
                           mean_age_s=sum(ages)/len(ages),max_age_s=max(ages))
    old = MAY.read_bytes()
    if sha(old) != MAY_SHA or records.pop('may') != json.loads(gzip.decompress(old))['records']:
        raise ValueError('Control extraction differs from prior May data')
    shared = {}
    for a,b in itertools.combinations(PERIODS,2):
        counts = {kind:len(values & identities[b][kind]) for kind,values in identities[a].items()}
        if counts['source_row'] or counts['trip_id']:
            raise ValueError('Overlapping trip histories')
        shared[a+'__'+b] = counts
    body = json.dumps(records,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    meta = dict(url='https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015',
                csv_sha256=SOURCE_SHA,total_rows=line,excluded_missing_flag=flagged,
                may_sha256=MAY_SHA,reproduced_may=True,body_sha256=sha(body),
                origin_lon_lat=ORIGIN,local_time='Europe/Lisbon 08:30 and 18:30, UTC+00 before 30 March, UTC+01 thereafter',
                sampling='25 boundaries every 15 s. Latest recorded in-area position, never interpolated. Source rows are 1-based after the header.',
                limits='Distinct trip IDs can share taxis. Windows sample the same city, two clock hours, and only recorded rides. Missing-data trips are excluded. IDs denote trip segments, not independent vehicles.',
                partitions=stats,shared=shared)
    return body,meta


def build():
    body,meta = extract()
    DATA.write_bytes(gzip.compress(body,mtime=0))
    META.write_bytes((json.dumps(meta,indent=2,sort_keys=True)+'\n').encode())


def load_tracks(part):
    if part not in ('train','test'):
        raise ValueError(part)
    meta = json.loads(META.read_bytes())
    body = gzip.decompress(DATA.read_bytes())
    if sha(body) != meta['body_sha256'] or meta['csv_sha256'] != SOURCE_SHA:
        raise ValueError('Porto cache checksum mismatch')
    records = json.loads(body)[part]
    if set(records) != set(windows(part).values()):
        raise ValueError('Wrong Porto windows')
    result = {}
    for key,seq in records.items():
        if len(seq) != N+1:
            raise ValueError('Wrong boundary count')
        frames = []
        for i,obs in enumerate(seq):
            ids = [key+':'+row[0] for row in obs]
            pos = np.asarray([row[1:3] for row in obs],float).reshape(-1,2)
            frames.append(Frame(i*float(T),ids,pos,np.zeros(len(ids))))
        result[key] = frames
    return result


if __name__ == '__main__':
    if '--build' in sys.argv:
        build()
    from finish_study.run import prep_frames
    for part in ('train','test'):
        prep_frames(load_tracks(part))
    print(META.read_text(encoding='utf-8'))
