"""Build all splits once using python -B -m study8.traffic.build [--scanned]."""
import argparse,gzip,itertools,json
from collections import Counter
from . import DATA,META,SPLITS,_records
from .scan import ROOT,HERE,CACHE,T,N,ORIGIN,PERIODS,SOURCE_SHA,extract,encode,sha,write

def statistics(group,slots,refs):
    sizes=[];ages=[];imp=Counter()
    rowset=set();empty=[];segments=0;one=0;terminal=0;lengths=[]
    for ss,seq in group.items():
        seq=seq[:slots+1];cnt=Counter()
        for i,obs in enumerate(seq):
            taxis=[];sizes.append(len(obs))
            for segment,x,y,age in obs:
                trip,first=segment.split('-')
                if trip not in refs:raise AssertionError(('Row missing',trip))
                taxis.append(refs[trip][1]);rowset.add(trip)
                assert 0<=age<T and abs(x)<=600 and -300<=y<=900
                assert cnt[segment]==i-int(first)
                ages.append(age);cnt[segment]+=1
            assert len(set(taxis))==len(taxis)
        included=[k for k in cnt if int(k.split('-')[1])<slots]
        if not included:empty.append(ss)
        segments+=len(included);terminal+=len(cnt)-len(included)
        one+=sum(cnt[k]==1 for k in included)
        lengths.append(len(included))
    ids=dict(source_row=rowset,trip_id={refs[t][0] for t in rowset},taxi_id={refs[t][1] for t in rowset})
    d=dict(slots=slots,seconds=slots*T,windows=len(group),days=len(group)//2,empty_windows=empty,positions=sum(sizes),
           boundaries=len(sizes),empty_boundaries=sizes.count(0),peak_concurrent=max(sizes),mean_concurrent=sum(sizes)/len(sizes),
           segments=segments,one_boundary_admissions=one,only_terminal_segments=terminal,
           minimum_admissions=min(lengths),maximum_admissions=max(lengths),mean_age_s=sum(ages)/len(ages),max_age_s=max(ages),
           source_rows=len(rowset),trip_ids=len(ids['trip_id']),taxis=len(ids['taxi_id']))
    return d,ids

def build(scanned=False):
    if scanned:source=json.loads(gzip.decompress(CACHE.read_bytes()))
    else:source=extract()
    assert source['csv_sha256']==SOURCE_SHA
    refs={str(i):pair for i,pair in source['refs'].items()}
    src=source['records']
    assert all(not b for seq in src['jul14'].values() for b in seq)
    groups={k:src[v] for k,v in SPLITS.items()}
    old_path=ROOT/'opportunity/dates.json.gz';may_path=ROOT/'contact_study/porto_15s.json.gz'
    old=json.loads(gzip.decompress(old_path.read_bytes()))['test']
    may=json.loads(gzip.decompress(may_path.read_bytes()))['records']
    assert {s:seq[:25] for s,seq in groups['june'].items()}==old
    assert {s:seq[:25] for p in ('train','val') for s,seq in groups[p].items()}==may
    ids={};counts={}
    for part,group in groups.items():
        counts[part]={}
        for n in (24,60,120,240):
            counts[part][n],ids[part]=statistics(group,n,refs)
        print(part,'segments', {n:x['segments'] for n,x in counts[part].items()},'peak',counts[part][N]['peak_concurrent'],'single boundary',counts[part][N]['one_boundary_admissions'])
    shared={}
    for a,b in itertools.combinations(groups,2):
        overlap={k:len(v & ids[b][k]) for k,v in ids[a].items()}
        if overlap['source_row'] or overlap['trip_id']:raise ValueError((a,b,'Overlap',overlap))
        shared[a+'__'+b]=overlap
    payload=encode(groups)
    meta={k:source[k] for k in ('total_rows','csv_sha256','excluded_missing_flag','trip_starts_utc')}
    meta.update(source='UCI Porto, 2015 ECML PKDD challenge, train.csv',
        url='https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015',
        doi='10.24432/C55W25',body_sha256=sha(payload),origin_lon_lat=ORIGIN,
        local='Europe/Lisbon 08:30 and 18:30. WET (UTC+0) January, WEST (UTC+1) in May, June and July.',
        partitions={k:{'year_month_first_last_day':PERIODS[v], 'duplicate_taxi_at_boundary':source['conflicts'].get(v,0),
                       'by_slots':counts[k]} for k,v in SPLITS.items()},
        protocol='Prefixes of the same 60 minute session. Every 15 s including both endpoints. No minimum trace length. Admit a segment whenever observed at a decision boundary before the last frame.',
        limitations='Reuses taxis and the same city. The reserved January 2014 and July 2013 traces precede May and June 2014 in source time. Different window lengths are nested.',
        reason='2014 July outside trace coverage. All 56 requested July 2014 windows had zero positions. Use January 2014 as test and July 2013 as additional replication.',
        shared=shared, v7_prefix_check={'May':len(may),'June':len(old),'exact_frames_per_session':25,
            'may_file_sha256':sha(may_path.read_bytes()),'june_file_sha256':sha(old_path.read_bytes())},
        implementation={name:sha((HERE/name).read_bytes()) for name in ['scan.py','build.py','__init__.py']})
    write(DATA,gzip.compress(payload,mtime=0))
    write(META,(json.dumps(meta,indent=2,sort_keys=True)+'\n').encode())
    _records.cache_clear()
    assert _records()==groups
    print('Passed all source, cross-split and prefix checks. SHA-256 of uncompressed JSON:',meta['body_sha256'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scanned',action='store_true',help='Use the transient same-run single-pass cache generated by study8.traffic.scan')
    build(p.parse_args().scanned)

