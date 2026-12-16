"""Porto date holdout. The compatibility name 'aug' includes four later month ends.

Runtime needs the two packaged data files. Full extraction needs the V7--10 data archives.
"""
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import FunctionType
from zoneinfo import ZoneInfo
import gzip
import json
from study8.traffic import scan
from study10 import holdout as h

BASE = Path(__file__).resolve().parent
META = BASE/'meta.json'
DATA = BASE/'tracks.json.gz'
PART = 'aug'
RANGES = ((8,14,31),(9,29,30),(10,29,31),(11,29,30),(12,29,31))
HOURS = (8,12,16,18)
PREFIX = 200000


def windows(part=PART):
    if part != PART:
        from study10.noon.traffic import windows as prior
        return prior(part)
    z = ZoneInfo('Europe/Lisbon')
    times = {}
    for month, first, last in RANGES:
        for d in range(first,last+1):
            for hour in HOURS:
                dt = datetime(2013,month,d,hour,30,tzinfo=z)
                assert dt.utcoffset().total_seconds() == (3600 if month <= 9 else 0)
                times[int(dt.timestamp())] = dt.strftime('porto:%Y%m%d_%H%M')
    assert len(times) == 112
    return times


def measure(g, refs):
    # V8's statistics module assumes two windows per day, correct only that field.
    stats, ids = h.statistics(g,60,refs)
    stats['days'] = len({s.split('_')[0] for s in g})
    return stats,ids


def prior_groups(raw, refs):
    from study10.confirm import traffic as dec
    from study10.noon import traffic as noon
    old = h.check_prior(raw,refs)
    may = json.loads(gzip.decompress((scan.ROOT/'contact_study/porto_15s.json.gz').read_bytes()))['records']
    assert may == h.subset(raw['records'],('train','val'),24)
    old['v7_may'] = h.statistics(may,24,refs)[1]
    old['v7_june'] = h.statistics(h.subset(raw['records'],('june',),24),24,refs)[1]
    # Reserve the entire unfiltered V10 noon panel, including its two excluded trips.
    for part,stored in (h._groups() | dec._groups() | noon._groups()).items():
        assert stored == h.subset(raw['records'],(part,),60)
        old['v10_'+part] = measure(stored,refs)[1]
    return old


def disjoint(records,refs,old,prefix):
    """Keep a trip only in its first new window. Preserve all its segments in that window."""
    kept = {}
    rejected = []
    seen = {}
    for session,frames in sorted(records.items()):
        rows = {x[0].split('-')[0] for frame in frames for x in frame}
        retain = set()
        for row in sorted(rows,key=int):
            trip = refs[row][0]
            if int(row) <= PREFIX or trip in prefix:
                reason = 'reserved_prefix'
            elif row in old['source_row'] or trip in old['trip_id']:
                reason = 'prior_panel'
            elif trip in seen:
                reason = 'already_in_' + seen[trip]
            else:
                retain.add(row)
                seen[trip] = session
                continue
            rejected.append(dict(session=session,source_row=int(row),reason=reason))
        kept[session] = [[x for x in frame if x[0].split('-')[0] in retain] for frame in frames]
    return kept,rejected


def build():
    from study10.confirm import traffic as dec
    from study10.noon import traffic as noon
    if not __debug__:
        raise ValueError('Run without -O')
    oldmeta = json.loads(h.V8_META.read_bytes())
    for name,digest in oldmeta['implementation'].items():
        assert scan.sha((scan.HERE/name).read_bytes()) == digest
    periods = scan.PERIODS | h.PRIOR | h.PARTS | dec.DATES | noon.DATES | {PART:RANGES}
    raw = FunctionType(scan.extract.__code__,dict(vars(scan),windows=windows,PERIODS=periods))()
    assert raw['csv_sha256'] == oldmeta['csv_sha256'] == scan.SOURCE_SHA
    assert raw['total_rows'] == oldmeta['total_rows']
    refs = {str(k):v for k,v in raw['refs'].items()}
    old = prior_groups(raw,refs)
    union = {k:set.union(*(x[k] for x in old.values())) for k in next(iter(old.values()))}
    prefix = set()
    with scan.RAW.open('rb') as stream:
        next(stream)
        for _ in range(PREFIX):
            prefix.add(next(stream).split(b',',1)[0].strip(b'"').decode('ascii'))
    candidate = h.subset(raw['records'],(PART,),60)
    before,raw_ids = measure(candidate,refs)
    initial_duplicates,_ = noon.repeats(candidate,refs)
    group,rejected = disjoint(candidate,refs,union,prefix)
    stats,ids = measure(group,refs)
    assert stats['days']==28 and stats['windows']==112 and not stats['empty_windows'],stats
    assert min(map(int,ids['source_row']))>PREFIX and not (ids['trip_id']&prefix)
    assert stats['source_rows']==stats['trip_ids']
    overlaps={k:h.overlap(ids,v) for k,v in old.items()}
    shared=h.overlap(ids,union)
    repeats,_ = noon.repeats(group,refs)
    assert repeats['trip_id']==repeats['source_row']==0
    ts = {key:datetime.fromtimestamp(t,timezone.utc).isoformat() for t,key in windows().items()}
    summary = {k:oldmeta[k] for k in ('csv_sha256','total_rows','source','doi','url','origin_lon_lat','excluded_missing_flag')}
    body = scan.encode({PART:group})
    summary.update(
        part=PART, calendar_2013_month_first_last=RANGES, windows_utc=ts, timezone='Europe/Lisbon',
        local_hours=HOURS,local_minute=30,slots=60,step_s=15,counts=stats,unfiltered_counts=before,
        prior_overlap_before_filter=noon.intersect(raw_ids,union),
        repeats_before_filter=initial_duplicates,excluded_by_window=rejected,
        shared_with_first_200000=len(ids['trip_id']&prefix),
        first_row=min(map(int,ids['source_row'])),
        rows_in_metadata_audit_prefix_500000=sum(int(r)<=500000 for r in ids['source_row']),
        overlap_by_panel=overlaps,overlap_any=shared,repeated_in_distinct_windows=repeats,
        by_month={month:measure({s:v for s,v in group.items() if s.startswith(f'porto:2013{month:02d}')},refs)[0]
                  for month,_,_ in RANGES},
        by_hour={f'{hr:02d}:30':measure({s:v for s,v in group.items() if s.endswith(f'_{hr:02d}30')},refs)[0]
                 for hr in HOURS},
        admissions={s:len({x[0] for f in frames[:-1] for x in f}) for s,frames in group.items()},
        body_sha256=scan.sha(body),implementation_sha256=scan.sha(Path(__file__).read_bytes()),
        inputs={p.relative_to(scan.ROOT).as_posix():scan.sha(p.read_bytes()) for p in
                (h.V8_META,h.META,dec.META,noon.META,Path(h.__file__),Path(dec.__file__),Path(noon.__file__))},
        v8_code_sha256=oldmeta['implementation'],
        note='All 28 dates differ from archived V7 through V10 panels. All 61 boundaries were checked. '
             'Earlier metadata review covered the first 500,000 trip IDs and start times. '
             'The first 200,000 raw lines were reserved and excluded. '
             'Same city, recurring taxis, earlier calendar dates than May 2014 development. '
             'The aug loader key includes month-end dates after August.')
    assert sum(summary['admissions'].values())==stats['segments']
    for p,x in ((DATA,gzip.compress(body,mtime=0)),(META,(json.dumps(summary,sort_keys=True,indent=2)+'\n').encode())):
        if p.exists():
            if p==DATA:
                assert gzip.decompress(p.read_bytes())==body
            else:
                assert json.loads(p.read_bytes())==json.loads(x)
        else:
            with p.open('xb') as stream:
                stream.write(x)
    _groups.cache_clear()
    assert _groups()[PART]==group
    print('PASS',stats,shared,repeats,rejected,summary['body_sha256'],flush=True)


@lru_cache(None)
def _groups():
    m = json.loads(META.read_bytes())
    body = gzip.decompress(DATA.read_bytes())
    if scan.sha(body)!=m['body_sha256'] or m['csv_sha256']!=scan.SOURCE_SHA:
        raise ValueError('Invalid Porto holdout checksum')
    data = json.loads(body)
    if set(data)!={PART} or set(data[PART])!=set(windows().values()) or any(len(g)!=61 for g in data[PART].values()):
        raise ValueError('Unexpected holdout calendar or window length')
    return data


def install():
    """Install a read-only split in the current process, preserving preinstalled splits."""
    from study8 import sim
    if getattr(sim.raw,'_study11_aug',False):
        return
    h.install()
    prev = sim.raw
    make = FunctionType(h.tracks.__code__,dict(vars(h),_groups=_groups))
    @lru_cache(None)
    def combined(part):
        return make(part) if part==PART else prev(part)
    for name in vars(prev):
        if name.endswith('_installed'):
            setattr(combined,name,getattr(prev,name))
    combined._study11_aug = True
    sim.raw = combined
    sim.obs.cache_clear()


if __name__=='__main__':
    build()
