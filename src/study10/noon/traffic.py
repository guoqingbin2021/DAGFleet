"""Porto 2013-12 daytime windows. Build with python -B -m study10.noon.traffic."""
from pathlib import Path
from types import FunctionType
from functools import lru_cache
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from collections import defaultdict
import gzip
import json
from .. import holdout as h
from ..confirm import traffic as dec
from study8.traffic import scan

BASE = Path(__file__).resolve().parent
DATA = BASE/'tracks.json.gz'
META = BASE/'meta.json'
PART = 'noon'
DATES = {PART:(2013,12,1,28)}
HOURS = (12,16)


def windows(part):
    if part != PART:
        return dec.windows(part)
    year,month,first,last = DATES[part]
    zone = ZoneInfo("Europe/Lisbon")
    result = {}
    for day in range(first,last+1):
        for hour in HOURS:
            t = datetime(year,month,day,hour,30,tzinfo=zone)
            assert t.utcoffset().total_seconds()==0
            result[int(t.timestamp())]=t.strftime("porto:%Y%m%d_%H%M")
    return result


def intersect(a,b):
    return {k:len(v & b[k]) for k,v in a.items()}


def repeats(group,refs):
    where = {k:defaultdict(list) for k in ('trip_id','source_row','taxi_id')}
    for session,frames in sorted(group.items()):
        ids = h.statistics({session:frames},60,refs)[1]
        for k,s in ids.items():
            for item in s:
                where[k][item].append(session)
    return {k:sum(len(v)>1 for v in index.values()) for k,index in where.items()}, {
        t:ss for t,ss in where['source_row'].items() if len(ss)>1}


def build():
    assert __debug__ and not (BASE/'lock.json').exists()
    oldmeta = json.loads(h.V8_META.read_bytes())
    for name, digest in oldmeta["implementation"].items():
        assert scan.sha((scan.HERE/name).read_bytes()) == digest
    raw = FunctionType(scan.extract.__code__, dict(vars(scan), windows=windows,
                 PERIODS=scan.PERIODS | h.PRIOR | h.PARTS | dec.DATES | DATES))()
    assert raw['csv_sha256'] == oldmeta['csv_sha256'] == scan.SOURCE_SHA
    assert raw['total_rows'] == oldmeta['total_rows']
    refs = {str(k):v for k,v in raw['refs'].items()}
    old = h.check_prior(raw,refs)
    dev = scan.ROOT/'contact_study/porto_15s.json.gz'
    may = json.loads(gzip.decompress(dev.read_bytes()))['records']
    assert may == h.subset(raw['records'],('train','val'),24)
    old['v7_may'] = h.statistics(may,24,refs)[1]
    old['v7_jun'] = h.statistics(h.subset(raw['records'],('june',),24),24,refs)[1]
    for part, stored in (h._groups() | dec._groups()).items():
        assert stored == h.subset(raw['records'],(part,),60)
        old['v10_'+part] = h.statistics(stored,60,refs)[1]
    union = {k:set.union(*(x[k] for x in old.values())) for k in next(iter(old.values()))}
    group = h.subset(raw['records'],(PART,),60)
    stats, ids = h.statistics(group,60,refs)
    assert stats['windows']==56 and not stats['empty_windows']
    repeated,rows = repeats(group,refs)
    am,pm = [h.statistics({s:v for s,v in group.items() if s.endswith(str(hour)+'30')},60,refs)[1] for hour in HOURS]
    overlaps = {k:intersect(ids,b) for k,b in old.items()}
    previous = intersect(ids,union)
    first = min(map(int,ids['source_row']))
    prefix = set()
    with scan.RAW.open("rb") as f:
        next(f)
        for _ in range(200000):
            prefix.add(next(f).split(b",", 1)[0].strip(b'"').decode("ascii"))
    assert first>200000 and not (ids['trip_id'] & prefix)
    blob = scan.encode({PART:group})
    summary = {k:oldmeta[k] for k in ('csv_sha256','total_rows','source','doi','url','origin_lon_lat','excluded_missing_flag')}
    summary.update(calendar=DATES[PART],windows_utc={k:datetime.fromtimestamp(ts,timezone.utc).isoformat() for ts,k in windows(PART).items()},
                   timezone='Europe/Lisbon',step_s=scan.T,slots=60,counts=stats,first_row=first,
                   shared_with_first_200000=len(ids['trip_id']&prefix),
                   rows_in_metadata_audit_prefix_500000=sum(int(r)<=500000 for r in ids['source_row']),
                   overlap_by_panel=overlaps,overlap_any=previous,body_sha256=scan.sha(blob),
                   prior_source_rows_repeated=sorted(ids['source_row']&union['source_row']),
                   repeated_in_distinct_noon_windows=repeated,repeated_noon_rows=rows,
                   shared_1230_1630=intersect(am,pm),
                   v8_code_sha256=oldmeta['implementation'],v10_traffic_sha256=json.loads(h.META.read_bytes())['body_sha256'],
                   confirm_sha256=json.loads(dec.META.read_bytes())['body_sha256'],
                   implementation_sha256=scan.sha(Path(__file__).read_bytes()),
                   note='December 1 to 28, 12:30 and 16:30 Lisbon time. Same dates and city as the earlier December study. Taxis can recur. Historical panels were matched frame by frame. All overlaps include the final observation.')
    assert not (BASE/'lock.json').exists()
    scan.write(DATA,gzip.compress(blob,mtime=0))
    scan.write(META,(json.dumps(summary,sort_keys=True,indent=2)+'\n').encode())
    _groups.cache_clear()
    assert _groups()[PART]==group
    print('PASS noon',stats,previous,repeated,first,flush=True)


@lru_cache(None)
def _groups():
    summary=json.loads(META.read_bytes())
    blob=gzip.decompress(DATA.read_bytes())
    assert scan.sha(blob)==summary['body_sha256'] and summary['csv_sha256']==scan.SOURCE_SHA
    d=json.loads(blob)
    assert set(d)=={PART} and set(d[PART])==set(windows(PART).values())
    assert all(len(frames)==61 for frames in d[PART].values())
    return d


def install():
    from study8 import sim
    if getattr(sim.raw,'_noon_installed',False):
        return
    dec.install()
    prev=sim.raw
    make=FunctionType(h.tracks.__code__,dict(vars(h),_groups=_groups))
    @lru_cache(None)
    def combined(part):
        return make(PART) if part==PART else prev(part)
    combined._noon_installed=combined._dec_installed=combined._study10_installed=True
    sim.raw=combined


if __name__=='__main__':
    build()

