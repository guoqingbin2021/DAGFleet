"""Independent follow-up. Reconstruct all earlier archived partitions before importing December."""
from pathlib import Path
from types import FunctionType
from functools import lru_cache
from datetime import datetime, timezone
import gzip
import json
from .. import holdout as h
from study8.traffic import scan

BASE = Path(__file__).resolve().parent
DATA = BASE/'tracks.json.gz'
META = BASE/'meta.json'
PART = 'dec'
DATES = {PART:(2013,12,1,28)}


def windows(part):
    context = dict(vars(h), PARTS=h.PARTS|DATES)
    return FunctionType(h.windows.__code__,context)(part)


def build():
    assert __debug__ and not (BASE/'lock.json').exists()
    oldmeta = json.loads(h.V8_META.read_bytes())
    for name, digest in oldmeta["implementation"].items():
        assert scan.sha((scan.HERE/name).read_bytes()) == digest
    raw = FunctionType(scan.extract.__code__, dict(vars(scan), windows=windows,
                 PERIODS=scan.PERIODS | h.PRIOR | h.PARTS | DATES))()
    assert raw['csv_sha256'] == oldmeta['csv_sha256'] == scan.SOURCE_SHA
    assert raw['total_rows'] == oldmeta['total_rows']
    refs = {str(k): v for k,v in raw['refs'].items()}
    old = h.check_prior(raw,refs)
    for part, stored in h._groups().items():
        assert stored == h.subset(raw['records'],(part,),60)
        old['v10_'+part] = h.statistics(stored,60,refs)[1]
    union = {k:set.union(*(x[k] for x in old.values())) for k in next(iter(old.values()))}
    group = h.subset(raw['records'],(PART,),60)
    stats, ids = h.statistics(group,60,refs)
    assert stats['windows']==56 and not stats['empty_windows']
    print('December statistics',stats,flush=True)
    overlaps={k:h.overlap(ids,b) for k,b in old.items()}
    previous=h.overlap(ids,union)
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
                   timezone='Europe/Lisbon', step_s=scan.T,slots=60,counts=stats,first_row=first,
                   shared_with_first_200000=len(ids['trip_id']&prefix),
                   rows_in_metadata_audit_prefix_500000=sum(int(r)<=500000 for r in ids['source_row']),
                   overlap_by_panel=overlaps,overlap_any=previous,body_sha256=scan.sha(blob),
                   v8_code_sha256=oldmeta['implementation'],v10_traffic_sha256=json.loads(h.META.read_bytes())['body_sha256'],
                   note='Prior panels matched frame-by-frame. December is a separate date sample in the same city. Taxis and function profiles recur.')
    scan.write(DATA,gzip.compress(blob,mtime=0))
    scan.write(META,(json.dumps(summary,sort_keys=True,indent=2)+'\n').encode())
    assert _groups()[PART]==group
    print('PASS December overlap',previous,'first source row',first,flush=True)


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
    if getattr(sim.raw,'_dec_installed',False):
        return
    h.install()
    prev=sim.raw
    make=FunctionType(h.tracks.__code__,dict(vars(h),_groups=_groups))
    @lru_cache(None)
    def combined(part):
        return make(PART) if part==PART else prev(part)
    combined._dec_installed=combined._study10_installed=True
    sim.raw=combined


if __name__=='__main__':
    build()

