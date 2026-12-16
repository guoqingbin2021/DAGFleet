"""In-memory exclusion of the two repeated Porto trips. Raw archives stay unchanged."""
from functools import lru_cache
from types import FunctionType
import json
from . import traffic as t
from .. import holdout as h
from ..confirm import traffic as dec

EXCLUDE = frozenset(('720442','771780'))


def source_ids(group):
    return {entry[0].split('-')[0] for seq in group.values() for frame in seq for entry in frame}


@lru_cache(None)
def _groups():
    raw = t._groups()[t.PART]
    previous = source_ids(dec._groups()['dec'])
    meta = json.loads(t.META.read_bytes())
    assert set(meta['prior_source_rows_repeated']) == EXCLUDE == source_ids(raw) & previous
    assert meta['counts']['trip_ids'] == meta['counts']['source_rows'] == 1791
    assert meta['overlap_any']['trip_id'] == len(EXCLUDE)
    result = {s:[ [x for x in frame if x[0].split('-')[0] not in EXCLUDE]
                for frame in seq] for s,seq in raw.items()}
    assert len(result) == 56 and set(result) == set(raw)
    assert len(source_ids(result)) == 1789 and not source_ids(result) & previous
    assert all(len(seq)==61 and any(seq[:-1]) for seq in result.values())
    return {t.PART:result}


def counts():
    data = _groups()[t.PART]
    rows = [[x for x in frame] for frames in data.values() for frame in frames]
    info = {}
    for s,seq in data.items():
        admitted = {x[0] for row in seq[:-1] for x in row}
        info[s] = len(admitted)
    assert sum(info.values()) == 1933
    return dict(segments=sum(info.values()),source_rows=len(source_ids(data)),trip_ids=1789,
            positions=sum(map(len,rows)),windows=len(data),admissions=info,
            body_sha256=t.scan.sha(t.scan.encode(_groups())))


def install():
    from study8 import sim
    if getattr(sim.raw,'_noon_clean_installed',False):
        return
    t.install()
    prev=sim.raw
    make=FunctionType(h.tracks.__code__,dict(vars(h),_groups=_groups))
    @lru_cache(None)
    def combined(part):
        return make(t.PART) if part==t.PART else prev(part)
    combined._noon_clean_installed = combined._noon_installed = True
    combined._dec_installed = combined._study10_installed = True
    sim.raw = combined
    sim.obs.cache_clear()

