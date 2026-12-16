"""Porto trip-disjoint replays in September and November 2013.

Run python -B -m study10.holdout to rebuild from the local UCI train.csv.
Use install() in each worker before calling study8.sim.sessions or sim.obs.
The packaged tracks and metadata suffice for runtime loading.
"""
import gzip
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from types import FunctionType
from zoneinfo import ZoneInfo

from study8.traffic import META as V8_META, SPLITS, _records, scan
from study8.traffic.build import statistics

BASE = Path(__file__).resolve().parent
OUT = BASE / "traffic"
META, DATA = OUT / "meta.json", OUT / "tracks.json.gz"
PARTS = {"nov": (2013, 11, 1, 28), "sep": (2013, 9, 1, 28)}
PRIOR = {"oct": (2013, 10, 1, 28), "feb": (2014, 2, 1, 28),
         "mar": (2014, 3, 1, 31), "apr": (2014, 4, 1, 30)}
SLOTS = 60


def windows(part):
    if part in scan.PERIODS:
        return scan.windows(part)
    year, month, first, last = (PARTS | PRIOR)[part]
    zone = ZoneInfo("Europe/Lisbon")
    out = {}
    for day in range(first, last + 1):
        # Check zoneinfo against the two historical daylight-saving transitions.
        west = (part in ("sep", "apr") or (part == "oct" and day < 27)
                or (part == "mar" and day >= 30))
        for h in (8, 18):
            t = datetime(year, month, day, h, 30, tzinfo=zone)
            if t.utcoffset().total_seconds() != 3600 * west:
                raise ValueError(f"Invalid Lisbon offset on {t}")
            out[int(t.timestamp())] = t.strftime("porto:%Y%m%d_%H%M")
    return out


def subset(source, parts, slots):
    return {session: seq[:slots + 1] for part in parts
            for session, seq in source[part].items()}


def archived(data, meta, field="body_sha256"):
    details = json.loads(meta.read_bytes())
    data = gzip.decompress(data.read_bytes())
    assert details["csv_sha256"] == scan.SOURCE_SHA
    assert scan.sha(data) == details[field]
    return json.loads(data)


def check_prior(raw, refs):
    """Check archived partitions frame by frame, then collect trip identifiers."""
    src, v8, root = raw["records"], _records(), BASE.parent
    old = {}
    for split, name in SPLITS.items():
        assert v8[split] == src[name], split
        old["v8_" + split] = (v8[split], scan.N)
    v9 = root / "study9/traffic_oct"
    oct13 = archived(v9 / "tracks.json.gz", v9 / "meta.json")
    assert oct13 == subset(src, ("oct",), SLOTS)
    old["v9_oct"] = (oct13, SLOTS)
    feb = root / "evidence7/holdout"
    feb14 = archived(feb / "feb.json.gz", feb / "meta.json", "feb_digest")
    assert feb14 == subset(src, ("feb",), 24)
    old["v7_feb"] = (feb14, 24)
    v7 = root / "opportunity"
    dev = archived(v7 / "dates.json.gz", v7 / "dates_meta.json")
    assert dev["train"] == subset(src, ("mar", "apr"), 24)
    assert dev["test"] == subset(src, ("june",), 24)
    old["v7_mar_apr"] = (dev["train"], 24)
    return {k: statistics(d, n, refs)[1] for k, (d, n) in old.items()}


def overlap(a, b):
    values = {kind: len(ids & b[kind]) for kind, ids in a.items()}
    if values["trip_id"] or values["source_row"]:
        raise ValueError(f"Trip overlap {values}")
    return values


def build():
    if not __debug__:
        raise ValueError("Do not use -O for source verification")
    v8 = json.loads(V8_META.read_bytes())
    for name, digest in v8["implementation"].items():
        assert scan.sha((scan.HERE / name).read_bytes()) == digest
    # Execute the original V8 extraction function with a private, expanded calendar.
    context = dict(vars(scan), windows=windows, PERIODS=scan.PERIODS | PRIOR | PARTS)
    raw = FunctionType(scan.extract.__code__, context)()
    assert raw["csv_sha256"] == v8["csv_sha256"] == scan.SOURCE_SHA
    assert raw["total_rows"] == v8["total_rows"]
    refs = {str(n): pair for n, pair in raw["refs"].items()}
    old = check_prior(raw, refs)
    previous = {k: set.union(*(v[k] for v in old.values())) for k in next(iter(old.values()))}
    # A historical audit reserved the first 200k rows for previous Porto readers.
    prefix_ids = set()
    with scan.RAW.open("rb") as f:
        next(f)
        for _ in range(200000):
            prefix_ids.add(next(f).split(b",", 1)[0].strip(b'"').decode("ascii"))
    groups, ids, details = {}, {}, {}
    for part in PARTS:
        group = subset(raw["records"], (part,), SLOTS)
        counts, current = statistics(group, SLOTS, refs)
        assert counts["windows"] == 56 and not counts["empty_windows"]
        first_row = min(map(int, current["source_row"]))
        assert first_row > 200000 and not (current["trip_id"] & prefix_ids)
        groups[part], ids[part] = group, current
        dates = {key: datetime.fromtimestamp(ts, timezone.utc).isoformat()
                 for ts, key in windows(part).items()}
        details[part] = dict(
            calendar=PARTS[part], starts_utc=dates, counts=counts,
            body_sha256=scan.sha(scan.encode(group)), first_row=first_row,
            shared_with_first_200000_trip_ids=len(current["trip_id"] & prefix_ids),
            rows_in_metadata_audit_prefix_500000=sum(int(r) <= 500000 for r in current["source_row"]),
            shared_with_older_panels={n: overlap(current, v) for n, v in old.items()},
            shared_with_any_older_panel=overlap(current, previous))
    shared = overlap(ids["nov"], ids["sep"])
    body = scan.encode(groups)
    meta = {k: v8[k] for k in ("csv_sha256", "source", "doi", "url", "total_rows",
                              "origin_lon_lat", "excluded_missing_flag")}
    meta.update(
        step_s=scan.T, slots=SLOTS, timezone="Europe/Lisbon", panels=details,
        shared_nov_sep=shared, body_sha256=scan.sha(body), v8_code_sha256=v8["implementation"],
        implementation_sha256=scan.sha(Path(__file__).read_bytes()),
        archived_frames_matched={k: 241 if k.startswith("v8_") else 61 if k == "v9_oct" else 25
                                 for k in old},
        protocol=("Each panel covers days 1 to 28 at 08:30 and 18:30 local time. "
                  "September uses UTC+1 and November uses UTC+0. "
                  "The last of 61 observations confirms the final service interval. "
                  "All earlier segments count, including single observations."),
        limitations=("Same city and overlapping taxis. Both months precede May 2014 in time. "
                     "The earlier 500000-row metadata audit scanned trip IDs and timestamps. "
                     "Trip disjointness was tested against archived panels and the first 200000 rows."))
    OUT.mkdir(exist_ok=True, parents=True)
    scan.write(DATA, gzip.compress(body, mtime=0))
    scan.write(META, (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode())
    _groups.cache_clear()
    assert _groups() == groups
    for part, p in details.items():
        loaded = tracks(part)
        assert sum(len({i for f in seq[:-1] for i in f.ids})
                   for seq in loaded.values()) == p["counts"]["segments"]
        print(part, p["counts"], p["shared_with_any_older_panel"], p["first_row"])
    print("nov/sep overlap:", shared)
    print("Verified SHA-256:", meta["body_sha256"])


@lru_cache(maxsize=1)
def _groups():
    meta = json.loads(META.read_bytes())
    payload = gzip.decompress(DATA.read_bytes())
    if meta["csv_sha256"] != scan.SOURCE_SHA or scan.sha(payload) != meta["body_sha256"]:
        raise ValueError("Porto source or track hash mismatch")
    groups = json.loads(payload)
    if groups.keys() != PARTS.keys():
        raise ValueError("Unexpected Porto partitions")
    for part, group in groups.items():
        if set(group) != set(windows(part).values()) or any(len(s) != SLOTS + 1 for s in group.values()):
            raise ValueError(f"Unexpected boundaries in {part}")
        if scan.sha(scan.encode(group)) != meta["panels"][part]["body_sha256"]:
            raise ValueError(f"Hash mismatch in {part}")
    return groups


def tracks(part):
    import numpy as np
    from revision.data_prepare import Frame
    result = {}
    for session, seq in _groups()[part].items():
        frames = []
        for i, sample in enumerate(seq):
            ids = [session + ":" + row[0] for row in sample]
            pos = np.asarray([row[1:3] for row in sample], float).reshape(-1, 2)
            frames.append(Frame(float(i * scan.T), ids, pos, np.zeros(len(ids))))
        result[session] = frames
    return result


def install():
    """Extend the simulator in memory only. Safe to call in each worker."""
    from study8 import sim
    if getattr(sim.raw, "_study10_installed", False):
        return
    previous = sim.raw

    @lru_cache(maxsize=None)
    def combined(part):
        if part in PARTS:
            return tracks(part)
        return previous(part)

    combined._study10_installed = True
    sim.raw = combined


if __name__ == "__main__":
    build()
