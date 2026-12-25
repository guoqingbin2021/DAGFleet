"""Crop further road windows from the raw UCI Porto taxi file.

Source: Moreira-Matias et al., doi:10.24432/C55W25 (CC BY 4.0), train.csv.

The package ships cropped traces only. This script restates the cropping rule and proves it
by rebuilding every shipped file (`verify`) before it is used for new windows:
  * boundaries at session start + 15 k seconds, k = 0..60. Session names are Lisbon local
    time: UTC for January to March, UTC + 1 h for the April, May and June panels;
  * a trip's fix i is stamped TIMESTAMP + 15 i; the latest fix at most 14 s old is used;
  * local metres on a sphere of radius 6371 km around traces.traffic.scan.ORIGIN, y carries +300 m;
  * a fix is kept if both offsets from the window centre are within 600 m;
  * the id is <row of train.csv, from 1>-<slot where the present unbroken segment starts>;
  * a taxi with two trips at one boundary keeps the later-started one; frames list trips by start time.
The shipped evaluation panels also leave out whole trips that had been seen in some other session.
Those sessions are not all in the package, so `verify` checks that nothing else differs: every
shipped record is rebuilt exactly, and every additional record belongs to a trip that the shipped
panel does not contain at all. For new windows a trip is used in its first session only.

New windows are picked from the May training sessions only, before any replay:
  centres on a 100 m grid inside the 5 km terrain site, window fully inside the site,
  no overlap with the shipped window or with a window already picked, most vehicle
  segments first. No delivery result enters the choice.

  py -3.13 -B -X utf8 review_window_data.py extract RAW.zip   cache the fixes of all sessions (once)
  py -3.13 -B -X utf8 review_window_data.py verify            rebuild the seven shipped files
  py -3.13 -B -X utf8 review_window_data.py build             choose and write the new windows
"""

import sys, io, csv, json, gzip, math, zipfile
from calendar import timegm
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from traces.traffic.scan import ORIGIN

PARTS = ["train", "feb", "mar", "apr", "fresh", "blind", "jan"]
CACHE = ROOT.parent / "审稿补实验_原始数据" / "porto_fixes.npz"
OUT = ROOT / "review_windows"
SX = math.pi * 6371000 / 180
SITE, HALF, COUNT = 2500.0, 600.0, 3


def shipped(part):
    return json.loads(gzip.decompress((ROOT / "src/traces/traffic" / (part + ".json.gz")).read_bytes()))


def sessions():
    out = {}
    for p in PARTS:
        for s in sorted(shipped(p)):
            t = time.strptime(s.split(":")[1], "%Y%m%d_%H%M")
            assert (t.tm_mon, t.tm_mday) <= (3, 28) or 4 <= t.tm_mon <= 6  # away from the clock change
            out[s] = (p, timegm(t) - (3600 if t.tm_mon >= 4 else 0))
    return out


def rows(raw):
    """Yield (row number, record) from train.csv, possibly inside nested zip files."""
    z = zipfile.ZipFile(raw)
    names = z.namelist()
    if "train.csv" not in names:
        inner = next(n for n in names if n.endswith("train.csv.zip") or n.endswith("train.zip"))
        z = zipfile.ZipFile(io.BytesIO(z.read(inner)))
    csv.field_size_limit(1 << 30)
    with z.open(next(n for n in z.namelist() if n.endswith("train.csv"))) as f:
        yield from enumerate(csv.DictReader(io.TextIOWrapper(f, "utf-8", newline="")), 1)


def extract(raw):
    ses = sessions()
    names = sorted(ses)
    start = np.array([ses[s][1] for s in names])
    order = np.argsort(start)
    sorted_start = start[order]
    got = []
    n = 0
    for n, r in rows(raw):
        ts = int(r["TIMESTAMP"])
        poly = r["POLYLINE"]
        size = poly.count("[") - 1
        if size < 1:
            continue
        # sessions whose [start, start+900] meets the trip
        lo = np.searchsorted(sorted_start, ts - 900)
        hi = np.searchsorted(sorted_start, ts + 15 * size, "right")
        if lo >= hi:
            continue
        pts = json.loads(poly)
        assert len(pts) == size
        for j in order[lo:hi]:
            for k in range(61):
                a = int(start[j]) + 15 * k - ts
                if a >= 0 and a // 15 < size:
                    lon, lat = pts[a // 15]
                    got.append((j, k, n, a % 15, lon, lat, int(r["TAXI_ID"]), r["MISSING_DATA"] == "True", ts))
    a = np.array(got, float)
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, fixes=a, names=np.array(names), rows=n)
    print("rows", n, "fixes", len(a), "of flagged trips", int(a[:, 7].sum()))


def load():
    with np.load(CACHE, allow_pickle=False) as z:
        a, names = z["fixes"], z["names"].tolist()
    x = (a[:, 4] - ORIGIN[0]) * SX * math.cos(math.radians(ORIGIN[1]))
    y = (a[:, 5] - ORIGIN[1]) * SX
    return names, a, x, y


def crop(names, a, x, y, cx, cy, keep, once=False):
    """Records of all sessions in `keep` for the window centred at (cx, cy) metres from ORIGIN."""
    ok = (np.abs(x - cx) <= HALF) & (np.abs(y - cy) <= HALF)
    b = a[ok]
    u, v = np.round(x[ok] - cx, 5), np.round(y[ok] - cy + 300.0, 5)
    out = {s: [[] for _ in range(61)] for s in keep}
    seen = {}
    order = np.lexsort((b[:, 2], b[:, 8], b[:, 1], b[:, 0]))  # session, slot, trip start, row
    latest = {(b[i, 0], b[i, 1], b[i, 6]): i for i in order}
    home = {}
    if once:
        when = {j: timegm(time.strptime(q.split(":")[1], "%Y%m%d_%H%M")) for j, q in enumerate(names)}
        for j, n in set(zip(b[:, 0].astype(int), b[:, 2].astype(int))):
            home[n] = min(home.get(n, j), j, key=when.get)
    for i in order:
        if latest[b[i, 0], b[i, 1], b[i, 6]] != i or (once and home[int(b[i, 2])] != int(b[i, 0])):
            continue
        s, k, n = names[int(b[i, 0])], int(b[i, 1]), int(b[i, 2])
        if s not in out:
            continue
        last, first = seen.get((s, n), (-9, 0))
        if last != k - 1:
            first = k
        seen[s, n] = k, first
        out[s][k].append([f"{n}-{first}", float(u[i]), float(v[i]), int(b[i, 3])])
    return out


def verify():
    names, *rest = load()
    bad = 0
    for p in PARTS:
        old = shipped(p)
        new = crop(names, *rest, 0.0, 0.0, sorted(old))
        total = wrong = other = 0
        left_out = set()
        for s in old:
            used = {r[0].split("-")[0] for f in old[s] for r in f}
            for f, g in zip(old[s], new[s]):
                same = [r for r in g if r[0].split("-")[0] in used]
                left_out |= {(s, r[0].split("-")[0]) for r in g if r[0].split("-")[0] not in used}
                other += len(g) - len(same)
                total += len(f)
                # same trips, same order, same ids, ages and coordinates
                wrong += len(f) != len(same) or any(
                    u[0] != v[0] or u[3] != v[3] or max(abs(u[1] - v[1]), abs(u[2] - v[2])) > 2e-5
                    for u, v in zip(f, same)
                )
        bad += wrong
        print(p, "records", total, "frames that differ", wrong, "trips left out by the shipped panel", len(left_out), "records", other)
    return bad


def choose(names, a, x, y):
    may = {i for i, s in enumerate(names) if s.startswith("porto:201405")}
    ok = np.isin(a[:, 0], list(may)) & (np.abs(x) <= SITE) & (np.abs(y) <= SITE)
    j, k, n, u, v = a[ok, 0], a[ok, 1], a[ok, 2], x[ok], y[ok]
    trip = (j * 1e8 + n).astype(np.int64)
    o = np.lexsort((k, trip))
    trip, k, u, v = trip[o], k[o], u[o], v[o]
    follows = np.r_[False, (trip[1:] == trip[:-1]) & (k[1:] == k[:-1] + 1)]
    grid = np.arange(-(SITE - HALF), SITE - HALF + 1, 100.0)
    score = {}
    for cx in grid:
        for cy in grid:
            inside = (np.abs(u - cx) <= HALF) & (np.abs(v - cy) <= HALF)
            score[cx, cy] = int((inside & ~(follows & np.r_[False, inside[:-1]])).sum())
    print("shipped window segments in May", score[0.0, 0.0])
    picked = [(0.0, 0.0)]
    while len(picked) <= COUNT:
        free = [c for c in score if all(max(abs(c[0] - p[0]), abs(c[1] - p[1])) >= 2 * HALF for p in picked)]
        picked.append(max(free, key=lambda c: (score[c], -abs(c[0]) - abs(c[1]), c)))
    return [(c, score[c]) for c in picked[1:]]


def build():
    assert verify() == 0, "the cropping rule does not reproduce the shipped files"
    names, *rest = load()
    OUT.mkdir(exist_ok=True)
    meta = {}
    for tag, (c, n) in zip("BCD", choose(names, *rest)):
        meta[tag] = dict(centre_m=c, may_segments=n)
        for p in PARTS:
            d = crop(names, *rest, *c, sorted(shipped(p)), once=True)
            blob = json.dumps(d, separators=(",", ":")).encode()
            (OUT / f"{tag}_{p}.json.gz").write_bytes(gzip.compress(blob, 9, mtime=0))
            meta[tag][p] = sum(len({r[0] for f in s for r in f}) for s in d.values())
        print(tag, meta[tag])
    (OUT / "windows.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    dict(extract=lambda: extract(sys.argv[2]), verify=lambda: print("differences", verify()), build=build)[sys.argv[1]]()
