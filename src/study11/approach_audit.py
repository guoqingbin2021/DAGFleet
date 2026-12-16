"""Decompose the effect of disabling approach credit in the paired V11 logs.

Run python -B study11/approach_audit.py from the evidence root.  Read-only,
standard library only. The optional --test path selects a fresh replay.

Reach means that at least one of a segment's four jobs received computation.
The logs do not contain the slot of the first grant.  The home-position
stratum is a geometric check against stationary aircraft, not a reconstruction
of the moving fleet at the time of a segment's arrival.
"""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean, stdev


BASE = Path(__file__).resolve().parent
N_JOBS = 4
RADIUS = 180
FIELDS = "session seed vehicle job arrived depth cold seconds grants service finish".split()


def static_opportunities():
    # revision.physics.docks and study8.sim.obs add the same world OFFSET.
    # Work in raw trace coordinates and read the station array without imports.
    module = ast.parse((BASE.parent / "revision/physics.py").read_text(encoding="utf8"))
    docks, = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == "docks"]
    array, = [s.value for s in docks.body if isinstance(s, ast.Assign)
              and getattr(s.targets[0], "id", None) == "stations"]
    pads = ast.literal_eval(array.args[0])[:4]
    assert pads == [[-135, 150], [135, 450], [135, 150], [-135, 450]]
    body = gzip.decompress((BASE / "august/tracks.json.gz").read_bytes())
    meta = json.loads((BASE / "august/meta.json").read_bytes())
    assert hashlib.sha256(body).hexdigest() == meta["body_sha256"]
    result = {}
    for session, frames in json.loads(body)["aug"].items():
        assert len(frames) == 61
        visible = defaultdict(dict)
        for t, points in enumerate(frames):
            for raw, x, y, *_ in points:
                assert t not in visible[raw]
                visible[raw][t] = {k for k, pad in enumerate(pads)
                                   if math.dist((x, y), pad) <= RADIUS + 1e-7}
        for raw, cover in visible.items():
            start = min(cover)
            if start == 60:  # Final observation, no admission.
                continue
            feasible = any(pads_here & cover.get(t + 1, set())
                           for t, pads_here in cover.items())
            result[session, session + ":" + raw] = (
                start, len(cover), bool(cover[start]), feasible
            )
    assert len(result) == 3085
    return result


def events(test, arm):
    with gzip.open(test / (arm + ".csv.gz"), "rt", encoding="utf8", newline="") as f:
        rows = csv.reader(f)
        assert next(rows) == FIELDS
        yield from rows


def totals(test, arm):
    rows = {}
    with (test / (arm + ".csv")).open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            key = r["session"], r["seed"]
            assert key not in rows
            assert (int(r["batch"]), int(r["fleet"]), float(r["radius"])) == (4, 4, RADIUS)
            rows[key] = (r["pair_hash"], int(r["admitted"]), int(r["delivered"]))
    assert len(rows) == 560
    return rows


def audit(test):
    assert __debug__, "Run without -O"
    geometry = static_opportunities()
    a, b = (totals(test, arm) for arm in ("df", "nostage"))
    assert a.keys() == b.keys() and all(a[k][:2] == b[k][:2] for k in a)
    counts = defaultdict(Counter)
    runs = defaultdict(Counter)
    seen = set()
    rows = zip(events(test, "df"), events(test, "nostage"), strict=True)
    for key, paired in groupby(rows, key=lambda r: tuple(r[0][:3])):
        session, seed, vehicle = key
        assert key not in seen
        seen.add(key)
        start, n_obs, inside, feasible = geometry[session, vehicle]
        group = list(paired)
        assert len(group) == N_JOBS
        reach = [False, False]
        outcome = Counter(segments=1)
        for j, (x, y) in enumerate(group):
            assert len(x) == len(y) == len(FIELDS)
            assert x[:8] == y[:8] and int(x[3]) == j and int(x[4]) == start
            for side, r in enumerate((x, y)):
                served = int(r[8]) > 0
                assert served == (float(r[9]) > 0)
                assert int(r[10]) < 0 or served
                reach[side] |= served
            on, off = int(x[10]) >= 0, int(y[10]) >= 0
            outcome.update(done_on=on, done_off=off, only_on=on and not off,
                           only_off=off and not on, net=int(on) - int(off))
        outcome.update(reach_on=reach[0], reach_off=reach[1])
        assert n_obs > 1 or not any(reach)
        runs[session, seed].update(outcome)
        membership = ("neither", "off_only", "on_only", "both")[2 * reach[0] + reach[1]]
        labels = ["all", membership, "home_pair" if feasible else "no_home_pair"]
        if n_obs == 1:
            labels.append("one_observation")
        if start == 0:
            labels.append("t0_inside" if inside else "t0_outside")
        for label in labels:
            counts[label].update(outcome)
    assert len(seen) == 15425 and runs.keys() == a.keys()
    by_date = defaultdict(list)
    for k, r in runs.items():
        assert N_JOBS * r["segments"] == a[k][1]
        assert r["done_on"] == a[k][2] and r["done_off"] == b[k][2]
        by_date[k[0].split("_")[0]].append(
            100 * (r["reach_on"] - r["reach_off"]) / r["segments"])
    assert len(by_date) == 28 and all(len(v) == 20 for v in by_date.values())
    daily = [mean(v) for v in by_date.values()]
    half = 2.0518305164802833 * stdev(daily) / math.sqrt(28)  # t(.975, 27)
    columns = "segments reach_on reach_off done_on done_off only_on only_off net".split()
    print("on=df, off=nostage. Segments count segment/draw pairs. done and only count jobs.")
    print("stratum," + ",".join(columns))
    for label in ("all", "both", "on_only", "off_only", "neither", "home_pair",
                  "no_home_pair", "one_observation", "t0_inside", "t0_outside"):
        print(label, *(counts[label][f] for f in columns), sep=",")
    print("Reach gain (mean over dates, pp): %.3f [%.3f, %.3f], positive on %d/28 dates"
          % (mean(daily), mean(daily) - half, mean(daily) + half, sum(d > 0 for d in daily)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=BASE / "test")
    audit(parser.parse_args().test)
