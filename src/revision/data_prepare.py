"""Verified FHWA NGSIM replay, WfCommons 1.5 graphs and the frozen site grid.

Use `python -m revision.data_prepare` to check all resources. This module never
changes the original data directory. Downloaded copies and recovered files go
under revision/data_sources. Runs with verified local files need no connection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.parse
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data"
CACHE = Path(__file__).resolve().parent / "data_sources"
SPEC = json.loads((CACHE / "checksums.json").read_bytes())
WF_REV = "c777f8ecee2b189ca16b00145109de926c9e53e9"
LICENSE_REV = "d47d67174c7789a635f0c51f28640e35e5b9c3fe"
FHWA = "https://data.transportation.gov/resource/8ect-6jqj.json"
SPLIT = {"train": ("i-80",), "val": ("us-101",), "test": ("lankershim", "peachtree")}
COLUMNS = ("vehicle_id", "frame_id", "global_time", "local_x", "local_y", "v_vel", "location")
# SHA-256 of sorted column tuples. Multiplicity matters, response order does not.
TRAFFIC = {
    "i-80": ("independent_i80_20261104/measured_15s_rows.json", 30425,
             "b10934d72c061bb2fe657a09b8a8cf06e0b080ab66e5afd19a3c64db07e7135d"),
    "us-101": ("middleware_windows_20261104/us-101_15s.json", 31984,
               "f1b62e96be1f3ef03dd7918088dd8bd27038a2be68a29477b933c2bad18ba859"),
    "lankershim": ("middleware_windows_20261104/lankershim_15s.json", 10721,
                   "349f0636886147e58f41861c33939064675c1814a6ca8d8c7cf01574b5ba295d"),
    "peachtree": ("ngsim/peachtree_15s.json", 5806,
                  "6641bd47c1d5109833df0c5212c9b0558dbb54a1af6d427cf243b825be28a68b"),
}


@dataclass(frozen=True)
class Frame:
    """One observed boundary. Locations and speeds retain their original scale."""
    time: float
    ids: list[str]
    positions: np.ndarray
    speeds: np.ndarray


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _save(p: Path, payload: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as w:
        temp = Path(w.name)
        w.write(payload)
    try:
        os.replace(temp, p)
    finally:
        temp.unlink(missing_ok=True)


def _get(url: str) -> bytes:
    if os.environ.get("DAGFLEET_OFFLINE") == "1":
        raise FileNotFoundError("Missing dataset in offline mode: " + url)
    import requests
    for trial in range(4):
        try:
            response = requests.get(url, timeout=(15, 120))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if trial == 3:
                raise
            time.sleep(2 ** trial)


def _url(site: str) -> str:
    return FHWA + "?" + urllib.parse.urlencode({
        "$where": f"location='{site}' AND global_time % 15000 = 0",
        "$select": ",".join(COLUMNS), "$order": "global_time,vehicle_id", "$limit": "100000",
    })


def _traffic_records(site: str):
    suffix, count, expected = TRAFFIC[site]
    target = CACHE / f"{site}_15s.json"
    errors = []
    for path in (LOCAL / "raw" / suffix, target, None):
        if path is not None and not path.exists():
            continue
        payload = _get(_url(site)) if path is None else path.read_bytes()
        try:
            rows = sorted(tuple(str(r[c]) for c in COLUMNS) for r in json.loads(payload))
            digest = _sha(json.dumps(rows, separators=(",", ":")).encode())
            if len(rows) != count or digest != expected:
                raise ValueError(f"expected {count} records and {expected}, found {len(rows)} and {digest}")
        except (KeyError, ValueError, TypeError) as exc:
            errors.append(f"{path or site}: {exc}")
            continue
        if path is None:
            _save(target, payload)
        return rows
    raise ValueError("No verified records available. " + " | ".join(errors))


def _frames(site: str, rows):
    # Each source was recorded at 10 Hz. Restarted frame indices identify
    # separate takes even when the published global timestamps overlap.
    sessions = defaultdict(lambda: defaultdict(dict))
    for vehicle, frame, stamp, x, y, v, name in sorted(set(rows)):
        ts, index = int(stamp), int(frame)
        if name != site or ts % 15000:
            raise ValueError(f"Location or sampling mismatch in {site}")
        current = sessions[ts - 100 * index][ts]
        if vehicle in current:
            raise ValueError(f"Ambiguous observation for {site}/{vehicle}/{ts}")
        current[vehicle] = (float(x), float(y), float(v))
    traces = {}
    for n, (_, times) in enumerate(sorted(sessions.items())):
        key = f"{site}:{n}"
        seq, entered = [], {}
        prev = set()
        for ts, observations in sorted(times.items()):
            if seq and ts / 1000 - seq[-1].time != 15:
                raise ValueError(f"Gap within {key}, cannot interpolate or concatenate")
            order = sorted(observations, key=int)
            for vehicle in order:
                if vehicle not in prev:
                    entered[vehicle] = ts
            ids = [f"{key}:{vehicle}:{entered[vehicle]}" for vehicle in order]
            xyz = np.asarray([observations[vehicle] for vehicle in order], dtype=np.float64) * 0.3048
            if not np.isfinite(xyz).all() or (xyz[:, 2] < 0).any():
                raise ValueError(f"Invalid field in {key} at {ts}")
            seq.append(Frame(ts / 1000, ids, xyz[:, :2].copy(), xyz[:, 2].copy()))
            prev = set(order)
        traces[key] = seq
    return traces


def load_tracks(split: str) -> dict[str, list[Frame]]:
    """Read exactly one spatial split. No train-time access to test records."""
    if split not in SPLIT:
        raise ValueError(f"Unknown split {split!r}")
    return {key: seq for site in SPLIT[split]
            for key, seq in _frames(site, _traffic_records(site)).items()}


def _workflow_url(rel):
    rev = LICENSE_REV if rel == "LICENSE" else WF_REV
    return f"https://raw.githubusercontent.com/wfcommons/WfInstances/{rev}/{rel}"


def _wf_bytes(rel: str, expected: str, local: Path, cache: Path) -> bytes:
    for p in (local / rel, cache / rel, None):
        if p is not None and not p.exists():
            continue
        b = p.read_bytes() if p is not None else _get(_workflow_url(rel))
        # Reproduce the original Windows checkout byte for byte; workflow IDs
        # in this repository are content hashes, including line endings.
        if _sha(b) != expected:
            b = b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if _sha(b) == expected:
            return b
    raise ValueError(f"Snapshot checksum mismatch for {rel}")


@lru_cache(maxsize=1)
def workflow_root() -> Path:
    local, cache = LOCAL / "raw" / "wfinstances", CACHE / "wfinstances"
    keys = SPEC["workflow_crlf_sha256"]
    def intact(folder):
        known = {k for k in keys if k.endswith(".json")}
        actual = {p.relative_to(folder).as_posix() for p in folder.glob("pegasus/*/*.json")}
        return actual == known and all((folder / k).is_file() and
                                        _sha((folder / k).read_bytes()) == h for k, h in keys.items())
    if intact(local):
        return local / "pegasus"
    if not intact(cache):
        def fetch(k):
            p = cache / k
            if not p.exists() or _sha(p.read_bytes()) != keys[k]:
                _save(p, _wf_bytes(k, keys[k], local, cache))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, keys))
        if not intact(cache):
            raise RuntimeError("Unexpected files or checksum mismatch in workflow cache")
    return cache / "pegasus"


@lru_cache(maxsize=1)
def workflow_archive():
    """Original real DAG parser, fixed topology-disjoint split and train-only scales."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from diffu_spot.real_workflows import RealWorkflowArchive
    archive = RealWorkflowArchive(workflow_root(), split_seed=7)
    seen = set()
    for key, expected in zip(("train", "val", "test"), (30, 9, 13)):
        group = archive.splits[key]
        signatures = {w.topology_id for w in group}
        if seen & signatures or len(group) != expected:
            raise ValueError(f"Topology split mismatch in {key}")
        seen.update(signatures)
    return archive


def site_path(name: str = "dem_terrain.npz") -> Path:
    """Use the project's original site, never a substitute elevation product."""
    key = {"dem_terrain.npz": "terrain_sha256", "map.osm": "osm_sha256"}[name]
    for p in (LOCAL / name, CACHE / name):
        if p.exists() and _sha(p.read_bytes()) == SPEC[key]:
            return p
    with zipfile.ZipFile(CACHE / "site.zip") as z:
        b = z.read(name)
    if _sha(b) != SPEC[key]:
        raise ValueError(f"Corrupt frozen site archive member {name}")
    _save(CACHE / name, b)
    return CACHE / name


def prepare():
    """Validate source metadata and lengths only. No test outcomes are computed."""
    result = {"splits": {}, "traffic": {}, "workflow_revision": WF_REV,
              "workflow_license_revision": LICENSE_REV, "source_checksums": SPEC,
              "traffic_doi": "10.21949/1504477", "traffic_license": "CC BY-SA 3.0",
              "coordinates": "NGSIM Local_X, Local_Y in feet times 0.3048; no rescaling or interpolation"}
    for split in SPLIT:
        tracks = load_tracks(split)
        result["splits"][split] = {}
        for key, seq in tracks.items():
            xy = np.vstack([f.positions for f in seq])
            counts = list(map(lambda f: len(f.ids), seq))
            result["splits"][split][key] = {"boundaries": len(seq), "start_s": seq[0].time,
                "end_s": seq[-1].time, "n_min": min(counts), "n_max": max(counts),
                "xy_min_m": xy.min(axis=0).tolist(), "xy_max_m": xy.max(axis=0).tolist()}
        for site in SPLIT[split]:
            count, checksum = TRAFFIC[site][1:]
            unique = sum(len(f.ids) for k, seq in tracks.items() if k.split(":")[0] == site for f in seq)
            result["traffic"][site] = {"url": _url(site), "raw_rows": count, "duplicate_rows": count - unique,
                                      "canonical_sha256": checksum}
    archive = workflow_archive()
    result["workflow_manifest"] = archive.fingerprint
    result["workflow_splits"] = {k: [w.workflow_id for w in v] for k, v in archive.splits.items()}
    result["workflow_normalizer"] = archive.normalization
    result["workflow_root"] = str(workflow_root())
    result["terrain_path"], result["osm_path"] = str(site_path()), str(site_path("map.osm"))
    with np.load(result["terrain_path"], allow_pickle=False) as grid:
        z = grid["heights"]
        if not np.isfinite(z).all() or z.shape != (256, 256):
            raise ValueError("Invalid terrain grid")
        result["elevation_range"] = [float(z.min()), float(z.max())]
    digest = _sha(json.dumps({"traffic": result["traffic"], "pinned": SPEC, "split": SPLIT},
                             sort_keys=True, separators=(",", ":")).encode())
    result["input_sha256"] = digest
    _save(CACHE / "prepared.json", (json.dumps(result, indent=2) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Require cached resources")
    args = parser.parse_args()
    if args.offline:
        os.environ["DAGFLEET_OFFLINE"] = "1"
    data = prepare()
    print("Verified sources:", data["input_sha256"])
    print("Trace lengths:", {k: {s: v['boundaries'] for s, v in rows.items()} for k, rows in data["splits"].items()})
    print("Workflow counts:", {k: len(v) for k, v in data["workflow_splits"].items()})
