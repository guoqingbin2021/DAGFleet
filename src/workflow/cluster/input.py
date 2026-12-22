"""Alibaba Group, cluster-trace-v2018. Stage-level DAG sample.
https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018
The included extract retains the first 256 graphs passing the structural checks."""

import collections
import csv
import hashlib
import heapq
import os
from pathlib import Path
import re
import tarfile
import io
import zlib

URL = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/batch_task.tar.gz"
ARCHIVE_SHA256 = "7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6"
PREFIX_SHA256 = "59b16d64457e286a1ea0822573d61f2337fa9bb06e23325fdfc6f1202cd42b9a"
CSV_SHA256 = "479ad837ab60d492b16578d9bbb6fbdac4e75dc483bad9257a57a6ca3f2081ea"
SHA256 = CSV_SHA256
CACHE = Path(__file__).with_name("batch_task.prefix")
N = 256


def _prefix():
    if CACHE.exists():
        data = CACHE.read_bytes()
    else:
        if os.environ.get("DAGFLEET_OFFLINE") == "1":
            raise FileNotFoundError(CACHE)
        import requests

        with requests.get(
            URL, headers={"Range": "bytes=0-1048575"}, stream=True, timeout=(15, 60)
        ) as r:
            r.raise_for_status()
            blob = r.raw.read(1048576)
        if hashlib.sha256(blob).hexdigest() != PREFIX_SHA256:
            raise ValueError("unexpected Alibaba archive prefix")
        head = zlib.decompressobj(31).decompress(blob, 1049088)
        info = tarfile.TarInfo.frombuf(head[:512], "ascii", "strict")
        if info.name != "batch_task.csv" or info.size != 802261444:
            raise ValueError("Alibaba member mismatch")
        data = head[512:]
    if hashlib.sha256(data).hexdigest() != CSV_SHA256:
        raise ValueError("unexpected Alibaba input digest")
    if not CACHE.exists():
        temp = CACHE.with_suffix(".%d.tmp" % os.getpid())
        temp.write_bytes(data)
        os.replace(temp, CACHE)
    return data


def _graph(job, rows):
    if len(rows) < 2:
        return "singleton"
    stages = {}
    for name, num, j, kind, status, start, end, cpu, mem in rows:
        match = re.fullmatch(r"([A-Za-z])(\d+)((?:_\d+)*)", name)
        if not match:
            return "unnamed"
        if status != "Terminated" or not num.isdigit() or int(num) < 1:
            return "unfinished_or_empty"
        if not start.isdigit() or not end.isdigit() or int(end) <= int(start):
            return "invalid_duration"
        i = int(match[2])
        pred = list(map(int, match[3].split("_")[1:]))
        if i in stages or len(set(pred)) != len(pred):
            return "duplicate"
        stages[i] = (pred, match[1], int(num), int(start), int(end), name)
    if set(stages) != set(range(1, len(stages) + 1)):
        return "missing_stage"
    kids = collections.defaultdict(list)
    degree = {}
    for i, t in stages.items():
        degree[i] = len(t[0])
        for j in t[0]:
            if j not in stages:
                return "missing_parent"
            kids[j].append(i)
    if not kids:
        return "no_edge"
    order = []
    queue = [i for i in stages if not degree[i]]
    heapq.heapify(queue)
    while queue:
        i = heapq.heappop(queue)
        order.append(i)
        for k in kids[i]:
            degree[k] -= 1
            if degree[k] == 0:
                heapq.heappush(queue, k)
    if len(order) != len(stages):
        return "cycle"
    index = {k: i for i, k in enumerate(order)}
    vals = [stages[k] for k in order]
    return dict(
        id=job,
        family="alibaba2018",
        parents=[sorted(index[p] for p in x[0]) for x in vals],
        seconds=[float(x[4] - x[3]) for x in vals],
        types=[x[1] for x in vals],
        instances=[x[2] for x in vals],
        names=[x[5] for x in vals],
        starts=[x[3] for x in vals],
        ends=[x[4] for x in vals],
    )


def load_graphs():
    import gzip, json

    data = gzip.decompress(Path(__file__).with_name("stages.json.gz").read_bytes())
    if (
        hashlib.sha256(data).hexdigest()
        != "9e79a21e637d320a780cc109fee12677e664cb812bbde68e038901b50011b3db"
    ):
        raise ValueError("Unexpected Alibaba stage sample")
    return json.loads(data)


def extract_source_graphs():
    groups = collections.defaultdict(list)
    text = _prefix().rsplit(b"\n", 1)[0].decode("ascii")
    for row in csv.reader(io.StringIO(text)):
        if len(row) != 9:
            raise ValueError("Alibaba column count")
        groups[row[2]].append(row)
    groups.popitem()
    graphs = []
    reasons = collections.Counter()
    for job, rows in groups.items():
        item = _graph(job, rows)
        if isinstance(item, str):
            reasons[item] += 1
            continue
        graphs.append(item)
        if len(graphs) == N:
            break
    if len(graphs) != N:
        raise ValueError("insufficient complete jobs")
    if __name__ == "__main__":
        print("exclusions:", dict(reasons))
    return graphs


if __name__ == "__main__":
    g = load_graphs()
    print(
        "jobs",
        len(g),
        "first",
        g[0]["id"],
        "last",
        g[-1]["id"],
        "stages",
        sum(len(r["seconds"]) for r in g),
        "instances",
        sum(sum(r["instances"]) for r in g),
        "multistage instances",
        sum(i > 1 for r in g for i in r["instances"]),
        "overlap jobs",
        sum(
            any(r["starts"][i] < r["ends"][j] for i, ps in enumerate(r["parents"]) for j in ps)
            for r in g
        ),
    )
