"""Compact Azure Functions 2019 profiles, with no task or dependency model."""
import csv
import gzip
import hashlib
import io
from pathlib import Path

_DIR=Path(__file__).resolve().parent
_DIGESTS={
    "train": "29694033b59f35d97d6dcc6073955e200bdcb6d5179801f8cb88a01f3bd059b5",
    "val": "dcf0a17085bc0fdf2527ad71bde1c31f211739940a9b028e2b14959ac6872c51",
    "test": "6810d6255040dc5ac74bccb74e6b65770b9903b01745625847290ddae33cc672",
}

def load(part):
    """Return all Day 1 profiles in HashFunction order. See manifest.json for provenance.

    Per row: id/owner/app are hashed source IDs. count is the reported number of
    measurements. average_ms retains a zero mean. seconds is the replay duration
    proxy max(1 ms, average_ms)/1000. No cold-start or transfer time is included.
    """
    if part not in _DIGESTS:raise ValueError('part must be train, val or test')
    data=gzip.decompress((_DIR/(part+'.csv.gz')).read_bytes())
    if hashlib.sha256(data).hexdigest()!=_DIGESTS[part]:raise ValueError('Azure Functions profile checksum mismatch')
    rows=csv.reader(io.StringIO(data.decode('ascii')))
    if next(rows)!=['id','owner','app','count','ms_count_sum']:raise ValueError('Unexpected columns')
    result=[]
    for key,owner,app,n,w in rows:
        ms=int(w)/int(n)
        result.append(dict(id=key,owner=owner,app=app,count=int(n),average_ms=ms,seconds=max(1.,ms)/1000.))
    return result

