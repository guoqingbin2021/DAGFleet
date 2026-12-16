"""Read sealed Porto traces at their native 15-second interval."""
import gzip,hashlib,json
from pathlib import Path
from functools import lru_cache
from .scan import HERE, SOURCE_SHA, T, N, windows, sha

SPLITS={'train':'train','val':'val','june':'june','test':'jan14','july':'jul13'}
DATA=HERE/'tracks.json.gz'
META=HERE/'meta.json'

@lru_cache(maxsize=1)
def _records():
    body=gzip.decompress(DATA.read_bytes())
    metadata=json.loads(META.read_bytes())
    if sha(body)!=metadata['body_sha256'] or metadata['csv_sha256']!=SOURCE_SHA:
        raise ValueError('Porto checksum mismatch')
    records=json.loads(body)
    if set(records)!=set(SPLITS):
        raise ValueError('Missing Porto split')
    for name,source in SPLITS.items():
        if set(records[name])!=set(windows(source).values()):
            raise ValueError(f'Wrong windows for {name}')
        if any(len(s)!=N+1 for s in records[name].values()):
            raise ValueError(f'Incomplete {name} window')
    return records

def load_tracks(part, slots=N):
    """Return a fresh dict of Frame lists at [0,slots], with no lookahead filter."""
    import numpy as np
    from revision.data_prepare import Frame
    if not isinstance(slots,int) or isinstance(slots,bool) or not 1<=slots<=N:
        raise ValueError(f'slots must be an integer in [1,{N}]')
    records=_records()[part]
    result={}
    for session,seq in records.items():
        frames=[]
        for i,sample in enumerate(seq[:slots+1]):
            ids=[session+':'+row[0] for row in sample]
            pos=np.asarray([row[1:3] for row in sample],float).reshape(-1,2)
            frames.append(Frame(float(i*T),ids,pos,np.zeros(len(ids))))
        result[session]=frames
    return result

