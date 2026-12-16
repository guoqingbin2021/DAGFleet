"""DAGFleet 10. Separate experimental track; study8 artifacts are read-only."""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['DAGFLEET_OFFLINE']='1'
from pathlib import Path
BASE=Path(__file__).resolve().parent
