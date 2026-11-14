"""Freeze a new disabled C32 runtime, never an enabled plan or user start."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_c32_runtime_v2 import prepare,digest

if __name__=='__main__':
    p=prepare()
    print(json.dumps(dict(status=p['status'],protocol_sha256=digest(p),execution_enabled=False,
        authorization_created=False,model_calls=0,optimizer_updates=0)))
