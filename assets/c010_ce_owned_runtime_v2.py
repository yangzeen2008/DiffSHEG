"""C/E sealed lifecycle entry boundary. No real worker modes are admitted.

The separate model-free verifier invokes the C/E lifecycle using JSON-only
fixture children. A model/checkpoint/supplied optimizer path is never entered.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract,protocol_sha,require_execution_admission


def run(output):
    require_execution_admission()  # before output allocation or process creation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--describe',action='store_true');p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.describe:
        plan=load_contract()
        print(json.dumps(dict(status='C_E_MODEL_FREE_OWNED_CHAIN_ONLY_REAL_EXECUTION_DISABLED',
            protocol_sha256=protocol_sha(plan),execution_enabled=False,training_authorized=False)))
    else:run(a.out)


if __name__=='__main__':main()
