"""Freeze the independent, disabled CE2 implementation; never make a permit."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce2_contract import candidate_from_history,PROTOCOL,protocol_sha
from utils.c010_es_owned_process import file_binding,bounded_json

FILES=('utils/c010_ce2_contract.py','utils/c010_ce2_evaluation.py','utils/c010_ce2_capture.py',
       'utils/c010_ce2_stages.py','utils/c010_ce2_owner.py','utils/c010_ce2_consumer.py',
       'assets/c010_ce2_runtime_v1.py','assets/c010_ce2_owner_v1.py','assets/prepare_c010_ce2_v1.py',
       'utils/c010_arm_dual_executor.py','utils/c010_arm_zero_update_pipeline.py',
       'utils/c010_ce_live_outputs.py','utils/c010_ce_production_owner.py')


def main():
    p=candidate_from_history([file_binding(ROOT/f) for f in FILES])
    PROTOCOL.parent.mkdir(parents=True,exist_ok=False);bounded_json(PROTOCOL,p)
    print(json.dumps(dict(status=p['status'],protocol_sha256=protocol_sha(p),execution_enabled=False,authorization_created=False)))


if __name__=='__main__':main()
