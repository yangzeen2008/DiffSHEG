"""Fresh bounded continuation; frozen v1 STOP and all its sources preserved."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_remaining_once_lan_v1 as A
from assets import c010_matched_exposure_remaining_risk_scope_v2 as S
from assets import c010_matched_exposure_once_lan_v1 as O
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets.c010_matched_exposure_training_v1 import clone,require,SHORT_LIMITS

PREP=ROOT/'logs/c010_matched_exposure_remaining_evaluation_CPU_20261108_v2'
OUTPUT=ROOT/'logs/c010_matched_exposure_remaining_evaluation_real_LAN_20261108_once_v2'
CPU_ENTRY=A.CPU_ENTRY
_validate=clone(A.validate,PREP=PREP,OUTPUT=OUTPUT)

def validate(context,definition):
    material=_validate(context,definition)
    previous=O.bound_json(definition['previous_attempt_STOP_proof'])
    require(previous['status']=='DIRECT_REMAINING_RISK_GLOBAL_COPY_NAMEERROR_STOP'
        and previous['all10_carried_E9_metric_size_SHA_match'] is True
        and previous['new_risk_native_terminal_count'] is None
        and definition['carried_research_seconds']==previous['carried_research_seconds']
        and definition['carried_evaluation_seconds']==previous['carried_evaluation_seconds']
        and definition['continuation_phase_caps']==previous['continuation_phase_caps']
        and definition['carried_material_preparation_seconds']==previous['carried_material_preparation_seconds'],
        'Latest STOP actual/conservative debits retained; no reused claim or clock')
    return material

_grant=clone(O.grant_for,E=SimpleNamespace(manifest=S.manifest),CPU_ENTRY=CPU_ENTRY)
_register=clone(O.V.register,grant_for=_grant)
run_stage=E.constant_clone(O.V.run_stage,{10800:7200},globals_changes=dict(__file__=__file__,register=_register,FullJob=A.Job,FullOwnerSupervisor=O.Supervisor))
owner=clone(A.owner,PREP=PREP,OUTPUT=OUTPUT,validate=validate,run_stage=run_stage)
child=clone(A.child,PREP=PREP,OUTPUT=OUTPUT,validate=validate,S=S)

if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact remaining v2 entry')
    require('torch' not in sys.modules,'Fresh role before neural imports')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    if sys.argv[1]=='--owner':
        result=owner(sys.argv[2]);raise SystemExit(0 if result['status'].startswith('COMPLETE_') else 1)
    child(sys.argv[2])
