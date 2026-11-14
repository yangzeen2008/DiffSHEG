"""Fresh CPU-only original-metrics completion, without any neural replay."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_remaining_once_lan_v1 as A
from assets import c010_matched_exposure_metrics_only_scope_v3 as S
from assets import c010_matched_exposure_once_lan_v1 as O
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets.c010_matched_exposure_training_v1 import clone,require

PREP=ROOT/'logs/c010_matched_exposure_metrics_only_CPU_20261108_v3'
OUTPUT=ROOT/'logs/c010_matched_exposure_metrics_only_real_LAN_20261108_once_v3'
CPU_ENTRY=ROOT/'assets/c010_matched_exposure_metrics_only_cpu_entry_v3.py'
_validate=E.constant_clone(A.validate,{512:0},globals_changes=dict(PREP=PREP,OUTPUT=OUTPUT))

def validate(context,definition):
    material=_validate(context,definition);proof=O.bound_json(definition['complete_risk_proof'])
    require(proof['status']=='ALL_CURRENT_RISK_ROWS_PERSISTED_NEURAL_WORK_COMPLETE_ACCOUNTING_STOP'
        and proof['all_parts_size_SHA_match'] is True and proof['risk_rows']==11136 and proof['parts_count']==44
        and proof['raw_native_risk_root_calls']==768 and proof['current_worker_new_risk_root_calls']==512
        and proof['raw_native_whole_root_calls']==24512 and proof['accounting_gap_carried_E9_risk_calls']==256
        and proof['derived_complete_comparable_root_calls']==24768 and proof['unpersisted_rows']==0,
        'Complete actual neural work, no new model/risk/generation calls authorized')
    require(definition['carried_research_seconds']==proof['carried_research_seconds']
        and definition['carried_evaluation_seconds']==proof['carried_evaluation_seconds']
        and definition['continuation_phase_caps']==proof['continuation_phase_caps']
        and definition['carried_material_preparation_seconds']==proof['carried_material_preparation_seconds']
        and definition['completed_risk_origin']['parts']==proof['parts']
        and definition['completed_risk_origin']['row_canonical_sha256']==proof['row_canonical_sha256'],
        'Exact persisted rows and strictly carried clocks; preserve raw counter and UNKNOWN')
    return material

class Job(A.Job):
    def validate_completion(self,expected):
        require(expected['stage']=='EVALUATE','CPU metrics only')
        packet=O.V.R.read_json(self.root/'evaluation/pair_completion.json')
        require({k:packet[k] for k in expected}==expected
            and packet['worker']==dict(pid=self.registration['pid'],create_time=self.registration['create_time']),
            'Exact current CPU terminal identity')
        result=packet['result']
        require(result['status']=='COMPLETE_CURRENT_CPU_METRICS_NUMERICS_NOT_NEURAL_RUNTIME_ADMISSION'
            and result['counts']==N.COUNTS and result['torch_imported'] is False
            and result['current_worker_new_model_calls']==result['current_worker_new_generation_root_calls']==result['current_worker_new_risk_root_calls']==0
            and result['updates']==result['VJPs']==0 and result['checkpoint_reads']==0
            and result['current_CPU_RNG_restored'] is True and result['NumPy_error_flags_restored'] is True
            and result['source_risk_phase_RNG_restored'] is None,'Current CPU facts cannot certify prior neural host state')
        require(len(result['CPU_exit_receipts'])==21 and all(x['exits']['all_recorded_owned_identities_exited'] for x in result['CPU_exit_receipts'])
            and packet['CPU_identities']=={str(k):v for k,v in self.identities().items()},'All21 CPU descendants naturally exited')
        return result

_grant=clone(O.grant_for,E=SimpleNamespace(manifest=S.manifest),CPU_ENTRY=CPU_ENTRY)
_register=clone(O.V.register,grant_for=_grant)
_run=E.constant_clone(O.V.run_stage,{10800:7200},globals_changes=dict(__file__=__file__,register=_register,FullJob=Job,FullOwnerSupervisor=O.Supervisor))
def run_stage(root,stage,contract,meta,quota,limits,started):
    definition=O.bound_json(meta['definition_binding'])
    contract['completed_risk_origin']=definition['completed_risk_origin']
    contract['current_worker_capabilities']=dict(models=False,checkpoint_reads=False,generation=False,risk_forwards=False,CPU_metrics=True)
    return _run(root,stage,contract,meta,quota,limits,started)

owner=clone(A.owner,PREP=PREP,OUTPUT=OUTPUT,validate=validate,run_stage=run_stage)
child=clone(A.child,PREP=PREP,OUTPUT=OUTPUT,validate=validate,S=S)

if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child') and 'torch' not in sys.modules,'Fresh CPU-only continuation role')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if sys.argv[1]=='--owner':
        result=owner(sys.argv[2]);raise SystemExit(0 if result['status'].startswith('COMPLETE_') else 1)
    child(sys.argv[2])
