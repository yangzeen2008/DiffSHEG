"""Fresh final7+JSON CPU continuation; real RSS supervision, no CUDA fiction."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_metrics_only_once_lan_v3 as P
from assets import c010_matched_exposure_remaining_once_lan_v1 as A
from assets import c010_matched_exposure_last_metrics_scope_v4 as S
from assets import c010_cpu_only_resource_supervision_v4 as CPU
from assets import c010_matched_exposure_once_lan_v1 as O
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets.c010_matched_exposure_training_v1 import clone,require

PREP=ROOT/'logs/c010_matched_exposure_last_CPU_20261108_v4'
OUTPUT=ROOT/'logs/c010_matched_exposure_last_real_LAN_20261108_once_v4'
CPU_ENTRY=ROOT/'assets/c010_matched_exposure_last_cpu_entry_v4.py'
_base=E.constant_clone(A.validate,{512:0,20:7},globals_changes=dict(PREP=PREP,OUTPUT=OUTPUT))
_parent=clone(P.validate,_validate=_base)

def validate(context,definition):
    material=_parent(context,definition);proof=O.bound_json(definition['partial_metrics_proof'])
    require(proof['status']=='CURRENT23_METRICS_COMPLETE_CPU_TELEMETRY_ADMISSION_STOP'
        and proof['all_current_inputs_size_SHA_match'] is True and proof['metric_packets']==23
        and proof['current_candidate_metric_packets']==13 and len(proof['remaining_metric_jobs'])==7
        and definition['completed_scoring_origin']['jobs']==proof['jobs']
        and definition['completed_scoring_origin']['metrics']==proof['completed_metrics']
        and definition['completed_scoring_origin']['missing_jobs']==proof['remaining_metric_jobs']
        and definition['carried_research_seconds']==proof['carried_research_seconds']
        and definition['carried_evaluation_seconds']==proof['carried_evaluation_seconds']
        and definition['continuation_phase_caps']==proof['continuation_phase_caps'],
        'Only missing7 and original JSON; completed13 never measured again')
    return material

class Job(P.Job):
    read_telemetry=CPU.read_cpu_telemetry
    _completed=E.constant_clone(P.Job.validate_completion,{21:8})
    def validate_completion(self,expected):
        result=self._completed(expected)
        require(result['current_worker_new_metric_producers']==7 and len(result['CPU_exit_receipts'])==8,
            'Actual7 metric and1 JSON exits, never claim21 fresh CPU exits')
        return dict(result,worker=dict(pid=self.registration['pid'],create_time=self.registration['create_time']),family=str(self.root))

_grant=clone(O.grant_for,E=SimpleNamespace(manifest=S.manifest),CPU_ENTRY=CPU_ENTRY)
_register=clone(O.V.register,grant_for=_grant)
_run=E.constant_clone(O.V.run_stage,{10800:7200},globals_changes=dict(__file__=__file__,register=_register,FullJob=Job,FullOwnerSupervisor=CPU.Supervisor))
def run_stage(root,stage,contract,meta,quota,limits,started):
    definition=O.bound_json(meta['definition_binding'])
    contract.update(completed_risk_origin=definition['completed_risk_origin'],completed_scoring_origin=definition['completed_scoring_origin'],
        current_worker_capabilities=dict(models=False,checkpoint_reads=False,generation=False,risk_forwards=False,CPU_metrics=True))
    return _run(root,stage,contract,meta,quota,limits,started)

owner=clone(A.owner,PREP=PREP,OUTPUT=OUTPUT,validate=validate,run_stage=run_stage)
child=clone(A.child,PREP=PREP,OUTPUT=OUTPUT,validate=validate,S=S)

if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child') and 'torch' not in sys.modules,'Fresh final CPU-only role')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if sys.argv[1]=='--owner':
        result=owner(sys.argv[2]);raise SystemExit(0 if result['status'].startswith('COMPLETE_') else 1)
    child(sys.argv[2])
