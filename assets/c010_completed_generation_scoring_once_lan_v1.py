"""One fresh risk/scoring role for this task's immutable completed all30."""
import copy
import json
import os
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_completed_training_evaluation_once_lan_v1 as N
from assets import c010_antithetic_full_pair_once_lan_v4 as V
from assets import c010_antithetic_full_evaluation_scope_v1 as E
from assets import c010_completed_generation_scoring_scope_v1 as S
from utils import c010_auxiliary_bundle_prepare_v1 as C

PREP=ROOT/'logs/c010_completed_generation_scoring_CPU_20261108_v1'
OUTPUT=ROOT/'logs/c010_completed_generation_scoring_real_LAN_20261108_once_v1'
CPU_ENTRY=ROOT/'assets/c010_completed_generation_scoring_cpu_entry_lan_v1.py'


def validate_start(context,definition):
    V.require(context['schema']=='c010_completed_generation_scoring_start_v1'
              and context['formal_start_authorized'] is True and context['evaluation_authorized'] is True
              and context['training_authorized'] is False and context['single_attempt'] is True
              and context['automatic_retry'] is False and bool(context['user_instruction'].strip())
              and Path(context['output_root']).resolve()==OUTPUT and context['limits']==V.FULL_LIMITS,
              'Fresh authorized scoring-only continuation; no new training or generation')
    V.require(context['definition_binding']==V.binding(PREP/'definition.json')
              and context['definition_sha256']==V.canonical_sha(definition),'Exact current definition binding')
    baseline_context=V.bound_json(definition['baseline_context'])
    baseline=V.bound_json(baseline_context['definition_binding'])
    N.validate_start(baseline_context,baseline)  # Metadata validation, not reuse of its old role/grant.
    V.require(definition['origin']==baseline['origin'] and definition['endpoints']==baseline['endpoints']
              and definition['immutable_snapshots']==baseline['immutable_snapshots'],
              'Exact completed training provenance, all eleven immutable bindings and e014 endpoints')
    clean=copy.deepcopy(definition['evaluation_definition'])
    del clean['completed_generation_origin'];del clean['continuation_phase_caps']
    V.require(clean==baseline['evaluation_definition'],'Only provenance and decreasing phase budgets added')
    previous=V.bound_json(definition['previous_evaluation_result'])
    proof=V.bound_json(definition['post_exit_proof'])
    clocks=V.bound_json(definition['previous_clock_binding'])
    V.require(previous['status']=='STOP' and previous['actual_updates_certified']==1510
              and previous['additional_updates']==0 and previous['possible_partial_step'] is False
              and previous['immutable_full_SHA_readbacks']==baseline['immutable_snapshots'],
              'Last actual STOP, zero extra updates and final eleven SHA observations preserved')
    V.require(proof['all_identities_exited'] is True and proof['probe_identity_exited'] is True
              and proof['all_30_capture_SHA_match'] is True and proof['probe_native_exit']==0
              and proof['controller_matching_identity_alive'] is False
              and all(row['match'] is True for row in proof['captures']), 'Actual generation SHA and creation identity exits')
    debit=max(1.,proof['elapsed_seconds'])  # Preserve timer's raw zero; conservative one-second accounting floor.
    V.require(definition['carried_research_seconds']==previous['cumulative_research_elapsed_seconds']+debit
              and definition['carried_evaluation_seconds']==previous['cumulative_evaluation_seconds']+debit,
              'Same original cumulative budgets, including post-exit observation')
    setup=clocks['previous_claim']['carried_evaluation_seconds']+clocks['first_capture_mtime']+2-clocks['previous_owner_create_time']+debit
    caps=definition['evaluation_definition']['continuation_phase_caps']
    V.require(caps==dict(SETUP=180-setup,GENERATE_ALL30=2400-previous['elapsed_seconds']-debit)
              and 0<caps['SETUP']<180 and 0<caps['GENERATE_ALL30']<2400,
              'Conservative observed setup bound and spent-generation wall, never renewed phases')
    origin=definition['evaluation_definition']['completed_generation_origin']
    V.require(origin['carried_evaluation_seconds']==definition['carried_evaluation_seconds'],
              'The fresh identity issue time is distinct from cumulative evaluation accounting')
    packet=V.bound_json(origin['generation_packet']);stop=V.bound_json(origin['risk_STOP'])
    V.require(stop['risk_root_calls']==stop['rows']==0 and stop['whole_root_calls']==24000,
              'Prior fixed grid has zero forwards/rows, not a partially repeated risk experiment')
    V.require(packet['model_calls']==packet['generation_model_calls']==24000
              and packet['training_model_calls']==packet['label_payload_reads']==0,'Observed complete generation count')
    C.check_generation_barrier(packet['receipts'])
    V.require(origin['captures']==[row['binding'] for row in proof['captures']]
              and {r['file']['path']:r['file'] for r in packet['receipts']}=={r['path']:r for r in origin['captures']},
              'Exact same thirty predictions, no resampling or selection')
    source_slots=V.bound_json(origin['saved_endpoints'])
    V.require(source_slots=={slot:dict(copy.deepcopy(definition['endpoints'][arm]),arm=slot,source_arm=arm)
                            for slot,arm in E.SLOTS.items()},'Generation used exactly the completed I/AT e014s')
    V.require(all(definition['source_bindings'].get(k)==v for k,v in baseline['source_bindings'].items()),
              'All original seventy source pins unchanged')
    for name,sha in definition['source_bindings'].items():
        V.require(V.binding(ROOT/name)['sha256']==sha,'Current exact source closure: '+name)


class SharedQuota(N.SharedContinuationQuota):
    def __init__(self,root):
        super().__init__(root);self.generation=V.FamilyQuota(S.GENERATION_FAMILY)

    def scan(self,root=None):
        V.require(not self.stopped,'Shared quota STOP remains terminal')
        try:
            total=super().scan(root)+self.generation.scan()
            self.maximum=max(self.maximum,total)
            self.last['generation_family_named_bytes']=self.generation.last['named_bytes']
            self.last['total_named_bytes']=total
            V.require(total<=32<<30,'Training, previous generation and new scoring share one 32GiB')
            return total
        except BaseException:self.stopped=True;raise

    def receipt(self):
        result=super().receipt();result['scope']='THREE_CURRENT_TASK_FAMILIES_SHARE_ORIGINAL_32GIB'
        result['completed_generation']=self.generation.receipt();return result


def protocol(definition,**kwargs):
    result=E.protocol_from_definition(definition,**kwargs)
    result['completed_generation_origin']=copy.deepcopy(definition['completed_generation_origin'])
    result['continuation_phase_caps']=copy.deepcopy(definition['continuation_phase_caps'])
    result['continuation_issued']=kwargs['worker_active_started']+definition['completed_generation_origin']['carried_evaluation_seconds']
    return result


_grant=E.clone(V.grant_for,E=types.SimpleNamespace(current_manifest=S.manifest),CPU_ENTRY=CPU_ENTRY)
_register=E.clone(V.register,grant_for=_grant)
_run_stage=E.clone(V.run_stage,register=_register,__file__=__file__)
_child=E.clone(V.child,validate_start=validate_start,PairEvaluationServices=S.EvaluationServices,evaluation_port=S.evaluation_port)
child=E.clone(N.child,_child=_child)


def write_packet(path,value):
    if Path(path)==OUTPUT/'owner_result.json':
        value=copy.deepcopy(value)
        risk=None
        if value['error'] is None:risk=768
        else:
            stop=OUTPUT/'evaluation/fixed_risk/STOP.json'
            if stop.exists():risk=json.loads(stop.read_text())['risk_root_calls']
        value['generation_count_origin']='CARRIED_SAME_TASK_REAL_ALL30_NO_REPEAT'
        value['carried_generation_root_calls']=24000
        value['new_generation_root_calls']=0
        value['new_risk_root_calls']=risk
        value['new_training_updates']=0
        value['whole_comparison_root_calls']=None if risk is None else 24000+risk
    return V.write_packet(path,value)


_v=types.SimpleNamespace(**dict(vars(V),write_packet=write_packet))
_e=types.SimpleNamespace(**dict(vars(E),protocol_from_definition=protocol))
owner=E.clone(N.owner,V=_v,E=_e,OUTPUT=OUTPUT,PREP=PREP,validate_start=validate_start,
              SharedContinuationQuota=SharedQuota,_run_stage=_run_stage)


if __name__=='__main__':
    V.require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact no-new-generation entry')
    V.require('torch' not in sys.modules,'Configure before numerical import')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    (owner if sys.argv[1]=='--owner' else child)(sys.argv[2])
