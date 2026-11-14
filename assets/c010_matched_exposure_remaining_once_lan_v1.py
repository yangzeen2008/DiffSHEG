"""One evaluation-only continuation; no training branch and no sampler replay."""
import copy
import json
import os
from pathlib import Path
import secrets
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_once_lan_v1 as O
from assets import c010_matched_exposure_remaining_scope_v1 as S
from assets import c010_matched_exposure_training_v1 as T
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets.c010_antithetic_learning_backend_v1 import Limits,require
from assets.c010_antithetic_probe_transport_v1 import read_packet,write_packet
from assets.c010_antithetic_probe_services_v1 import actual_identity,canonical_sha

PREP=ROOT/'logs/c010_matched_exposure_remaining_evaluation_CPU_20261108_v1'
OUTPUT=ROOT/'logs/c010_matched_exposure_remaining_evaluation_real_LAN_20261108_once_v1'
CPU_ENTRY=ROOT/'assets/c010_matched_exposure_remaining_cpu_entry_lan_v1.py'


def validate(context,definition):
    require(context['schema']=='c010_matched_exposure_remaining_evaluation_start_v1'
        and context['formal_start_authorized'] is True and context['training_authorized'] is False
        and context['evaluation_authorized'] is True and context['single_attempt'] is True
        and context['automatic_retry'] is False and context['old_budget_reused'] is False,
        'Only remaining risk/metrics/decision of this same matched-exposure study')
    require(Path(context['output_root'])==OUTPUT and context['definition_binding']==O.V.binding(PREP/'definition.json')
        and context['definition_sha256']==canonical_sha(definition) and definition['limits']==T.SHORT_LIMITS,
        'New independent output/role; no refreshed original7200 budget')
    require(definition['scientific_proposal']['sha256']==O.PROPOSAL_SHA
        and O.V.binding(definition['scientific_proposal']['path'])==definition['scientific_proposal']
        and definition['new_worker_counts']==dict(generation_root_calls=0,risk_root_calls=512,physical_scorers=20,JSON_consumers=1,updates=0),
        'Original scientific design and only the still-unperformed work')
    prior=O.bound_json(definition['origin']['owner_result']);closure=O.bound_json(definition['origin']['closure'])
    proof=O.bound_json(definition['completed_generation_proof']);exits=O.bound_json(definition['previous_exit_proof'])
    require(prior['status']=='STOP' and prior['actual_updates_certified']==60 and prior['possible_partial_step'] is False
        and closure['status']=='COMPLETE_MATCHED_EXPOSURE_TRAINING_PAIR'
        and closure['actual_counts']==dict(root_calls=240,VJPs=240,updates=60), 'Real complete original training, never retrain')
    require(proof['all30_size_SHA_match'] is True and proof['current_generation_new_root_calls']==16000
        and proof['carried_original_E9_generation_root_calls']==8000
        and proof['complete_current_generation_root_calls']==24000 and proof['generation_label_payload_reads']==0,
        'Exact current completed all30, no new samples or noise')
    require(exits['all_recorded_identities_exited'] is True and exits['native_exit']==0
        and exits['controller_creation_identity_exited'] is True, 'Old creators exited; old STOP is not a grant')
    require(definition['carried_research_seconds']==proof['carried_research_seconds']
        and definition['carried_evaluation_seconds']==proof['carried_evaluation_seconds']
        and definition['continuation_phase_caps']==dict(SETUP=proof['setup_remaining_seconds'],GENERATE_ALL30=proof['generation_conservative_remaining_seconds'])
        and 0<definition['carried_research_seconds']<7200 and 0<definition['carried_evaluation_seconds']<4200,
        'All prior actual/conservative debits and tighter phase balances retained')
    require(definition['immutable_snapshots']==prior['immutable_full_SHA_readbacks']
        and len(definition['immutable_snapshots'])==3,'Only E9 and the two existing update0030 endpoints')
    for stage,slot in zip(closure['stages'],('I','AT')):
        r=stage['supervisor']['handoff']
        require(r['actual_updates_certified']==30 and r['possible_partial_step'] is False
            and r['endpoint']==definition['endpoints'][slot], 'Original two clean fixed endpoints and native30')
    for path,sha in definition['source_bindings'].items():
        require(O.V.binding(ROOT/path)['sha256']==sha,'Preserved old/new exact source: '+path)
    return O.bound_json(definition['material_index'])


class Job(O.Job):
    def validate_completion(self,expected):
        require(expected['stage']=='EVALUATE','Continuation cannot create training')
        packet=O.V.R.read_json(self.root/'evaluation/pair_completion.json')
        worker=dict(pid=self.registration['pid'],create_time=self.registration['create_time'])
        require({k:packet[k] for k in expected}==expected and packet['worker']==worker,'Exact current numerical terminal')
        r=packet['result']
        require(r['status']=='COMPLETE_MATCHED_EXPOSURE_REMAINING_NUMERICS_NOT_RUNTIME_ADMISSION'
            and r['counts']==N.COUNTS and r['current_worker_new_generation_root_calls']==0
            and r['current_worker_carried_generation_root_calls']==24000 and r['current_worker_new_risk_root_calls']==512
            and r['current_worker_new_model_calls']==512 and r['updates']==r['VJPs']==0,
            'Only actual512 risk, no generation or optimization; complete comparison uses carried data')
        require(r['RNG_restored'] is True and r['runtime_flags_restored'] is True
            and len(r['CPU_exit_receipts'])==21
            and all(x['exits']['all_recorded_owned_identities_exited'] for x in r['CPU_exit_receipts']),
            'Actual current worker restoration and natural20+1 CPU exits')
        require(packet['CPU_identities']=={str(k):v for k,v in self.identities().items()},'Actual complete current CPU registry')
        return r


_grant=T.clone(O.grant_for,E=SimpleNamespace(manifest=S.manifest),CPU_ENTRY=CPU_ENTRY)
_register=T.clone(O.V.register,grant_for=_grant)
run_stage=E.constant_clone(O.V.run_stage,{10800:7200},globals_changes=dict(__file__=__file__,register=_register,FullJob=Job,FullOwnerSupervisor=O.Supervisor))


def owner(context_path):
    issued=time.monotonic();context=json.loads(Path(context_path).read_text('utf-8'));definition=O.bound_json(context['definition_binding'])
    material=validate(context,definition)
    require(not OUTPUT.exists(),'Fresh one-time continuation; never reuse old failed root')
    OUTPUT.mkdir();started=issued-definition['carried_research_seconds'];identity=actual_identity()['current']
    write_packet(OUTPUT/'claim.json',dict(owner=identity,attempt_started=issued,accounting_started=started,
        carried_research_seconds=definition['carried_research_seconds'],carried_evaluation_seconds=definition['carried_evaluation_seconds'],
        activation=O.V.binding(context_path),training_authorized=False,generation_authorized=False,automatic_retry=False))
    quota=O.SharedQuota(OUTPUT,definition['shared_family_roots']);observed=None;error=None;readbacks=[]
    try:
        import psutil,shutil,subprocess
        free=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip().splitlines()
        resources=dict(gpu_count=len(free),gpu_free_MiB=float(free[0]) if len(free)==1 else None,
            host_available_bytes=psutil.virtual_memory().available,disk_free_bytes=shutil.disk_usage(OUTPUT).free)
        write_packet(OUTPUT/'resource_preflight.json',resources)
        require(resources['gpu_count']==1 and resources['gpu_free_MiB']>=10240
            and resources['host_available_bytes']>=16<<30 and resources['disk_free_bytes']>=48<<30,'Same startup resource gates')
        quota.scan();endpoints=copy.deepcopy(definition['endpoints'])
        slots={slot:dict(copy.deepcopy(endpoints[arm]),arm=slot,source_arm=arm) for slot,arm in E.E.SLOTS.items()}
        endpoint_file=OUTPUT/'endpoints_update0030.json';write_packet(endpoint_file,slots)
        evdef=copy.deepcopy(definition['evaluation_definition'])
        evdef['current_code_bindings']=[dict(O.V.binding(ROOT/path),readers=list(E.E.ROLES)) for path in definition['source_bindings']]
        contract=E.protocol_from_definition(evdef,family=str(OUTPUT),family_root=OUTPUT,endpoints=endpoints,
            saved_endpoints_binding=O.V.binding(endpoint_file),training_closure_binding=definition['origin']['closure'],
            owner_started=started,worker_active_started=issued-definition['carried_evaluation_seconds'],nonce=secrets.token_hex(24),material=material)
        contract.update(completed_training_origin=definition['origin'],completed_generation_origin=definition['completed_generation_origin'],
            continuation_issued=issued,continuation_phase_caps=definition['continuation_phase_caps'],owner=identity)
        contract['backend_spec'].update(execution_enabled=True,execution_ready=True);(OUTPUT/'evaluation').mkdir()
        observed=run_stage(OUTPUT,'EVALUATE',contract,dict(definition_binding=context['definition_binding'],activation_binding=O.V.binding(context_path),endpoints=endpoints),
            quota,Limits(**T.SHORT_LIMITS),started)
        write_packet(OUTPUT/'stage_EVALUATE.json',dict(stage='EVALUATE',supervisor=observed))
        require(observed['status']=='PASS_STAGE_HANDOFF_ONLY','Complete remaining full panel and current creation identities exited')
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    deadline=min(started+7200,time.monotonic()+300)
    try:
        for binding in definition['immutable_snapshots']:
            actual=O.V.binding(binding['path'],deadline);require(actual==binding,'Original E9 and fixed current endpoints unchanged after new risk/metrics')
            readbacks.append(actual)
        quota.scan()
    except BaseException as exc:
        if error is None:error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        else:error['final_readback_error']=repr(exc)
    now=time.monotonic()
    result=dict(status='COMPLETE_MATCHED_EXPOSURE_REMAINING_FULL_PANEL_NOT_RUNTIME_ADMISSION' if error is None else 'STOP',error=error,
        evaluation_stage=observed,actual_training_updates_certified=60,actual_updates_certified=60,additional_updates=0,possible_partial_step=False,
        immutable_full_SHA_readbacks=readbacks,elapsed_seconds=now-issued,cumulative_research_elapsed_seconds=now-started,
        cumulative_evaluation_seconds=now-issued+definition['carried_evaluation_seconds'],carried_research_seconds=definition['carried_research_seconds'],
        carried_evaluation_seconds=definition['carried_evaluation_seconds'],shared_quota=quota.receipt(),
        past_generation_worker_host_RNG_flags='UNKNOWN_NO_SUCCESS_TERMINAL_PRESERVED',old_neural_RNG_flags='UNKNOWN_PRESERVED',
        default_promotion=False,quality_rules_changed=False,automatic_retry=False,automatic_training_extension=False)
    write_packet(OUTPUT/'owner_result.json',result)
    print(json.dumps(dict(status=result['status'],actual_updates_certified=60,additional_updates=0,elapsed_seconds=result['elapsed_seconds'])),flush=True)
    return result


def child(worker_root):
    wr=Path(worker_root).resolve();boot=read_packet(wr/'bootstrap.json');contract=boot['contract']
    require(boot['stage']=='EVALUATE','No training or generator child entry')
    definition=O.bound_json(boot['definition_binding']);context=O.bound_json(boot['activation_binding']);material=validate(context,definition)
    require(contract['family_root']==str(OUTPUT),'Only current fresh continuation root')
    me=actual_identity()['current'];expected=dict(stage='EVALUATE',nonce=contract['nonce'],contract_sha256=canonical_sha(contract))
    write_packet(wr/'registration.json',dict(me,**expected))
    while not Path(str(wr/'grant.json')+'.ready').exists():
        require(time.monotonic()<contract['worker_active_deadline'],'Same cumulative issued registration deadline');time.sleep(.02)
    grant=read_packet(wr/'grant.json');O.V.await_monitor(wr,contract,'EVALUATE')
    services=S.EvaluationServices()._initialize_owned(grant)
    result=S.run_remaining(services,boot['endpoints'],contract['family'],material)
    services.evaluation_json('pair_completion.json',dict(expected,worker=me,result=result,CPU_identities=services.context.known_children))


if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact remaining-evaluation entry')
    require('torch' not in sys.modules,'Fresh process before neural imports')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    if sys.argv[1]=='--owner':
        r=owner(sys.argv[2]);raise SystemExit(0 if r['status'].startswith('COMPLETE_') else 1)
    child(sys.argv[2])
