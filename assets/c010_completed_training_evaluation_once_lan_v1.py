"""Single independent evaluation-only continuation of the completed LAN pair.

No training branch is reachable. Old STOP/source/claims remain unchanged.
Import creates no identity, output root, neural runtime or research process.
"""
import copy
import json
import os
from pathlib import Path
import secrets
import sys
import time
import traceback
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0, str(ROOT))
from assets import c010_antithetic_full_pair_once_lan_v4 as V
from assets import c010_antithetic_full_evaluation_scope_v1 as E
from assets.c010_completed_training_evaluation_scope_v1 import (
    TRAINING_FAMILY, completed_training_manifest, EvaluationServices)

PREP = ROOT/'logs/c010_completed_training_evaluation_CPU_20261108_v1'
OUTPUT = ROOT/'logs/c010_completed_training_evaluation_real_LAN_20261108_once_v1'
CPU_ENTRY = ROOT/'assets/c010_completed_training_evaluation_cpu_entry_lan_v1.py'


def validate_start(context, definition):
    V.require(context['schema']=='c010_completed_training_evaluation_start_v1'
              and context['formal_start_authorized'] is True
              and context['training_authorized'] is False and context['evaluation_authorized'] is True
              and context['single_attempt'] is True and context['automatic_retry'] is False
              and bool(context['user_instruction'].strip()), 'Exact authorized evaluation-only continuation')
    V.require(Path(context['output_root']).resolve()==OUTPUT and context['limits']==V.FULL_LIMITS
              and context['definition_binding']==V.binding(PREP/'definition.json')
              and V.canonical_sha(definition)==context['definition_sha256'], 'Exact new current context and frozen definition')
    prior = V.bound_json(definition['origin']['owner_result'])
    closure = V.bound_json(definition['origin']['closure'])
    proof = V.bound_json(definition['post_exit_proof'])
    clock = V.bound_json(definition['previous_clock_binding'])
    V.require(prior['status']=='STOP' and prior['actual_updates_certified']==1510
              and prior['possible_partial_step'] is False and prior['automatic_retry'] is False,
              'Preserve original real STOP and certified training')
    V.require(closure['status']=='COMPLETE_CURRENT_TRAINING_PAIR'
              and closure['family']==str(TRAINING_FAMILY.resolve())
              and closure['actual_counts']==dict(root_calls=6020,VJPs=6020,updates=1510),
              'Complete original pair, never retrain or select a new endpoint')
    V.require(proof['all_original_identities_exited'] is True and proof['all_11_files_match'] is True
              and proof['probe_identity_exited'] is True and proof['probe_native_exit']==0
              and proof['controller_matching_identity_alive'] is False, 'Actual post-exit full SHA and identity proof')
    V.require(definition['carried_research_seconds']==prior['cumulative_research_elapsed_seconds']+proof['elapsed_seconds']
              and definition['carried_research_seconds']<10800
              and definition['carried_evaluation_seconds']==clock['claim.json']['attempt_started']+prior['elapsed_seconds']
                  -clock['EVALUATE_CONTROL/bootstrap.json']['contract']['worker_active_started']
              and 0<definition['carried_evaluation_seconds']<180,
              'Old research and post-exit readback consume the same budget')
    V.require(len(definition['immutable_snapshots'])==11
              and definition['immutable_snapshots']==[row['binding'] for row in proof['files']]
              and all(row['match'] is True for row in proof['files']), 'Exact eleven post-exit SHA bindings')
    restored = []
    for stage,arm in zip(closure['stages'],('I','AT')):
        supervisor=stage['supervisor'];result=supervisor['handoff']
        V.require(stage['stage']=='TRAIN_'+arm and supervisor['status']=='PASS_STAGE_HANDOFF_ONLY'
                  and supervisor['exits']['all_recorded_owned_identities_exited'] is True
                  and result['actual_updates_certified']==755 and result['possible_partial_step'] is False
                  and result['native_counters']['steps_completed']==result['API_counts']['step_completed']==755
                  and result['counts']==dict(root_calls=3010,VJPs=3010,updates=755,Adam_step=2265),
                  'Exact clean native/API training completion for both arms')
        V.require(definition['endpoints'][arm]==result['endpoint'], 'Only the original fixed e014 endpoint')
        restored.append(result['restore_anchor'])
    V.require(restored[0]==restored[1] and restored[0]['Adam_step']==1510,
              'Identical original parent/Adam/RNG/order schedules')
    for name,sha in definition['source_bindings'].items():
        V.require(V.binding(ROOT/name)['sha256']==sha,'Frozen continuation source: '+name)


class SharedContinuationQuota:
    """Original 32GiB across *both* old training and new evaluation families."""
    def __init__(self, root):
        self.root=Path(root).absolute()
        self.original=V.FamilyQuota(TRAINING_FAMILY)
        self.current=V.FamilyQuota(root)
        self.stopped=False;self.maximum=0;self.last=None

    def scan(self, root=None):
        V.require(root is None or Path(root).absolute()==self.root,'Current monitor root only')
        V.require(not self.stopped,'Shared continuation quota STOP is terminal')
        try:
            old=self.original.scan();new=self.current.scan();total=old+new
            self.last=dict(original_named_bytes=old,current_named_bytes=new,total_named_bytes=total,cap_bytes=32<<30)
            self.maximum=max(self.maximum,total)
            V.require(total<=32<<30,'Same original shared 32GiB, never two independent quotas')
            return total
        except BaseException:
            self.stopped=True;raise

    def receipt(self):
        return dict(scope='ORIGINAL_TRAINING_PLUS_CURRENT_EVALUATION_SHARED_32GIB',
                    root=str(self.root),stopped=self.stopped,maximum_observed_named_bytes=self.maximum,
                    last=self.last,original=self.original.receipt(),current=self.current.receipt(),
                    native_transient_overshoot_precluded=False,OS_partition_or_reservation=False)


_grant = E.clone(V.grant_for, E=types.SimpleNamespace(current_manifest=completed_training_manifest),CPU_ENTRY=CPU_ENTRY)
_register = E.clone(V.register, grant_for=_grant)
_run_stage = E.clone(V.run_stage, register=_register,__file__=__file__)
_child = E.clone(V.child,validate_start=validate_start,PairEvaluationServices=EvaluationServices)


def child(path):
    bootstrap=V.read_packet(Path(path)/'bootstrap.json')
    V.require(bootstrap['stage']=='EVALUATE' and bootstrap['contract']['training_authorized'] is False,
              'No training role in continuation entry')
    return _child(path)


def owner(context_path):
    issued=time.monotonic()
    context=json.loads(Path(context_path).read_text(encoding='utf-8'))
    definition=V.bound_json(context['definition_binding']);validate_start(context,definition)
    V.require(not OUTPUT.exists(),'Independent fresh single-attempt output; never reuse v4 STOP')
    OUTPUT.mkdir()
    started=issued-definition['carried_research_seconds']
    identity=V.actual_identity()['current']
    V.write_packet(OUTPUT/'claim.json',dict(owner=identity,attempt_started=issued,accounting_started=started,
        activation=V.binding(context_path),training_authorized=False,automatic_retry=False,
        carried_research_seconds=definition['carried_research_seconds'],
        carried_evaluation_seconds=definition['carried_evaluation_seconds']))
    quota=SharedContinuationQuota(OUTPUT);observed=None;error=None;final_bindings=[]
    try:
        import psutil,shutil,subprocess
        free=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                            capture_output=True,text=True,check=True,timeout=10).stdout.strip().splitlines()
        resources=dict(gpu_count=len(free),gpu_free_MiB=float(free[0]) if len(free)==1 else None,
                       host_available_bytes=psutil.virtual_memory().available,disk_free_bytes=shutil.disk_usage(OUTPUT).free)
        V.write_packet(OUTPUT/'resource_preflight_attempt.json',resources)
        V.require(resources['gpu_count']==1 and resources['gpu_free_MiB']*2**20>=10<<30
                  and resources['host_available_bytes']>=16<<30 and resources['disk_free_bytes']>=48<<30,
                  'Unchanged original resource admission')
        quota.scan()
        endpoints=copy.deepcopy(definition['endpoints'])
        slots={slot:dict(copy.deepcopy(endpoints[arm]),arm=slot,source_arm=arm) for slot,arm in E.SLOTS.items()}
        endpoint_file=OUTPUT/'endpoints_e014.json';V.write_packet(endpoint_file,slots)
        evdef=copy.deepcopy(definition['evaluation_definition'])
        evdef['current_code_bindings']=[dict(V.binding(ROOT/name),readers=list(E.ROLES)) for name in definition['source_bindings']]
        # Include all this attempt's admission/model restoration/registration
        # time in the remaining evaluation and SETUP allowance as well.
        contract=E.protocol_from_definition(evdef,family=str(OUTPUT),family_root=OUTPUT,endpoints=endpoints,
            saved_endpoints_binding=V.binding(endpoint_file),training_closure_binding=definition['origin']['closure'],
            owner_started=started,worker_active_started=issued-definition['carried_evaluation_seconds'],
            nonce=secrets.token_hex(24),formal_start_authorized=True)
        contract['completed_training_origin']=copy.deepcopy(definition['origin'])
        contract['backend_spec'].update(execution_enabled=True,execution_ready=True)
        contract['owner']=identity
        (OUTPUT/'evaluation').mkdir()
        observed=_run_stage(OUTPUT,'EVALUATE',contract,dict(definition_binding=context['definition_binding'],
            activation_binding=V.binding(context_path),endpoints=endpoints),quota,V.Limits(**V.FULL_LIMITS),started)
        V.write_packet(OUTPUT/'stage_EVALUATE.json',dict(stage='EVALUATE',supervisor=observed))
        V.require(observed['status']=='PASS_STAGE_HANDOFF_ONLY','Original full panel, restoration and all CPU identities exited')
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    # No semantic payload read: independent final full-file SHA after the stage
    # has exited, whether success or STOP. This consumes the original time cap.
    try:
        for row in definition['immutable_snapshots']:
            actual=V.binding(row['path'],min(started+10800,issued+6000))
            V.require(actual==row,'Immutable original E9/ten snapshots after evaluation')
            final_bindings.append(actual)
        quota.scan()
    except BaseException as exc:
        if error is None:error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        else:error['final_readback_error']=type(exc).__name__+': '+str(exc)
    now=time.monotonic()
    result=dict(status='COMPLETE_FULL_PAIR_NUMERICAL_COMPARISON_NOT_QUALITY_PASS' if error is None else 'STOP',
        error=error,evaluation_stage=observed,training_origin=definition['origin'],actual_updates_certified=1510,
        additional_updates=0,possible_partial_step=False,immutable_full_SHA_readbacks=final_bindings,
        elapsed_seconds=now-issued,cumulative_research_elapsed_seconds=now-started,
        carried_research_seconds=definition['carried_research_seconds'],
        cumulative_evaluation_seconds=now-issued+definition['carried_evaluation_seconds'],
        shared_quota=quota.receipt(),default_promotion=False,quality_rules_changed=False,automatic_retry=False,queue=[])
    V.write_packet(OUTPUT/'owner_result.json',result)
    print(json.dumps(dict(status=result['status'],actual_updates_certified=1510,elapsed_seconds=result['elapsed_seconds'])),flush=True)
    return result


if __name__=='__main__':
    V.require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact evaluation-only entry')
    V.require('torch' not in sys.modules,'CUDA flags set before Torch import')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    (owner if sys.argv[1]=='--owner' else child)(sys.argv[2])
