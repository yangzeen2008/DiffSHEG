"""Publish source-only C7 bridge and disabled execution contract; never start.

Reviews only new admission/projection/declaration seams. Does not repeat IO,
control, restore or graph suites, or issue authorization/permit/claim files.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_c7_one_shot_admission_v1 as A

OUT=A.PREP
BLUEPRINT=ROOT/'logs/c010_C7_namespace_revision_CPU_20261107_v2/disabled_blueprint_v2.json'
HANDOFF=ROOT/'logs/c010_C7_zero_update_handoff_CPU_20261107_v1/handoff_v1.json'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    A.require(not A.ACTIVATION.exists() and not A.OUTPUT.exists(),'No activation or real run already exists')
    OUT.mkdir(exist_ok=False)
    from assets import c010_c7_one_shot_runtime_v1 as Runtime
    from assets import run_c010_c7_one_shot_v1 as Runner
    original=read(BLUEPRINT);handoff=read(HANDOFF)
    A.require(handoff['status']=='BOUNDED_ZERO_UPDATE_CHECKS_CLOSED_NOT_PRODUCTION_EXECUTION_ADMISSION',
              'Use the completed bounded checks, do not rerun')
    initial=[bind(BLUEPRINT),bind(HANDOFF)]
    save('scope_v1.json',dict(status='NEW_ADMISSION_SOURCE_AND_CONTRACT_ONLY',input_bindings=initial,
        model_calls=0,VJPs=0,updates=0,old_closed_suites_repeated=False,
        authorization_records_issued=0,permits_issued=0,claims_created=0,owners_or_children_launched=0))
    plan=copy.deepcopy(original)
    plan.update(schema='c010_C7_one_shot_disabled_plan_v1',status='C7_ONE_SHOT_SOURCE_PREPARED_DISABLED',
        execution_enabled=False,training_authorized=False,evaluation_authorized=False,execution_ready=False,
        stage_bridge_enabled=False,activation_id=None,activation_identity=None,output_root=None,permit=None,
        previous_blueprint_binding=bind(BLUEPRINT),bounded_zero_update_handoff=bind(HANDOFF),
        entry_source=bind(ROOT/'assets/c010_c7_one_shot_runtime_v1.py'),
        one_shot_driver_source=bind(ROOT/'assets/run_c010_c7_one_shot_v1.py'),
        admission_source=bind(ROOT/'assets/c010_c7_one_shot_admission_v1.py'),
        proposed_run_id=A.RUN_ID,proposed_future_output_root=str(A.OUTPUT),
        current_validation_scope=handoff['accepted_scopes'],
        actual_C7_restore_and_single_batch_graph_verified=True,
        full_production_owner_or_role_authorization_verified=False,
        full_C7_training_loop_verified=False,C7_quality_benefit='NOT_EVALUATED',
        remaining=['No new explicit-start authorization, active plan, permit or exclusive claim has been issued.',
                   'First full production owner/role authorization and numerical chain remain unexecuted.',
                   'Full128/accumulation/training loop and C7 trajectory quality remain unverified.'],
        queue=[],automatic_retry=False,automatic_resume=False)
    for field in ('corrected_zero_update_probe_source','corrected_zero_update_probe_executed',
                  'zero_update_diagnostic_stop_binding'):
        plan.pop(field,None)
    plan['backend_spec']['remaining_implementation_launch_blockers']=list(plan['remaining'])
    plan['backend_spec']['training_IO_source']=plan['entry_source']
    files=[ROOT/name for name in ('assets/c010_c7_one_shot_admission_v1.py',
        'assets/c010_c7_one_shot_runtime_v1.py','assets/run_c010_c7_one_shot_v1.py',
        'assets/run_c010_auxiliary_pair_20261106_single_v4.py','assets/c010_owned_runtime_control_v5.py',
        'assets/c010_owned_backend_v5.py','assets/c010_owned_backend_v6.py')]
    sources={row['path']:row for row in plan['runtime_source_bindings']}
    for path in files:
        row=bind(path);sources[row['path']]=row
    plan['runtime_source_bindings']=list(sources.values())
    for row in plan['runtime_source_bindings']:A.require(bind(Path(row['path']))==row,'Current source binding')
    save('disabled_plan_v1.json',plan)
    contract=dict(schema='c010_C7_one_shot_execution_contract_v1',run_id=A.RUN_ID,
        status='SOURCE_CONTRACT_ONLY_NOT_AUTHORIZED',disabled_plan_binding=bind(OUT/'disabled_plan_v1.json'),
        evidence_handoff_binding=bind(HANDOFF),single_attempt=True,automatic_retry=False,automatic_resume=False,
        owner_total_seconds=6000,expected_counts=copy.deepcopy(plan['proposed_expected_new_counts']),
        proposed_budget=copy.deepcopy(plan['proposed_budget']),
        scientific_scope=dict(arm='C7_group',epochs=[10,11,12,13,14],train_windows=38468,
            updates=755,microbatch=128,grad_accum_steps=2,LR=2e-5,parent_epoch=9,parent_Adam_step=1510,
            selected_terms=plan['hypothesis_terms'],all_original_nine_losses_still_computed=True,
            no_new_smoke_updates=True,no_D_group=True),
        ordering=['Verify new current authorization/contract/plan/source bindings.',
            'Atomically consume one outer claim before owner preflight; any STOP consumes this attempt.',
            'Original resource admission, owned worker handshake and early role-specific IO installation.',
            'Restore E9/Adam/RNG, train only C7 for the fixed755 updates.',
            'Freeze current C7 e014 and generate only10 cases with original50-step RK4/self-history.',
            'Matched old30+new10 declarations and current capture hashes before labels/risk/scoring.',
            'C7-only fixed risk256 calls/3712 rows,10 new metric packets,three full C7 comparisons.',
            'Publish every benefit/regression and complete STOP/cleanup/resource receipts.'],
        quality_contract=copy.deepcopy(plan['backend_spec']['quality_contract']),
        no_automatic_default_promotion=True,independent_confirmation=False,
        naturalness='NOT_MEASURED',full_C7_production_chain='NOT_RUN',
        prerequisites_not_issued=dict(authorization=str(A.AUTHORIZATION),active_plan=str(A.ACTIVE_PLAN),
            permit=str(A.PERMIT),exclusive_claim=str(A.CLAIM),future_output=str(A.OUTPUT)),
        future_authorization_requirements=dict(schema='c010_C7_explicit_start_authorization_v1',
            scope_id_must_match=A.RUN_ID,explicit_current_scope_start_required=True,
            actual_user_message_reference_required=True,continuation_only_is_not_approval=True,
            full_production_limitations_acknowledgement_required=True,start_validity_seconds_max=1800,
            contract_plan_permit_SHA_bindings_required=True,
            local_record_is_not_cryptographic_chat_authentication=True),
        allowed_active_plan_changes=list(A.ACTIVE_FLAGS)+['status','activation_id','activation_identity','output_root'],
        active_plan_status=A.ACTIVE_STATUS,
        STOP_policy=copy.deepcopy(plan['failure_policy']),
        actual_resource_floors_still_required=True,failed_resource_admission_not_auto_retried=True,
        output_root_not_created=True,execution_enabled=False,training_authorized=False,evaluation_authorized=False,
        execution_ready=False,permit=None,activation_id=None,queue=[])
    save('execution_contract_v1.json',contract)

    # In-memory activation-slot projection is not an authorization or permit.
    active=copy.deepcopy(plan)
    active.update({key:True for key in A.ACTIVE_FLAGS})
    active.update(status=A.ACTIVE_STATUS,activation_id=A.RUN_ID,activation_identity=A.RUN_ID,output_root=str(A.OUTPUT))
    A.validate_projection(active,plan)
    checks=[dict(name='activation_slot_only_projection_matches_frozen_template',status='PASS_IN_MEMORY_ONLY')]
    def reject(name,call,fragment):
        try:call()
        except RuntimeError as exc:
            A.require(fragment in str(exc),name+': unexpected rejection '+str(exc))
            checks.append(dict(name=name,status='EXPECTED_REJECTION',reason=str(exc)))
        else:raise RuntimeError('Missing rejection: '+name)
    reject('disabled_public_owner_before_factory',lambda:Runtime.owner_main(plan,None),'DISABLED')
    reject('no_authorization_child_before_HELLO',Runtime.child_main,'NOT_ACTIVATED')
    reject('no_authorization_outer_before_claim',Runner.supervise,'NOT_ACTIVATED')
    for name,mutate in (
        ('changed_LR',lambda p:p['backend_spec']['fixed_scope'].__setitem__('common_LR',4e-5)),
        ('changed_budget',lambda p:p['proposed_budget'].__setitem__('owner_total_seconds',6001)),
        ('changed_parent',lambda p:p['backend_spec']['parent'].__setitem__('sha256','0'*64))):
        changed=copy.deepcopy(active);mutate(changed)
        reject(name,lambda changed=changed:A.validate_projection(changed,plan),'scientific contract')
    changed=copy.deepcopy(active);changed['activation_id']='old_A_B'
    reject('old_scope_identity',lambda:A.validate_projection(changed,plan),'activation identity')
    changed=copy.deepcopy(active);changed['automatic_retry']=True
    reject('automatic_retry_not_allowed',lambda:A.validate_projection(changed,plan),'No retry')
    ns,runtime_audits=Runtime.runtime_namespace(plan)
    A.require(ns['closed_gate'] is A.closed_gate,'Only private admission namespace is replaced')
    reject('private_child_requires_new_bootstrap',ns['child_main'],'NOT_ACTIVATED')
    _,outer_audits=Runner.declared_functions()
    A.require(not Runtime.Previous.LIVE_C7_RUNTIME_ENABLED and not Runtime.Previous.Previous.LIVE_C7_RUNTIME_ENABLED
              and not Runtime.R.LIVE_OWNED_RUNTIME_ENABLED,'All previous literal switches remain false')
    A.require(not A.ACTIVATION.exists() and not A.OUTPUT.exists(),'No actual activation, claim or run created')
    A.require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),
              'Source-only admission review')
    save('new_admission_review_v1.json',dict(status='NEW_C7_ADMISSION_SOURCE_REVIEW_PASS_NOT_FULL_EXECUTION',
        checks=checks,runtime_declaration_audits=runtime_audits[-1:],outer_declaration_audits=outer_audits,
        old_switches_unchanged=True,authorization_records_issued=0,permits_issued=0,claims_created=0,
        production_control_bodies_invoked=0,processes_launched=0,IO_installs=0,model_calls=0,VJPs=0,updates=0,
        old_test_suites_repeated=False,full_production_entry_verified=False,execution_ready=False))
    A.require(all(bind(Path(row['path']))==row for row in initial),'Old inputs unchanged')
    save('completion_v1.json',dict(status='C7_ONE_SHOT_BRIDGE_AND_DISABLED_CONTRACT_PREPARED_NOT_ACTIVATED',
        input_bindings=initial,inputs_unchanged=True,preparation_source=bind(Path(__file__)),
        source_bindings=[bind(path) for path in files],
        output_bindings=[bind(OUT/name) for name in ('scope_v1.json','disabled_plan_v1.json',
            'execution_contract_v1.json','new_admission_review_v1.json')],
        new_model_calls=0,VJPs=0,updates=0,new_quality_scores=0,activation_records_issued=0,
        exclusive_claims_created=0,execution_ready=False,queue=[]))
    print(json.dumps(dict(status='C7_ONE_SHOT_SOURCE_AND_DISABLED_CONTRACT_PREPARED',new_admission_checks=len(checks),
        model_calls=0,updates=0,activation_records_issued=0,execution_ready=False)))


if __name__=='__main__':main()
