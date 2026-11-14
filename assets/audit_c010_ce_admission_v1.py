"""Read-only C/E execution-admission audit; no tests/models/data payloads.

Reuse saved, hash-checked reviews and inspect decisive static restrictions.
Write an exclusive new review and a non-executable migration specification.
No gate edit, permit, launcher, resource probe or prospective evidence is made.
"""
from pathlib import Path
import argparse
import ast
import copy
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract,protocol_sha,PROTOCOL
from utils.c010_original_endpoint_driver import RECIPES,C,E,tasks,require
from utils.c010_es_owned_process import file_binding,bounded_json


def read_json(path):
    return json.loads(Path(path).read_text('utf8'))


def bound_metadata(binding):
    path=Path(binding['path'])
    require(path.suffix.lower() in ('.py','.md','.json'), 'Audit must not read checkpoint/array payloads')
    require(file_binding(path)==binding,'Saved binding changed: '+str(path))
    return binding


def restriction(path,function,select,label):
    path=ROOT/path;source=path.read_text('utf8');tree=ast.parse(source)
    fn=next(node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name==function)
    found=[node for node in ast.walk(fn) if select(node,ast.get_source_segment(source,node) or '')]
    require(bool(found),'Expected frozen restriction missing: '+label)
    node=min(found,key=lambda n:n.lineno)
    return dict(id=label,path=str(path.resolve()),function=function,line=node.lineno,end_line=node.end_lineno,
                source=ast.get_source_segment(source,node),binding=file_binding(path),
                method='static source/AST observation; no function execution')


def audit(out):
    plan=load_contract();out=out.resolve()
    require(not out.exists(),'Exclusive new admission audit output')
    handoff_path=ROOT/'logs/c010_ce_production_owner_20261025/final_handoff_v1.json'
    handoff=read_json(handoff_path)
    require(handoff['protocol_sha256']==protocol_sha(plan),'Current frozen protocol differs from last handoff')
    # The record index is a mutable directory, not an executable/source input.
    index=(ROOT/'paper-workbench/records/README.md').resolve();verified={}
    for b in handoff['artifacts']+handoff['lifecycle_bindings']+handoff['prior_bindings_verified_unchanged']+plan['source_bindings']:
        if Path(b['path']).resolve()==index:continue
        key=str(Path(b['path']).resolve())
        if key in verified:require(verified[key]==b,'Conflicting saved bindings: '+key)
        else:verified[key]=bound_metadata(b)
    for b in (plan['original_candidate_binding'],plan['input_join_binding']):
        verified[str(Path(b['path']).resolve())]=bound_metadata(b)
    history=[]
    for relative,kind,key in (
        ('logs/c010_ce_contract_checks_20261025/attempt1/offline_review_v1.json','JSON evaluation branches','passed'),
        ('logs/c010_ce_owned_chain_20261025/assembly_review_v1.json','older C/E metadata ownership chain','checks_passed'),
        ('logs/c010_ce_production_stages_20261025/attempt1/offline_review_v1.json','production bodies with dependency doubles','passed'),
        ('logs/c010_ce_production_owner_20261025/attempt2/offline_review_v1.json','production-schema owned chain with doubles','passed'),
        ('logs/c010_ce_production_owner_20261025/consumer_checks_v1/offline_review_v1.json','strict synthetic completion consumer','passed')):
        path=(ROOT/relative).resolve();binding=verified.get(str(path))
        require(binding is not None,'Historical review must already be hash-bound: '+relative)
        value=read_json(path)
        history.append(dict(kind=kind,saved_status=value['status'],saved_checks=value[key],binding=binding,
                            reused_without_rerun=True,actual_C_E_training_quality_evidence=False))
    restrictions=[
        restriction('utils/c010_ce_contract.py','load_contract',
            lambda n,s:isinstance(n,ast.Call) and 'execution_enabled' in s and 'is False' in s,'FROZEN_FALSE_FLAGS_ONLY'),
        restriction('utils/c010_ce_contract.py','require_execution_admission',
            lambda n,s:isinstance(n,ast.Raise),'UNCONDITIONAL_PUBLIC_START_STOP'),
        restriction('utils/c010_ce_production_stages.py','_scope',
            lambda n,s:isinstance(n,ast.Call) and 'plan==load_contract()' in s,'STAGES_REQUIRE_EXACT_HISTORICAL_PLAN'),
        restriction('utils/c010_ce_evaluation.py','_validate',
            lambda n,s:isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='require'
                and bool(n.args) and isinstance(n.args[0],ast.Constant) and n.args[0].value is False,
            'PROSPECTIVE_EVALUATOR_UNCONDITIONAL_STOP'),
        restriction('utils/c010_ce_production_owner.py','finalize',
            lambda n,s:isinstance(n,ast.Call) and "token['origin']=='synthetic_fixture'" in s,
            'OWNER_FINALIZER_FIXTURE_ONLY'),
        restriction('utils/c010_ce_production_owner.py','finalize',
            lambda n,s:isinstance(n,ast.Call) and "status='SYNTHETIC_COMPLETE_ONLY'" in s and 'actual_model_calls=0' in s,
            'OWNER_COMPLETION_LITERAL_SYNTHETIC_AND_ZERO_COUNTERS'),
        restriction('utils/c010_ce_production_owner.py','read_completion',
            lambda n,s:isinstance(n,ast.Call) and "c['status']=='SYNTHETIC_COMPLETE_ONLY'" in s,
            'TERMINAL_CONSUMER_FIXTURE_ONLY')]
    schedule=tasks(plan);by_phase={}
    for t in schedule:by_phase[t.phase]=by_phase.get(t.phase,0)+t.field_cap
    training={r:sum(t.field_cap for t in schedule if t.recipe==r and t.kind.endswith('_update')) for r in RECIPES}
    limits=plan['limits'];phases=sum(limits['phase_seconds'].values());stages=phases+limits['CPU_scoring_seconds']
    require(len(schedule)==96 and sum(by_phase.values())==153824 and training=={C:64,E:38400},'Frozen schedule mismatch')
    require(stages==12600<limits['worker_seconds']<limits['watchdog_seconds']<limits['owner_seconds'], 'Original stop-bound arithmetic')
    blockers=[
        dict(id='USER_SCOPE',category='authorization',status='NOT_AUTHORIZED',
            finding='Standing user scope says no additional training; continue is not a new real-update start instruction',
            resolution='Preserve no-training scope; this audit creates no permit or queued action'),
        dict(id='VERSIONED_CONTRACT',category='technical',status='IMPLEMENTATION_REQUIRED',
            evidence_ids=['FROZEN_FALSE_FLAGS_ONLY','STAGES_REQUIRE_EXACT_HISTORICAL_PLAN'],
            finding='Current loader/stages require the historical disabled plan; a new plan cannot be consumed merely by editing a flag',
            resolution='Separate versioned candidate protocol/loader and matching digest throughout caller, stages, owner and consumer; preserve v1'),
        dict(id='PROSPECTIVE_TERMINAL',category='technical',status='IMPLEMENTATION_REQUIRED',
            evidence_ids=['OWNER_FINALIZER_FIXTURE_ONLY','OWNER_COMPLETION_LITERAL_SYNTHETIC_AND_ZERO_COUNTERS','TERMINAL_CONSUMER_FIXTURE_ONLY'],
            finding='Owner finalization/readback accept only synthetic completion and write zero real counters',
            resolution='New version must preserve origin and genuine worker counters end to end; never relabel synthetic completions'),
        dict(id='PROSPECTIVE_EVALUATOR',category='technical',status='IMPLEMENTATION_REQUIRED',
            evidence_ids=['PROSPECTIVE_EVALUATOR_UNCONDITIONAL_STOP'],
            finding='Evaluator still rejects prospective evidence even when all three in-memory flags are true',
            resolution='Independent prospective evidence/decision namespace with unchanged physical definitions, per-case costs, core thresholds and control interpretation'),
        dict(id='REAL_COMPONENT_INTEGRATION',category='evidence',status='NOT_EXECUTED_NOT_QUALITY_EVIDENCE',
            finding='Current full C/E body/owner tests use metadata ports; real E9 loading, AD/update and raw-array scoring were not integrated in those runs',
            resolution='Keep as an explicit unvalidated runtime boundary; do not repeat old component research or claim real quality from fixture passes'),
        dict(id='STARTUP_RESOURCES',category='runtime_precondition',status='UNMEASURED_THIS_AUDIT',
            finding='GPU/host/disk startup free resources and completion within stop caps are not established by fixture timings',
            resolution='Retain original fail-closed startup checks and absolute stop bounds; no resource scan or budget extension in this audit')]
    source_paths=[
        'utils/c010_ce_contract.py','utils/c010_ce_evaluation.py','utils/c010_ce_capture.py',
        'utils/c010_ce_production_stages.py','utils/c010_ce_production_owner.py','utils/c010_ce_production_consumer.py',
        'utils/c010_ce_live_outputs.py','assets/c010_ce_production_runtime_v2.py','assets/c010_ce_production_owner_v1.py',
        'utils/c010_original_endpoint_driver.py','utils/c010_original_source_adapter.py','utils/c010_original_objective_control.py',
        'utils/c010_arm_dual_executor.py','utils/c010_es_bound_inputs.py','utils/c010_es_owned_process.py',
        'utils/c010_conditional_endpoint_pair.py','utils/c010_conditional_energy_score.py','utils/c010_es_control_objective.py',
        'utils/c010_arm_screen_metrics.py','utils/c010_arm_screen_gate.py','utils/c010_arm_zero_update_pipeline.py']
    bundle=dict(schema='c010_ce_reviewed_candidate_source_bundle_v1',protocol_sha256=protocol_sha(plan),
        production_and_core_component_bindings=[file_binding(ROOT/p) for p in source_paths],
        historical_protocol_source_bindings=plan['source_bindings'],
        purpose='reviewed source inventory for a disabled next version; not a complete enabled launch permit',
        transitive_runtime_environment_fully_attested=False,execution_enabled=False,training_authorized=False)
    candidate=dict(schema='c010_ce_prospective_migration_spec_v1',status='NON_EXECUTABLE_REVIEWED_WORK_ORDER',
        based_on_protocol_sha256=protocol_sha(plan),new_protocol_sha256=None,new_entrypoint=None,
        execution_enabled=False,execution_ready=False,training_authorized=False,
        parent=copy.deepcopy(plan['parent']),optimizer=copy.deepcopy(plan['optimizer']),residual=copy.deepcopy(plan['residual']),
        data=copy.deepcopy(plan['data']),limits=copy.deepcopy(limits),field_cap=153824,updates_per_recipe=8,
        endpoint_step=8,head_snapshot_steps=[0,4,8],equal_compute=False,
        original_evaluator_rules_binding=file_binding(ROOT/'utils/c010_ce_evaluation.py'),
        original_science_gate_binding=file_binding(ROOT/'utils/c010_arm_screen_gate.py'),
        original_metric_producer_binding=file_binding(ROOT/'utils/c010_arm_screen_metrics.py'),
        preserve=dict(old_protocol_and_scores=True,old_actual_REGRESSION_STOP=True,all_per_case_regressions=True,
            core_five_percent_thresholds=True,control_original_loss_manipulation_check=True,
            own_history_and_independent_reference=True,synthetic_real_origin_separation=True,
            fixed_step8_no_checkpoint_selection=True,no_new_data_or_sealed_holdout=True,
            no_training_or_resource_budget_increase=True,no_automatic_retry_or_extension=True),
        required_versioned_changes=[b for b in blockers if b['category']=='technical'],
        next_bounded_work='implement a disabled prospective version across contract, owner/finalizer and evaluator/consumer as one change; validate new-only metadata cases',
        prospective_start_or_permission_generated=False,queued_actions=[])
    report=dict(schema='c010_ce_execution_admission_review_v1',status='EXECUTION_NO_GO_VERSIONED_PROSPECTIVE_PATH_NOT_IMPLEMENTED',
        protocol_sha256=protocol_sha(plan),protocol_binding=file_binding(PROTOCOL),prior_handoff_binding=file_binding(handoff_path),
        verified_saved_metadata_bindings=len(verified),verified_metadata_bindings=list(verified.values()),
        reused_review_evidence=history,static_restrictions=restrictions,blockers=blockers,
        reviewed_budget=dict(total_field_calls=153824,tasks=96,training_update_fields=training,phase_field_calls=by_phase,
            per_phase_stop_seconds=limits['phase_seconds'],phase_seconds_sum=phases,with_CPU_scoring_seconds=stages,
            owner_stop_seconds=limits['owner_seconds'],worker_stop_seconds=limits['worker_seconds'],
            watchdog_stop_seconds=limits['watchdog_seconds'],limits_are_stop_bounds_not_completion_guarantees=True),
        evidence_boundary=dict(current_CE_real_quality='NOT_EVALUATED',original_control_graph_tests_are_component_only=True,
            existing_source_join_receipt_binding=plan['input_join_binding'],current_weight_identity_reverified=False,
            current_GPU_or_host_resources_probed=False,metadata_tests_are_not_real_integration=True,
            same_update_count_is_not_equal_compute=True,opened_development_is_not_independent_confirmation=True,
            FM_unique_root_cause_or_convergence_established=False,producer_authenticated=False),
        actual_model_calls=0,actual_autodiff_calls=0,actual_optimizer_updates=0,new_child_processes=0,
        checkpoint_or_array_payload_reads=0,old_suites_rerun=False,new_test_suites_executed=0,
        execution_enabled=False,execution_ready=False,training_authorized=False,queued_actions=[])
    require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),'Metadata-only audit')
    out.mkdir(parents=True,exist_ok=False)
    bounded_json(out/'reviewed_source_bundle_v1.json',bundle)
    bounded_json(out/'prospective_migration_spec_v1.json',candidate)
    bounded_json(out/'admission_review_v1.json',report)
    print(json.dumps(dict(status=report['status'],verified_saved_metadata_bindings=len(verified),
        static_restrictions=len(restrictions),technical_migration_items=3,model_calls=0,optimizer_updates=0,
        test_suites_rerun=0),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);audit(p.parse_args().out)
