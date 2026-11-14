"""Consolidate completed C7 checks as metadata; never issue an activation."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_C7_zero_update_handoff_CPU_20261107_v1'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    paths={
        'disabled_blueprint':ROOT/'logs/c010_C7_namespace_revision_CPU_20261107_v2/disabled_blueprint_v2.json',
        'installed_IO':ROOT/'logs/c010_C7_IO_runtime_CPU_20261107_v1/completion_v1.json',
        'single_batch_graph':ROOT/'logs/c010_C7_real_graph_acceptance_CPU_20261107_v3/acceptance_v1.json',
        'control_scope':ROOT/'logs/c010_C7_control_integration_CPU_20261107_v1/scope_v1.json',
        'control_result':ROOT/'logs/c010_C7_control_integration_CPU_20261107_v1/completion_v1.json',
    }
    evidence={name:read(path) for name,path in paths.items()}
    inputs={name:bind(path) for name,path in paths.items()}
    control=evidence['control_result']; graph=evidence['single_batch_graph'];blueprint=evidence['disabled_blueprint']
    assert control['status']=='C7_CONTEXT_IO_TRANSPORT_STOP_FIXTURES_PASS_NOT_PRODUCTION_OWNER_ADMISSION'
    assert control['completed_cases']==3 and control['error'] is None and control['input_bindings_unchanged']
    assert control['actual_model_calls']==control['VJPs']==control['updates']==control['new_quality_scores']==0
    assert all(row['status']=='PASS_C7_CONTROL_FIXTURE_ONLY' and row['all_recorded_processes_exited']
               and row['error'] is None and not row['cleanup_errors'] for row in control['case_results'])
    assert control['case_results'][0]['worker_result']['child_deadline_restored']
    assert control['case_results'][2]['owned_leaf_verified']
    assert graph['actual_C7_restore_and_single_batch_graph_verified'] and graph['full_model_state_restored']
    assert not graph['execution_ready'] and not graph['training_authorized']
    assert evidence['installed_IO']['status']=='C7_INSTALLED_PYTHON_IO_FIXTURES_PASS_NOT_RUNTIME_ADMISSION'
    control_sources=evidence['control_scope']['input_bindings']
    for row in control_sources:assert bind(Path(row['path']))==row
    for section in (blueprint,blueprint['backend_spec'],blueprint['io_manifest_template']):
        assert all(section[k] is False for k in ('execution_enabled','training_authorized','execution_ready'))
    assert blueprint['evaluation_authorized'] is False and not blueprint['queue']
    assert all(blueprint[k] is None for k in ('permit','activation_id','output_root'))
    handoff=dict(schema='c010_C7_zero_update_evidence_handoff_v1',
        status='BOUNDED_ZERO_UPDATE_CHECKS_CLOSED_NOT_PRODUCTION_EXECUTION_ADMISSION',
        evidence_bindings=inputs,source_bindings=control_sources,
        accepted_scopes={
            'C7_installed_Python_IO':'Three synthetic roles,29 checks; no OS/native-write sandbox claim',
            'actual_restore_and_selected_loss_graph':'E9 plus one exposed train batch16,1 forward/1 VJP,0 updates; full state restored',
            'C7_context_IO_CPU_transport_STOP':'Three new CPU fixture scenarios; production gate remains closed',
            'legacy_primitive_tests':'Existing PASS reused, not rerun'},
        current_control=dict(scenarios=3,elapsed_seconds=control['elapsed_seconds'],
            registered_identity_exit_observations=sum(len(row['exit_observation']['rows']) for row in control['case_results']),
            all_recorded_processes_exited=True,normal_consumer_handoff=True,cooperative_STOP=True,
            independent_C7_phase_deadline=True,STOP_with_live_owned_descendant_cleanup=True,
            current_model_calls=0,current_VJPs=0,current_updates=0,current_quality_scores=0),
        closed_do_not_repeat=['Synthetic IO suite','Single-batch restore/graph/state diagnostic',
                              'Legacy primitive tests','These C7 control fixture scenarios'],
        still_unverified={
            'production_owner_main_and_child_dispatch':'NOT_INVOKED; public entry gates remain hard closed',
            'production_Context_authorization_and_IO_install_path':'NOT_ADMITTED; fixture directly installed attested IO',
            'real_end_to_end_training_generation_risk_scoring_under_one_owner':'NOT_RUN',
            'C7_full128_microbatch_accumulation_training_loop':'NOT_RUN',
            'C7_trajectory_quality_benefit':'NOT_EVALUATED'},
        next_bounded_action='Prepare a separately versioned single-attempt production admission bridge and concrete execution contract; source only, no automatic start',
        proposed_future_budget_unchanged=copy.deepcopy(blueprint['proposed_budget']),
        proposed_future_counts_unchanged=copy.deepcopy(blueprint['proposed_expected_new_counts']),
        execution_enabled=False,training_authorized=False,evaluation_authorized=False,execution_ready=False,
        permit=None,activation_id=None,output_root=None,queue=[],automatic_retry=False,automatic_resume=False,
        old_data_scores_failures_and_blueprints_preserved=True,complete_quality_gate_unchanged=True,
        no_new_model_gradient_score_or_research_payload_read_by_this_finalizer=True)
    save('handoff_v1.json',handoff)
    assert all(bind(path)==inputs[name] for name,path in paths.items())
    save('completion_v1.json',dict(status=handoff['status'],handoff_binding=bind(OUT/'handoff_v1.json'),
        inputs_unchanged=True,finalizer_source=bind(Path(__file__)),new_model_calls=0,new_VJPs=0,updates=0,
        new_quality_scores=0,execution_ready=False,queue=[]))
    print(json.dumps(dict(status=handoff['status'],C7_control_scenarios=3,
        exited_identity_observations=handoff['current_control']['registered_identity_exit_observations'],
        new_model_calls=0,updates=0,execution_ready=False)))


if __name__=='__main__':main()
