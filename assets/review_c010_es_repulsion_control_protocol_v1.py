"""Independent metadata and field-ledger review, never execution admission."""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_es_repulsion_control_protocol_20261025'
def read(p):return json.loads(p.read_text('utf8'))
def main():
    p=read(OUT/'paired_protocol_v1.json')
    for b in p['source_bindings']:
        f=Path(b['path']);assert f.stat().st_size==b['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==b['sha256']
    assert p['execution_enabled']==p['execution_ready']==p['training_authorized_by_this_spec']==False
    assert p['executable_entrypoint'] is None and p['queued_actions']==[]
    common=p['common'];data=p['data'];recipes=p['recipes']
    assert len(recipes)==2 and all(x['common_spec']=='common' for x in recipes)
    assert [x['gradient_term'] for x in recipes]==['terms.attraction','terms.score']
    assert common['updates_per_recipe']==8 and common['head_snapshot_steps']==[0,4,8]
    assert common['optimizer']['learning_rate']==2e-5 and common['optimizer']['max_grad_norm']==.5
    assert common['CFM_loss_in_updates'] is common['old_four_physical_rollout_losses_in_updates'] is False
    schedule=common['train_schedule'];monitor=common['train_monitor']['fixed_conditions']
    assert [x['source_index'] for x in schedule]==[0,1,2,3]*2
    assert len({x['pair_seed'] for x in schedule})==8 and len({x['pair_seed'] for x in monitor})==4
    assert not {x['pair_seed'] for x in schedule}&{x['pair_seed'] for x in monitor}
    assert not {x['clip'] for x in data['train']}&{x['clip'] for x in data['development']}
    assert len(data['train'])==4 and len(data['development'])==8
    assert data['independent_confirmation_sources']==[] and not data['sealed_output_reads_allowed']
    assert all(x['noise_seeds']==[1234,4321] for x in data['development'])
    s=common['sampling'];one_chain=s['windows']*s['RK4_steps_per_window']*4
    assert one_chain==800 and s['draws_per_update']==2 and s['commit_sizes']==[30,10,10,10]
    forward_pair=2*2*one_chain;backward_pair=2*one_chain
    derived=dict(shared_initial_train_monitor=4*forward_pair,
        both_recipes_updates=2*8*(forward_pair+backward_pair),
        both_recipes_fixed_train_monitor_4_and_8=2*2*4*forward_pair,
        both_recipes_development_endpoint_cases=2*8*2*2*one_chain)
    assert sum(derived.values())==192000==p['call_accounting']['total_actual_field_cap']
    assert sum(x['total_fields'] for x in p['call_accounting']['entries'])==192000
    assert all(x['units']*x['fields_per_unit']==x['total_fields'] for x in p['call_accounting']['entries'])
    assert p['call_accounting']['unique_postbaseline_fields_per_recipe']=={'A_attraction':89600,'B_full_ES':89600}
    limits=p['limits']
    sum_phase=limits['shared_initial_monitor_seconds']+2*limits['train_and_fixed_monitors_seconds_per_recipe']+2*limits['development_seconds_per_recipe']
    assert sum_phase==13200<limits['worker_seconds']<limits['watchdog_seconds']<limits['owner_seconds']==14400
    assert p['evaluation']['cases_per_recipe']==16 and p['evaluation']['total_candidate_cases']==32
    assert p['evaluation']['compare_steps']==[8] and p['evaluation']['step4_not_selectable']
    assert p['evaluation']['legacy_gate_protocol_not_impersonated']
    protected={
        'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    for f,h in protected.items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    result=dict(status='SPEC_CONTENT_AND_LEDGER_REVIEW_PASS_NOT_RUNTIME_ADMISSION',
        only_objective_factor_differs=True,unique_training_noise_pairs=8,fixed_monitor_noise_pairs=4,
        old_train_noise_seed_fields_are_label_lookup_metadata=True,actual_training_seed_authority='common.train_schedule[*].pair_seed',
        independent_field_ledger=derived,total_proposed_field_calls=192000,update_cap_per_recipe=8,whole_task_update_cap=16,
        phase_wall_caps_sum_seconds=sum_phase,owner_stop_seconds=14400,
        initial_common_forward_bank_required_not_an_existing_result=True,
        checkpoint_and_bank_payload_checks_deferred_until_future_runtime=True,
        runner_not_yet_implemented=True,execution_ready=False,execution_enabled=False,training_admission=False,
        original_source_files_articles_and_quality_gate_unchanged=True,
        current_model_calls=0,current_optimizer_updates=0,current_new_motion=0,old_tests_rerun=False,queued_actions=[])
    with (OUT/'protocol_review_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
