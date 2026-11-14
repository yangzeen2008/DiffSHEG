"""New C/E JSON decision/metadata tests only; never replays old test suites."""
from pathlib import Path
import copy
import json
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.prepare_c010_ce_contract_v1 import build_plan
from assets.c010_ce_owned_runtime_v1 import normalize_completed,monitor_row,main as disabled_main
from utils.c010_ce_contract import protocol_sha,TERMS
from utils.c010_ce_evaluation import evaluate,task_identity,DEFINITION,SCHEMA
from utils.c010_ce_capture import validate_capture_manifests
from utils.c010_original_endpoint_driver import C,E,RECIPES,tasks
from utils.c010_es_owned_process import file_binding,bounded_json


def fixture(p,old):
    r=dict(counter_kind='simulated',errors=[],resources_closed=True,real_model_calls=0,real_optimizer_updates=0,
           discarded_smoke_updates=0,pending_optimizer_update=None,equal_compute_claimed=False,
           owner_seconds=2.,worker_seconds=1.,CPU_scoring_seconds=.2,owned_stages_completed_seconds=1.5,
           peak_GPU_allocated_bytes=0,peak_GPU_reserved_bytes=0,peak_tree_RSS_bytes=0,output_bytes=0,log_bytes=0,
           phase_seconds=dict.fromkeys(p['limits']['phase_seconds'],.1),task_time_basis='elapsed_from_owner_start',
           actual_full_field_calls_including_recompute=153824,optimizer_updates=dict.fromkeys(RECIPES,8),
           update_attempts=dict.fromkeys(RECIPES,8),initializations={},tasks=[],monitors=[])
    for name in ('original_nine_terms_unchanged','original_control_GT_bridge','candidate_full_history_gradient',
                 'reference_independent','parent_parameters_and_buffers_unchanged','input_payload_bindings_verified',
                 'shared_zero_bank_identity_verified','owner_tree_identity_verified','head_only_updates',
                 'no_carried_parent_moments','no_dummy_padding_calls'):r[name]=True
    for recipe in RECIPES:
        r['initializations'][recipe]=dict(head_sha256='a'*64,parent_model_sha256=p['parent']['expected_model_state_sha256_from_archive'],
            adam_state_empty=True,zero_last_affine=True,trainable_parameters=34392,optimizer_instance=recipe+'_fixture_only')
    for t in tasks(p):
        r['tasks'].append(dict(task_identity(t),actual_fields=t.field_cap,completed_elapsed=(t.index+1)/100.))
        if t.kind not in ('original_monitor','endpoint_monitor'):continue
        if t.kind=='original_monitor':
            total=100. if t.step==0 else 95. if t.recipe==C else 90.
            values=dict.fromkeys(TERMS,total/9);values['final_loss']=total
            receipt=dict(objective='unchanged_full_original_nine_terms',graphs=8)
        else:values=dict(attraction=1.,repulsion=.2,full_ES=.8);receipt=dict(labels_read_after_both_returns=True)
        r['monitors'].append(monitor_row(t,values,receipt))
    # Reuse NUMBERS only from an explicitly synthetic old fixture. This is not
    # a relabeled actual A/B run; C/E task counters and monitors are new fiction.
    oldkeys=list(old['recipes']);rows={C:copy.deepcopy(old['recipes'][oldkeys[0]]),E:copy.deepcopy(old['recipes'][oldkeys[1]])}
    for row in rows[C]:row['candidate']=copy.deepcopy(row['baseline'])
    return dict(schema=SCHEMA,protocol_sha256=protocol_sha(p),origin='synthetic_fixture',precision='float32',
                definition=copy.deepcopy(DEFINITION),parent_checkpoint_sha256=p['parent']['expected_checkpoint_sha256_from_archive'],
                motion_cache_id=p['data']['motion_cache_id'],runtime=r,recipes=rows)


def run(out):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=False);checks=[]
    p=build_plan();schedule=tasks(p)
    seed=ROOT/'logs/c010_es_control_implementation_20261025/revision3/synthetic_evidence_v1.json'
    old=json.loads(seed.read_text('utf8'));assert old['origin']=='synthetic_fixture'
    # Verify the existing seed against its previous final handoff, not a new
    # invented identity or a real motion/checkpoint read.
    handoff=json.loads((ROOT/'logs/c010_es_control_implementation_20261025/final_handoff_v1.json').read_text('utf8'))
    b=file_binding(seed);assert any(x==b for x in handoff['artifacts'])
    base=fixture(p,old)
    def case(name,mutate,expected):
        x=copy.deepcopy(base);mutate(x);result=evaluate(x,p)
        assert result['decision']==expected,(name,result['decision'],result['errors'])
        assert result['default_promotion'] is result['automatic_training_extension'] is False
        assert result['unique_FM_root_cause_established'] is result['convergence_established'] is False
        assert result['status']==('SYNTHETIC_TEST_ONLY' if x['origin']=='synthetic_fixture' else expected)
        checks.append(dict(name=name,passed=True,decision=result['decision'],status=result['status'],errors=result['errors']))
        return result
    stop='INCOMPLETE_OR_RUNTIME_STOP'
    support=case('optimized_original_control_no_quality_gain_ES_all_core_gains',lambda x:None,'FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE')
    def no_optimization(x):
        for m in x['runtime']['monitors']:
            if m['kind']=='original_monitor' and m['recipe']==C and m['step']==8:
                m['values']=dict.fromkeys(TERMS,100/9);m['values']['final_loss']=100.
    case('unoptimized_control_cannot_be_objective_mismatch_evidence',no_optimization,'ENDPOINT_QUALIFIED_CONTROL_MANIPULATION_INCONCLUSIVE')
    def both_pass(x):x['recipes'][C]=copy.deepcopy(old['recipes'][list(old['recipes'])[0]])
    case('both_pass_does_not_show_new_objective_necessity',both_pass,'BOTH_QUALIFIED_NO_NECESSITY_SHOWN')
    def c_only(x):
        both_pass(x)
        for row in x['recipes'][E]:row['candidate']=copy.deepcopy(row['baseline'])
    case('original_control_only',c_only,'ORIGINAL_CONTROL_ONLY_QUALIFIED_THIS_BUDGET')
    def neither(x):
        for row in x['recipes'][E]:row['candidate']=copy.deepcopy(row['baseline'])
    case('neither_qualified_is_inconclusive',neither,'NEITHER_QUALIFIED_THIS_BUDGET_INCONCLUSIVE')
    world=next(iter(base['recipes'][E][0]['candidate']['world_hand_errors']))
    case('one_world_regression_kept_despite_core_gains',lambda x:x['recipes'][E][0]['candidate']['world_hand_errors'].__setitem__(world,1.1),'BENEFIT_WITH_REMAINING_REGRESSIONS_NO_PROMOTION')
    case('E_pass_but_C_better_one_cost_is_tradeoff',lambda x:x['recipes'][C][0]['candidate']['world_hand_errors'].__setitem__(world,.2),'ENDPOINT_QUALIFIED_C_E_TRADEOFF_NO_DOMINANCE')
    case('old_AB_schema_rejected',lambda x:x.__setitem__('schema',old['schema']),stop)
    case('old_AB_protocol_digest_rejected',lambda x:x.__setitem__('protocol_sha256',old['protocol_sha256']),stop)
    case('old_AB_recipe_names_rejected',lambda x:x.__setitem__('recipes',copy.deepcopy(old['recipes'])),stop)
    case('simulation_cannot_claim_prospective_run',lambda x:x.__setitem__('origin','prospective_run'),stop)
    case('simulation_cannot_claim_observed_counters',lambda x:x['runtime'].__setitem__('counter_kind','observed'),stop)
    case('simulation_actual_update_forbidden',lambda x:x['runtime'].__setitem__('real_optimizer_updates',16),stop)
    case('old_192k_total_rejected',lambda x:x['runtime'].__setitem__('actual_full_field_calls_including_recompute',192000),stop)
    ci=next(t.index for t in schedule if t.kind=='original_update')
    case('C_original_macro_not_ES_4800_calls',lambda x:x['runtime']['tasks'][ci].__setitem__('actual_fields',4800),stop)
    case('task_order_missing_rejected',lambda x:x['runtime']['tasks'].pop(),stop)
    case('pending_attempt_rejected',lambda x:x['runtime'].__setitem__('pending_optimizer_update',[ci,C,1]),stop)
    case('extra_update_attempt_rejected',lambda x:x['runtime']['update_attempts'].__setitem__(C,9),stop)
    case('phase_cap_enforced',lambda x:x['runtime']['phase_seconds'].__setitem__('shared',1201),stop)
    case('GPU_cap_enforced',lambda x:x['runtime'].__setitem__('peak_GPU_allocated_bytes',(6<<30)+1),stop)
    case('CPU_score_cap_enforced',lambda x:x['runtime'].__setitem__('CPU_scoring_seconds',601),stop)
    case('owner_clock_must_cover_scoring',lambda x:x['runtime'].__setitem__('owned_stages_completed_seconds',1.1),stop)
    case('absolute_ticks_cannot_be_elapsed_times',lambda x:x['runtime']['tasks'][0].__setitem__('completed_elapsed',9999),stop)
    case('equal_compute_claim_rejected',lambda x:x['runtime'].__setitem__('equal_compute_claimed',True),stop)
    case('missing_original_monitor_rejected',lambda x:x['runtime']['monitors'].pop(0),stop)
    case('nine_term_decomposition_forgery_rejected',lambda x:x['runtime']['monitors'][0]['values'].__setitem__('final_loss',1),stop)
    def negative_ES(x):
        for m in x['runtime']['monitors']:
            if m['kind']=='endpoint_monitor':m['values']=dict(attraction=.1,repulsion=.2,full_ES=-.1)
    case('signed_unbiased_ES_not_clamped_to_nonnegative',negative_ES,'FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE')
    case('missing_development_case_rejected',lambda x:x['recipes'][E].pop(),stop)
    case('checkpoint4_selection_rejected',lambda x:x['recipes'][E][0].__setitem__('endpoint_update',4),stop)
    case('cross_recipe_E9_mismatch_rejected',lambda x:x['recipes'][E][0]['baseline']['world_hand_errors'].__setitem__(world,2),stop)
    case('NaN_loss_rejected',lambda x:x['runtime']['monitors'][0]['values'].__setitem__('final_loss',float('nan')),stop)
    # One clock serialization test, no new driver/process rehearsal.
    raw=[dict(seeds=(1,),completed_elapsed=100.2),dict(seeds=(2,),completed_elapsed=100.7)]
    normalized=normalize_completed(raw,owner_start=100.,worker_completed=101.)
    assert abs(normalized[-1]['completed_elapsed']-.7)<1e-10 and raw[-1]['completed_elapsed']==100.7
    checks.append(dict(name='normalize_driver_monotonic_ticks_once_without_mutating_old_receipts',passed=True))
    with patch('utils.c010_ce_contract.load_contract',return_value=p):
        try:disabled_main()
        except ValueError as exc:assert 'execution-disabled' in str(exc)
        else:raise AssertionError('Disabled entry ran')
    checks.append(dict(name='public_entry_stops_before_component_import_or_output_spawn',passed=True))
    # C/E capture bank preflight: placeholder bytes only, never raw motion.
    root=out/'metadata_placeholders';root.mkdir();manifests=[];nonce='b'*48
    for t in schedule:
        if t.kind!='development':continue
        source=p['data']['development'][t.source_index];path=root/('placeholder_'+str(t.index)+'.txt');path.write_text('synthetic metadata placeholder; NOT motion','utf8')
        manifests.append(dict(schema='c010_ce_endpoint_capture_v1',protocol_sha256=protocol_sha(p),attempt_nonce=nonce,
            status='COMPLETE_CAPTURE_NOT_QUALITY_PASS',origin='prospective_capture',task_index=t.index,recipe=t.recipe,
            endpoint_update=8,actual_fields=1600,labels_read_by_capture=0,optimizer_updates_by_capture=0,
            identity=dict(clip=source['clip'],source_speaker_id=source['source_speaker_id'],window_indices=source['window_indices'],seed=t.seeds[0]),
            arrays_binding=file_binding(path)))
    assert validate_capture_manifests(manifests,plan=p,attempt_nonce=nonce,output_root=root)
    checks.append(dict(name='new_capture_bank_metadata_preflight_only_no_arrays_or_labels_scored',passed=True))
    for name,mutate in (
        ('last_capture_wrong_nonce',lambda ms:ms[-1].__setitem__('attempt_nonce','c'*48)),
        ('duplicate_capture_task',lambda ms:ms.__setitem__(-1,copy.deepcopy(ms[0]))),
        ('old_capture_schema',lambda ms:ms[-1].__setitem__('schema','c010_es_control_endpoint_capture_v1')),
        ('missing_capture_before_any_label_read',lambda ms:ms.pop()),
        ('last_capture_incomplete_before_any_label_read',lambda ms:ms[-1].__setitem__('status','INCOMPLETE')),
        ('capture_outside_owned_root',lambda ms:ms[-1].__setitem__('arrays_binding',b))):
        ms=copy.deepcopy(manifests);mutate(ms)
        try:validate_capture_manifests(ms,plan=p,attempt_nonce=nonce,output_root=root)
        except ValueError:pass
        else:raise AssertionError(name)
        checks.append(dict(name=name,passed=True))
    assert not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules)
    bounded_json(out/'synthetic_CE_evidence_v1.json',base)
    bounded_json(out/'synthetic_support_decision_v1.json',support)
    report=dict(schema='c010_ce_offline_review_v1',status='JSON_AND_METADATA_CHECKS_PASS_NOT_REAL_RUNTIME_OR_QUALITY',
        protocol_sha256=protocol_sha(p),passed=len(checks),checks=checks,seconds=time.monotonic()-started,
        numeric_seed_binding=b,old_suites_rerun=False,raw_motion_arrays_read=0,real_labels_read=0,
        real_checkpoints_read=0,model_calls=0,autodiff_calls=0,optimizer_updates=0,new_child_processes=0,
        real_CE_capture_or_CPU_metric_execution_validated=False,prospective_owner_sealing_validated=False)
    bounded_json(out/'offline_review_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','passed','seconds','model_calls','optimizer_updates')}))


if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,required=True)
    run(a.parse_args().out)
