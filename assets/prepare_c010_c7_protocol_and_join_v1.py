"""Prepare a disabled protocol and check the new40-receipt handoff only.

No owner, worker, numerical library, model, array, metric evaluator or legacy
test suite is invoked. Reference score packets are bound by their existing
manifest declarations, not rescored or relabeled as C7.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_C7_protocol_join_CPU_20261107_v1'
OLD=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    save('preparation_scope_v1.json',dict(status='PREPARE_ONLY_NO_OWNER_OR_EVALUATOR',
        new_checks=['Matched40 declarations defer all three JSON loaders until complete.',
                    'Missing new C7 case refuses before loaders.',
                    'Duplicate C7 identity refuses before loaders.',
                    'C7 condition/noise mismatch refuses before loaders.'],
        real_metric_decisions=0,model_calls=0,updates=0))
    from utils import c010_c7_quality_join_v1 as J
    from assets import c010_c7_training_backend_v1 as T
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    from utils import c010_auxiliary_bundle_quality_v1 as Q
    input_paths=[ROOT/'utils/c010_c7_quality_join_v1.py',ROOT/'assets/c010_c7_training_backend_v1.py',
        ROOT/'logs/c010_C7_backend_source_CPU_20261107_v1/completion_v1.json',
        OLD/'generation_complete.json',OLD/'metric_only_result.json',OLD/'quality_consumer_manifest.json',
        OLD/'quality_decision/index.json',OLD/'quality_decision/consumer_status.json',OLD/'endpoints.json',
        ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/activation_consumption_v1.json',
        ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/active_plan_v1.json']
    inputs=[bind(p) for p in input_paths]
    old_generation=read(OLD/'generation_complete.json')
    old_metrics=read(OLD/'metric_only_result.json')
    old_manifest=read(OLD/'quality_consumer_manifest.json')
    assert bind(OLD/'generation_complete.json')==old_manifest['generation_binding']
    assert bind(OLD/'metric_only_result.json')==old_manifest['metrics_binding']
    assert len(old_generation['receipts'])==len(old_metrics['cases'])==30
    assert {(r['case_id'],r['track']) for r in old_generation['receipts']}=={
        (case['id'],track) for case in C.cases() for track in J.REFERENCE_TRACKS}
    assert read(OLD/'quality_decision/consumer_status.json')['status']=='JSON_DECISION_CONSUMER_COMPLETED'
    assert read(input_paths[-2])['all_recorded_owned_identities_exited'] is True
    # Bind metadata only. No old capture, scoring bundle, checkpoint, or metric
    # packet payload is opened by this preparation script.
    references=dict(status='EXISTING_REFERENCE_DECLARATIONS_NOT_NEW_SCORING',
        generation_binding=bind(OLD/'generation_complete.json'),
        metric_index_binding=bind(OLD/'metric_only_result.json'),
        decision_binding=bind(OLD/'quality_decision/index.json'),
        consumer_status_binding=bind(OLD/'quality_decision/consumer_status.json'),
        endpoints_binding=bind(OLD/'endpoints.json'),
        source_registry_binding=old_manifest['source_registry_binding'],
        generation_receipts=old_generation['receipts'],metric_packet_bindings=old_metrics['cases'],
        packet_payloads_rehashed_now=False,arrays_or_checkpoint_payloads_read=False,
        future_owned_consumer_must_recheck_exact_bindings=True)
    save('reference_handoff_v1.json',references)
    prior_limits=read(input_paths[-1])['owner_budget']['resource_and_disk_limits_from_consumed_plan']
    limits={k:v for k,v in prior_limits.items() if not isinstance(v,(dict,list)) and k not in
        ('owner_total_seconds','owner_preflight_seconds','worker_active_seconds',
         'worker_total_including_cleanup_seconds','cleanup_seconds','owner_publication_seconds')}
    phases=[dict(name=n,seconds=s) for n,s in (
        ('SETUP',180),('TRAIN_C7_group',1200),('GENERATE_C7_ALL10',2400),
        ('FIXED_RISK_C7',600),('PREPARE_CPU_SCORE_INPUTS',120),
        ('CPU_SCORE_ONLY',900),('FINAL_EVIDENCE_AUDIT',180))]
    assert sum(p['seconds'] for p in phases)==5580
    new_counts=dict(training_model_calls=1505,generation_model_calls=8000,
        fixed_risk_model_calls=256,model_calls=9761,update_attempts=755,completed_updates=755,
        new_generation_captures=10,new_metric_packets=10,new_fixed_risk_rows=3712,
        reused_reference_captures=30,reused_reference_metric_packets=30,
        joined_receipt_count=40,joined_record_count=40,new_cost_difference_rows=8670,
        new_smoke_training_updates=0,retrained_reference_arms=0)
    assert new_counts['model_calls']==sum(new_counts[k] for k in
        ('training_model_calls','generation_model_calls','fixed_risk_model_calls'))
    protocol=dict(schema='c010_C7_single_arm_protocol_v1',status='PROTOCOL_ONLY_DISABLED_NOT_RUNTIME_ADMISSION',
        execution_enabled=False,training_authorized=False,evaluation_authorized=False,execution_ready=False,
        owner_implemented=False,owned_C7_generation_and_risk_implemented=False,
        owned_JSON_consumer_implemented=False,JSON_join_component_implemented=True,
        activation_identity=None,output_root=None,permit=None,automatic_retry=False,automatic_resume=False,
        training_arms=[T.ARM],hypothesis_terms=list(T.C7.C7_TERMS),
        reference_restore_anchor=T.REFERENCE_RESTORE_ANCHOR,
        training_reference=dict(parent='original E9',parent_Adam_step=1510,LR=2e-5,updates=755,
            keep_original_data_order_RNG_prefix_and_trainable_scope=True),
        proposed_budget=dict(owner_total_seconds=6000,owner_preflight_seconds=180,
            worker_active_seconds=5580,worker_total_including_cleanup_seconds=5700,
            cleanup_seconds=120,owner_publication_seconds=120,stages=phases,resource_and_disk_limits=limits,
            proposed_only_not_executed_or_measured=True),
        proposed_expected_new_counts=new_counts,
        label_barrier=dict(new_C7_generations_complete_before_labels=10,combined_reference_plus_new_receipts=40,
            generation_worker_label_payload_reads=0,old_development_exposure_not_blind=True),
        stage_role_IO=dict(training_worker='Original bound training inputs; only C7 model/e010..e014 and RNG sidecars.',
            generation_worker='Frozen new C7 endpoint and original audio/HuBERT/id/noise only; no GT/sem/old metrics.',
            risk_worker='After complete generation: frozen C7, original fixed grid/labels; no optimizer or update.',
            physical_scorer='After barrier: ten C7 capture/label/source bundles, unchanged physical producer.',
            decision_consumer='After barrier: immutable old30 plus new10 JSONs; exact file/provenance checks; no model.'),
        evaluation=dict(new_track=T.ARM,reference_tracks=list(J.REFERENCE_TRACKS),
            comparisons=['C7_vs_E9','C7_vs_A','C7_vs_B'],cases=C.cases(),
            unchanged_rule_bindings=Q.FROZEN_RULES,unchanged_metric_bindings=Q.FROZEN_MATH,
            recompute_old_scores=False,regenerate_old_tracks=False,thresholds_changed=False,
            independent_confirmation=False,naturalness='NOT_MEASURED',default_promotion=False,
            future_new_endpoint_binding=None,new_generation_binding=None,new_metrics_binding=None),
        fixed_risk=dict(new_C7_root_calls=256,new_C7_scalar_rows=3712,read_all_original_nine_terms=True,
            selected_seven_total_must_use_original_FP32_sum_order=True,
            old_A_B_totals_not_reconstructed_by_double_precision_or_interpolation=True,
            same_definition_common_risks_comparable=True,adapter_not_yet_implemented=True),
        reference_handoff_binding=bind(OUT/'reference_handoff_v1.json'),
        failure_policy='Any admission/provenance/shape/resource/worker failure STOP; keep partial evidence; no automatic retry.',
        remaining=['Single C7 owner and exact IO enforcement/activation.',
            'C7-only generation and fixed-risk adapters, final count checks and clean endpoint handoff.',
            'Owned JSON file collector/sharding and new packet provenance authentication.',
            'Actual state/graph/runtime validation only within an appropriately authorized future scope.'],queue=[])
    save('disabled_protocol_v1.json',protocol)
    # Only metadata handoff checks; no numerical metric packet or evaluate call.
    h=lambda s:hashlib.sha256(s.encode()).hexdigest()
    all_receipts=[]
    for case in C.cases():
        for track in J.TRACKS:
            all_receipts.append(dict(case_id=case['id'],track=track,status='GENERATION_COMPLETE',
                frames=60,split='val',cache_id=C.VAL_CACHE_ID,mode='cold_self_history',label_payload_reads=0,
                conditions_sha256=h(case['source_key']),noise_sha256=h(str(case['seed'])),
                committed_sha256=h(case['id']+track)))
    old=[r for r in all_receipts if r['track']!=J.NEW_TRACK]
    new=[r for r in all_receipts if r['track']==J.NEW_TRACK]
    calls=[]
    def loader(role,value):
        calls.append(role);return value
    def assemble(c7):
        return J.assemble_after_generation('synthetic_fixture',old,c7,
            sources_loader=lambda:loader('sources',{}),
            reference_records_loader=lambda:loader('reference_records',[{'track':r['track']} for r in old]),
            c7_records_loader=lambda:loader('C7_records',[{'track':r['track']} for r in c7]))
    packet=assemble(new)
    assert calls==['sources','reference_records','C7_records'] and len(packet['records'])==40
    checks=[dict(check='complete40_deferred_assembly',passed=True,loader_calls=list(calls),
                 origin='SYNTHETIC_DECLARATIONS_ONLY_NOT_METRICS')]
    faults=[('missing_C7_case',copy.deepcopy(new[:-1])),('duplicate_C7_identity',copy.deepcopy(new)),
            ('mismatched_C7_noise',copy.deepcopy(new))]
    faults[1][1][-1]=copy.deepcopy(faults[1][1][0])
    faults[2][1][0]['noise_sha256']=h('different_noise')
    for label,bad in faults:
        calls.clear()
        try: assemble(bad)
        except ValueError as exc:
            assert calls==[]
            checks.append(dict(check=label,passed=True,loader_calls=[],error=str(exc)))
        else: raise AssertionError(label+' did not stop before loaders')
    assert C.TRACKS==J.REFERENCE_TRACKS and Q.PAIRINGS==(
        ('A_vs_E9','E9','A_nine'),('B_vs_E9','E9','B_four'),('B_vs_A','A_nine','B_four'))
    assert not any(n in sys.modules for n in ('torch','numpy','models','trainers'))
    assert all(bind(Path(b['path']))==b for b in inputs)
    save('join_checks_v1.json',dict(status='PASS_NEW_C7_METADATA_HANDOFF_ONLY',checks=checks,
        real_metric_evaluator_calls=0,original_reference_scores_recomputed=False,
        model_calls=0,updates=0,new_generation=0,new_motion_measurements=0,new_quality_scores=0,
        numerical_validation_cardinality_adaptations=2,other_validation_AST_unchanged=True,
        original_track_registry_and_pairings_unchanged=True))
    save('completion_v1.json',dict(status='COMPLETE_DISABLED_PROTOCOL_AND_JSON_JOIN_COMPONENT',
        input_bindings=inputs,inputs_unchanged=True,preparation_script=bind(Path(__file__)),
        output_bindings=[bind(OUT/name) for name in ('preparation_scope_v1.json','reference_handoff_v1.json',
            'disabled_protocol_v1.json','join_checks_v1.json')],
        owner_or_model_launched=False,training_authorized=False,evaluation_authorized=False,queue=[]))
    print(json.dumps(dict(status='COMPLETE_DISABLED_PROTOCOL_AND_JSON_JOIN_COMPONENT',new_checks=4,
        reference_records=30,future_new_records=10,actual_new_records=0,model_calls=0,updates=0,
        new_scores=0,owner_implemented=False,execution_ready=False)))


if __name__=='__main__':
    main()
