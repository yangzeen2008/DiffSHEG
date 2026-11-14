"""Disabled one-attempt protocol consolidation: metadata/source review only.

No launcher, owner token, model import, payload read, training, scoring or retry.
Proposed limits are deliberately separate from the null executable owner_budget.
"""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_auxiliary_bundle_runtime_protocol_CPU_20261102'
GIB = 1 << 30
MIB = 1 << 20


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def binding(path):
    path = Path(path).resolve()
    if path.suffix.lower() in ('.npz','.npy','.tar','.pt','.pth','.mdb','.bvh','.rng','.zip'):
        raise RuntimeError('Protocol preparation does not hash research payloads or source archives')
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(value):
    assert binding(value['path']) == {key:value[key] for key in ('path','bytes','sha256')}, value['path']
    return value


def save(path, value):
    raw = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')
    assert len(raw) <= 1 << 20
    with Path(path).open('xb') as stream:
        stream.write(raw)


def prepare(snapshot):
    assert not OUT.exists(), 'Exclusive disabled protocol preparation'
    assert snapshot['kind'] == 'READ_ONLY_SNAPSHOT_NOT_ADMISSION'
    prior_path = ROOT/'logs/c010_auxiliary_bundle_quality_semantics_CPU_20261102/final_handoff_v1.json'
    prior = read(prior_path)
    assert prior['status'] == 'NEW_SYNTHETIC_JSON_SEMANTICS_ACCEPTED_NOT_REAL_QUALITY'
    immutable = prior['immutable_bindings_verified']+prior['runtime_file_bindings']
    immutable += [prior['readback'],prior['entry_source'],prior['record'],binding(prior_path)]
    immutable = list({b['path']:b for b in immutable}.values())
    for row in immutable:
        checked(row)
    base_path = ROOT/'logs/c010_auxiliary_bundle_quality_CPU_20261102/disabled_quality_wiring_spec_v1.json'
    base = read(base_path)
    assert base['training_authorized'] is False and base['owner_budget'] is None and base['output'] is None
    risk_path = ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4/protocol_v1.json'
    risk = read(risk_path)
    assert risk['model_calls_max']==768 and risk['batch_max']==16
    assert len(risk['train_indices'])==16 and len(risk['development_indices'])==100
    assert len(risk['flow_times'])==8 and len(risk['seeds'])==2 and len(risk['prefix_strata'])==2
    assert risk['prefix_weights']==[.2,.8]
    # Pin provenance only. Do not open old risk rows, old model endpoints or any NPZ.
    grid_keys=('flow_times','seeds','prefix_strata','prefix_weights','train_indices','development_indices',
               'batch_max','evaluation_mode','dropout_disabled','classifier_free',
               'scalar_batch_vs_sample_absolute_tolerance','scalar_batch_vs_sample_relative_tolerance',
               'risk_direction_relative_resolution','risk_direction_absolute_resolution')
    grid={key:risk[key] for key in grid_keys}
    microbatches=math.ceil(38468/128)
    updates=math.ceil(microbatches/2)*5
    training_fields=microbatches*5*2
    generation_fields=5*2*3*4*50*4
    risk_fields=(math.ceil(16/16)+math.ceil(100/16))*8*2*2*3
    risk_rows=116*8*2*2*3
    assert (microbatches,updates,training_fields,generation_fields,risk_fields,risk_rows)==(301,755,3010,24000,768,11136)
    assert base['fixed_scope']['train_model_calls_per_arm']==1505
    assert base['fixed_scope']['generation_model_calls']==generation_fields
    backend=ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py'
    tree=ast.parse(backend.read_text('utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RealBackend')
    methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    assert not any('risk' in name.lower() for name in methods)
    assert ast.unparse(methods['run'].body[0]).startswith('self._admission(permit)')
    assert any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LIVE_BACKEND_ENABLED' for t in n.targets)
               and ast.literal_eval(n.value) is False for n in tree.body)
    clean=ast.unparse(methods['_clean_checkpoint'])
    assert "'.partial'" in clean and "'.rng'" in clean
    assert any(isinstance(n,ast.For) and isinstance(n.iter,ast.Call) and ast.unparse(n.iter)=='range(10, 15)'
               for n in ast.walk(methods['_train_arm']))
    stages=[dict(name='SETUP_ARCHIVE_CACHE',seconds=180),
            dict(name='TRAIN_A_NINE',seconds=1200),dict(name='TRAIN_B_FOUR',seconds=1200),
            dict(name='GENERATE_ALL_30',seconds=2400),dict(name='FIXED_RISK_E9_A_B',seconds=600),
            dict(name='PREPARE_CPU_SCORE_INPUTS',seconds=120),
            dict(name='PHYSICAL_SCORE_AND_JSON_DECISION',seconds=900),
            dict(name='FINAL_EVIDENCE_AUDIT',seconds=180)]
    active=sum(row['seconds'] for row in stages)
    assert active==6780 and 180+active+120+120==7200
    parent_size=base['parent']['bytes']
    checkpoint_storage=dict(clean_checkpoints=10,per_file_cap_bytes=2*GIB,
        parent_size_reference_bytes=parent_size,
        ten_parent_size_reference_bytes=parent_size*10,
        simultaneous_extra_serialized_file_copies=1,temporary_file_cap_bytes=2*GIB,
        nested_atomic_names='trainer .partial.tmp-PID -> .partial -> .tar: renames, not three simultaneous copies',
        RNG_sidecars=10,RNG_sidecar_file_cap_bytes=MIB,model_checkpoint_count_does_not_mean_two_endpoints_only=True,
        no_checkpoint_deletion_or_rotation=True)
    proposed=dict(owner_total_seconds=7200,owner_preflight_seconds=180,
        worker_active_seconds=active,worker_total_including_cleanup_seconds=6900,
        cleanup_seconds=120,owner_publication_seconds=120,stages=stages,
        original_backend_budget_projection=dict(total_seconds=active,train_seconds_per_arm=1200,
            generation_seconds=2400,score_seconds=900,host_rss_bytes=12*GIB,
            cuda_allocated_bytes=9*GIB,cuda_reserved_bytes=10*GIB),
        process_tree_RSS_cap_bytes=12*GIB,minimum_host_available_at_admission_bytes=16*GIB,
        minimum_host_available_during_run_bytes=4*GIB,
        CUDA_allocated_cap_bytes=9*GIB,CUDA_reserved_cap_bytes=10*GIB,
        minimum_GPU_free_at_admission_bytes=10*GIB,minimum_GPU_free_during_run_bytes=512*MIB,
        output_bytes=24*GIB,checkpoint_storage=checkpoint_storage,
        non_checkpoint_subtree_bytes=2*GIB,log_bytes=64*MIB,
        minimum_disk_free_at_admission_bytes=40*GIB,minimum_disk_free_during_run_bytes=16*GIB,
        JSON_file_bytes=MIB,decision_subtree_bytes=32*MIB,
        independent_JSON_consumer_seconds=60,independent_JSON_consumer_renews_score_deadline=False,
        poll_seconds=.2,recursive_output_inventory_seconds=2,
        caps_are_proposed_not_implemented_or_measured=True)
    headroom=dict(kind='Snapshot arithmetic only; recheck at any future admission',
        host_available_meets_proposed_admission=snapshot['host']['available_bytes']>=16*GIB,
        GPU_free_meets_proposed_admission=snapshot['GPU']['free_MiB']*MIB>=10*GIB,
        disk_free_meets_proposed_admission=snapshot['workspace_volume']['free_bytes']>=40*GIB,
        allocator_cap_not_an_OS_GPU_partition=True,headroom_not_new_training_peak_measurement=True)
    gaps=[
        dict(id='AUTHORIZATION',kind='authorization',blocking=True,status='NOT_GRANTED',
             issue='Current instructions continue to prohibit training; no permit, token, launcher or command.'),
        dict(id='OWNED_RUNTIME',kind='implementation',blocking=True,status='NOT_IMPLEMENTED_FOR_FULL_RUN',
             issue='Full-run external owner, ancestry/create-time identity, descendant watchdog and bounded cleanup are absent. Do not reuse the fixed180-second v4 owner.'),
        dict(id='TRAINING_IO',kind='implementation',blocking=True,status='READ_ONLY_ZERO_IO_NOT_REUSABLE_AS_IS',
             issue='Existing OwnedDependencyIO denies research-payload writes including owned NPZ/RNG. New exact owned-output write/quota policy and process-local cache bootstrap are required; preserve immutable input roots.'),
        dict(id='FIXED_RISK',kind='implementation',blocking=True,status='MISSING_FROM_CURRENT_BACKEND',
             issue='Bind E9 and NEW A/B endpoints to original grid/pure loss closure. Never invoke the historical old-E14 launcher or consume its scores.'),
        dict(id='COUNTS_PHASES_FILES',kind='implementation',blocking=True,status='PARTIAL_IN_BASE_BACKEND',
             issue='Base checks some time/RSS/CUDA counts, but has no full recursive file/log/disk cap or complete added-stage/call accounting; proposed limits alone do not enforce them.'),
        dict(id='CONSUMER_END_TO_END',kind='runtime_evidence',blocking=False,status='NOT_MEASURED',
             required_when='Future authorized attempt scoring phase',
             issue='Pure decision and pack/unpack passed synthetic checks; real file collection and subprocess completion remain unverified.'),
        dict(id='REAL_GRADIENT_UPDATE',kind='runtime_evidence',blocking=False,status='NOT_MEASURED',
             required_when='First in-budget microbatch of any future explicitly authorized training',
             issue='v4 proves scalar routing, not backward connectivity. No separate VJP/update smoke or extra update is authorized.'),
        dict(id='CHECKPOINT_REPLAY',kind='recovery_evidence',blocking=False,status='NOT_VERIFIED',
             required_when='Before any separately authorized recovery; auto-resume remains prohibited',
             issue='Clean writer exists but exact Adam/RNG replay is unverified. Never certify resume from file existence.'),
        dict(id='REAL_QUALITY_AND_RISK',kind='scientific_completion',blocking=False,status='NOT_EVALUATED',
             required_when='Complete all fixed outputs/metrics before any scientific conclusion',
             issue='No new A/B endpoints or actions exist. Synthetic gates cannot decide training sufficiency, population objective bias or FM inevitability.'),
    ]
    protocol=dict(schema='c010_auxiliary_bundle_disabled_single_attempt_protocol_v1',
        status='DISABLED_PROTOCOL_CONSOLIDATED_IMPLEMENTATION_GAPS_REMAIN',
        training_authorized=False,execution_enabled=False,execution_ready=False,
        owner_budget=None,output=None,launcher=None,attempt_nonce=None,execution_command_created=False,
        automatic_retry=False,automatic_resume=False,automatic_extension=False,queue=[],
        fixed_scope=base['fixed_scope'],parent=base['parent'],precision='float32',
        training=dict(arms=['A_nine','B_four'],sequential=True,epochs=list(range(10,15)),
            windows_per_epoch=38468,microbatch=128,accumulation=2,microbatches_per_epoch=301,
            tail_microbatch_samples=68,updates_per_arm=755,common_LR=2e-5,Adam_parent_step=1510,Adam_endpoint_step=2265,
            model_and_Adam_restored_separately_from_same_E9_for_each_arm=True,
            keep_original_GT_bridge_dropout_clip_and_all_nine_loss_computation=True,
            no_epoch_or_LR_search=True,no_monitor_or_smoke_updates=True,
            zero_update_observer_buffer_rollback_not_installed_in_actual_training=True,
            mutable_owned_working_model_not_immutable_parent_checkpoint=True),
        proposed_counts=dict(training_root_encoder_forwards=training_fields,original_backward_calls_if_training_authorized=3010,
            optimizer_update_attempts_max=1510,optimizer_updates_on_success=1510,
            generation_root_encoder_forwards=generation_fields,fixed_risk_root_encoder_forwards=risk_fields,
            total_root_encoder_forwards=training_fields+generation_fields+risk_fields,
            independent_autograd_grad_or_VJP_calls=0,discarded_smoke_updates=0,
            fixed_risk_rows=risk_rows,generation_cases=10,tracks=3,generation_receipts=30,
            logical_field_counts_not_FLOP_or_equal_wall_time_claims=True),
        risk=dict(status='ADAPTER_NOT_IMPLEMENTED',grid=grid,grid_metadata_binding=binding(risk_path),
            track_mapping=['E9 current fixed parent','A_nine newly produced endpoint','B_four newly produced endpoint'],
            original_risk_script_for_source_reference_only=binding(ROOT/'assets/measure_c010_e095_fixed_risk_v1.py'),
            historical_launcher_or_old_E14_model_paths_not_invoked=True,
            use_frozen_loss_epoch=9,all_original_weighted_terms_and_both_nine_and_four_term_totals=True,
            selected_four_sum_FP32_in_original_order_no_live_requires_grad_assertion=True,
            rows_storage='All11136 rows in hash-bound <=256-row JSON shards, <=1MiB each; exact index reconstruction, no dropped rows',
            eval_mode_no_optimizer_no_backward=True,
            aggregation='Equal windows within source and equal sources within split; prefix weights0.2/0.8; retain separate strata',
            no_population_or_convergence_claim=True,missing_stage_cannot_be_silently_skipped=True),
        evaluation=dict(cases_from_disabled_preparation=True,source_keys=5,seed_cases=10,
            frames_per_case=60,commits=[30,10,10,10],track_order=['E9','A_nine','B_four'],
            all30_generation_receipts_and_file_bindings_before_any_development_GT_open=True,
            fixed_risk_scheduled_after_generation_barrier=True,
            raw_generation_history_full192_own_track_only=True,
            no_old_scores_as_new_baseline=True,structural_protection=base['structural_protection'],
            quality_spec_binding=binding(base_path),fixed_289_coordinates_and_five_gains_unchanged=True,
            all8670_cost_differences_retained=True,
            numerical_regression_or_no_gain_is_completed_diagnostic_not_permission_to_extend=True),
        proposed_limits=proposed,hardware_snapshot=snapshot,snapshot_headroom=headroom,
        filesystem=dict(inputs_read_only=True,outputs_only_new_owner_bound_run_root=True,
            old_STOP_scores_manuscripts_checkpoints_and_default_inference_unchanged=True,
            reject_preexisting_output_root=True,no_output_deletion_on_failure=True,
            no_native_syscall_sandbox_claim=True,training_specific_IO_policy_required=True),
        stop_and_cleanup=dict(triggers=['STOP_REQUESTED','owner_or_worker_deadline','phase_deadline',
            'RSS_or_CUDA_or_free_memory_limit','disk_or_output_or_log_limit','extra_call_or_update',
            'input_or_parent_or_pair_identity_mismatch','nonfinite_loss_or_gradient',
            'child_failure_or_incomplete_generation_risk_or_metric_evidence'],
            stop_before_next_microbatch_when_cooperative=True,
            external_owner_must_stop_native_stall_even_if_worker_does_not_poll=True,
            kill_only_descendants_with_recorded_matching_creation_times=True,
            preserve_partial_files_failed_status_last_clean_epoch_and_all_consumed_counts=True,
            incomplete_accumulation_or_partial_step_never_relabelled_clean=True,
            bounded_release_then_kill_no_implicit_resume=True,
            report_GPU_background_not_assume_zero_memory=True),
        admission_gap_register=gaps,implementation_launch_blockers=[g['id'] for g in gaps if g['kind']=='implementation'],
        runtime_evidence_does_not_require_repeating_old_tests_before_launch=True,
        entry_source=binding(Path(__file__)),source_and_evidence_bindings=immutable,
        next_nontraining_scope='Implement and statically review a fixed-risk adapter for new E9/A/B endpoints using the frozen grid and original pure loss closure. No model, payload, VJP, update, sample, score or old risk replay.')
    assert protocol['proposed_counts']['total_root_encoder_forwards']==27778
    assert 10*2*GIB+2*GIB+2*GIB==proposed['output_bytes']
    assert parent_size<checkpoint_storage['per_file_cap_bytes']
    assert all(not protocol[k] for k in ('training_authorized','execution_enabled','execution_ready'))
    assert protocol['owner_budget'] is None and protocol['output'] is None
    assert not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules)
    compile(ast.parse(Path(__file__).read_text('utf-8')),str(Path(__file__)),'exec')
    OUT.mkdir()
    save(OUT/'hardware_snapshot_v1.json',snapshot)
    save(OUT/'disabled_single_attempt_protocol_v1.json',protocol)
    save(OUT/'consistency_readback_v1.json',dict(status='DISABLED_PROTOCOL_ARITHMETIC_AND_SOURCE_REVIEW_ONLY',
        proposed_stage_active_seconds=active,proposed_owner_total_seconds=7200,proposed_root_encoder_forwards=27778,
        checkpoint_count=10,parent_sized_checkpoint_bytes=10*parent_size,
        missing_fixed_risk_stage_verified_by_method_inventory=True,
        read_only_zero_IO_conflict_verified_by_source=True,
        proposed_caps_enforced=False,execution_ready=False,training_authorized=False,
        actual=dict(model_calls=0,backward_or_VJP=0,optimizer_updates=0,new_scores=0,
                    research_payload_reads=0,decision_evaluate_calls=0,new_synthetic_checks=0,old_tests_repeated=0),
        prior_bindings_verified=len(immutable),protocol_binding=binding(OUT/'disabled_single_attempt_protocol_v1.json')))
    for row in immutable:
        checked(row)
    print('DISABLED_SINGLE_ATTEMPT_PROTOCOL_CONSOLIDATED: implementation gaps remain; no execution')


if __name__=='__main__':
    raise SystemExit('Metadata helper only: prepare(explicit_read_only_hardware_snapshot); no runtime entry')
