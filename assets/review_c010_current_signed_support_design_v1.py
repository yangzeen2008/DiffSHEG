"""One stdlib-only eligibility/design review of current signed-support evidence."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_current_four_corner_signed_support_design_JSON_20261109_v1'
CURRENT=ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1'
PUBLIC=ROOT/'logs/c010_current_signed_amplitude_CPU_20261108_v1'
CURRENT_REMOTE=ROOT/'logs/c010_shared_audio_receiver_real_LAN_20261109_once_v1'
ALIASES={'EE':'D00','AA':'D11','AE':'D10','EA':'D01'}

def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):
    raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def save(name,value):
    with (P/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)

def main():
    start=time.monotonic()
    if sys.argv[1:]==['--resume-affected-field-review']:
        assert read(P/'field_review_native_STOP.json')['completed_case_rows']==0
        assert not (P/'proposal.json').exists()
    else:
        assert not sys.argv[1:];P.mkdir(exist_ok=False)
    final=read(CURRENT/'final_state.json');plan=read(CURRENT/'plan.json');manifest=read(CURRENT/'readback_manifest.json')
    assert final['status']=='COMPLETE_SHARED_AUDIO_RECEIVER_FULL_PANEL_FINITE_SIGNATURE_SUPPORTED_NO_RECIPE'
    assert final['native_launch_exit']==0 and final['roles_native0_naturally_exited']==22
    current_bindings={x['remote']['path']:x for x in manifest}
    def authenticated(local):
        row=next(x for x in manifest if Path(x['local'])==local)
        b=bind(local);assert b['bytes']==row['remote']['bytes'] and b['sha256']==row['remote']['sha256']
        return read(local),row['remote']
    jobs,jobs_binding=authenticated(CURRENT/'evidence/scoring_jobs.json')
    metrics,metrics_binding=authenticated(CURRENT/'evidence/metric_only_result.json')
    assert len(jobs['jobs'])==len(metrics['cases'])==40
    metric_index={(x['case_id'],x['track']):x for x in metrics['cases']}
    packets={};field_rows=[];case_rows=[]
    by_case={}
    for job in jobs['jobs']:
        key=job['case_id'],job['track'];m=metric_index[key]
        q=CURRENT/'evidence/metrics'/(job['case_id']+'_'+job['track']+'.json')
        packet,b=authenticated(q);assert b==dict(path=m['path'],bytes=m['bytes'],sha256=m['sha256'])
        assert packet['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS'
        assert packet['input_bundle_sha256']==job['bundle']['sha256']
        a=packet['metrics'];packets[key]=packet
        amplitude={k:v for k,v in a['native173'].items() if k.startswith('amplitude_absolute_error/')}
        assert len(amplitude)==56 and all(type(v) in (int,float) for v in amplitude.values())
        # Exact producer return schema has only absolute amplitudes; derivative
        # self-motion energies are not pairwise-SO3 amplitudes.
        assert set(a)=={'native173','self_motion','segment_errors','world_hand_errors','target_sha256','capture_sha256','conditions_sha256','noise_sha256','measurement_definition'}
        assert not any('amplitude' in k for k in a['self_motion'])
        assert all('absolute_GT_error' in k for k in a['world_hand_errors'] if 'pairwise' in k)
        by_case.setdefault(job['case_id'],[]).append((a['target_sha256'],a['measurement_definition']['statistics_sha256'],a['conditions_sha256'],a['noise_sha256']))
        field_rows.append(dict(case_id=job['case_id'],track=job['track'],alias=ALIASES[job['track']],
            metric=b,absolute_amplitude_fields=56,raw_pairwise_prediction_or_target_amplitude_fields=0,
            target_sha256=a['target_sha256'],statistics_sha256=a['measurement_definition']['statistics_sha256']))
        case_rows.append(dict(case_id=job['case_id'],source=job['case_id'].split('_seed_')[0],seed=int(job['case_id'].split('_seed_')[1]),
            track=job['track'],alias=ALIASES[job['track']],metric=b,bundle=job['bundle'],metadata=job['metadata'],
            target_sha256=a['target_sha256'],statistics_sha256=a['measurement_definition']['statistics_sha256'],
            source_metadata_sha256=a['measurement_definition']['source_metadata_sha256']))
    assert len(by_case)==10 and all(len(x)==4 and len(set(x))==1 for x in by_case.values())
    # Reuse only the explicitly public, all30-open E9 signed result. No old
    # motion arrays or sealed run is opened. I/AT rows are not reused as new arms.
    old_plan=read(PUBLIC/'plan.json');old_state=read(PUBLIC/'launch_state.json')
    rb=next(x for x in old_state['output_bindings'] if x['local']=='result.json')
    raw=(PUBLIC/'result.json').read_bytes();assert len(raw)==rb['bytes'] and hashlib.sha256(raw).hexdigest()==rb['sha256']
    old=json.loads(raw);assert old_state['status']=='COMPLETE_CURRENT_SIGNED_AMPLITUDE' and old_state['native_launch_exit']==0
    assert old['status']=='COMPLETE_CURRENT_SIGNED_AMPLITUDE_NOT_QUALITY_ADMISSION' and old['exact_original_absolute_matches']==1680
    assert old['weights_read']==old['model_calls']==old['optimizer_updates']==old['VJP']==0
    old_inputs={x['path']:x for x in old_plan['input_bindings']}
    old_cases={(x['clip'],x['seed']):x for x in old_plan['cases'] if x['track']=='E9'}
    carried=[];bridges=[]
    for case in case_rows:
        if case['track']!='EE':continue
        prev=old_cases[case['source'],case['seed']]
        old_metric=old_inputs[prev['metric']];old_bundle=old_inputs[prev['bundle']]
        for old_b,new_b in [(old_metric,case['metric']),(old_bundle,case['bundle'])]:
            assert (old_b['bytes'],old_b['sha256'])==(new_b['bytes'],new_b['sha256'])
        rows=[x for x in old['rows'] if x['track']=='E9' and x['clip']==case['source'] and x['seed']==case['seed']]
        assert len(rows)==56
        for row in rows:
            key='amplitude_absolute_error/'+row['span']+'/'+str(row['start'])+':'+str(row['stop'])+'/'+row['kind']+'/'+row['group']
            assert row['absolute_error']==abs(row['signed_error'])==abs(row['prediction']-row['target'])==packets[case['case_id'],'EE']['metrics']['native173'][key]
            carried.append(dict(row,current_case_id=case['case_id'],current_track='EE',current_alias='D00',original_track='E9',new_measurement=False))
        bridges.append(dict(case_id=case['case_id'],old_metric=old_metric,current_metric=case['metric'],old_bundle=old_bundle,current_bundle=case['bundle'],full_input_bytes_SHA_identical=True,carried_scalar_rows=56))
    assert len(carried)==560 and len(bridges)==10
    metric_source=ROOT/'utils/c010_arm_screen_metrics.py';tree=ast.parse(metric_source.read_text('utf-8'))
    frozen=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_MATH' for t in n.targets))
    source_rows=[]
    for name,sha in frozen.items():
        b=bind(ROOT/name);assert b['sha256']==sha==plan['source_bindings'][name];source_rows.append(b)
    old_worker=ROOT/'assets/measure_c010_current_signed_amplitude_v1.py'
    assert bind(old_worker)['sha256']==old_plan['source_sha256']
    new_cases=[x for x in case_rows if x['track']!='EE'];assert len(new_cases)==30
    new_input_bytes=sum(x['metric']['bytes']+x['bundle']['bytes'] for x in new_cases)
    positive_sources=[k for k,v in read(CURRENT/'evidence/quality_decision/causal_contrasts.json')['sources'].items() if v['P']>0]
    assert positive_sources==['val_chain_00000','val_chain_01000','val_chain_02000','val_chain_03000']
    save('current_metric_field_audit.json',dict(status='ALL40_CURRENT_METRIC_JSON_FIELDS_AND_SHA_AUDITED',rows=field_rows,
        absolute_amplitude_values=2240,raw_pairwise_amplitude_values=0,derivative_energy_is_not_pairwise_amplitude=True,
        all40_target_stats_condition_noise_metadata_equal_within_case=True,new_array_or_model_or_metric_Q_calls=0))
    save('current_D00_public_E9_carry.json',dict(status='CURRENT_D00_SCALAR_REUSE_NOT_NEW_MEASUREMENT',
        public_source_binding=dict(rb,local_full_path=str(PUBLIC/'result.json')),public_scope_report=str(ROOT/'paper-workbench/records/2026-11-08-c010-current-signed-amplitude-readback.md'),
        eligibility='Prior report explicitly opened all30 inputs; only E9 subset, with full NPZ+metric SHA equality to current D00',
        input_identity_bridges=bridges,rows=carried,new_physical_measurements=0,
        historical_neural_runtime_UNKNOWN_and_current32MiB_NOT_CERTIFIED='PRESERVED'))
    proposal=dict(schema='c010_current_four_corner_signed_support_design_v1',
        status='ADMIT_COMPLETE_CURRENT_SIGNED_SUPPORT_DESIGN_UNISSUED_EXECUTION',execution_budget_issued=False,
        scientific_scope='Finite physical interpretation of current fixed-interface effects, not a new recipe or population confirmation',
        aliases=ALIASES,all_cases=case_rows,new_physical_cases=new_cases,carried_cases=10,
        expected_new_scalar_amplitudes=1680,expected_carried_scalar_amplitudes=560,expected_complete_scalar_rows=2240,
        expected_case_group_partitions=320,groups='Original five gesture and three face groups; both arms mandatory',
        supports=['0:10','10:20','20:30','30:40','40:50','50:60','0:60'],
        question=dict(name='H_P_DEFICIT_ONLY_DISCOVERY',conditioned_on_known_positive_P_sources=positive_sources,
            U='mean(max(A_GT-A_pred,0)) over both seeds and first three original blocks within source',
            O='mean(max(A_pred-A_GT,0)) on exactly the same support',J='U+O, the original absolute error; not a new quality score',
            hypothesis='For every listed positive-P source, D10-D00 has delta_U>0 and delta_O<=0',
            refutation='Any delta_U<=0 or delta_O>0 refutes the deficit-only explanation',
            unknown='Any required provenance, exact-absolute or support control failure makes physical interpretation UNKNOWN',
            all_five_sources_both_seeds_all_four_corners_reported=True,source04000_not_dropped=True,
            post_exposure_developmental_hypothesis_not_independent_confirmation=True),
        math=dict(physical='Reuse original _physical, _groups, _amplitude and _rotation_log with existing Float64 CPU scoring and .01 AA std floor',
            exact_original_absolute_reproduction='All1680 new rows exactly equal current native173;560 carried rows already exactly verified, never loosen quality tolerance',
            gesture_partition='F=A_full^2,W=mean(A_block^2),X=(6F-W)/5; original ordered pairs incl self,600 within/3000 cross',
            interpretation='X is mean cross-block geodesic squared distance, not cross-generation-window cause or fraction of amplitude error',
            independent_control='For30 new cases, one original _rotation_log full-pair tensor per pred/GT; direct within/cross block masks verify each of five gesture groups',
            pair_tensor_evaluations=60,partition_identity_control_relative_tolerance=1e-12,partition_identity_control_absolute_tolerance=1e-12,
            partition_tolerance_not_applied_to_original_abs_match_or_quality_gate=True,
            face_partition='Original coefficient variance: full variance minus mean block variance; separate from SO3 formula',
            new_original_physical_calls=60,new_original_amplitude_calls=120,new_model_root_calls=0,
            full_producer_or_Q_calls=0,optimizer_VJP_updates_checkpoints=0),
        complete_quality=dict(existing_current_final_state=bind(CURRENT/'final_state.json'),existing_quality_index=bind(CURRENT/'evidence/quality_decision/index.json'),
            all_17340_costs=bind(CURRENT/'analysis/all_17340_costs.csv'),all_regressions=bind(CURRENT/'analysis/all_regressions.csv'),
            all_30_cores=bind(CURRENT/'analysis/all_30_core_checks.json'),all_six_original_gates='REGRESSION_STOP_PRESERVED',
            no_short_panel_new_score_or_gate_relaxation=True,naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED'),
        inputs=dict(current_jobs_binding=jobs_binding,current_metrics_binding=metrics_binding,
            new30_bundle_and_metric_bytes=new_input_bytes,new30_bundle_bytes=sum(x['bundle']['bytes']for x in new_cases),
            arrays_read_only_on_authorized_remote=True,local_motion_array_or_GT_payload_reads=0,
            do_not_decode_D00_or_old_I_AT_arrays=True,current_all40_before_GT_gate_already_completed=True,
            ten_current_D00_metrics_JSON_reference_only=True,paired_GT_stats_identity='Check current metric target/stats/source digests plus actual new bundle semantic hashes, then compare carried E9 amplitudes by exact input SHA bridge'),
        execution_proposal=dict(total_seconds=180,stages=dict(SETUP=10,CPU_PHYSICAL=120,FINAL_READBACK_EXIT_SCALAR_ANALYSIS=50),
            issued=False,old_unused_budget_reused=False,prepare_transfer_seconds=180,prepare_transfer_separate=True,
            CPU_tree_RSS_bytes=2<<30,CPU_available_RAM_min_bytes=4<<30,disk_free_min_bytes=16<<30,
            GPU_initialization_allowed=False,new_output_scalar_bytes=4<<20,single_JSON_max_bytes=1<<20,
            output_layout='Per-case bounded scalar packets plus one lossless index; no motion NPZ/checkpoints written',
            all_old_current_new_families_combined_bytes=32<<30,original_software_16_input40_and_checkpoint3_GiB_caps_preserved=True,
            watchdog_interval_seconds=.2,resource_observation_not_OS_instant_hard_isolation=True,
            host='192.168.50.158',account='Administrator',host_fingerprint='SHA256:U3foVZA/I/RNhdkDI5Ki65naleftykBetPMzZb6YjgQ',
            one_fresh_exclusive_claim_owner_root=True,no_automatic_retry=True,
            stop='Input/source/hash/dtype/finiteness/exact metric/partition/time/resource/identity failure preserves STOP and completed/unknown counts; no same-failure-turn reactivation',
            restoration_exit='Publish actual CPU RNG/grad flag/CUDA-not-initialized; verify native0 and creation-time exits of role/launcher/controller/one observer; no old neural receipt repair',
            unchanged_math_no_rerun_tests='Reuse passed original metric/geometry functions; only changed alias/carry/role IO/partition-mask controls if implementation changes them; no old suites/smokes'),
        original_math_bindings=source_rows,original_signed_worker_source=bind(old_worker),
        prior_signed_measurement_reused_not_rerun=True,default_inference_changed=False,training_queue=False,
        only_next='Implement this whole accepted design, verify only new carry/metadata/partition-mask/IO edges, then issue its independent bounded grant and execute once under standing authorization if all admission holds; otherwise record concrete refusal')
    save('proposal.json',proposal)
    save('review_result.json',dict(status=proposal['status'],all40_field_absence_verified=True,D00_remeasurement_avoided=10,
        authenticated_carried_D00_rows=560,missing_current_raw_amplitudes_requiring_new_physical_readback=1680,
        original_math_sources_verified=7,full_frozen_source_bindings_unchanged=True,
        research_arrays_weights_GT_payload_models_metrics_Q_calls=0,remote_contacts=0,new_execution_budget=False,
        current_quality_improvement_claim=False,elapsed_seconds=time.monotonic()-start,only_next=proposal['only_next']))
    save('source_and_input_bindings.json',dict(sources=[bind(Path(__file__)),bind(metric_source),bind(old_worker)]+source_rows,
        current_final_state=bind(CURRENT/'final_state.json'),current_plan=bind(CURRENT/'plan.json'),readback_manifest=bind(CURRENT/'readback_manifest.json'),
        public_previous_signed_result=dict(rb,local_full_path=str(PUBLIC/'result.json')),public_plan=bind(PUBLIC/'plan.json'),public_native_state=bind(PUBLIC/'launch_state.json')))
    print(json.dumps(dict(status=proposal['status'],current_metric_packets=40,raw_amplitudes_missing_in_current_metrics=2240,
        reused_D00_scalar_rows=560,prospective_new_rows=1680,prospective_new_array_cases=30,execution_budget_issued=False)))

if __name__=='__main__':main()
