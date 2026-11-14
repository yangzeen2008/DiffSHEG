"""Owned CPU readback of the passing case and exposed-val readiness, no model."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import hashlib,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e522_passed_case_and_open_validation_20261020';OUT=ROOT/NS
SOURCE='assets/analyze_e522_passed_case_and_validation_v1.py'
PRIOR='logs/e521_fixed_reserve_candidate_20261020'
CARD='bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2/bank/data_card.json'
CORE='assets/development_condition_bank_v1.py'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Fixed CPU review input '+b['path'])


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<4<<20,'Compact saved-point analysis output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E522_NONCE')==token['nonce']
        and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original owned CPU review worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No child or network in CPU review'))
    def budget():
        c.require(time.monotonic()-began<60 and not (OUT/'STOP.json').exists(),'Saved-point review60/STOP')
        c.require(not any(n.split('.')[0] in ('torch','scipy','models','trainers','datasets') for n in sys.modules),
                    'Only NumPy for public condition arrays, no GPU/model/AD')
    for b in plan['input_bindings']:verify(b)
    actual_plan=read(PRIOR+'/execution_plan_v1.json');actual=read(plan['actual_details_binding']['path'])
    audit=read(PRIOR+'/independent_serialized_output_and_original_gates_readback_v1.json')
    model=read(plan['model_binding']['path']);old=read(actual_plan['E515_details_binding']['path'])
    start=read(actual_plan['E470_details_binding']['path']);registry=read(actual_plan['current_registry_binding']['path'])
    coefficient=read(actual_plan['correction_coefficient_binding']['path']);a=list(map(F,coefficient['exact_serialized_coefficients']))
    reserve=read(plan['reserve_binding']['path'])['rows'];caps={r['metric']:r['original_native_cap'] for r in model['native173_original_direct_guards']}
    profiles={label:obj['native']['profiles']['fixed_candidate'] for label,obj in (('E470',start),('E515',old),('E521',actual))}
    metrics=[]
    for key in sorted(caps):
        cap=F(caps[key]);value=F(profiles['E521'][key]);prev=F(profiles['E515'][key]);base=F(profiles['E470'][key])
        metrics.append(dict(metric=key,original_cap=caps[key],E470_value=profiles['E470'][key],E515_value=profiles['E515'][key],
            E521_value=profiles['E521'][key],E521_exact_cap_headroom=str(cap-value),
            exact_change_from_E515=str(value-prev),exact_change_from_E470=str(value-base),
            worsened_from_E515=value>prev,worsened_from_E470=value>base,
            resolved_E515_failure=prev>cap>=value,retained_E515_pass=prev<=cap and value<=cap,E521_passed=value<=cap))
    counts={label:sum(F(v)<=F(caps[k]) for k,v in profile.items()) for label,profile in profiles.items()}
    c.require(len(metrics)==173 and counts==dict(E470=163,E515=169,E521=173)
        and sum(r['worsened_from_E515'] for r in metrics)==121
        and sum(r['resolved_E515_failure'] for r in metrics)==4
        and sum(r['retained_E515_pass'] for r in metrics)==169,'All173 values and regressions retained without reweighting')
    metric_binding=save('all173_exact_gains_regressions_and_headroom_v1.json',dict(rows=metrics,passed_counts=counts,
        E515_worsenings=121,E515_resolved=4,E515_retained=169,scientific_tolerance=0,
        no_aggregate_quality_score=True,exact_change_uses_stored_binary64_values=True))
    digest=hashlib.sha256();smallest=[];old_failed=[];new_failed=[];positive=zero=0
    for i,definition in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        v=F(actual['all5985_actual_values'][i]['value']);vold=F(old['all5985_actual_values'][i]['value'])
        b=F(start['all5985_actual_values'][i]['value']);prediction=b+sum(F(g)*x for g,x in zip(registry['primitive_plus_response_rows'][i],a))
        for offset,sign,name in ((0,-1,'upper_exact'),(1,1,'lower_exact')):
            side=2*i+offset;bound=F(Decimal(definition[name]));slack=sign*(v-bound);prior_slack=sign*(vold-bound)
            r=reserve[side];scale=F(r['exact_original_row_scale']);pred=sign*(prediction-bound);empirical=F(r['exact_empirical_reserve'])
            digest.update(('{}|{}\n'.format(side,slack)).encode('ascii'))
            row=dict(original_side_index=side,key=definition['key'],original_bound_exact=str(bound),E515_exact_slack=str(prior_slack),
                E521_exact_slack=str(slack),E521_slack_float=float(slack),exact_E470_scaled_actual_slack=str(slack/scale),
                fixed_empirical_reserve=str(empirical),new_exact_original_prediction_slack=str(pred),
                new_exact_reserved_prediction_slack=str(pred-empirical),exact_new_adverse_prediction_error=str(max(F(0),pred-slack)),
                observed_new_adverse_error_exceeds_fixed_reserve=max(F(0),pred-slack)>empirical)
            if prior_slack<0:old_failed.append(row)
            if slack<0:new_failed.append(side)
            positive+=slack>0;zero+=slack==0
            smallest.append((slack/scale,side,row));smallest.sort(key=lambda t:(t[0],t[1]));smallest=smallest[:12]
    c.require(not new_failed and [r['original_side_index'] for r in old_failed]==[19,25,228,262]
        and positive+zero==11970 and not audit['all_failed_physical_sides'],'Every original side rechecked, four failures resolved')
    physical_binding=save('all_original_side_readback_and_four_resolved_targets_v1.json',dict(original_sides=11970,
        positive_slack_sides=positive,zero_slack_sides=zero,failed_sides=new_failed,
        all11970_exact_slack_sha256=digest.hexdigest(),hash_schema='ASCII side_index|exact_slack newline, original order',
        twelve_smallest_E470_scaled_actual_slacks=[r for unused,unused2,r in smallest],four_E515_failed_sides=old_failed,
        row_scale_is_diagnostic_not_quality_or_robustness=True,empirical_reserve_is_not_future_error_bound=True))
    card=read(CARD);verify(card['bank_binding'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(actual_plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    from assets.development_condition_bank_v1 import validate_bank
    with np.load(ROOT/card['bank_binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    bank_audit=validate_bank(bank,card['clips']);budget()
    with np.load(ROOT/plan['current_bank_binding']['path'],allow_pickle=False) as z:
        stat_names=('aa_mean','aa_std','face_mean','face_std')
        parity={name:bool(z[name].dtype==bank[name].dtype and z[name].shape==bank[name].shape
                            and z[name].tobytes()==bank[name].tobytes()) for name in stat_names}
    c.require(all(parity.values()) and len(card['clips'])==4,'Exact current statistics, unchanged four exposed-val sources')
    metadata_base='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/'
    train={r['clip'] for r in read(metadata_base+'train/temporal_alignment_manifest.json')['clips']}
    val={r['clip'] for r in read(metadata_base+'val/temporal_alignment_manifest.json')['clips']}
    development_case=read(actual_plan['original_runtime_protocol_binding']['path'])['case']
    c.require(not train&val and development_case['clip_id'] in train
        and all(r['clip'] in val and r['clip']!=development_case['clip_id'] for r in card['clips']),
        'Current recorded source metadata separates tuning train clip and four val clip IDs')
    cases=[]
    methods=['unmoved_B1','original_CFM_fixed_point','fixed_E521']
    for i,clip in enumerate(card['clips']):
        for j,seed in enumerate((144123,244123)):
            order=methods[i%3:]+methods[:i%3]
            if j:order=list(reversed(order))
            cases.append(dict(case_id=clip['clip']+'/'+str(seed)+'/cold_start_first60',clip_id=clip['clip'],source_index=i,
                speaker_bank_value=clip['speaker'],seed=seed,window_indices=[0,1,2,3],
                val_cache_window_indices=clip['window_indices'][:4],mode='cold_start',initial_history='empty_mask',
                warmup_window_indices=[],score_relative_frames=[0,60],raw_source_score_frames15=[100,160],
                raw_source_visible_frames15=[100,164],point_order=order,
                seed_rule='Same existing run_stage0_rollout seed and local window reset for all paired methods',
                GT_prefixes_authorized=False,field_calls_per_network_per_point=800))
    first=cases[0]
    design=dict(status='CPU_INPUTS_VALIDATED_WIDER_CASE_DESIGN_NOT_GPU_READY',cases=cases,case_count=8,
        fixed_case_order=True,selection_rule='All four historical E259 exposed-val sources in original order, two fixed historical seeds; never choose by new outputs',
        inference_windows_per_case=4,committed_frames_per_case=60,lookahead_frames=4,independent_clip_count=4,
        parameter_points=methods,rollouts_for_full_plan=24,expected_field_calls_per_network_full_plan=19200,
        future_first_case_only=first,remaining_cases_auto_authorized=False,
        E521_parameter_digest=read(PRIOR+'/fixed_parameter_construction_receipt_v1.json')['candidate_parameter_named_digest'],
        E521_scalar_contract_binding=actual_plan['correction_coefficient_binding'],
        B1_buffers_binding=next(r['binding'] for r in read(actual_plan['original_runtime_protocol_binding']['path'])['materials'] if r['role']=='raw_B1'),
        CFM_delta_metadata_binding=plan['CFM_delta_metadata_binding'],
        bank_binding=card['bank_binding'],card_binding=plan['card_binding'],bank_value_audit=bank_audit,statistics_parity_with_tuning_bank=parity,
        bank_adapter_required='Select original source row and first four feature windows; score target_joined first60; retain64 visible GT frames for support; never pass GT to generation',
        B1_and_CFM_reference_requirement='Both are fresh forwards for this new input and seed, using fixed original parameter definitions and same B1 buffers; no old Scott output or historical branch50 output reuse',
        case_local_cap_rule='For each of same173 native error metrics, min(new unmoved_B1 value,new original_CFM value), zero scientific tolerance; freeze formula before collecting references',
        current_Scott_absolute_caps_transfer_allowed=False,
        raw_guard_requirement='Rebuild each new-case physical173/42/1440/OR guard from own GT and paired reference values; independent proof of native/physical equivalence required before candidate admission',
        no_reference_dependent_candidate_selection=True,no_refit_or_step_change=True,
        exposure_boundary='All four val clips and both seeds were previously used in E260/E261 for a different branch sampler; development cross-clip check only, not sealed/untouched test or unseen speaker',
        E9_checkpoint_selection_exposure_exhaustively_audited=False,recording_session_independence_verified=False,
        historical_branch_outputs_read=False,sealed_outputs_read=False,
        rollout_backend='Original RK4/50, full joint network, actual Float64 parameter points, own generated20-frame histories',
        runtime_implementation_ready=False,GPU_execution_ready=False,
        gaps=['CPU bank schema adapter to original case_features/gt_normalized',
              'Fresh paired B1 and original CFM reference workers with frozen parameter receipts',
              'Per-case173 and physical/min/OR contract compiler independent of Scott constants',
              'Owned first-triplet lifecycle, resource/cost budget and state restoration preflight'],
        no_CI_or_population_speed_or_generalization_claim=True,training_authorized=False,default_change_authorized=False)
    design_binding=save('cross_clip_development_validation_design_v1.json',design)
    for b in plan['input_bindings']:verify(b)
    budget();save('CPU_result_v1.json',dict(status='COMPLETE_PASSING_CASE_REVIEW_AND_EXPOSED_VAL_DESIGN',
        metric_binding=metric_binding,physical_binding=physical_binding,validation_design_binding=design_binding,
        current_actual_quality='173/173_42/42_1440/1440_7/7_OR_SINGLE_TUNED_CASE_ONLY',
        new_validation_outputs=0,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_output_points=0,
        new_coefficients=0,new_solver_calls=0,optimizer_updates=0,CPU_seconds=time.monotonic()-began))


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh one bounded saved-output and val-input review, no retry')
    scope=read(PRIOR+'/next_CPU_saved_reserve_candidate_analysis_scope_v1.json')
    for b in scope['input_bindings']:verify(b)
    actual_plan=read(PRIOR+'/execution_plan_v1.json');card=read(CARD)
    old_bank_protocol=read('logs/e259_open_val_bank_r2_20261013/protocol_v1.json')
    core=next(row for row in old_bank_protocol['sources'] if row['binding']['path']==CORE);c.verify(core)
    original=read(actual_plan['original_runtime_protocol_binding']['path'])
    finite=read('logs/e296_finite_points_20261014/protocol_v1.json')
    delta=next(row for row in finite['materials'] if row['role']=='CFM_delta')
    # Only metadata for the large original CFM map here; no claim of a new full SHA.
    s=(ROOT/delta['binding']['path']).stat();c.require(c.identity(s)==delta['identity'],'Original CFM fixed map file identity before future full-map readiness')
    metadata='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/'
    paths=[SOURCE,CARD,CORE,'assets/worker_platform_cache_e390_v1.py',PRIOR+'/post_delivery_check_v1.json',
        'logs/e296_finite_points_20261014/protocol_v1.json','logs/e259_open_val_bank_r2_20261013/protocol_v1.json',
        'paper-workbench/records/2026-10-13-open-validation-input-alignment.md',
        'paper-workbench/records/2026-10-13-open-validation-two-seed-replication.md',
        metadata+'train/temporal_alignment_manifest.json',metadata+'val/temporal_alignment_manifest.json']
    inputs={b['path']:b for b in scope['input_bindings']}
    for path in paths:inputs[path]=c.snapshot(path)['binding']
    extras=[card['bank_binding'],actual_plan['platform_binding'],actual_plan['original_runtime_protocol_binding'],
        actual_plan['physical_plan_binding'],next(r['binding'] for r in original['materials'] if r['role']=='bank')]
    physical=read(actual_plan['physical_plan_binding']['path']);extras.append(physical['inputs']['model']['binding'])
    for b in extras:inputs[b['path']]=b
    for b in inputs.values():verify(b)
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(input_bindings=list(inputs.values()),actual_details_binding=next(b for b in scope['input_bindings'] if b['path'].endswith('actual_native_and_physical_all_original_gates_v1.json') and b['path'].startswith(PRIOR)),
        model_binding=physical['inputs']['model']['binding'],reserve_binding=next(b for b in scope['input_bindings'] if b['path'].endswith('all11970_original_side_empirical_reserves_v1.json')),
        card_binding=c.snapshot(CARD)['binding'],current_bank_binding=next(r['binding'] for r in original['materials'] if r['role']=='bank'),
        CFM_delta_metadata_binding=delta,large_CFM_map_full_SHA_reverified=False,
        worker_seconds=60,owner_seconds=80,RSS_cap_bytes=1<<30,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<80 and not (OUT/'STOP.json').exists(),'CPU review owner80/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One CPU review process/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,E522_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Complete passing-case and exposed-val input review')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='CPU review native cleanup incomplete'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_PASSING_CASE_AND_VAL_INPUT_REVIEW' if not errors else 'STOP_CPU_REVIEW_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,owner_seconds=time.monotonic()-began,peak_RSS_bytes=peak))
    c.require(not errors,'CPU review and owned resources completed')
    print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Explicit bounded --run for CPU-only saved evidence and exposed val inputs')
