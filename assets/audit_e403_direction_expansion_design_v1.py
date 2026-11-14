# -*- coding: utf-8 -*-
"""Bounded CPU design from admitted receipts only, no full map reads."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.certificate_new_column_e403_v1 import evaluate,pack,unpack
SOURCE='assets/audit_e403_direction_expansion_design_v1.py';HELPER='assets/certificate_new_column_e403_v1.py'
NS='logs/e403_direction_expansion_design_20261018';OUT=ROOT/NS;PRE='logs/e401_composite_vjp_preparation_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded JSON output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only expansion design')
    prior=read(PRE+'actual_execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb,'Accepted CPU-only no-direction design scope');scope=read(sb['path'])
    p399=read('logs/e399_certificate_information_20261018/CPU_plan_v1.json');packet_path='logs/e399_certificate_information_20261018/prospective_single_composite_VJP_math_packet_v1.json';packet=read(packet_path)
    paths=dict(prior=PRE+'actual_execution_summary_20261018_v1.json',scope=sb['path'],admission=scope['actual_map_receipt_admission_binding']['path'],review=prior['CPU_review_binding']['path'],worker=prior['worker_binding']['path'],packet=packet_path,certificate=packet['original_certificate_binding']['path'],model=packet['original_model_binding']['path'],
        manifest=scope['original_current20_manifest_binding']['path'],normal_spec=p399['inputs']['spec']['binding']['path'],numeric='logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json',registry=p399['inputs']['registry']['binding']['path'],
        original_JVP_protocol=p399['inputs']['original_numeric']['binding']['path'],historical_JVP='logs/e392_final_direction_batch_20261018/actual_execution_result_20261018_v1.json',protection_contract=p399['inputs']['contract']['binding']['path'])
    for b in (scope['actual_map_receipt_admission_binding'],scope['original_current20_manifest_binding'],packet['original_certificate_binding'],packet['original_model_binding']):c.require(c.snapshot(b['path'])['binding']==b,'Actual admitted mathematical input binding')
    for entry in read(paths['registry'])['original_column_reports']:
        b=entry['binding'];c.require(c.snapshot(b['path'])['binding']==b,'Actual original20 complete physical report');paths['report%02d'%entry['index']]=b['path']
    old=read(PRE+'protocol_v1.json')
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,HELPER):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_E403_CPU_SIGN_EXPECTATIONS_AND_CERTIFICATE_COLUMN_DESIGN',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,HELPER]+list(c.HELPERS))],protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_full_map_reads=0,new_network_calls=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,automatic_retries=0,direct_human_reply='按方案继续推进主线',scope=scope['scope']))
    print(json.dumps(dict(status='PASS_E403_CPU_DESIGN_SCOPE_FROZEN',binding=binding)),flush=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E403_NONCE')==token['nonce'],'Original owned CPU design worker')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch','numpy','scipy','models','datasets','trainers') for n in sys.modules),'No framework, network or solver import')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    prior=get('prior');scope=get('scope');review=get('review');manifest=get('manifest');spec=get('normal_spec');packet=get('packet');certificate=get('certificate');model=get('model');numeric=get('numeric');original=get('original_JVP_protocol');contract=get('protection_contract')
    c.require(prior['status']=='PASS_E402_ONE_ACTUAL_COMPOSITE_PARAMETER_VJP_FULL_CPU_ADMISSION' and review['status']=='PASS_ONE_COMPOSITE_PARAMETER_MAP_AND20_ADJOINTS_CPU_REVIEW' and prior['original_resources_closed'],'Actual full parameter VJP/CPU admission before design')
    c.require(c.identity(c.plain(ROOT/scope['admitted_parameter_map_binding']['path']))==scope['admitted_parameter_map_identity'],'Admitted full gradient identity only; no new full read')
    geometry=review['descriptive_parameter_information'];norm2=geometry['squared_norm'];norm=math.sqrt(norm2)
    c.require(norm2>0 and math.isclose(norm2,math.fsum(review['gradient_map']['branch_squared_norm'].values()),abs_tol=1e-12,rel_tol=1e-8),'Actual nonzero full parameter norm, not output-q norm')
    c.require(geometry==scope['parameter_geometry']==prior['parameter_information'] and geometry['outside_existing20_squared_norm_raw']>0,'Actual numerical information outside original20')
    c.require(spec['metric_order']==manifest['current28_metrics'] and spec['current20_basis_order']==manifest['current28_metrics'][:20] and spec['recovery28_from_current20']==manifest['recovery28_from_current20'],'Original raw20/native28 recovery order')
    W=spec['recovery28_from_current20'];factors=spec['native_chain_factors'];raw20=[];raw20_exact=[]
    for j,row in enumerate(review['adjoint_checks']):
        oldnorm=math.sqrt(manifest['current20_Gram'][j][j]);observed=row['observed_parameter_adjoint'];exact=-F(oldnorm)*F(observed)/F(norm);value=-oldnorm*observed/norm
        c.require(oldnorm==spec['unit_direction_norms'][j] and row['direction_index']==j,'Original named basis direction normalization')
        c.require(abs(value-float(exact))<=original['dot_abs_tolerance']+original['dot_rel_tolerance']*abs(float(exact)),'Independent exact rounded-observation raw20 prediction')
        raw20.append(value);raw20_exact.append(exact)
    predictions=[]
    for i,metric in enumerate(spec['metric_order']):
        budget();value=factors[i]*math.fsum(float(a)*b for a,b in zip(W[i],raw20));exact=F(factors[i])*sum((F(a)*v for a,v in zip(W[i],raw20_exact)),F(0))
        with localcontext() as ctx:
            ctx.prec=70;independent=Decimal.from_float(factors[i])*sum((Decimal.from_float(a)*Decimal.from_float(v) for a,v in zip(W[i],raw20)),Decimal(0))
        c.require(abs(value-float(exact))<=1e-12+1e-10*abs(float(exact)) and abs(value-float(independent))<=1e-12+1e-10*abs(float(independent)),'Independent native28 recovery from actual archived parameter inner products')
        predictions.append(dict(metric=metric,expected_native_adjoint=value,exact_expression_from_archived_rounded_observations=pack(exact),Decimal70_recovery=str(independent),zero_filled=False))
    prediction_binding=save('signed_direction_and_known28_predictions_v1.json',dict(status='CPU_PREDICTIONS_ONLY_NO_PARAMETER_DIRECTION_CONSTRUCTED',admitted_gradient_binding=scope['admitted_parameter_map_binding'],admitted_gradient_identity=scope['admitted_parameter_map_identity'],parameter_squared_norm=norm2,parameter_norm=norm,
        prospective_direction='d = -g / sqrt(admitted_full_parameter_squared_norm)',prospective_direction_sign=-1,prospective_positive_raw_normalizer=norm,
        theoretical_fixed_seed_directional_derivative=-norm,theoretical_identity='q dot J_theta d = g dot d = -||g|| in exact arithmetic for the same q and reference. Future actual streamed g dot d is the primary target; do not substitute this prediction for a measurement.',
        no_orthogonal_projection_subtraction=True,original20_projection_squared_norm=geometry['projection_on_existing20_squared_norm'],rounded_outside_fraction_is_not_exact_orthogonality_claim=True,
        raw20_predicted_inner_products=raw20,native28_predictions=predictions,predictions_derived_from_archived_rounded_inner_products_not_new_full_map_read=True,
        near_zero_large_scale_native_adjoint_checks_may_be_numerically_difficult=True,original_adjoint_abs_tolerance=original['adjoint_abs_tolerance'],original_adjoint_rel_tolerance=original['adjoint_rel_tolerance'],no_tolerance_relaxation_or_near_zero_replacement=True,
        no_step_radius_weight_or_correction_coefficient_selected=True,no_new_parameter_vector_file_or_point=True))
    replay=[]
    for j in range(20):
        budget();report=get('report%02d'%j);audit=evaluate(report,packet,certificate,model,numeric,c.require)
        c.require(unpack(audit['exact_certificate_new_entry'])==0 and unpack(audit['actual_machine_coefficient_new_entry'])==unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]),'All20 real old columns: exact cancellation, actual machine residual retained')
        c.require(all(r['actual_primitive_slope']==t['original20_primitive_response'][j] for r,t in zip(audit['terms'],packet['primitive_terms'])),'All420 original physical primitive observations unchanged')
        replay.append(dict(direction_index=j,**audit))
    replay_binding=save('original21_certificate_and_real20_replay_v1.json',dict(status='PASS_ORIGINAL20_ACTUAL_COLUMNS_AND21_FIXED_CERTIFICATE_SIDES',reports=replay,original_negative_RHS=certificate['weighted_original_RHS_exact'],original_certificate_not_declared_broken_by_parameter_norm=True,actual_new_column_certificate_entry_unknown=True))
    history=get('historical_JVP');history_rows=history['accepted_columns'];c.require(len(history_rows)==4 and history['complete_original20_projected_columns'],'Actual same-reference JVP history')
    acquisition=save('one_new_direction_response_acquisition_protocol_v1.json',dict(status='DESIGN_FIXED_INPUTS_AND_NUMERICS_ONLY_NOT_EXECUTABLE_OR_GPU_AUTHORIZED',prediction_binding=prediction_binding,original20_certificate_replay_binding=replay_binding,
        original_gradient_binding=scope['admitted_parameter_map_binding'],original_gradient_identity=scope['admitted_parameter_map_identity'],original_normal_spec_binding=plan['inputs']['normal_spec']['binding'],original_admitted_parameter_review_binding=plan['inputs']['review']['binding'],actual_output_seed_binding=scope['original_seed_binding'],
        proposed_direction_index=20,proposed_direction_sign=-1,raw_gradient_normalizer=norm,
        direction_materialization='Only inside a separately accepted one-JVP worker: full SHA/named-layout stream original g once, construct each temporary tangent tensor as -raw_g/positive_norm. No separate1.248GB direction file is needed. Check complete552/156042224 shape, original full raw SHA, finite/nonzero normalized norm, and accumulate actual g dot constructed_d. Preserve exact anchor primals, buffers and original source state.',
        proposed_network_operation='One checkpoint-free full conditional/generated-history forward-AD trajectory, original raw Float32 noise factories and original Double parameter tangent. Exactly800 calls per joint/audio/expression/gesture, no backward/VJP, no second ordinary forward, no finite point.',
        required_durable_output='All13 exact E346 primal arrays and nine actual floating tangent arrays before final expensive source hashing; all three live generated-prefix tangent CopySlices/known-mask/commit identities. Missing computed tangent is failure, never zero.',
        required_adjoint_targets=dict(original_native28=predictions,extra_composite_fixed_q='Actual q dot captured committed JVP versus actual streamed g dot constructed_d; independently Decimal70 accumulation. Also report theoretical -||g|| and numerical difference separately.'),
        required_full_physical_responses=dict(native_metrics=173,canonical_regions=42,transition_energies=2773,raw_face_coordinates=3060,original_floor_records=1440,existential_OR_groups=7,primitive_rows=len(model['primitive_rows']),primitive_sides=len(model['conjunctive_rhs_exact'])),
        required_original_native_gates_preserved=True,all147_currently_passing_caps_preserved=True,
        native_nonsmooth_rules='Recover actual plus/minus directional abs/max/tie/peak predicates from complete atom responses; do not replace raw amplitude energies by native absolute errors, select a witness for any OR group, or discard true amplitude lower bounds.',
        numerical_limits=dict(native28_abs=original['adjoint_abs_tolerance'],native28_rel=original['adjoint_rel_tolerance'],composite_adjoint_abs=original['adjoint_abs_tolerance'],composite_adjoint_rel=original['adjoint_rel_tolerance'],dot_abs=original['dot_abs_tolerance'],dot_rel=original['dot_rel_tolerance'],physical_output_plan_binding=plan['inputs']['numeric']['binding'],scientific_tolerance=0),
        certificate_review='Use certificate_new_column_e403_v1.evaluate on the actual full protection report. Compute exact rational sum(sign*lambda*observed_primitive_slope), actual Float64-weight sum and coefficient-rounding difference separately. Nonzero exact new entry invalidates only these old multipliers for the expanded serialized affine matrix; require negative entry at inherited numerical agreement limits to corroborate the chosen negative sign. It does not establish feasibility or finite quality. Another certificate may remain.',
        proposed_shared_seconds=600,GPU_supervisor_seconds=480,independent_GPU_hard_stop_seconds=500,CPU_seconds=80,CPU_latest_owner_second=580,cleanup_reserve_seconds=20,
        proposed_caps=dict(field_calls_per_network=800,new_network_JVPs=1,parameter_VJPs=0,free_GPU_MiB=10240,free_host_bytes=16<<30,free_disk_bytes=16<<30,CUDA_allocated_bytes=6<<30,tree_RSS_bytes=8<<30,CPU_RSS_bytes=2<<30,metadata_and_capture_bytes=32<<20,new_full_map_export_bytes=0),
        actual_history_binding=plan['inputs']['historical_JVP']['binding'],actual_history_max_GPU_parent_seconds=max(r['GPU_parent_seconds'] for r in history_rows),actual_history_max_column_seconds=max(r['whole_column_seconds'] for r in history_rows),new_composite_direction_GPU_runtime_and_numerics_unknown=True,budget_is_hard_stop_not_a_completion_guarantee=True,
        requires_CPU_executor_adaptation_and_startup_review_before_any_GPU_authorization=True,no_training_or_correction_solve_or_new_parameter_point=True,automatic_later_batches=False,automatic_retries=0,
        no_automatic_search_or_quality_claim_after_one_column=True))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_E403_CPU_SIGN_NATIVE28_AND_EXACT_CERTIFICATE_COLUMN_DESIGN',prediction_binding=prediction_binding,certificate_replay_binding=replay_binding,acquisition_design_binding=acquisition,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,actual_old_columns_replayed=20,actual_primitive_pairs_replayed=420,native_predictions=28,parameter_norm=norm,predicted_composite_directional_derivative=-norm,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,original_quality='147/173',training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_review_v1.json',report))),flush=True)

def run():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One bounded CPU design, no retry');nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0,new_GPU_calls=0))
    unused,jobs,closer,support=c.helpers();proc=job=cleanup=construction=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'Owned single CPU process2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E403_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E403_CPU_SIGN_NATIVE28_AND_EXACT_CERTIFICATE_COLUMN_DESIGN','Actual CPU design completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    report=dict(status='PASS_E403_CPU_DESIGN_AND_RESOURCES_CLOSED' if not errors else 'E403_CPU_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_network_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_outcome_v1.json',report),errors=errors)),flush=True);return int(bool(errors))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
