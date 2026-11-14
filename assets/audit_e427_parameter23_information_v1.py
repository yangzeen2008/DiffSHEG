"""CPU-only saved-receipt information audit; no large map reads or solves."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.certificate_column23_e427_v1 import evaluate,pack,unpack
SOURCE='assets/audit_e427_parameter23_information_v1.py';HELPER='assets/certificate_column23_e427_v1.py';FINAL='assets/finalize_e427_parameter23_information_v1.py'
NS='logs/e427_parameter23_information_20261018';OUT=ROOT/NS;PRE='logs/e425_composite23_vjp_preparation_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh E427 CPU audit namespace')
    prior=read(PRE+'actual_execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb,'Accepted CPU-only scope unchanged');scope=read(sb['path'])
    packet_path='logs/e423_certificate23_information_20261018/prospective_certificate23_composite_math_packet_v1.json';packet=read(packet_path)
    paths=dict(prior=PRE+'actual_execution_summary_20261018_v1.json',scope=sb['path'],review=prior['CPU_review_binding']['path'],admission=scope['actual_receipt_admission_binding']['path'],packet=packet_path,certificate=packet['original_certificate_binding']['path'],model=packet['original_model_binding']['path'],registry=scope['original_response_registry_binding']['path'],manifest=scope['original_current20_manifest_binding']['path'],numeric='logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json',spec='logs/e379_directional_response_feasibility_20261018_v2/archived_normals_and_adjoint_expectations_v1.json',eye=scope['eye_coordinate_witness_binding']['path'],seed_review=scope['original23_term_seed_review_binding']['path'],JVP_history='logs/e419_frozen_reference_resume_20261018/actual_execution_summary_20261018_v1.json',protocol21='logs/e401_composite_vjp_preparation_20261018/protocol_v1.json',protocol22='logs/e414_clock35_repair_20261018/protocol_v1.json',protocol23=PRE+'protocol_v1.json')
    for key in ('actual_receipt_admission_binding','original_response_registry_binding','original_current20_manifest_binding','eye_coordinate_witness_binding','original23_term_seed_review_binding'):
        b=scope[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual admitted evidence: '+key)
    for key in ('original_certificate_binding','original_model_binding'):
        b=packet[key];c.require(c.snapshot(b['path'])['binding']==b,'Original23 certificate/model bound')
    registry=read(paths['registry']);c.require(registry['direction_indices']==list(range(22)) and len(registry['original_column_reports'])==22,'Exactly22 admitted actual columns')
    for j,row in enumerate(registry['original_column_reports']):
        c.require(row['index']==j and c.snapshot(row['binding']['path'])['binding']==row['binding'],'Ordered actual physical report SHA');paths['report%02d'%j]=row['binding']['path']
    old=read(PRE+'protocol_v1.json')
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,HELPER,FINAL):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(status='FROZEN_E427_NO_MAP_READ_NO_SOLVE_INFORMATION_AUDIT',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,HELPER,FINAL,'assets/certificate_new_column_e403_v1.py']+list(c.HELPERS))],protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,full_parameter_map_reads=0,new_network_calls=0,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False,scope=scope['scope']))
    print(json.dumps(dict(status='PASS_E427_CPU_PREPARED',binding=pb)),flush=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E427_NONCE')==token['nonce'],'Original owned CPU worker identity')
    forbidden=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=os.fsdecode(args[0]).lower()
            if path.endswith(('.bin','.npy','.npz','.tar','.pt','.pth')):
                forbidden.append(path);raise RuntimeError('No parameter, array or model file opens in metadata audit')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','torch','scipy','models','datasets','trainers') for n in sys.modules),'No array, model, AD or solver framework imported')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Bounded32MiB outputs')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path']);scope=get('scope');prior=get('prior');review=get('review');admission=get('admission');packet=get('packet');model=get('model');certificate=get('certificate');numeric=get('numeric');eye=get('eye');seed_review=get('seed_review')
    c.require(prior['status']=='PASS_E426_ACTUAL23_COMPOSITE_PARAMETER_VJP_AND_STABLE22_ADJOINTS' and review['status']=='PASS_ONE_COMPOSITE23_PARAMETER_MAP_AND22_ADJOINTS_CPU_REVIEW' and prior['original_resources_closed'] and admission['original_jobs_and_handles_closed'],'Actual new map and full CPU admission, no output proxy')
    geom=review['descriptive_parameter_information'];norm2=geom['squared_norm'];norm=math.sqrt(norm2)
    c.require(geom==scope['parameter_information']==prior['parameter_information'] and norm2>0 and geom['outside_existing22_norm_not_computed'],'Same actual nonzero norm; no invented projection residual')
    for row in scope['original22_map_rows']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All22 original map identities, no opens')
    c.require(c.identity(c.plain(ROOT/scope['admitted_parameter_map_binding']['path']))==scope['admitted_parameter_map_identity'],'New map identity only')
    c.require(len(review['adjoint_checks'])==len(scope['original22_direction_rules'])==len(geom['actual22_unit_direction_pairings'])==22,'Exactly22 actual normalized pairings')
    align=[]
    with localcontext() as ctx:
        ctx.prec=100;dn=Decimal.from_float(norm2).sqrt()
        for j,(row,rule,target) in enumerate(zip(review['adjoint_checks'],scope['original22_direction_rules'],geom['actual22_unit_direction_pairings'])):
            want=row['primary_expected_actual_q_dot_saved_JVP'];tol=1e-10+1e-7*abs(want);got=row['observed_stable_parameter_adjoint']
            c.require(row['direction_index']==rule['direction_index']==j and row['passed'] and got==target and row['numeric_limit']==tol and abs(got-want)<=tol and rule['positive_raw_normalizer']>0 and rule['direction_sign']==(1 if j<20 else -1),'Original actual signs, norms, pairings and numerical gate')
            ratio=got/norm;decimal=Decimal.from_float(got)/dn;c.require(abs(ratio-float(decimal))<=4*math.ulp(ratio),'Independent Decimal100 normalized pairing')
            align.append(dict(direction_index=j,actual_stable_pairing=got,normalized_direction_scale=ratio,Decimal100_normalized_pairing=str(decimal),arithmetic_allowance=row['arithmetic_allowance'],original_AD_agreement_limit=tol,actual_output_pairing=want,exact_orthogonality_claim=False,actual_rounded_direction_not_assumed_exact_unit_norm=True))
    info=save('actual_parameter23_information_v1.json',dict(status='ACTUAL_NONZERO_GRADIENT_WITH_TINY22_PAIRINGS_NO_SPAN_SOLVE',parameter_squared_norm=norm2,positive_raw_normalizer=norm,Decimal100_norm=str(dn),pairings=align,max_abs_pairing=max(abs(r['actual_stable_pairing']) for r in align),max_abs_normalized_direction_scale=max(abs(r['normalized_direction_scale']) for r in align),outside_existing22_squared_norm=None,parameter_basis_rank_not_computed=True,small_pairings_are_numerical_evidence_not_exact_span_nonmembership=True,original_response_shape=[173,22],new_response_column_unknown=True,no_vector_or_Gram_solve=True))
    c.require(len(packet['primitive_terms'])==23 and len(seed_review['all506_primitive_pairs'])==506,'Actual23 terms and complete506 archived checks')
    replay=[];eyes=[]
    for j in range(22):
        budget();report=get('report%02d'%j);r=evaluate(report,packet,certificate,model,numeric,c.require)
        c.require(all(row['actual_primitive_slope']==t['original22_primitive_response'][j] for row,t in zip(r['terms'],packet['primitive_terms'])),'All506 selected actual physical slopes replay')
        c.require(unpack(r['exact_certificate_new_entry'])==0 and unpack(r['actual_machine_coefficient_new_entry'])==unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]),'Exact23 weights still annihilate22 current columns; machine residuals retained')
        raw=next(row for row in report['raw_face_coordinates'] if (row['frame'],row['channel_index'])==(5,9))
        c.require(raw['raw_coordinate_plus_derivative']==eye['existing22_actual_raw_eye_responses'][j]!=0 and raw['value']==eye['physical_primitive']['base'] and raw['effective_raw_lower']==eye['physical_primitive']['lineage']['effective_raw_lower'],'Actual eye response/base/lower bound unchanged')
        eyes.append(dict(direction_index=j,raw_eye_plus_response=raw['raw_coordinate_plus_derivative'],original_lower_slack=raw['lower_slack']));replay.append(dict(direction_index=j,**r))
    replay_binding=save('certificate23_actual22_column_replay_v1.json',dict(status='PASS_REAL22_COLUMNS_506_PRIMITIVES_EXACT23_CERTIFICATE',all22_reports=replay,weighted_original_RHS=certificate['weighted_original_RHS_exact'],certificate_still_valid_on_existing22_affine_screen=True,parameter_norm_does_not_change_current_certificate=True,new_direction_certificate_entry=None,nonzero_new_entry_would_not_prove_feasibility=True))
    raw_terms=[t for t in packet['primitive_terms'] if t['family']=='raw_face'];c.require(len(raw_terms)==1 and raw_terms[0]['primitive_index']==3189 and raw_terms[0]['sign']==-1 and eye['normalized_output_index']==1110 and all(v==0 for v in eye['existing22_output_covector_values']),'Same specific raw-eye lower bound and admitted output witness')
    partial=F(raw_terms[0]['actual_signed_Float64_scalar_coefficient'])*F(raw_terms[0]['physical_primitive_lineage']['raw_expression_scale'])
    c.require(partial==unpack(eye['new_machine_scalar_output_component_exact']) and float(partial)==seed_review['actual_eye_derivative'],'Exact original eye component retained in admitted23 output seed')
    eye_binding=save('eye_output_to_parameter_evidence_boundary_v1.json',dict(status='OUTPUT_COORDINATE_GAP_AND_NONZERO_COMPOSITE_PARAMETER_GRADIENT_DISTINGUISHED',normalized_output_index=1110,raw_eye_key='raw_face/5/9',original_lower_margin_exact=eye['original_raw_lower_margin_exact'],original_output_gap_witness_binding=scope['eye_coordinate_witness_binding'],existing22_raw_eye_responses=eyes,new23_output_component_exact=pack(partial),actual23_output_component=seed_review['actual_eye_derivative'],actual_composite_parameter_squared_norm=norm2,individual_eye_parameter_gradient_not_acquired=True,eye_component_survival_cannot_be_isolated_from_composite_map=True,no_actual_parameter_span_independence_or_unique_cause_claim=True,no_new_column_or_finite_safe_step_claim=True,no_floor_removed_or_relaxed=True))
    candidate=save('prospective_negative23_gradient_math_v1.json',dict(status='MATH_ONLY_NO_DIRECTION_OR_EXPECTATION_VECTOR_CONSTRUCTED',source_gradient_binding=scope['admitted_parameter_map_binding'],source_gradient_identity=scope['admitted_parameter_map_identity'],proposed_direction_index=22,proposed_direction_sign=-1,positive_raw_normalizer=norm,theoretical_formula='d_ideal=-g23/sqrt(saved_stable_norm_squared); actual d_round=Float64((-g23)/saved_positive_normalizer)',ideal_self_adjoint_prediction=-norm,prediction_not_measurement=True,future_primary_self_adjoint='Stable actual g23 dot actual rounded d; do not substitute ideal -norm.',no_projection_subtraction=True,no_parameter_direction_file_or_tensor=True,no_parameter_point=True,no_step_radius_or_correction_weight_selected=True))
    spec=get('spec');c.require(len(spec['metric_order'])==28 and len(spec['current20_basis_order'])==20,'Original raw20/native28 contract')
    # Only paths/bindings from already admitted protocols: no seed-array opens.
    composite_seeds=[get('protocol'+str(i))['seed_binding'] for i in (21,22,23)]
    jhistory=get('JVP_history')
    acquisition=save('one_new_direction_minimal_acquisition_protocol_v1.json',dict(status='CPU_DESIGN_ONLY_NO_EXECUTOR_OR_GPU_RUN',candidate_math_binding=candidate,actual_information_binding=info,certificate_replay_binding=replay_binding,eye_boundary_binding=eye_binding,original_anchor_hash=packet['original_anchor_hash'],source_gradient_binding=scope['admitted_parameter_map_binding'],source_gradient_identity=scope['admitted_parameter_map_identity'],positive_raw_normalizer=norm,proposed_direction_index=22,proposed_direction_sign=-1,needed_new_data='Exactly one actual complete-reference JVP at E346. No parameter VJP batch or finite parameter point.',parameter_reference_before_output_observation='First stream g23 plus22 original raw covectors using stable products on actual rounded (-g23)/fixed_norm; freeze raw20,old21,old22,new23-self pairings and rounded direction norm/named digest before any new JVP output.',native28_reference='Original raw20-to-native28 recovery and chain rules on new stable raw products. Never rescale archived normalized-direction pairings into new raw expectations.',must_not_rescale_archived_normalized_pairings=True,future_full_parameter_files=23,future_full_input_bytes=28711769216,future_coordinates=156042224,future_named_tensors=552,future_stable_products=24,future_first_chunk_exact_products=6144,stable_product_order='20 raw originals +2 historical composites +new self +rounded direction norm',new_native28_and3_composite_actual_parameter_expectations_unknown=True,composite_seed_bindings=composite_seeds,actual_GPU_step='One complete-reference forward AD,800 field calls/network; original13 primal arrays,9 floating tangent arrays,3 generated-history tangents; exact rounded direction named digest matches CPU. Durable capture and full source/RNG/object restoration.',required_response_review='31 adjoints =native28+old21+old22+new23; full173 native/42 regions/2773 transition energies/3060 raw-face coordinates/6120 sides/1440 floors/all7 OR. Exact23 and actual machine certificate projection/rounding, plus explicit raw_face/5/9 lower-side response. A broken certificate is not feasibility or finite safety.',adjoint_count=31,numerical_limits=dict(adjoint_abs=1e-10,adjoint_rel=1e-7,primitive_slope_abs=numeric['slope_abs'],primitive_slope_rel=numeric['slope_rel'],value_abs=numeric['value_abs'],value_rel=numeric['value_rel'],scientific_tolerance=0),historical_stable23_file_CPU_seconds=review['CPU_seconds'],historical_last_JVP_summary_binding=plan['inputs']['JVP_history']['binding'],proposed_total_seconds=2100,proposed_reference_CPU_seconds=1300,proposed_reference_latest_owner_second=1300,proposed_GPU_supervisor_seconds=480,proposed_independent_GPU_latest_owner_second=1800,proposed_response_CPU_seconds=240,proposed_response_CPU_latest_owner_second=2040,proposed_cleanup_seconds=60,budget_is_limit_not_completion_guarantee=True,repeated_duration_confirmation_required=False,source_clock_for_future_CPU_preparation='assets/development_sampling_qpc_contract_e414_v1.py',must_test_actual2100_clock_and_consumers=True,original_resource_and_numerical_limits_retained=True,new_network_JVPs_after_executable_preflight=1,new_parameter_VJPs=0,do_not_materialize_direction_during_CPU_preparation=True,no_Gram_or_correction_solve=True,no_point_update_training_or_auto_retry=True))
    budget();c.require(not forbidden,'No prohibited file open attempted')
    b=save('CPU_review_v1.json',dict(status='PASS_E427_PARAMETER23_INFORMATION_AND_ACTUAL22_CERTIFICATE_REPLAY',actual_information_binding=info,certificate_replay_binding=replay_binding,eye_boundary_binding=eye_binding,candidate_math_binding=candidate,acquisition_design_binding=acquisition,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,original22_columns_replayed=22,actual_primitive_pairs_replayed=506,new_gradient_norm=norm,max_abs_normalized_direction_scale=max(abs(r['normalized_direction_scale']) for r in align),parameter_outside_existing22_norm_unknown=True,prohibited_open_attempts=forbidden,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,original_quality='147/173',response_registry_shape=[173,22],training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E427_CPU_INFORMATION',binding=b)),flush=True)

def run():
    c.framework_free();began=time.monotonic();c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One bounded CPU audit');nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0,new_GPU_calls=0))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU parent110/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One CPU process2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E427_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E427_PARAMETER23_INFORMATION_AND_ACTUAL22_CERTIFICATE_REPLAY','Actual bounded CPU audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    b=save('CPU_outcome_v1.json',dict(status='PASS_E427_CPU_INFORMATION_AND_RESOURCES_CLOSED' if not errors else 'STOP_E427_CPU_AUDIT_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_parameter_points=0,new_updates=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('CPU metadata-only modes')
