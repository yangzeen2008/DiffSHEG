"""CPU receipts/actual21 columns only; forbid parameter-file opens and solves."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.certificate_column22_e416_v1 import evaluate,pack,unpack
SOURCE='assets/audit_e416_parameter22_information_v1.py';HELPER='assets/certificate_column22_e416_v1.py'
NS='logs/e416_parameter22_information_20261018';OUT=ROOT/NS;PRE='logs/e414_clock35_repair_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Bounded JSON')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh no-direction CPU audit')
    prior=read(PRE+'actual_execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'])['binding']==sb,'Accepted CPU-only information scope');scope=read(sb['path'])
    packet_path='logs/e411_certificate22_information_20261018/prospective_certificate22_composite_math_packet_v1.json';packet=read(packet_path)
    paths=dict(prior=PRE+'actual_execution_summary_20261018_v1.json',scope=sb['path'],review=prior['CPU_review_binding']['path'],admission=scope['actual_receipt_admission_binding']['path'],worker=prior['worker_binding']['path'],packet=packet_path,certificate=packet['original_certificate_binding']['path'],model=packet['original_model_binding']['path'],registry=scope['original_response_registry_binding']['path'],manifest=scope['original_current20_manifest_binding']['path'],numeric='logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json',spec='logs/e379_directional_response_feasibility_20261018_v2/archived_normals_and_adjoint_expectations_v1.json',stable_history=PRE+'author_review_v1.json',JVP_history='logs/e404_certificate_direction_preparation_20261018/stopped_execution_summary_20261018_v1.json')
    for key in ('actual_receipt_admission_binding','original_response_registry_binding','original_current20_manifest_binding'):b=scope[key];c.require(c.snapshot(b['path'])['binding']==b,'Admitted receipt/input unchanged')
    for key in ('original_certificate_binding','original_model_binding'):b=packet[key];c.require(c.snapshot(b['path'])['binding']==b,'Original22-term exact certificate/model binding')
    registry=read(paths['registry']);c.require(registry['direction_indices']==list(range(21)) and len(registry['original_column_reports'])==21,'All21 actual projected-response columns')
    for row in registry['original_column_reports']:
        b=row['binding'];c.require(c.snapshot(b['path'])['binding']==b,'Actual complete physical response SHA');paths['report%02d'%row['index']]=b['path']
    old=read(PRE+'protocol_v1.json')
    for row in old['sources']+old['protected']:c.verify(row)
    for path in (SOURCE,HELPER,'assets/finalize_e416_parameter22_information_v1.py'):ast.parse((ROOT/path).read_bytes())
    OUT.mkdir();plan=save('CPU_plan_v1.json',dict(status='FROZEN_E416_NO_GRAM_SOLVE_NO_MAP_READ_CPU_INFORMATION_AUDIT',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(path) for path in dict.fromkeys([SOURCE,HELPER,'assets/certificate_new_column_e403_v1.py','assets/finalize_e416_parameter22_information_v1.py']+list(c.HELPERS))],protected=old['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,full_parameter_map_reads=0,new_network_calls=0,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False,scope=scope['scope']))
    print(json.dumps(dict(status='PASS_E416_CPU_AUDIT_PREPARED',binding=plan)),flush=True)

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E416_NONCE')==token['nonce'],'Owned CPU worker identity')
    # An OS/Python audit hook makes the no-parameter-read claim operational.
    # Source/DLL imports and declared JSON evidence remain accessible.
    forbidden=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=os.fsdecode(args[0]).lower()
            if path.endswith(('.bin','.npy','.npz','.tar','.pt','.pth')):
                forbidden.append(path);raise RuntimeError('No parameter/array/model file opens in this metadata-only audit')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90/2GiB/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','torch','scipy','models','datasets','trainers') for n in sys.modules),'No framework or solver imported')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Bounded32MiB output')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda k:read(plan['inputs'][k]['binding']['path']);scope=get('scope');prior=get('prior');review=get('review');admission=get('admission');packet=get('packet');model=get('model');certificate=get('certificate');registry=get('registry');numeric=get('numeric')
    c.require(prior['status']=='PASS_E415_ACTUAL22_COMPOSITE_PARAMETER_VJP_AND_STABLE21_ADJOINTS' and review['status']=='PASS_ONE_COMPOSITE22_PARAMETER_MAP_AND21_ADJOINTS_CPU_REVIEW' and prior['original_resources_closed'] and admission['original_jobs_and_handles_closed'],'Actually admitted new complete covector, not an output-space proxy')
    geom=review['descriptive_parameter_information'];norm2=geom['squared_norm'];norm=math.sqrt(norm2)
    c.require(geom==scope['parameter_information']==prior['parameter_information'] and norm2>0 and geom['outside_existing21_norm_not_computed'],'Same actual nonzero norm; do not invent a Gram residual')
    for row in scope['original21_map_rows']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original21 map identity only')
    c.require(c.identity(c.plain(ROOT/scope['admitted_parameter_map_binding']['path']))==scope['admitted_parameter_map_identity'],'New gradient identity only, no file open')
    norms=[];align=[]
    with localcontext() as ctx:
        ctx.prec=100;dn=Decimal.from_float(norm2).sqrt()
        for j,(row,rule,target) in enumerate(zip(review['adjoint_checks'],scope['original21_direction_rules'],geom['actual21_unit_direction_pairings'])):
            want=row['primary_expected_actual_q_dot_saved_JVP'];tol=1e-10+1e-7*abs(want);observed=row['observed_stable_parameter_adjoint']
            c.require(row['direction_index']==rule['direction_index']==j and row['passed'] and observed==target and row['numeric_limit']==tol and abs(observed-want)<=tol,'All21 actual stable pairings and original unchanged agreement gates')
            c.require(rule['positive_raw_normalizer']>0 and rule['direction_sign']==(1 if j<20 else -1),'Original signs and normalizers')
            ratio=observed/norm;independent=Decimal.from_float(observed)/dn
            c.require(abs(ratio-float(independent))<=4*math.ulp(ratio),'Independent normalized pairing arithmetic')
            align.append(dict(direction_index=j,actual_stable_pairing=observed,normalized_direction_scale=ratio,Decimal100_normalized_pairing=str(independent),arithmetic_allowance=row['arithmetic_allowance'],original_AD_agreement_limit=tol,actual_output_pairing=want,exact_orthogonality_claim=False,actual_rounded_direction_not_assumed_exact_unit_norm=True))
    info_binding=save('actual_parameter22_information_v1.json',dict(status='ACTUAL_NONZERO_NEW_GRADIENT_WITH_TINY21_DIRECTION_PAIRINGS_NO_SPAN_SOLVE',parameter_squared_norm=norm2,positive_raw_normalizer=norm,Decimal100_norm=str(dn),pairings=align,max_abs_pairing=max(abs(row['actual_stable_pairing']) for row in align),max_abs_normalized_direction_scale=max(abs(row['normalized_direction_scale']) for row in align),outside_existing21_squared_norm=None,parameter_basis_rank_not_computed=True,small_pairings_are_numerical_evidence_not_exact_span_nonmembership=True,original_response_shape=[173,21],new_response_column_unknown=True,no_vector_or_Gram_solve=True))
    replay=[]
    for j in range(21):
        budget();report=get('report%02d'%j);result=evaluate(report,packet,certificate,model,numeric,c.require)
        c.require(all(row['actual_primitive_slope']==term['original21_primitive_response'][j] for row,term in zip(result['terms'],packet['primitive_terms'])),'Every462 real physical slopes match original packet')
        c.require(unpack(result['exact_certificate_new_entry'])==0 and unpack(result['actual_machine_coefficient_new_entry'])==unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]),'Original22 certificate still annihilates21 acquired columns exactly; preserve machine residuals')
        replay.append(dict(direction_index=j,**result))
    replay_binding=save('certificate22_actual21_column_replay_v1.json',dict(status='PASS_REAL21_COLUMNS_462_PRIMITIVES_EXACT22_CERTIFICATE',all21_reports=replay,weighted_original_RHS=certificate['weighted_original_RHS_exact'],certificate_still_valid_on_existing21_affine_screen=True,parameter_norm_does_not_change_current_certificate=True,new_direction_certificate_entry=None,new_column_could_break_this_certificate_without_proving_feasibility=True))
    # Freeze a mathematical candidate only. Its actual rounded tensor and its
    # parameter-side expected adjoints do not exist in this CPU audit.
    candidate_binding=save('prospective_negative22_gradient_math_v1.json',dict(status='MATH_ONLY_NO_DIRECTION_OR_EXPECTATION_VECTOR_CONSTRUCTED',source_gradient_binding=scope['admitted_parameter_map_binding'],source_gradient_identity=scope['admitted_parameter_map_identity'],proposed_direction_index=21,proposed_direction_sign=-1,positive_raw_normalizer=norm,theoretical_formula='d_ideal=-g_new/sqrt(saved_stable_norm_squared); actual d_round=Float64((-g_new)/saved_positive_normalizer)',ideal_self_adjoint_prediction=-norm,prediction_not_measurement=True,future_primary_self_adjoint='Stable actual g_new dot actual rounded d, not the theoretical -norm.',no_projection_subtraction=True,no_parameter_direction_file_or_tensor=True,no_parameter_point=True,no_step_radius_or_correction_weight_selected=True))
    # Reusing normalized old-direction products would require undoing rounded
    # coordinate division. It is not a valid near-zero native28 reference.
    history=get('stable_history');jhistory=get('JVP_history');spec=get('spec')
    c.require(len(spec['metric_order'])==28 and len(spec['current20_basis_order'])==20 and len(spec['recovery28_from_current20'])==28,'Preserved native28/raw20 recovery contract')
    acquisition=save('one_new_direction_minimal_acquisition_protocol_v1.json',dict(status='CPU_DESIGN_ONLY_NOT_EXECUTABLE_OR_GPU_AUTHORIZED',candidate_math_binding=candidate_binding,actual_information_binding=info_binding,certificate_replay_binding=replay_binding,original_anchor_hash=packet['original_anchor_hash'],source_gradient_binding=scope['admitted_parameter_map_binding'],source_gradient_identity=scope['admitted_parameter_map_identity'],positive_raw_normalizer=norm,proposed_direction_index=21,proposed_direction_sign=-1,
        needed_new_data='One actual complete-reference JVP response column at the unchanged E346 anchor. No new VJP batch and no finite parameter point.',parameter_reference_before_output_observation='First stream newg plus21 original raw covectors with validated stable product-and-sum expansions on actual rounded d=(-newg)/fixed_norm. Freeze20 raw parameter pairings,old-composite pairing and actual new-self pairing,full SHA/named summaries and rounded direction named digest before reading any new JVP output.',native28_reference='Use the original raw20-to-native28 recovery/chain rules on these new stable raw products; preserve exact machine recovery. Never scale old unit-direction pairings to fabricate a new near-zero native28 target.',must_not_reuse_E415_normalized_pairings_as_raw_expectations=True,
        future_full_parameter_files=22,future_full_input_bytes=27463431424,future_coordinates=156042224,future_named_tensors=552,new_native28_parameter_expectations_currently_unknown=True,old_composite_parameter_expectation_currently_unknown=True,new_self_actual_parameter_expectation_currently_unknown=True,
        actual_GPU_step='One checkpoint-free full-reference forward AD using exactly the same rounded named direction,800 field calls/network,all13 original primal arrays,9 floating tangent arrays and3 live generated-history tangents. Durable raw capture before final probes.',
        required_response_review='Original native28 adjoints plus old and new composite adjoints; full173 native,42 canonical regions,2773 transition energies,3060 raw-face coordinates and6120 bounds,1440 floors,all7OR groups. Run exact22-weight and actual Float64-weight certificate entries and rounding difference on the actual complete physical report. No finite-step or feasibility inference from breaking one certificate.',
        numerical_limits=dict(adjoint_abs=1e-10,adjoint_rel=1e-7,primitive_slope_abs=numeric['slope_abs'],primitive_slope_rel=numeric['slope_rel'],value_abs=numeric['value_abs'],value_rel=numeric['value_rel'],scientific_tolerance=0),
        historical_stable22_file_CPU_seconds=history['CPU_seconds'],historical_actual_JVP_case_seconds=jhistory['original_case_seconds'],historical_JVP_STOP_preserved_not_reclassified=True,
        proposed_total_seconds=2100,proposed_reference_CPU_seconds=1300,proposed_reference_latest_owner_second=1300,proposed_GPU_supervisor_seconds=480,proposed_independent_GPU_latest_owner_second=1800,proposed_response_CPU_seconds=240,proposed_response_CPU_latest_owner_second=2040,proposed_cleanup_seconds=60,budget_is_limit_not_completion_guarantee=True,
        source_clock_for_future_CPU_preparation='assets/development_sampling_qpc_contract_e414_v1.py',must_test_actual2100_descriptor_constructor_and_all_consumers_before_run=True,
        original_10GiB_GPU_free_16GiB_host_16GiB_disk_6GiB_CUDA_8GiB_tree_2GiB_CPU_limits_retained=True,
        new_network_JVPs_if_later_separately_authorized=1,new_parameter_VJPs_if_later_separately_authorized=0,GPU_authorized=False,do_not_materialize_direction_during_CPU_preparation=True,no_Gram_or_correction_solve=True,no_point_update_training_or_auto_retry=True))
    budget();c.require(not forbidden,'No prohibited map/model/array open attempted')
    report=save('CPU_review_v1.json',dict(status='PASS_E416_PARAMETER22_INFORMATION_AND_ACTUAL21_CERTIFICATE_REPLAY',actual_information_binding=info_binding,certificate_replay_binding=replay_binding,candidate_math_binding=candidate_binding,acquisition_design_binding=acquisition,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,original21_columns_replayed=21,actual_primitive_pairs_replayed=462,new_gradient_norm=norm,max_abs_normalized_direction_scale=max(abs(row['normalized_direction_scale']) for row in align),parameter_outside_existing21_norm_unknown=True,prohibited_open_attempts=forbidden,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,original_quality='147/173',response_registry_shape=[173,21],training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E416_CPU_INFORMATION',binding=report)),flush=True)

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
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E416_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_E416_PARAMETER22_INFORMATION_AND_ACTUAL21_CERTIFICATE_REPLAY','Actual CPU audit complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    b=save('CPU_outcome_v1.json',dict(status='PASS_E416_CPU_INFORMATION_AND_RESOURCES_CLOSED' if not errors else 'STOP_E416_CPU_AUDIT_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_parameter_points=0,new_updates=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    else:raise SystemExit('CPU-only information modes')
