# -*- coding: utf-8 -*-
"""CPU output-cotangent preparation, measured-map projection and cost comparison."""
from pathlib import Path
import hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e348_derivative_acquisition_v1.py';NS='logs/e348_derivative_acquisition_20261018';OUT=ROOT/NS;N=156042224
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists() or not any(OUT.iterdir()),'Fresh empty CPU derivative preparation');pre='logs/e347_remaining26_attribution_20261018_r2/';summary=read(pre+'execution_summary_20261018_v1.json');prior=read(pre+'CPU_plan_v1.json');protocol=read('logs/e346_joint55_fixed_point_20261018/protocol_v1.json');mats={x['role']:x['binding']['path'] for x in protocol['materials']};export=read('logs/e346_joint55_fixed_point_20261018/materialization_plan_v1.json')
    paths=dict(requirements=summary['missing_same_anchor_derivative_plan_binding']['path'],raw=prior['inputs']['raw']['binding']['path'],gate=prior['inputs']['gate']['binding']['path'],bank=mats['bank'],quality=mats['quality_requirements'],protocol='logs/e346_joint55_fixed_point_20261018/protocol_v1.json',known48='logs/e340_three_face_floors_parameter_20261018/augmented48_parameter_information_manifest_v1.json',history3='logs/e340_three_face_floors_parameter_20261018/execution_result_20261018_v1.json',history6='logs/e323_sixth_basis_batch_20261018/execution_summary_20261018_v1.json',current_result='logs/e346_joint55_fixed_point_20261018/execution_result_20261018_v1.json')
    sources=[SOURCE,'assets/audit_e346_joint55_fixed_point_v1.py','assets/probe_e346_joint55_fixed_point_v1.py','assets/individual_activity_pullback_bank_e310_v1.py','assets/probe_e250_cold_sampling_cost_v2.py','assets/experimental_rollout_pair_quality_v1.py']+[x['binding']['path'] for x in protocol['sources'] if x['binding']['path'] in ('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py')]
    big=export['big_files'][45:48]
    for row in big:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'] and row['binding']['bytes']==N*8,'Original three actual full parameter maps stable')
    for row in prior['protected']:c.verify(row)
    for path in sources:compile((ROOT/path).read_bytes(),path,'exec')
    OUT.mkdir(exist_ok=True);b=save('CPU_plan_v1.json',dict(status='FROZEN_CPU_OUTPUT_NORMALS_AND_ACQUISITION_COST_COMPARISON',inputs={k:c.snapshot(v) for k,v in paths.items()},sources=[c.snapshot(v) for v in sources],big_files=big,protected=prior['protected'],CPU_seconds=180,parent_timeout_seconds=200,CPU_RSS_bytes=2<<30,output_bytes=16<<20,chunk_coordinates=262144,BLAS_threads=1,output_cotangents=20,output_coordinates=11520,map_projection_source_vectors=3,scalar_abs=1e-10,scalar_rel=1e-9,gradient_abs=1e-10,gradient_rel=1e-8,projection_abs=1e-10,projection_rel=1e-9,
        scope='Run the real physical objective on the saved E346 output with CPU autograd for20 output-space normals, verify eight same-anchor full/support derivative identities, compile all173 original quality guards, and stream the three existing E340 full real maps once to verify a3x3 projection against archived Gram. Compare exact byte/field arithmetic and observed prior VJP costs. No live network, GPU, parameter VJP, new point, full parameter export, solve, training or manuscript edits.',
        pilot_order=['amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/right_fingers','component_mse/face_reconstruction/interior/mouth_jaw','component_mse/gesture_pose/interior/left_fingers'],proposed_pilot_budget_seconds=900,all20_GPU_batch_authorized=False,new_GPU_calls=0,new_parameter_VJPs=0,new_model_outputs=0,new_QP_solves=0,new_parameter_files=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E348_CPU_PREPARED',binding=b)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E348_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU preparation')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<180 and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU180sec/2GiB/STOP');c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') or n.startswith('scipy.optimize') for n in sys.modules),'CPU physical objective only, no network or optimizer imports');c.require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<plan['output_bytes'],'Output16MiB cap')
    get=lambda k:read(plan['inputs'][k]['binding']['path']);requirements=get('requirements');gate=get('gate');protocol=get('protocol');known=get('known48');requests=requirements['requests'];c.require(len(requests)==20 and len({x['metric'] for x in requests})==20,'Fixed20 scalar expressions')
    from assets.audit_e346_joint55_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from utils.rollout_objectives import compute_rollout_objectives,_physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.experimental_rollout_pair_quality_v1 import profile
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['raw']['binding']['path'],allow_pickle=False) as z:committed=z['fixed_candidate_committed'].copy()
    committed_sha=hashlib.sha256(committed.tobytes(order='C')).hexdigest();prediction=torch.from_numpy(committed).requires_grad_(True);target=torch.from_numpy(bank['gt_normalized'][0,:60][None].astype(np.float64));stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    objective=compute_rollout_objectives(prediction,target,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats);native=profile(objective['metrics']);frozen=gate['profiles']['fixed_candidate'];c.require(set(native)==set(frozen) and all(math.isclose(native[k],frozen[k],abs_tol=1e-10,rel_tol=1e-9) for k in native),'All173 original saved native scalars reproduced before CPU output autograd')
    rotation,face=_physical(prediction,**stats);groups,facegroups=_groups(CANONICAL_SPINE_NECK_141_JOINTS);part=rotation[:,:10,groups['right_fingers']];energy=_rotation_log(part[:,:,None].transpose(-1,-2)@part[:,None,:]).square().sum(-1).mean();normals={};records=[]
    for request in requests:
        budget();key=request['metric']
        if key.startswith('component_mse/'):
            _,kind,region,group=key.split('/');scalar=objective['group_losses'][kind][region][group];expected=frozen[key];representation='native_component_MSE'
        else:scalar=energy;expected=objective['metrics']['amplitude']['prediction'][0]['gesture_pairwise_rms_radians']['right_fingers']**2;representation='squared_native_amplitude_energy'
        c.require(math.isclose(float(scalar.detach()),expected,abs_tol=1e-10,rel_tol=1e-9),'Actual objective scalar equals frozen original representation');q=torch.autograd.grad(scalar,prediction,retain_graph=True)[0].detach().cpu().contiguous().numpy().copy();c.require(q.shape==(1,60,192) and q.dtype==np.float64 and np.isfinite(q).all() and np.any(q),'Full finite nonzero real output-space normal')
        normals[key]=q;records.append(dict(metric=key,representation=representation,scalar_value=float(scalar.detach()),output_normal_squared_norm=float(np.square(q).sum()),output_normal_sha256=hashlib.sha256(q.tobytes(order='C')).hexdigest(),currently_failed=request['currently_failed']))
    identities=[]
    for recovery in requirements['recovery_expressions']:
        budget();key=recovery['metric'];_,kind,region,group=key.split('/');scalar=objective['group_losses'][kind][region][group];direct=torch.autograd.grad(scalar,prediction,retain_graph=True)[0].detach().numpy();rebuilt=sum(term['weight']*normals[term['metric']] for term in recovery['terms']);error=float(np.abs(direct-rebuilt).max());tol=plan['gradient_abs']+plan['gradient_rel']*float(np.abs(direct).max());c.require(error<=tol,'Actual original module support-cotangent identity');identities.append(dict(metric=key,maximum_abs_error=error,tolerance=tol,original_full_cap_retained=True))
    keys=[x['metric'] for x in requests];array=np.stack([normals[k] for k in keys]);c.require(array.shape==(20,1,60,192) and array.nbytes==1843200,'Exactly20 output normals, not156M-parameter maps')
    with (OUT/'E346_same_anchor20_output_normals_v1.npz').open('xb') as f:np.savez_compressed(f,normals=array);f.flush();os.fsync(f.fileno())
    normal_binding=c.snapshot(NS+'/E346_same_anchor20_output_normals_v1.npz',budget)['binding'];covered=set(keys)|{x['metric'] for x in requirements['recovery_expressions']};failed={x['metric'] for x in gate['failed_original_metrics']};c.require(len(failed)==26 and failed<=covered and len(covered)==28,'All current26 failures and two passing support rows covered')
    normal_review=save('real_CPU_output_normals_and_recovery_review_v1.json',dict(status='PASS20_REAL_PHYSICAL_OUTPUT_NORMALS_AT_SAVED_E346',output_binding=normal_binding,committed_output_sha256=committed_sha,common_parameter_anchor_hash=requirements['common_anchor_state_hash'],normal_order=keys,rows=records,support_derivative_identities=identities,all173_native_scalar_parity=True,raw_output_normal_bytes=array.nbytes,output_normals_are_not_parameter_covectors=True,new_network_executions=0,new_parameter_VJPs=0,actual_full_rollout_parameter_graph_validated_here=False))
    # Real saved full-coordinate maps verify the projection arithmetic only.
    del prediction,objective,energy,rotation,face,part,scalar,direct,rebuilt
    budget();projection_start=time.monotonic();products=np.zeros((3,3));compensation=np.zeros((3,3));files=[];digests=[hashlib.sha256() for _ in range(3)];coordinates=0
    try:
        for row in plan['big_files']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Real parameter-map input identity');files.append((ROOT/row['binding']['path']).open('rb',buffering=0))
        for tensor in known['named_layout']:
            for offset in range(0,tensor['count'],plan['chunk_coordinates']):
                budget();count=min(plan['chunk_coordinates'],tensor['count']-offset);x=np.empty((3,count),dtype=np.float64)
                for i,f in enumerate(files):data=memoryview(x[i]).cast('B');c.require(f.readinto(data)==len(data),'Every original map coordinate');digests[i].update(data)
                c.require(np.isfinite(x).all(),'Finite actual saved parameter-map chunks');add=x@x.T-compensation;total=products+add;compensation=(total-products)-add;products=total;coordinates+=count
        c.require(coordinates==N and all(f.read(1)==b'' for f in files),'All552 tensors/full156M coordinates and exact EOF')
        for row,f,h in zip(plan['big_files'],files,digests):c.require(c.identity(os.fstat(f.fileno()))==row['identity'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'] and h.hexdigest()==row['binding']['sha256'],'Full3-map SHAs and stable original handles')
    finally:
        for f in files:f.close()
    expected=np.asarray(known['parameter_Gram48'])[45:48,45:48];c.require(np.allclose(products,expected,atol=plan['projection_abs'],rtol=plan['projection_rel']),'Nine real projected products reproduce archived Gram48 sub-block')
    projected_review=save('real_archived3_map_projection_review_v1.json',dict(status='PASS_FULL_COORDINATE_REAL_MAP_PROJECTION_ARITHMETIC',actual_products=products.tolist(),archived_Gram_subblock=expected.tolist(),max_abs_error=float(np.abs(products-expected).max()),parameter_coordinates=N,named_parameter_tensors=len(known['named_layout']),full_map_SHAs_checked=3,actual_bytes_read=3*N*8,seconds=time.monotonic()-projection_start,source_anchor_is_old_theta1=True,new_E346_parameter_gradients_not_measured=True,does_not_validate_live_network_projection_adapter=True))
    caps={x['metric']:x for x in get('quality')['requirements']};guard_rows=[]
    for key,cap in caps.items():
        c.require(cap['scientific_tolerance']==0 and cap['required_maximum']==min(cap['original_B1_value'],cap['original_CFM_value']),'All original strict dual caps');guard_rows.append(dict(metric=key,original_cap=cap['required_maximum'],current_value=frozen[key],current_slack=cap['required_maximum']-frozen[key],current_passed=key not in failed,CPU_output_normal_covered=key in covered,parameter_gradient_at_E346_available=False,mandatory_actual_acceptance=True))
    guard_review=save('full173_guard_coverage_and_anchor_contract_v1.json',dict(status='ALL173_ACCEPTANCE_GUARDS_RETAINED_NOT_FULL_DERIVATIVE_COVERAGE',rows=guard_rows,original_metric_count=173,currently_passing=147,current_failed=26,output_normal_covered_original_metrics=28,covered_currently_passing=2,uncovered_currently_passing=145,current_anchor_parameter_covectors_available=0,old48_vectors_may_be_fixed_search_directions_not_current_anchor_gradients=True,all1440_floors_and_existential_upper_remain_mandatory=True,guard_gaps_block_automatic_correction_or_training=True))
    h3=get('history3');h6=get('history6');history=h3['actual_stage_costs']+h6['actual_stage_costs'];backwards=[x['seconds'] for x in history if x['stage'].startswith('physical_parameter_VJP_')];c.require(len(backwards)==9 and all(all(n==800 for n in x['counts'].values()) for x in history),'Nine archived actual complete-parameter VJP stage measurements')
    mean=math.fsum(backwards)/len(backwards);P=N*8;basis=48;rows=20;reference_read_rate=h3['fully_read_input_bytes']/h3['CPU_seconds'];normal_forwards=[x['seconds'] for x in history if x['stage']=='ordinary_B1'];checkpoint_forwards=[x['seconds'] for x in history if x['stage']=='checkpoint_B1'];parity_ref=max(normal_forwards)+max(checkpoint_forwards)
    approaches=[dict(method='full_reverse_covectors',parameter_reverse_sweeps=rows,new_parameter_map_bytes=rows*P,one_pass_48_old_plus20_new_review_read_bytes=(48+20)*P,prospective_source_equivalent_fields=(2+rows)*800,can_expand_parameter_search_span=True),dict(method='reverse_then_project_streaming_existing48',parameter_reverse_sweeps=rows,uncompressed20x48_matrix_bytes=20*48*8,retained_one_full_gradient_coordinate_bytes=P,basis_read_bytes_if_one_pass_per_reverse_sweep=rows*48*P,full_basis_cache_bytes=48*P,cache_fits_existing8GiB_host_cap=bool(48*P<=8<<30),prospective_source_equivalent_fields=(2+rows)*800,does_not_reduce_existing_pullback_autograd_cost=True,cannot_identify_outside_span_component_from_projections_alone=True),dict(method='forward_mode_JVP48_directions',directional_network_traces=48,uncompressed_output_Jacobian_bytes=48*11520*8,all20_metric_projections_then_CPU=True,actual_checkpoint_and_complete_reference_JVP_compatibility_validated=False,actual_cost_and_memory_unknown=True,prospective_source_equivalent_fields_if_each_trace_is800=(2+48)*800,not_selected_without_a_real_compatibility_and_cost_pilot=True)]
    cost_review=save('acquisition_cost_comparison_v1.json',dict(status='EXACT_BYTE_ARITHMETIC_AND_OLD_ANCHOR_TIMING_REFERENCES_ONLY',approaches=approaches,parameter_coordinates=N,bytes_per_full_map=P,observed_prior_VJP_seconds=backwards,observed_prior_VJP_mean_seconds=mean,reference20_reverse_core_seconds=[20*min(backwards),20*max(backwards)],reference20_reverse_plus_two_forward_seconds=[20*min(backwards)+parity_ref,20*max(backwards)+parity_ref],reference20_plus_forwards_exceeds30min=bool(20*min(backwards)+parity_ref>1800),reference_bulk_review_effective_bytes_per_second=reference_read_rate,stream_projected_basis_read_time_at_that_effective_rate_seconds=rows*48*P/reference_read_rate,one_pass_full_maps_review_time_at_that_effective_rate_seconds=(48+20)*P/reference_read_rate,these_are_not_E346_benchmarks_or_runtime_guarantees=True,projected_reverse_live_adapter_not_implemented=True,old_reference_bulk_timing_includes_hashing_and_numeric_work=True))
    pilot=save('proposed_three_scalar_pilot_requirements_v1.json',dict(status='BOUNDED_PILOT_DESIGN_ONLY_NOT_EXECUTION_READY_OR_AUTHORIZED',pilot_order=plan['pilot_order'],all_in_prepared20_order=all(k in keys for k in plan['pilot_order']),common_anchor_hash=requirements['common_anchor_state_hash'],full_displacement_binding=requirements['reconstruction_displacement_binding'],output_normal_bank_binding=normal_binding,proposed_parameter_VJPs=3,proposed_full_parameter_export_bytes=3*P,proposed_source_equivalent_field_cap=4000,proposed_shared_seconds=900,proposed_GPU_phase_seconds=660,proposed_independent_watchdog_seconds=680,proposed_CPU_review_seconds=180,cleanup_reserve_seconds=40,previous_three_VJP_case_seconds=h3['whole_case_seconds'],old48_plus_new3_review_source_bytes=51*P,chosen_method='Three full covectors first, using the existing audited reverse path, to measure current-anchor cost and whether missing information lies outside the fixed old48 span. No20-map launch or assumption of projection speedup.',
        remaining_preflight=['Implement a new-anchor executor that binds E346 parameter-state and committed/window/prefix parity, with original module/RNG restoration and native owned hard-stop.','Compare actual GPU scalar/output normals to the prepared CPU bank and require complete generated-history gradients and ordinary/checkpoint parity.','Retain all173 strict metric gates plus1440 floors and existential upper; the three collected covectors alone do not protect the other passing metrics.','A new explicit bounded pilot decision is needed before GPU starts. Stop after three covectors and CPU review; no correction solve, new parameter point, automatic later batch, training or paper writing.'],new_GPU_authorized=False,execution_ready=False,new_parameter_point_authorized=False,training_authorized=False))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU20_OUTPUT_NORMALS_REAL_PROJECTION_AND_COST_PLAN',review_bindings=dict(normals=normal_review,projection=projected_review,guards=guard_review,cost=cost_review,pilot=pilot),output_normal_bank_binding=normal_binding,prepared_output_normals=20,output_space_gradient_calls=28,actual_parameter_gradient_calls=0,support_gradient_identity_checks=len(identities),real_projection_products_checked=9,real_old_full_map_SHAs_checked=3,new_E346_parameter_gradients_available=0,covered_original_metrics_output_space=28,uncovered_passing_metric_derivatives=145,projected_matrix_payload_bytes=7680,full20_map_payload_bytes=20*P,projected_one_gradient_at_a_time_basis_read_bytes=20*48*P,recommended_pilot_parameter_VJPs=3,proposed_pilot_budget_seconds=900,execution_ready=False,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_files=0,new_QP_solves=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One CPU-only acquisition preparation');nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',scope='CPU real physical output gradients, old real-map projection arithmetic and derivative acquisition costs only'));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E348_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU20_OUTPUT_NORMALS_REAL_PROJECTION_AND_COST_PLAN','Actual CPU preparation and measured-map check')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            from assets.development_sampling_popen_close_v1 import close_original_popen_handle
            fact=close_original_popen_handle(proc);closed=fact['physical_handle_closed'] and fact['primary_failure'] is None
    c.require(closed,'Original CPU process handle physically closed');o=dict(status='PASS_E348_CPU_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'E348_CPU_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0)
    print(json.dumps(dict(status=o['status'],binding=save('actual_outcome_v1.json',o))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
