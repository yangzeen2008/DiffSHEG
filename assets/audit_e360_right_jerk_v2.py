# -*- coding: utf-8 -*-
"""Real CPU seam scalars/normals and prospective complete60-file review."""
from pathlib import Path
import ast,hashlib,json,math,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e360_right_jerk_v2 as p
SOURCE='assets/audit_e360_right_jerk_v2.py'
COMPLETE='COMPLETE_TWO_E346_RIGHT_JERK_PARAMETER_VJPS_ZERO_UPDATE'

def preflight_child():
    p.common.framework_free();start=time.monotonic();protocol=p.load('protocol_v1.json');p.check(protocol)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        p.require(time.monotonic()-start<40 and peak<2<<30 and not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Actual physical objective on CPU only, no network/CUDA')
    # The existing loader executes bound original leaves, not surrogate modules.
    from assets.audit_e349_three_scalar_pilot_v1 import physical_leaves
    physical_leaves(protocol,budget);mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']),budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large unchanged input identity; original runtime full SHA pending')
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    p.require(len(raw)==13 and hashlib.sha256(raw['fixed_candidate_committed'].tobytes(order='C')).hexdigest()==protocol['fixed_output_sha256'],'Same saved E346 committed/window/prefix arrays')
    with np.load(ROOT/mats['output_normals'],allow_pickle=False) as z:q=z['normals'].copy()
    from assets.right_jerk_scalar_e360_v2 import scalar
    from utils.rollout_objectives import compute_rollout_objectives
    prediction=torch.from_numpy(raw['fixed_candidate_committed']).requires_grad_(True);checks=[]
    for spec in protocol['metric_specs']:
        budget();value=scalar(prediction,bank,spec['metric']);normal=torch.autograd.grad(value,prediction)[0].detach().numpy();expected=q[spec['normal_index']];error=float(np.abs(normal-expected).max());tol=1e-10+1e-8*float(np.abs(normal).max())
        p.require(hashlib.sha256(expected.tobytes(order='C')).hexdigest()==spec['normal_sha256'] and error<=tol and np.any(normal) and abs(float(value.detach())-spec['scalar_value'])<=1e-10+1e-9*abs(spec['scalar_value']),'Two actual native jerk MSEs and complete11520-coordinate normals match frozen bank')
        checks.append(dict(label=spec['label'],metric=spec['metric'],scalar=float(value.detach()),output_normal_error=error,tolerance=tol,output_normal_nonzero=True))
    truth=torch.as_tensor(bank['gt_normalized'][0,:60][None],dtype=prediction.dtype)
    objective=compute_rollout_objectives(prediction,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    normal_manifest=p.read(mats['normal_manifest']);support=p.read(mats['support_plan']);recoveries=[]
    for metric in ('component_mse/gesture_jerk/full/right_fingers',):
        expression=next(x for x in support['recovery_expressions'] if x['metric']==metric)
        _,kind,unused,group=metric.split('/');value=objective['group_losses'][kind]['full'][group]
        full=torch.autograd.grad(value,prediction,retain_graph=True)[0].detach().numpy()
        weighted=sum(term['weight']*q[normal_manifest['normal_order'].index(term['metric'])] for term in expression['terms'])
        error=float(np.abs(full-weighted).max());tol=1e-10+1e-8*float(np.abs(full).max())
        p.require(error<=tol and expression['full_original_quality_cap_retained'],'Two weighted full-support output derivative identities in original module')
        recoveries.append(dict(metric=metric,terms=expression['terms'],normal_max_abs_error=error,tolerance=tol,full_scalar=float(value.detach()),original_full_cap_retained=True,not_a_parameter_VJP=True))
    budget();b=p.save('real_physical_CPU_preflight_v1.json',dict(status='PASS_TWO_REAL_RIGHT_JERK_NORMALS_AND_ONE_FULL_SUPPORT_IDENTITY_CPU',checks=checks,two_scalars_checked=True,two_full11520_output_normals_checked=True,support_recoveries=recoveries,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,no_live_parameter_graph_or_backward_validated=True))
    print(json.dumps(dict(status='PASS_REAL_SEAM_CPU_PREFLIGHT',binding=b)),flush=True)

def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'CPU_review_plan_v1.json').exists() and not (p.OUT/'run_consumed_v1.json').exists(),'Only CPU preparation, GPU not attempted')
    previous=p.read('logs/e349_three_scalar_pilot_20261018/CPU_review_plan_v1.json');big=previous['big_files'];existing=protocol['existing_current10_maps']
    p.require(len(big)==48 and len(existing)==10,'Full raw48 fixed directions and actual10 current covectors')
    current=[]
    for m in existing:
        row=dict(role=m['label'],binding=m['binding'],identity=p.common.identity(p.common.plain(ROOT/m['binding']['path'])))
        p.require(row['identity']['size']==1248337792,'Existing same-anchor complete map size');current.append(row)
    for row in big:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Fixed reference full map identity')
    text=(ROOT/p.SOURCE).read_text('utf8');baseline=(ROOT/'assets/probe_e349_three_scalar_pilot_v1.py').read_text('utf8');tree=ast.parse(text)
    forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','SGD','add_')];p.require(not forbidden,'No optimizer or parameter update callback')
    for begin,end in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:p.require(text[text.index(begin):text.index(end,text.index(begin))]==baseline[baseline.index(begin):baseline.index(end,baseline.index(begin))],'Same actual full-map export and original state/RNG/object restoration')
    p.require(text.count('pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)')==1 and text.count("mode='normal'")==1 and text.count("mode='checkpoint'")==1 and "Every archived E346 committed/window/prefix/mask exact" in text,'Actual complete-reference graph and exact E346 forward parity')
    unused,unused,closer,unused=p.helpers();proc=None;closed=None
    try:
        with (p.OUT/'physical_preflight_stdout.txt').open('xb') as out,(p.OUT/'physical_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-child'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=45)
        p.require(proc.returncode==0,'Actual original physical-module CPU preflight')
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original physical CPU process handle closed')
    inputs=previous['inputs'];plan=p.save('CPU_review_plan_v1.json',dict(status='FROZEN_FIXED48_CURRENT12_FULL60_FILE_REVIEW_AND_FIVE_RECOVERIES',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],inputs=inputs,big_files=big,existing_current10_files=current,CPU_seconds=180,CPU_RSS_bytes=2<<30,chunk_coordinates=262144,BLAS_threads=4,expected_parameter_coordinates=156042224,expected_full_files=60,expected_full_stream_bytes=74900267520,fresh_parameter_finite_difference_checks_available=False,old48_vectors_are_not_current_E346_covectors=True,support_weights=[3/19,16/19],all_original173_1440_and_upper_guards_retained=True))
    b=p.save('prepared_review_v1.json',dict(status='PASS_TWO_E346_RIGHT_JERK_EXECUTOR_CPU_PREFLIGHT',CPU_plan_binding=plan,physical_preflight_binding=p.snapshot(p.NS+'/real_physical_CPU_preflight_v1.json')['binding'],original_physical_CPU_process_handle_close=closed,actual_full_export_and_restoration_blocks_unchanged=True,actual_reverse_primitive_unchanged=True,old48_and_current10_file_identities_checked=True,full60_file_SHAs_deferred_to_authorized_runtime=True,GPU_started=False,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0))
    print(json.dumps(dict(status='PASS_E360_EXECUTOR_CPU_PREPARED',binding=b)),flush=True)

def main():
    p.common.framework_free();started=time.monotonic();plan=p.load('CPU_review_plan_v1.json');protocol=p.load('protocol_v1.json');pipeline=p.load('pipeline_deadline_v1.json');o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();begin=clock.sample();descriptor=pipeline['descriptor'];deadline=min(begin['tick']+180*begin['frequency_hz'],descriptor['owner_start_tick']+860*begin['frequency_hz'])
    def phase_budget():p.require(qpc.require_domain(descriptor,clock.sample())<deadline and not (p.OUT/'STOP.json').exists(),'CPU180 within owner860, STOP')
    phase_budget();p.require(o['status']==w['status']==COMPLETE and not o['errors'],'Actual two-right-jerk GPU case completed');clean=o['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'GPU resources closed before CPU')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(w)
    for row in protocol['sources']+protocol['protected']+list(plan['inputs'].values()):p.verify(dict(binding=row['binding'],identity=row['identity']),phase_budget)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']),phase_budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large material identity after worker SHA')
    p.require(plan['source_binding']==p.snapshot(SOURCE)['binding'] and plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Frozen CPU reviewer')
    phases=w['phase_receipts'];restored=phases[-1];p.require(p.load('restoration_receipt_v1.json')==restored and restored['source_state_before']==restored['source_state_after']==protocol['derived_encoder_hash'] and restored['execution_before']==restored['execution_after'] and restored['original_objects_restored'] and restored['source_restored'] and restored['anchor_state_unchanged'],'Original source/RNG/options/objects restored')
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),3200) and w['parameter_VJPs']==2 and len(w['records'])==4 and len(w['gradient_maps'])==2 and len(phases)==3,'Exactly two forwards, two real parameter pullbacks and restoration')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]=str(plan['BLAS_threads'])
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.right_jerk_parameter_review_e360_v2 import stream,geometry
    from assets.individual_region_basis_e313_v1 import coefficient_matrices
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        phase_budget();peak=max(peak,proc.memory_info().rss);p.require(peak<2<<30 and 'torch' not in sys.modules,'CPU-only complete60-file review2GiB')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};known=p.read(mats['known48']);existing=p.read(mats['existing_current10']);layout=w['named_layout'];p.require(layout==known['named_layout']==existing['named_layout'] and existing['current_gradient_anchor_hash']==protocol['temporary_anchor_hash'] and protocol['existing_current10_maps']==existing['current10_maps'],'Complete original named layout and current10 anchor')
    p.require(p.snapshot(w['raw_binding']['path'],budget)['binding']==w['raw_binding'],'Actual parity/cotangent archive SHA')
    with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:archive={k.replace('fixed_candidate','complete_condition_ordinary',1):z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/mats['output_normals'],allow_pickle=False) as z:q=z['normals'].copy()
    p.require(len(raw)==30 and len(archive)==13,'All actual forward arrays and two paired normal arrays')
    for key,value in archive.items():p.require(np.array_equal(raw[key],value) and np.array_equal(raw[key.replace('ordinary','checkpoint',1)],value),'All current ordinary/checkpoint/window/prefix/mask arrays equal E346 archive')
    new=[];normal_checks=[]
    for m,phase,spec,label,retain in zip(w['gradient_maps'],phases[:2],protocol['metric_specs'],protocol['metric_order'],protocol['VJP_retain_graph']):
        receipt=p.load(label+'_map_receipt_v1.json');p.require(m['label']==phase['method']==label and receipt['gradient_map']==m and receipt['named_layout']==layout and receipt['temporary_anchor_hash']==protocol['temporary_anchor_hash'] and receipt['B1_hash']==protocol['B1_hash'] and not receipt['admitted'] and phase['metric_spec']==spec and phase['retain_graph']==retain,'Ordered exact durable new map receipts')
        qb=raw[label+'_bank_output_cotangent'];qd=raw[label+'_direct_output_cotangent'];error=float(np.abs(qb-qd).max());tol=1e-10+1e-8*float(np.abs(qd).max());p.require(np.array_equal(qb,q[spec['normal_index']]) and error<=tol and abs(phase['metric_value']-spec['scalar_value'])<=1e-10+1e-9*abs(spec['scalar_value']) and phase['internal_prefix_grad_flags']==[False,True,True,True],'Two actual native scalars/normals with full live history')
        normal_checks.append(dict(metric=spec['metric'],output_normal_error=error,tolerance=tol,scalar_value=phase['metric_value']));new.append(dict(role=label,binding=m['binding'],identity=p.common.identity(p.common.plain(ROOT/m['binding']['path']))))
    maps=existing['current10_maps']+w['gradient_maps'];inputs=plan['big_files']+plan['existing_current10_files']+new
    p.require([x['binding'] for x in plan['existing_current10_files']]==[x['binding'] for x in existing['current10_maps']],'Already accepted ten maps never substituted')
    measured=stream(np,ROOT,inputs,layout,plan['chunk_coordinates'],budget,p.require);products=measured['products'];H=products[48:60]
    for i,m in enumerate(maps):p.require(measured['named_digests'][i]==m['named_digest'] and math.isclose(float(H[i,i]),math.fsum(m['branch_squared_norm'].values()),abs_tol=1e-6,rel_tol=1e-8),'Every twelve full named-coordinate digest and branch squared norm')
    unused,C=coefficient_matrices(p.read(plan['inputs']['design']['binding']['path'])['spec'],np);cross=np.vstack([C@products[:42],products[42:48]]);geom=geometry(np,known['parameter_Gram48'],cross,H,p.require)
    p.require(np.allclose(H[:10,:10],existing['current10_Gram'],atol=1e-8,rtol=1e-10) and np.allclose(cross[:,:10],existing['fixed48_to_current10_inner_products'],atol=1e-8,rtol=1e-10),'Independent full reread reproduces E358 geometry')
    W=np.vstack([np.eye(12),np.pad(np.asarray(existing['recovery14_from_current10'])[10:14],((0,0),(0,2))),[0.]*10+[3/19,16/19]])
    metrics=protocol['existing_current10_metrics']+[x['metric'] for x in protocol['metric_specs']]+['component_mse/face_reconstruction/full/mouth_jaw','component_mse/gesture_pose/full/left_fingers','component_mse/gesture_pose/full/right_fingers','component_mse/gesture_pose/full/all','component_mse/gesture_jerk/full/right_fingers']
    p.require(np.array_equal(W[12:16,:10],np.asarray(existing['recovery14_from_current10'])[10:14]) and not np.any(W[12:16,10:]),'Existing four support identities preserved in expanded coordinates');physical=p.load('real_physical_CPU_preflight_v1.json');p.require([x['metric'] for x in physical['support_recoveries']]==metrics[-1:] and all(x['normal_max_abs_error']<=x['tolerance'] for x in physical['support_recoveries']),'Original output-module weighted identities checked before acquisition')
    budget();manifest=p.save('fixed48_current12_and_recovered17_information_v1.json',dict(status='ACTUAL_CURRENT12_COVECTORS_FIVE_WEIGHTED_FULL_SUPPORT_DERIVATIVES',fixed_reference_anchor_hash=known['anchor_hash'],current_gradient_anchor_hash=protocol['temporary_anchor_hash'],B1_hash=protocol['B1_hash'],named_layout=layout,fixed48_labels=known['basis_labels'],current12_maps=maps,current17_metrics=metrics,current12_Gram=H.tolist(),fixed48_to_current12_inner_products=cross.tolist(),recovery17_from_current12=W.tolist(),recovered17_Gram=(W@H@W.T).tolist(),fixed48_to_recovered17_inner_products=(cross@W.T).tolist(),first_scalar_representation='squared_native_amplitude_energy; use the E350 local chain rule for the native error',other_scalars_representation='native_component_MSE',geometry=geom,weighted_recoveries_are_not_direct_VJPs_or_exported_maps=True,old48_not_relinearized_or_relabelled=True,new_parameter_points=0,training_authorized=False))
    report=dict(status='PASS_TWELVE_E346_COVECTORS_AND_FIVE_SUPPORT_RECOVERIES_CPU_REVIEW',parameter_information_manifest_binding=manifest,gradient_maps=w['gradient_maps'],all_current12_maps=maps,named_layout=layout,normal_and_scalar_checks=normal_checks,geometry=geom,all60_full_input_SHAs_verified=True,fully_read_input_bytes=measured['bytes_read'],complete_parameter_coordinates=measured['coordinates'],new_current_anchor_parameter_covectors=2,total_direct_current_covectors=12,recovered_current_parameter_derivatives=5,current_original_metric_derivative_coverage=17,current_failed_with_derivatives=16,current_passing_with_derivatives=1,unmeasured_failed_derivatives=10,unmeasured_passing_derivatives=146,fresh_parameter_finite_difference_checks_available=False,CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak,actual_stage_costs=w['records'],native_worker_exit=exit_fact,original_GPU_resources_closed=True,original_source_state_and_objects_restored=True,actual_field_calls_per_network=3200,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,all_original173_metrics_and1440_floor_plus_upper_guards_retained=True,does_not_certify_a_new_point_or_full_quality=True,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False)
    budget();print(json.dumps(dict(status=report['status'],binding=p.save('author_review_v1.json',report),seconds=report['CPU_seconds'])),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--preflight-child']:preflight_child()
    elif sys.argv[1:]==['--run']:main()
