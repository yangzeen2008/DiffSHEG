# -*- coding: utf-8 -*-
"""CPU native scalar/cotangent and saved parameter-probe preflight, no model."""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/preflight_e335_left_arm_seam_pose_v1.py';NS='logs/e335_left_arm_seam_pose_preflight_20261018';OUT=ROOT/NS
METRIC='component_mse/gesture_pose/seam/left_arm'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only left-arm seam-pose preflight');oldplan=read('logs/e329_real_output_cotangents_20261018/CPU_plan_v1.json');prior=read('logs/e334_joint51_constraints_20261018/execution_summary_20261018_v1.json')
    c.require(prior['status']=='PASS_51_ORIGINAL_LINEAR_CONDITIONS_JOINTLY_CERTIFIED' and prior['original_CPU_handle_closed'],'Completed joint51 CPU review')
    paths={k:oldplan['inputs'][k]['binding']['path'] for k in ('anchor_raw','candidate_raw','bank','native_metrics')}
    paths.update(reuse='logs/e329_real_output_cotangents_20261018/prospective_parameter_pullback_reuse_v1.json',cotangent_bank='logs/e329_real_output_cotangents_20261018/real_output_cotangents_v1.npz',output_summary='logs/e329_real_output_cotangents_20261018/execution_summary_20261018_v1.json',priority='logs/e332_remaining_constraint_priority_20261018/remaining123_priority_inventory_v1.json',output_manifest='logs/e329_real_output_cotangents_20261018/full173_output_constraint_manifest_v1.json',numeric_protocol='logs/e312_parameter_direction_20261015/protocol_v1.json',numeric_worker='logs/e312_parameter_direction_20261015/worker_result_v1.json',numeric_review='logs/e312_parameter_direction_20261015/author_review_v1.json',numeric_raw='logs/e312_parameter_direction_20261015/finite_point_outputs_v1.npz',known44_manifest='logs/e333_body_energy_parameter_20261018/augmented44_parameter_information_manifest_v1.json',joint51_summary='logs/e334_joint51_constraints_20261018/execution_summary_20261018_v1.json',joint51_certificate='logs/e334_joint51_constraints_20261018/joint51_minimum_norm_certificate_v1.json')
    reuse=read(paths['reuse']);c.require(METRIC in reuse['selected_new_primitive_metrics'] and c.snapshot(paths['cotangent_bank'])['binding']==reuse['cotangent_bank_binding'],'Actual previously verified cotangent and exact next metric')
    protected=read('logs/e334_joint51_constraints_20261018/CPU_plan_v1.json')['protected'];leaves=[x for x in oldplan['sources'] if x['binding']['path'].startswith(('utils/','datasets/'))]
    sources=leaves+[c.snapshot(p) for p in (SOURCE,'assets/output_quality_cotangents_e329_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')]
    for row in sources+protected:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_SINGLE_REAL_METRIC_CPU_PREFLIGHT_NO_GPU',metric=METRIC,inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=protected,CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=16<<20,fixed_output_h=[1e-4,5e-5],derivative_abs=1e-7,derivative_rel=1e-4,value_abs=1e-9,value_rel=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,
        scope='Re-differentiate the real native pose/seam/left_arm scalar on the fixed saved output; compare all11520 cotangent coordinates, independent SciPy scalars/output finite differences, and both resolutions of the existing four true parameter points. Inspect output span against earned44 only. No model or CUDA initialization, optimizer, GPU execution, or manuscript edits.'))
    print(json.dumps(dict(status='PASS_PREPARED_SINGLE_CPU_POSE_PREFLIGHT',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E335_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU process')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model import or CUDA initialization')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<plan['output_bytes'],'CPU output16MiB cap')
    # Execute only the original four physical-conversion leaves, without Dataset
    # package initialization. These are the unmodified real metric sources.
    bound={x['binding']['path']:x for x in plan['sources']};leaves={}
    for package in ('utils','datasets'):
        c.require(package not in sys.modules,'Fresh physical-conversion package');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.startswith(('utils/','datasets/')):leaves[path[:-3].replace('/','.')]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];c.verify(bound[path],budget);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            c.require(name in leaves and target is None,'Only original frozen physical leaves');return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.output_quality_cotangents_e329_v1 import IndependentScalars
    get=lambda k:read(plan['inputs'][k]['binding']['path']);reuse=get('reuse');known=get('known44_manifest');numeric_protocol=get('numeric_protocol');numeric_worker=get('numeric_worker');numeric_review=get('numeric_review');manifest=get('output_manifest')
    c.require(reuse['anchor_hash']==known['anchor_hash']==numeric_protocol['temporary_anchor_hash']==numeric_worker['temporary_anchor_hash'] and reuse['B1_hash']==known['B1_hash'],'Identical model anchor/B1 for the known44 and saved true probes')
    c.require(numeric_review['passed_checks']==numeric_review['total_checks']==3 and numeric_worker['raw_binding']==plan['inputs']['numeric_raw']['binding']==numeric_review['raw_binding'],'Exact already validated four real parameter outputs')
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['anchor_raw']['binding']['path'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['candidate_raw']['binding']['path'],allow_pickle=False) as z:candidate=z['restored_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['numeric_raw']['binding']['path'],allow_pickle=False) as z:probes={k:z[k+'_committed'].copy() for k in numeric_protocol['point_order']}
    c.require(hashlib.sha256(anchor.tobytes()).hexdigest()==reuse['committed_output_sha256'],'Exact previously bound committed output bytes')
    target=bank['gt_normalized'][0,:60][None].astype(np.float64);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);x=torch.from_numpy(anchor.copy()).requires_grad_(True);truth=torch.from_numpy(target);native=compute_rollout_objectives(x,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)
    c.require(native['metrics']==get('native_metrics')['metrics']['six_full_group_proposed_point'],'Complete native scalar dictionary exactly matches archived anchor')
    scalar=native['group_losses']['gesture_pose']['seam']['left_arm'];q=torch.autograd.grad(scalar,x)[0].detach().numpy().copy();gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);ids=list(gestures['left_arm']);frames=[30,40,50]
    names=[CANONICAL_SPINE_NECK_141_JOINTS[i] for i in ids];c.require(names==['LShoulder','LArm','LArm1','LHand'],'Actual four left-arm joints from authoritative layout')
    mask=np.zeros_like(q,dtype=bool)
    for frame in frames:
        for joint in ids:mask[:,frame,joint*3:joint*3+3]=True
    c.require(mask.sum()==36 and np.count_nonzero(q[~mask])==0 and np.isfinite(q).all() and np.linalg.norm(q)>0,'Exact native three-frame/four-joint support; no face, history or extra frame')
    with np.load(ROOT/plan['inputs']['cotangent_bank']['binding']['path'],allow_pickle=False) as z:
        primitive=z['primitive79'].copy();q_saved=primitive[reuse['primitive_metric_order'].index(METRIC)].reshape(1,60,192).copy();K=np.vstack([z['known42'],primitive[reuse['primitive_metric_order'].index('component_mse/face_jerk/seam/mouth_jaw')],primitive[reuse['primitive_metric_order'].index('amplitude_absolute_error/block/10:20/gesture_pairwise_rms_radians/all')]])
    error=float(np.abs(q-q_saved).max());c.require(error==0,'All11520 actual native cotangent coordinates reproduce frozen real bank exactly')
    independent=IndependentScalars(np,Rotation,bank,target,gestures,faces);values={};value_checks=[];points=dict(anchor=anchor,candidate=candidate,**probes)
    for label,point in points.items():
        budget();reference=independent.scalar(METRIC,point)
        if label=='anchor':actual=float(scalar.detach())
        else:
            with torch.no_grad():actual=float(compute_rollout_objectives(torch.from_numpy(point),truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['group_losses']['gesture_pose']['seam']['left_arm'])
        value_checks.append(dict(point=label,native=actual,independent=reference,error=abs(actual-reference)));c.require(math.isclose(actual,reference,abs_tol=plan['value_abs'],rel_tol=plan['value_rel']),'Native/SciPy scalar equality on each existing real output');values[label]=reference
    direction=np.zeros_like(q);direction[mask]=np.random.RandomState(335).normal(size=int(mask.sum()));direction/=np.linalg.norm(direction);checks=[]
    for label,d in (('fixed_support_direction',direction),('own_output_cotangent',q/np.linalg.norm(q))):
        exact=float(np.sum(q*d))
        for h in plan['fixed_output_h']:
            numeric=(independent.scalar(METRIC,anchor+h*d)-independent.scalar(METRIC,anchor-h*d))/(2*h);tol=plan['derivative_abs']+plan['derivative_rel']*abs(exact);checks.append(dict(direction=label,h=h,numeric=numeric,output_product=exact,error=abs(numeric-exact),tolerance=tol,passed=abs(numeric-exact)<=tol))
    c.require(all(c['passed'] for c in checks) and len(checks)==4,'All four independent output directional finite differences')
    derivatives=dict(h=(values['joint_Adam_h_plus']-values['joint_Adam_h_minus'])/2e-4,half_h=(values['joint_Adam_half_h_plus']-values['joint_Adam_half_h_minus'])/1e-4);resolution_error=abs(derivatives['h']-derivatives['half_h']);tol=plan['derivative_abs']+plan['derivative_rel']*max(map(abs,derivatives.values()));c.require(resolution_error<=tol,'Both cached true parameter finite-difference resolutions agree before a new VJP')
    normalized=K/np.linalg.norm(K,axis=1)[:,None];_,s,v=np.linalg.svd(normalized,full_matrices=False);c.require(np.count_nonzero(s>1e-10*s[0])==44,'Earned44 output directions independent');unit=q.reshape(-1)/np.linalg.norm(q);residual=unit-(unit@v.T)@v;residual_fraction=float(residual@residual);aug=np.vstack([normalized,unit]);sv=np.linalg.svd(aug,compute_uv=False);ranks={str(t):int(np.count_nonzero(sv>t*sv[0])) for t in plan['rank_sensitivity']}
    c.require(all(r==45 for r in ranks.values()),'Selected native cotangent adds independent output information; parameter rank remains unmeasured')
    angles=np.linalg.norm(independent.log(independent.rotation(anchor).swapaxes(-1,-2)@independent.target_rotation)[:,frames][:,:,ids],axis=-1);branch_gap=float(np.pi-angles.max());c.require(branch_gap>0,'Selected real pose errors strictly inside principal rotation-log branch')
    with (OUT/'fixed_left_arm_seam_pose_output_cotangent_v1.npz').open('xb') as f:np.savez_compressed(f,cotangent=q,mask=mask);f.flush();os.fsync(f.fileno())
    qbinding=c.snapshot(NS+'/fixed_left_arm_seam_pose_output_cotangent_v1.npz')['binding'];priority=next(r for r in get('priority')['records'] if r['metric']==METRIC);expression=next(r for r in manifest['constraints'] if r['metric']==METRIC);c.require(math.isclose(values['anchor'],expression['anchor_value'],abs_tol=1e-10) and values['candidate']>expression['original_required_maximum'],'Same original anchor metric and observed old-candidate failure')
    cached=save('cached_parameter_numeric_reference_v1.json',dict(metric=METRIC,anchor_hash=reuse['anchor_hash'],B1_hash=reuse['B1_hash'],values=values,derivatives=derivatives,two_resolution_error=resolution_error,tolerance=tol,raw_binding=plan['inputs']['numeric_raw']['binding'],direction_binding=numeric_protocol['direction_binding'],parameter_gradient_dot_not_yet_measured=True,new_model_evaluations=0))
    proposed=save('prospective_single_parameter_case_v1.json',dict(status='CPU_METRIC_PREFLIGHT_PASS_REAL_PARAMETER_VJP_NOT_EXECUTED',metric=METRIC,representation='Original geodesic pose squared-error metric in radians squared',native_group_loss_path=['gesture_pose','seam','left_arm'],cotangent_binding=qbinding,cached_numeric_reference_binding=cached,anchor_hash=reuse['anchor_hash'],B1_hash=reuse['B1_hash'],constraint=expression,joint_names=names,joint_indices=ids,seam_frames=frames,expected_complete_parameter_coordinates=156042224,expected_named_tensors=552,proposed_total_seconds=600,proposed_field_cap=2400,maximum_new_parameter_VJPs=1,maximum_new_parameter_points=0,proposed_CPU_span='Compare against earned44 complete parameter maps and verify cached parameter-direction products, all input hashes, original state restoration and resource closure within the same600sec.',requires_frozen_full_gpu_collector_and_cpu_reviewer=True,GPU_executor_preflight_not_yet_completed=True,GPU_started=False,training_authorized=False,automatic_next_metric_forbidden=True))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_NATIVE_LEFT_ARM_SEAM_POSE_PREFLIGHT',metric=METRIC,proposal_binding=proposed,cotangent_binding=qbinding,cached_numeric_binding=cached,native_scalar_checks=value_checks,independent_output_derivative_checks=checks,passed_output_checks=4,passed_scalar_checks=6,cached_parameter_derivatives=derivatives,cached_parameter_two_resolution_error=resolution_error,cached_parameter_resolution_tolerance=tol,all11520_cotangent_max_error=error,selected_joint_names=names,selected_joint_indices=ids,selected_frames=frames,maximum_support_coordinates=36,actual_nonzero_output_coordinates=int(np.count_nonzero(q)),minimum_selected_log_branch_gap_radians=branch_gap,output_residual_squared_fraction_outside_known44=residual_fraction,augmented_output_rank_sensitivity=ranks,anchor_metric=values['anchor'],old_candidate_metric=values['candidate'],original_metric_cap=expression['original_required_maximum'],old_candidate_relative_excess=priority['candidate_relative_excess'],native_autograd_calls=1,new_parameter_VJPs=0,real_parameter_gradient_or_cost_not_measured=True,new_GPU_calls=0,CUDA_initialized=False,new_model_calls=0,new_parameter_points=0,new_QP_solves=0,new_updates=0,paper_files_edited=False,known_original_parameter_conditions=51,remaining_original_parameter_conditions=122,quality='LOCAL_REGRESSION_STOP',training_authorized=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),derivatives=derivatives,output_residual_fraction=residual_fraction,seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU feasibility run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E335_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_NATIVE_LEFT_ARM_SEAM_POSE_PREFLIGHT','Actual CPU native pose preflight')
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
            import ctypes
            from ctypes import wintypes
            k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetHandleInformation.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.GetHandleInformation.restype=wintypes.BOOL;h=int(proc._handle);flags=wintypes.DWORD();c.require(k.GetHandleInformation(h,ctypes.byref(flags)),'Original owned CPU handle');proc._handle.Close();ctypes.set_last_error(0);closed=not k.GetHandleInformation(h,ctypes.byref(flags)) and ctypes.get_last_error()==6 and bool(proc._handle.closed)
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_POSE_PREFLIGHT_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_POSE_PREFLIGHT_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
