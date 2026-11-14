# -*- coding: utf-8 -*-
"""CPU native scalar/cotangent and saved parameter-probe preflight, no model."""
from pathlib import Path
import hashlib,importlib.abc,importlib.machinery,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/preflight_e338_face_min_v1.py';NS='logs/e338_face_min_preflight_20261018';OUT=ROOT/NS
METRIC='face_range_absolute_error/other_face/min'
ALIAS='face_range_absolute_error/face/min'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only face-min preflight');oldplan=read('logs/e329_real_output_cotangents_20261018/CPU_plan_v1.json');prior=read('logs/e337_joint52_constraints_20261018_r2/execution_summary_20261018_v1.json')
    c.require(prior['status']=='PASS_JOINT52_LOCAL_MINIMUM_NORM_WITHIN_ORIGINAL_RADIUS' and prior['original_CPU_handle_closed'],'Completed joint52 CPU review')
    paths={k:oldplan['inputs'][k]['binding']['path'] for k in ('anchor_raw','candidate_raw','bank','native_metrics')}
    paths.update(reuse='logs/e329_real_output_cotangents_20261018/prospective_parameter_pullback_reuse_v1.json',cotangent_bank='logs/e329_real_output_cotangents_20261018/real_output_cotangents_v1.npz',output_summary='logs/e329_real_output_cotangents_20261018/execution_summary_20261018_v1.json',priority='logs/e332_remaining_constraint_priority_20261018/remaining123_priority_inventory_v1.json',output_manifest='logs/e329_real_output_cotangents_20261018/full173_output_constraint_manifest_v1.json',numeric_protocol='logs/e312_parameter_direction_20261015/protocol_v1.json',numeric_worker='logs/e312_parameter_direction_20261015/worker_result_v1.json',numeric_review='logs/e312_parameter_direction_20261015/author_review_v1.json',numeric_raw='logs/e312_parameter_direction_20261015/finite_point_outputs_v1.npz',known45_manifest='logs/e336_left_arm_seam_pose_parameter_20261018/augmented45_parameter_information_manifest_v1.json',joint52_summary='logs/e337_joint52_constraints_20261018_r2/execution_summary_20261018_v1.json',joint52_certificate='logs/e337_joint52_constraints_20261018_r2/joint52_minimum_norm_solution_v1.json')
    known_summary=read('logs/e336_left_arm_seam_pose_parameter_20261018/execution_summary_20261018_v1.json');c.require(c.snapshot(paths['known45_manifest'])['binding']==known_summary['parameter_information_manifest_binding'],'Exact completed known45 parameter information')
    reuse=read(paths['reuse']);c.require(METRIC in reuse['primitive_metric_order'] and c.snapshot(paths['cotangent_bank'])['binding']==reuse['cotangent_bank_binding'],'Actual previously verified cotangent and exact next metric')
    protected=read('logs/e334_joint51_constraints_20261018/CPU_plan_v1.json')['protected'];leaves=[x for x in oldplan['sources'] if x['binding']['path'].startswith(('utils/','datasets/'))]
    sources=leaves+[c.snapshot(p) for p in (SOURCE,'assets/face_min_branch_e338_v1.py','assets/output_quality_cotangents_e329_v1.py','assets/probe_e250_cold_sampling_cost_v2.py')]
    for row in sources+protected:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_SINGLE_REAL_METRIC_CPU_PREFLIGHT_NO_GPU',metric=METRIC,inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=protected,CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=16<<20,fixed_output_h=[1e-7,5e-8],derivative_abs=1e-7,derivative_rel=1e-4,value_abs=1e-9,value_rel=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,
        scope='Differentiate the original physical face-min absolute-error formula and whole-face alias on the fixed saved output; compare all11520 cotangent coordinates, independent NumPy scalars/output finite differences, and both resolutions of the existing four true parameter points. Check exact min/sign branches on saved outputs and finite differences; inventory all1440 lower-bound obligations and the existential min upper bound. Inspect output span against earned45 only. No model or CUDA initialization, optimizer, GPU execution, or manuscript edits.'))
    print(json.dumps(dict(status='PASS_PREPARED_SINGLE_CPU_FACE_MIN_PREFLIGHT',binding=binding)),flush=True)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E338_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU process')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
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
    from utils.rollout_objectives import compute_rollout_objectives,_physical,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from utils.deployment_contract import FACIAL_CHANNELS
    from assets.face_min_branch_e338_v1 import inspect
    get=lambda k:read(plan['inputs'][k]['binding']['path']);reuse=get('reuse');known=get('known45_manifest');numeric_protocol=get('numeric_protocol');numeric_worker=get('numeric_worker');numeric_review=get('numeric_review');manifest=get('output_manifest')
    c.require(reuse['anchor_hash']==known['anchor_hash']==numeric_protocol['temporary_anchor_hash']==numeric_worker['temporary_anchor_hash'] and reuse['B1_hash']==known['B1_hash'],'Identical model anchor/B1 for the known45 and saved true probes')
    c.require(numeric_review['passed_checks']==numeric_review['total_checks']==3 and numeric_worker['raw_binding']==plan['inputs']['numeric_raw']['binding']==numeric_review['raw_binding'],'Exact already validated four real parameter outputs')
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['anchor_raw']['binding']['path'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['candidate_raw']['binding']['path'],allow_pickle=False) as z:candidate=z['restored_proposed_point'].copy()
    with np.load(ROOT/plan['inputs']['numeric_raw']['binding']['path'],allow_pickle=False) as z:probes={k:z[k+'_committed'].copy() for k in numeric_protocol['point_order']}
    c.require(hashlib.sha256(anchor.tobytes()).hexdigest()==reuse['committed_output_sha256'],'Exact previously bound committed output bytes')
    target=bank['gt_normalized'][0,:60][None].astype(np.float64);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);x=torch.from_numpy(anchor.copy()).requires_grad_(True);truth=torch.from_numpy(target);native=compute_rollout_objectives(x,truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)
    c.require(native['metrics']==get('native_metrics')['metrics']['six_full_group_proposed_point'],'Complete native scalar dictionary exactly matches archived anchor')
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);names=list(FACIAL_CHANNELS);ids=list(faces['other_face']);allids=list(faces['face']);expressions={r['metric']:r for r in manifest['constraints']};caps={key:expressions[key]['original_required_maximum'] for key in (METRIC,ALIAS)}
    unused_rotation,face=_physical(x,**stats);unused_target_rotation,target_face=_physical(truth,**stats)
    scalar=(face[:,:,ids].min()-target_face[:,:,ids].min()).abs();alias_scalar=(face.min()-target_face.min()).abs();q=torch.autograd.grad(scalar,x,retain_graph=True)[0].detach().numpy().copy();q_alias=torch.autograd.grad(alias_scalar,x)[0].detach().numpy().copy()
    anchor_branch,analytic,cells=inspect(np,anchor,bank,ids,names,caps[METRIC]);alias_branch,alias_analytic=inspect(np,anchor,bank,allids,names)
    signature=lambda r:(r['frame'],r['channel_index'],r['absolute_error_sign'])
    c.require(anchor_branch['exact_active_count']==1 and anchor_branch['runner_up_gap']>0 and anchor_branch['signed_error']!=0 and signature(anchor_branch)==signature(alias_branch),'Unique common min and nonzero absolute-error sign at anchor')
    with np.load(ROOT/plan['inputs']['cotangent_bank']['binding']['path'],allow_pickle=False) as z:
        primitive=z['primitive79'].copy();q_saved=primitive[reuse['primitive_metric_order'].index(METRIC)].reshape(1,60,192).copy();q_alias_saved=primitive[reuse['primitive_metric_order'].index(ALIAS)].reshape(1,60,192).copy();K=np.vstack([z['known42']]+[primitive[reuse['primitive_metric_order'].index(k)][None] for k in ('component_mse/face_jerk/seam/mouth_jaw','amplitude_absolute_error/block/10:20/gesture_pairwise_rms_radians/all','component_mse/gesture_pose/seam/left_arm')])
    error=float(np.abs(q-q_saved).max());alias_error=float(np.abs(q_alias-q_alias_saved).max());c.require(error==alias_error==0 and np.array_equal(q,analytic) and np.array_equal(q_alias,alias_analytic) and np.array_equal(q,q_alias) and np.count_nonzero(q)==1,'All native/cache/closed-form11520 coordinates exact; two original metrics share a local covector')
    branch_records=[];value_checks=[];values={key:{} for key in (METRIC,ALIAS)};points=dict(anchor=anchor,candidate=candidate,**probes)
    for label,point in points.items():
        budget()
        if label=='anchor':metric_dict=native['metrics']
        else:
            with torch.no_grad():metric_dict=compute_rollout_objectives(torch.from_numpy(point),truth,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics']
        for key,group,groupids in ((METRIC,'other_face',ids),(ALIAS,'face',allids)):
            if key==METRIC:row,unused_q,unused_cells=inspect(np,point,bank,groupids,names,caps[key])
            else:row,unused_q=inspect(np,point,bank,groupids,names)
            actual=abs(metric_dict['face_range']['prediction'][group]['min']-metric_dict['face_range']['target'][group]['min']);reference=row['absolute_error'];c.require(math.isclose(actual,reference,abs_tol=plan['value_abs'],rel_tol=plan['value_rel']),'Original native range metric equals independent NumPy min/absolute scalar')
            c.require(row['exact_active_count']==1 and signature(row)==signature(anchor_branch),'All saved output min/sign branches stable')
            if key==METRIC:c.require(row['native_min_error_gate']==(row['all_cells_meet_lower'] and row['some_cell_meets_upper']),'Exact min-error gate equals all-cell lower floors plus existential upper guard')
            branch_records.append(dict(point=label,metric=key,**row));value_checks.append(dict(point=label,metric=key,native=actual,independent=reference,error=abs(actual-reference)));values[key][label]=reference
    direction=np.zeros_like(q);direction[:,:,141+np.asarray(ids)]=np.random.RandomState(338).normal(size=(1,60,len(ids)));direction/=np.linalg.norm(direction);checks=[]
    for label,d in (('fixed_face_output_direction',direction),('own_output_cotangent',q/np.linalg.norm(q))):
        for h in plan['fixed_output_h']:
            for key,groupids,covector in ((METRIC,ids,q),(ALIAS,allids,q_alias)):
                plus,_=inspect(np,anchor+h*d,bank,groupids,names);minus,_=inspect(np,anchor-h*d,bank,groupids,names)
                c.require(signature(plus)==signature(minus)==signature(anchor_branch) and plus['exact_active_count']==minus['exact_active_count']==1,'Every output finite difference stays on the same exact branch')
                branch_records.extend([dict(point=label+'_plus_'+str(h),metric=key,**plus),dict(point=label+'_minus_'+str(h),metric=key,**minus)]);numeric=(plus['absolute_error']-minus['absolute_error'])/(2*h);exact=float(np.sum(covector*d));tol=plan['derivative_abs']+plan['derivative_rel']*abs(exact);checks.append(dict(metric=key,direction=label,h=h,numeric=numeric,output_product=exact,error=abs(numeric-exact),tolerance=tol,passed=abs(numeric-exact)<=tol))
    c.require(len(checks)==8 and all(row['passed'] for row in checks),'All eight independent output differences of both original metrics')
    derivatives={};resolution_checks=[]
    for key,rows in values.items():
        derivatives[key]=dict(h=(rows['joint_Adam_h_plus']-rows['joint_Adam_h_minus'])/2e-4,half_h=(rows['joint_Adam_half_h_plus']-rows['joint_Adam_half_h_minus'])/1e-4);d=derivatives[key];tol=plan['derivative_abs']+plan['derivative_rel']*max(map(abs,d.values()));resolution_checks.append(dict(metric=key,error=abs(d['h']-d['half_h']),tolerance=tol,passed=abs(d['h']-d['half_h'])<=tol))
    c.require(all(row['passed'] for row in resolution_checks),'Both original aliases pass fixed cached parameter-resolution agreement; parameter dot still unmeasured')
    normalized=K/np.linalg.norm(K,axis=1)[:,None];_,s,v=np.linalg.svd(normalized,full_matrices=False);c.require(np.count_nonzero(s>1e-10*s[0])==45,'Earned45 output covectors independent');unit=q.reshape(-1)/np.linalg.norm(q);residual=unit-(unit@v.T)@v;fraction=float(residual@residual);sv=np.linalg.svd(np.vstack([normalized,unit]),compute_uv=False);ranks={str(t):int(np.count_nonzero(sv>t*sv[0])) for t in plan['rank_sensitivity']};c.require(all(r==46 for r in ranks.values()),'One additional output direction; no inference about parameter rank')
    violating=sorted([row for row in cells if row['current_lower_violation']],key=lambda r:r['anchor_value']);critical=np.zeros((len(violating),11520),dtype=np.float64)
    for i,row in enumerate(violating):critical[i,row['flattened_output_index']]=row['output_normal_scale']
    critical_unit=critical/np.linalg.norm(critical,axis=1)[:,None];critical_res=critical_unit-(critical_unit@v.T)@v;cs=np.linalg.svd(critical_res,compute_uv=False);critical_rank={str(t):int(np.count_nonzero(cs>t*max(1.,float(cs[0])))) for t in plan['rank_sensitivity']};min_recovery_error=float(np.abs(q.reshape(-1)+critical[0]).max());c.require(min_recovery_error==0,'Current global-min error covector is minus the lowest violating-cell physical normal')
    # Raising only the currently lowest coordinate to the mandatory floor leaves
    # the other violating coordinates unchanged. This illustrates the min switch;
    # it is not a model update or a prediction of a parameter-gradient step.
    min_only_output=anchor.copy();first=violating[0];min_only_output[0,first['frame'],141+first['channel_index']]=float(min_only_output[0,first['frame'],141+first['channel_index']])+first['lower_required_output_delta'];after,unused_q,unused_cells=inspect(np,min_only_output,bank,ids,names,caps[METRIC]);c.require(not after['native_min_error_gate'],'Output-only illustration retains the other violated floors')
    with (OUT/'face_min_and_critical_output_covectors_v1.npz').open('xb') as f:np.savez_compressed(f,min_cotangent=q,whole_face_alias=q_alias,critical_floor_normals=critical);f.flush();os.fsync(f.fileno())
    covectors=c.snapshot(NS+'/face_min_and_critical_output_covectors_v1.npz')['binding']
    floor_manifest=save('exact_face_min_floor_obligations_v1.json',dict(status='EXACT_OUTPUT_FLOOR_AND_EXISTENTIAL_UPPER_REPRESENTATION_ONLY',metric=METRIC,original_error_cap=caps[METRIC],target_minimum=anchor_branch['target_minimum'],required_raw_floor=anchor_branch['required_minimum_lower'],required_minimum_upper=anchor_branch['required_minimum_upper'],total_lower_floor_obligations=len(cells),currently_violating_cells=violating,all_lower_floor_records=cells,existing_other_lower_floors_still_required=True,upper_guard='At least one of the1440 physical coefficients must remain <= required_minimum_upper; not silently discarded.',current_minimum_only_output_illustration=dict(kind='Pure saved-output algebra; zero model calls',new_minimum_frame=after['frame'],new_minimum_channel=after['channel_name'],remaining_error=after['absolute_error'],passes_original_gate=after['native_min_error_gate']),critical_output_rank_beyond_known45=critical_rank,global_min_error_is_negative_first_critical_normal=True,covector_binding=covectors,parameter_covectors_not_acquired=True,not_a_required_parameter_VJP_count=True,not_a_finite_parameter_correction=True))
    cached=save('cached_parameter_numeric_reference_v1.json',dict(metric=METRIC,alias_metric=ALIAS,anchor_hash=reuse['anchor_hash'],B1_hash=reuse['B1_hash'],values=values,derivatives=derivatives,resolution_checks=resolution_checks,raw_binding=plan['inputs']['numeric_raw']['binding'],direction_binding=numeric_protocol['direction_binding'],parameter_gradient_dot_not_yet_measured=True,new_model_evaluations=0))
    branch=save('active_min_branch_review_v1.json',dict(status='LOCAL_BRANCH_STABLE_ON_ALL_SAVED_AND_FD_POINTS_FINITE_FLOOR_RISK_RETAINED',branch_records=branch_records,anchor_branch=anchor_branch,whole_face_alias_branch=alias_branch,exact_local_alias=True,original_caps=caps,local_tighter_upper_change=expressions[METRIC]['upper_change'],alias_upper_change=expressions[ALIAS]['upper_change'],global_original_criteria_not_merged=True,strict_output_Linf_radius=min(anchor_branch['strict_output_Linf_branch_radius'],alias_branch['strict_output_Linf_branch_radius']),branch_certificate_applies_only_to_outputs_not_new_parameter_steps=True))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();report=dict(status='PASS_CPU_FACE_MIN_LOCAL_PREFLIGHT_WITH_FINITE_FLOOR_OBLIGATIONS',metric=METRIC,alias_metric=ALIAS,cotangent_binding=covectors,floor_manifest_binding=floor_manifest,branch_review_binding=branch,cached_numeric_binding=cached,native_scalar_checks=value_checks,independent_output_derivative_checks=checks,passed_output_checks=8,passed_scalar_checks=12,parameter_resolution_checks=resolution_checks,cached_parameter_derivatives=derivatives,all11520_primary_cotangent_max_error=error,all11520_alias_cotangent_max_error=alias_error,analytic_cotangents_exact=True,active_frame=anchor_branch['frame'],active_channel=anchor_branch['channel_name'],absolute_error_sign=anchor_branch['absolute_error_sign'],branch_observation_count=len(branch_records),minimum_observed_runner_up_gap=min(r['runner_up_gap'] for r in branch_records),output_residual_squared_fraction_outside_known45=fraction,augmented_output_rank_sensitivity=ranks,original_metric_cap=caps[METRIC],anchor_metric=values[METRIC]['anchor'],old_candidate_metric=values[METRIC]['candidate'],total_floor_obligations=len(cells),currently_violating_floor_cells=len(violating),violating_coordinates=[dict(frame=r['frame'],channel=r['channel_name'],required_raw_rise=-r['physical_floor_slack']) for r in violating],critical_output_rank_beyond_known45=critical_rank,range_repair_not_certified_by_single_minimum_gradient=True,known_original_parameter_conditions=52,remaining_original_parameter_conditions=121,native_autograd_calls=2,new_GPU_calls=0,CUDA_initialized=False,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_QP_solves=0,new_updates=0,paper_files_edited=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        next_step='CPU-only prepare exact saved-output cotangents and a real-parameter review protocol for the three currently violated physical floor coordinates, retaining all1440 lower floors and the existential upper guard. Do not count a single min VJP as a finite range repair or automatically launch GPU.')
    print(json.dumps(dict(status=report['status'],binding=save('author_review_v1.json',report),active_channel=anchor_branch['channel_name'],violating_cells=len(violating),critical_output_ranks=critical_rank,seconds=report['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One bounded CPU feasibility run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E338_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_FACE_MIN_LOCAL_PREFLIGHT_WITH_FINITE_FLOOR_OBLIGATIONS','Actual CPU min-branch and finite-floor preflight')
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
    c.require(closed,'Original CPU process handle physically closed');result=dict(status='PASS_CPU_FACE_MIN_PREFLIGHT_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_FACE_MIN_PREFLIGHT_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
