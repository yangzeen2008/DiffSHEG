# -*- coding: utf-8 -*-
"""CPU attribution of already saved E326 outputs; no new solve or model call."""
from pathlib import Path
import ast,collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/analyze_e327_finite_failure_attribution_v1.py'
NS='logs/e327_finite_failure_attribution_20261018';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU-only attribution')
    pre='logs/e326_single_full42_candidate_20261018/';protocol=read(pre+'protocol_v1.json');a=read(pre+'author_review_v1.json');co=read(pre+'coordinator_result_v1.json')
    c.require(co['status']=='PASS_SINGLE_CANDIDATE_GPU_AND_CPU_IN_ORIGINAL_BUDGET' and a['original_173_quality_metrics_evaluated'] and not a['frozen_finite_gate_accepted'],'Actual completed finite failure, preserve STOP')
    old='logs/e302_six_full_finite_20261014/';worker=read(old+'worker_result_v1.json')
    paths=dict(review=pre+'author_review_v1.json',summary=pre+'execution_summary_20261018_v1.json',metrics=pre+'metrics_native_v1.json',coordinator=pre+'coordinator_result_v1.json',raw=a['raw_binding']['path'],
        references='logs/e296_finite_points_20261014/metrics_native_v1.json',intervals='logs/e303_activity_restoration_20261014/native_interval_bank_v1.json',
        solution='logs/e325_full42_bounded_correction_20261018/coefficient_solution_v1.json',candidate='logs/e325_full42_bounded_correction_20261018/author_review_v1.json',
        anchor_metrics=old+'metrics_native_v1.json',anchor_worker=old+'worker_result_v1.json',anchor_raw=worker['raw_binding']['path'],bank=next(x['binding']['path'] for x in protocol['materials'] if x['role']=='bank'))
    c.require(c.snapshot(paths['raw'])['binding']==a['raw_binding'] and c.snapshot(paths['anchor_raw'])['binding']==worker['raw_binding'],'Actual raw candidate and original anchor bindings')
    candidate=read(paths['candidate']);anchor=next(r for r in worker['records'] if r['point']=='six_full_group_proposed_point')
    c.require(anchor['temporary_point_state_hash']==candidate['anchor_hash'] and anchor['original_source_restored'],'Exact same theta1 anchor, not another checkpoint')
    protected=read('logs/e325_full42_bounded_correction_20261018/CPU_plan_v1.json')['protected']
    for row in protected:c.verify(row)
    OUT.mkdir();binding=save('CPU_plan_v1.json',dict(status='FROZEN_SAVED_ENDPOINT_ATTRIBUTION_AND_REFERENCE_GAP',inputs={k:c.snapshot(v) for k,v in paths.items()},protected=protected,
        sources=[c.snapshot(x) for x in (SOURCE,'assets/experimental_rollout_pair_quality_v1.py','assets/probe_e250_cold_sampling_cost_v2.py','utils/rollout_objectives.py','utils/deployment_contract.py','datasets/beat_bvh_layout.py')],
        CPU_seconds=90,parent_timeout_seconds=110,CPU_RSS_bytes=1<<30,scalar_abs=1e-12,scalar_rel=1e-9,
        scope='All9 finite activity failures, all24 CFM regressions, endpoint energy identity, existing correction-ray room, dual-reference bounds and missing quality coverage. No new parameter solution or empirical margin selection.',
        max_new_parameter_solutions=0,new_GPU_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status='PASS_PREPARED_CPU_ENDPOINT_ATTRIBUTION',binding=binding)),flush=True)

def literal(path,name):
    for node in ast.parse((ROOT/path).read_bytes()).body:
        if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id==name for x in node.targets):return ast.literal_eval(node.value)
    raise RuntimeError('Missing frozen layout literal '+name)

def worker():
    start=time.monotonic();plan=load('CPU_plan_v1.json');c.require(os.environ.get('E327_NONCE')==load('run_consumed_v1.json')['nonce'],'Original owned CPU worker')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    from scipy.spatial.transform import Rotation
    from assets.experimental_rollout_pair_quality_v1 import compare_case,profile
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'],'CPU90sec/1GiB')
        c.require(not (OUT/'STOP.json').exists() and not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'CPU-only pure saved-data analysis')
    get=lambda k:read(plan['inputs'][k]['binding']['path'])
    a=get('review');s=get('solution');candidate=get('candidate');native=get('metrics')['metrics'];reference=get('references')['metrics'];anchor_native=get('anchor_metrics')['metrics'];intervals=get('intervals')['intervals'];keys=s['region_order'];actual_rows={r['region']:r for r in a['all_original_activity_regions']}
    metrics=dict(baseline=native['baseline_B1'],CFM=reference['CFM_proposed_point'],anchor=anchor_native['six_full_group_proposed_point'],candidate=native['restored_proposed_point'])
    c.require(metrics['baseline']==reference['baseline_B1']==anchor_native['baseline_B1'],'Identical original baseline metric reference')
    comparison=compare_case(metrics['CFM'],metrics['candidate']);c.require(comparison==a['original_complete_quality_comparisons']['vs_original_CFM'],'All173 comparisons reproduced without importing model framework')
    anchor_comparison=compare_case(metrics['CFM'],metrics['anchor']);anchor_reg={x['metric'] for x in anchor_comparison['rows'] if x['difference']>0};regressions=[dict(r) for r in comparison['rows'] if r['difference']>0]
    c.require(len(regressions)==24,'All24 actual CFM regressions')
    # Execute only the frozen pure group-index function, without package imports.
    node=next(n for n in ast.parse((ROOT/'utils/rollout_objectives.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='_groups')
    env=dict(FACIAL_CHANNELS=literal('utils/deployment_contract.py','FACIAL_CHANNELS'));exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen_group_indices','exec'),env)
    joint_names=literal('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');gestures,faces=env['_groups'](joint_names);gg={k:v for k,v in gestures.items() if k!='all'};fg={k:v for k,v in faces.items() if k!='face'}
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['anchor_raw']['binding']['path'],allow_pickle=False) as z:raw=dict(anchor=z['six_full_group_proposed_point'].copy(),baseline=z['baseline_B1'].copy())
    with np.load(ROOT/plan['inputs']['raw']['binding']['path'],allow_pickle=False) as z:raw['candidate']=z['restored_proposed_point'].copy()
    raw['GT']=bank['gt_normalized'][0,:60][None].astype(np.float64);physical={};rotation={};face_values={};parity=[]
    for point,v in raw.items():
        budget();c.require(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all(),'Actual saved Double output')
        rot=Rotation.from_rotvec((v[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3);face=v[...,141:]*bank['face_std']+bank['face_mean'];rotation[point]=rot;face_values[point]=face
        m=metrics['baseline'] if point=='GT' else metrics[point];side='target' if point=='GT' else 'prediction'
        for begin,end in [(0,60)]+[(j,j+10) for j in range(0,60,10)]:
            rr=rot[:,begin:end];pairs=rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:];z=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(1,end-begin,end-begin,47,3);ff=face[:,begin:end];center=ff-ff.mean(axis=1,keepdims=True)
            scope=m['full_unit_amplitude'][side] if (begin,end)==(0,60) else m['amplitude'][side][begin//10]
            for group,ids in {**gg,**fg}.items():
                key=f'{group}/{begin}:{end}';value=z[...,ids,:] if group in gg else center[...,ids];energy=float(np.square(value).sum(-1).mean()) if group in gg else float(np.square(value).mean());physical[point,key]=value
                kind='gesture_pairwise_rms_radians' if group in gg else 'face_temporal_std_coefficients';expected=scope[kind][group]**2;c.require(math.isclose(energy,expected,abs_tol=1e-12,rel_tol=1e-9),'Independent saved-output energy parity');parity.append(abs(energy-expected))
    def amplitude(m,key,side='prediction'):
        group,span=key.split('/');begin,end=map(int,span.split(':'));scope=m['full_unit_amplitude'][side] if span=='0:60' else m['amplitude'][side][begin//10];kind='gesture_pairwise_rms_radians' if group in gestures else 'face_temporal_std_coefficients';return scope[kind][group]
    active_lower=set(s['active_lower']);active_upper=set(s['active_upper']);activity=[];dual_bounds=[];raylo=[];rayhi=[]
    for key in keys:
        budget();r=actual_rows[key];group=key.split('/')[0];z0=physical['anchor',key];dz=physical['candidate',key]-z0;reduce=lambda v:float(v.sum(-1).mean()) if group in gg else float(v.mean());L=2*reduce(z0*dz);Q=reduce(dz*dz);delta_energy=reduce((z0+dz)**2)-reduce(z0**2);prediction=r['predicted_energy_change'];remainder=delta_energy-prediction;defect=L-prediction
        c.require(math.isclose(delta_energy,L+Q,abs_tol=1e-12,rel_tol=1e-9) and math.isclose(remainder,Q+defect,abs_tol=1e-12,rel_tol=1e-9) and math.isclose(remainder,r['nonlinear_remainder'],abs_tol=1e-12,rel_tol=1e-9),'All42 exact endpoint identities and archived parameter prediction')
        c.require(math.isclose(reduce(z0**2),r['anchor_energy'],abs_tol=1e-12,rel_tol=1e-9),'Same original physical anchor')
        lo=r['original_lower'];hi=r['original_upper'];pred=r['anchor_energy']+prediction;lower_slack=pred-lo;upper_slack=hi-pred;failed=r['status']!='PASS';side='upper' if r['status']=='ABOVE_UPPER' else 'lower' if r['status']=='BELOW_LOWER' else None
        activity.append(dict(region=key,status=r['status'],anchor_legal=r['anchor_legal'],active_side='lower' if key in active_lower else 'upper' if key in active_upper else None,failed_side=side,predicted_lower_slack=lower_slack,predicted_upper_slack=upper_slack,linearized_energy=pred,actual_energy=r['actual_energy'],nonlinear_remainder=remainder,endpoint_squared_output_change=Q,endpoint_secant_linear=L,secant_minus_parameter_linear=defect,
            decomposition_scope='Exact endpoint identity; neither a Hessian bound nor a new-point prediction',bound_crossing=bool(failed),error_increase=r['error_increase']))
        rhslo=lo-r['anchor_energy'];rhshi=hi-r['anchor_energy']
        if prediction!=0:
            ts=sorted((rhslo/prediction,rhshi/prediction));raylo.append((ts[0],key));rayhi.append((ts[1],key))
        truth=amplitude(metrics['baseline'],key,'target');base=amplitude(metrics['baseline'],key);cfm=amplitude(metrics['CFM'],key);err=min(abs(base-truth),abs(cfm-truth));newlo=max(0.,truth-err)**2;newhi=(truth+err)**2
        c.require(math.isclose(max(0.,truth-abs(base-truth))**2,lo,abs_tol=1e-12,rel_tol=1e-9) and math.isclose((truth+abs(base-truth))**2,hi,abs_tol=1e-12,rel_tol=1e-9),'Original B1-only bound provenance')
        dual_bounds.append(dict(region=key,target_amplitude=truth,baseline_error=abs(base-truth),CFM_error=abs(cfm-truth),required_error=err,old_lower_energy=lo,old_upper_energy=hi,dual_lower_energy=newlo,dual_upper_energy=newhi,
            tightened=abs(cfm-truth)<abs(base-truth),candidate_passes_old=r['status']=='PASS',candidate_passes_dual=abs(amplitude(metrics['candidate'],key)-truth)<=err,linear_prediction_satisfies_dual=newlo-1e-12<=pred<=newhi+1e-12,parameter_gradient_already_available=True))
    bykey={r['region']:r for r in dual_bounds};families=collections.Counter();inherited=0;new=0
    for row in regressions:
        parts=row['metric'].split('/');old_value=profile(metrics['anchor'])[row['metric']];row.update(anchor_metric=old_value,change_from_anchor=row['candidate']-old_value,inherited_from_anchor=row['metric'] in anchor_reg)
        inherited+=row['inherited_from_anchor'];new+=not row['inherited_from_anchor']
        if parts[0]=='amplitude_absolute_error':
            key=parts[4]+'/'+parts[2];row['region']=key
            if key in bykey:
                category='known_region_amplitude_reference_gap';row.update(existing42_region=True,original_B1_gate_pass=bykey[key]['candidate_passes_old'],CFM_stricter=bykey[key]['tightened'])
            else:category='composite_amplitude_not_explicitly_constrained';row['existing42_region']=False
        elif parts[0]=='component_mse' and parts[1]=='gesture_pose':category='pose_error_not_activity_constraint'
        elif parts[0]=='component_mse':category='temporal_error_not_activity_constraint'
        else:category='maximum_angle_not_activity_constraint'
        row['category']=category;families[category]+=1
    # Independent checks of all eight non-amplitude regressions, using saved data.
    nonactivity_checks=[];maxima=[];dt=1/15;ends0=np.arange(60);seam0=np.isin(ends0,[30,40,50]);ends1=np.arange(1,60);seam1=np.isin(ends1,[30,40,50]);ends3=np.arange(3,60);seam3=np.logical_or.reduce([(ends3-3<b)&(ends3>=b) for b in [30,40,50]])
    for point in ('baseline','anchor','candidate'):
        rot=rotation[point];pose=Rotation.from_matrix((rot.swapaxes(-1,-2)@rotation['GT']).reshape(-1,3,3)).as_rotvec().reshape(1,60,47,3);pose=np.square(pose).sum(-1)
        for group in ('left_arm','right_arm'):
            values={name:float(pose[:,mask][:,:,gestures[group]].mean()) for name,mask in [('full',np.ones(60,dtype=bool)),('seam',seam0),('interior',~seam0)]}
            c.require(math.isclose(values['full'],(3*values['seam']+57*values['interior'])/60,abs_tol=1e-12),'Exact pose full/seam/interior dependence')
            for name,value in values.items():
                expected=metrics[point]['component_mse']['gesture_pose'][name][group];c.require(math.isclose(value,expected,abs_tol=1e-12,rel_tol=1e-9),'Independent pose metric');nonactivity_checks.append(dict(point=point,metric=f'component_mse/gesture_pose/{name}/{group}',value=value,native=expected,error=abs(value-expected)))
        jerk=(np.diff(face_values[point],n=3,axis=1)-np.diff(face_values['GT'],n=3,axis=1))/dt**3;value=float(np.square(jerk[:,seam3][:,:,faces['mouth_jaw']]).mean());expected=metrics[point]['component_mse']['face_jerk']['seam']['mouth_jaw'];c.require(math.isclose(value,expected,abs_tol=1e-6,rel_tol=1e-9),'Independent physical seam jerk');nonactivity_checks.append(dict(point=point,metric='component_mse/face_jerk/seam/mouth_jaw',value=value,native=expected,error=abs(value-expected)))
        pair=rot[:,:-1].swapaxes(-1,-2)@rot[:,1:];ang=np.linalg.norm(Rotation.from_matrix(pair.reshape(-1,3,3)).as_rotvec().reshape(1,59,47,3),axis=-1);selected=ang[:,~seam1][:,:,gestures['left_arm']];flat=np.sort(selected.ravel());value=float(flat[-1]);expected=metrics[point]['max_adjacent_angle_radians']['prediction']['interior']['left_arm'];c.require(math.isclose(value,expected,abs_tol=1e-12,rel_tol=1e-9),'Independent maximum adjacent angle');nonactivity_checks.append(dict(point=point,metric='max_adjacent_angle_radians/interior/left_arm',value=value,native=expected,error=abs(value-expected)));maxima.append(dict(point=point,largest=value,runner_up=float(flat[-2]),gap=float(flat[-1]-flat[-2])))
    # The complete-face energy is exactly a weighted combination of two known rows.
    face_checks=[]
    for point,m in metrics.items():
        for begin,end in [(0,60)]+[(j,j+10) for j in range(0,60,10)]:
            span=f'{begin}:{end}';full=amplitude(m,'face/'+span)**2;combined=sum(len(faces[g])*amplitude(m,g+'/'+span)**2 for g in fg)/51;c.require(math.isclose(full,combined,abs_tol=1e-12,rel_tol=1e-9),'Exact composite face energy');face_checks.append(abs(full-combined))
    covered=set().union(*(set(v) for v in gg.values()));missing=[joint_names[j] for j in range(47) if j not in covered];low=max(raylo);high=min(rayhi)
    c.require(abs(low[0]-1)<1e-10 and abs(high[0]-1)<1e-10,'Existing correction ray has only numerical room at unit scale')
    remaining_gate=dict(original_scientific_gate_unchanged=True,required_activity_bounds=dual_bounds,scope='Derived intersection of already existing B1 and CFM amplitude-error criteria; this file is not a modified evaluation gate or a new parameter proposal',
        derived_composite_face_gradient=dict(region='face/20:30',terms={g+'/20:30':len(faces[g])/51 for g in fg},formula='a_face=(n_mouth*a_mouth+n_other*a_other)/51',needs_new_VJP=False),
        missing_gesture_all_joint_names=missing,missing_gesture_all_scope_segments=['10:20','30:40','50:60'],
        observed_nonactivity_failures_need_separate_parameter_covectors=True,pose_full_is_weighted_seam_interior=True,pose_independent_seam_interior_rows=4,
        warning='Protect all currently passing original173 criteria too. Addressing only observed failures, using one observed remainder as a bound, or restoring activity alone cannot certify another point.',new_parameter_solutions=0)
    requirements=save('dual_reference_activity_requirements_v1.json',remaining_gate)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();fail=[r for r in activity if r['bound_crossing']];new_reg=[x['metric'] for x in regressions if not x['inherited_from_anchor']]
    result=dict(status='PASS_CPU_SAVED_POINT_FAILURE_ATTRIBUTION_ONLY',activity_rows=activity,activity_failures=fail,activity_failures_count=len(fail),failures_on_active_linear_bound=sum(r['active_side'] is not None for r in fail),
        all42_endpoint_identities_verified=True,raw_energy_parity_checks=len(parity),raw_energy_parity_max_error=max(parity),
        original173_reproduced=True,CFM_regressions=regressions,CFM_regression_categories=dict(families),CFM_regressions_inherited=inherited,CFM_regressions_new=new,new_CFM_regression_metrics=new_reg,
        anchor_CFM_regressions=len(anchor_reg),repaired_anchor_CFM_regressions=len(anchor_reg-set(r['metric'] for r in regressions)),
        known_regional_CFM_amplitude_failures_passing_original_B1=sum(r.get('original_B1_gate_pass',False) for r in regressions),
        dual_reference_tightened_regions=sum(r['tightened'] for r in dual_bounds),candidate_dual_reference_region_failures=sum(not r['candidate_passes_dual'] for r in dual_bounds),linear_prediction_dual_reference_region_failures=sum(not r['linear_prediction_satisfies_dual'] for r in dual_bounds),
        existing_correction_ray=dict(numerical_lower_scale=low[0],lower_region=low[1],numerical_upper_scale=high[0],upper_region=high[1],width=high[0]-low[0],classification='Numerically singleton at scale1; no meaningful shrink room in the frozen linear model',nonlinear_feasibility_claim=False),
        independent_nonactivity_checks=nonactivity_checks,independent_nonactivity_check_count=len(nonactivity_checks),maximum_angle_active_gaps=maxima,exact_face_composite_energy_checks=len(face_checks),face_composite_energy_max_error=max(face_checks),
        requirement_binding=requirements,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,new_parameter_solutions=0,new_parameter_points=0,new_GPU_calls=0,new_parameter_VJPs=0,new_updates=0,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,
        next_step='CPU-only reformulation should first include both existing amplitude references and derived face-composite row, then explicitly account for missing pose/temporal/max-angle criteria. Observed residuals inform a proposal only; fresh finite verification remains necessary. No automatic new solve or GPU batch.')
    print(json.dumps(dict(status=result['status'],binding=save('author_review_v1.json',result),categories=dict(families),inherited=inherited,new=new,seconds=result['CPU_seconds'])),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'run_consumed_v1.json').exists(),'One CPU attribution run')
    nonce=uuid.uuid4().hex;save('run_consumed_v1.json',dict(nonce=nonce,human_reply='好按方案进行',new_GPU_calls=0));proc=None;errors=[];closed=False;start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,E327_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=plan['parent_timeout_seconds'])
        c.require(proc.returncode==0 and load('author_review_v1.json')['status']=='PASS_CPU_SAVED_POINT_FAILURE_ATTRIBUTION_ONLY','Actual CPU attribution completed')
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
    c.require(closed,'Original CPU process handle closed');result=dict(status='PASS_CPU_ATTRIBUTION_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'CPU_ATTRIBUTION_STOP',errors=errors,returncode=proc.returncode if proc else None,whole_seconds=time.monotonic()-start,original_process_closed=closed,new_GPU_calls=0,new_updates=0)
    print(json.dumps(dict(status=result['status'],binding=save('actual_outcome_v1.json',result))),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
