"""CPU review of one new native projected point against frozen real references."""
from pathlib import Path
import os,importlib.abc,importlib.machinery,importlib.util,json,math,runpy,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e307_cached_baseline_point_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
NEW=ROOT/'logs/e308_saved_restoration_output_20261015'
def publish(name,value):
    with (NEW/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=True,sort_keys=True,allow_nan=False)
    return p.snapshot(NEW/name)['binding']
def main():
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    p.common.framework_free()
    authorization=json.loads((NEW/'user_authorization_v1.json').read_bytes())
    frozen=json.loads((NEW/'CPU_review_plan_v1.json').read_bytes())
    p.require(authorization['direct_human_reply_confirmed'] and authorization['scope']=='ONE_SAVED_POINT_CPU_ONLY_REVIEW_300_SECONDS' and authorization['plan_binding']==p.snapshot(NEW/'CPU_review_plan_v1.json')['binding'],'New explicit CPU-only budget; no expired clock reuse')
    for binding in frozen['bindings']:p.require(p.snapshot(binding['path'])['binding']==binding,'Pinned saved raw, proposal, source and previous failed outcome')
    start=time.monotonic();clock=qpc.clock_module().NativeQPC();first=clock.sample();birth,birth_seconds=p.common.native_birth()
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=__import__('uuid').uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=300)
    publish('execution_clock_v1.json',dict(descriptor=descriptor,CPU_only=True,new_GPU_calls=0))
    def total_budget():p.require(qpc.require_domain(descriptor,clock.sample())<descriptor['owner_deadline_tick'],'Original standalone CPU5min deadline')
    protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');progress=p.load('progress_1.json')
    p.require(o['result'] is None and progress['point']=='restored_proposed_point' and progress['original_source_restored'] and all(v==800 for v in progress['counts'].values()),'Saved point only, producer end-to-end completion absent')
    c=o['owned_cleanup'];p.require(c['job_empty'] and c['job_close']['closed'] and c['popen_close']['physical_handle_closed'] and not c['failure_facts'],'GPU owned process closed')
    raw_binding=p.snapshot(p.NS+'/finite_point_outputs_v1.npz')['binding']
    exit_fact=dict(original_worker_failed=True,owned_GPU_process_closed=True,original_process=c['popen_close']['original_process'])
    for row in protocol['sources']+protocol['materials']+protocol['protected']:
        total_budget();p.verify({k:row[k] for k in ('binding','identity')},total_budget)
    archived=json.loads((ROOT/'logs/e296_finite_points_20261014/delivery_receipt_v1.json').read_bytes())
    for path in ['logs/e296_finite_points_20261014/metrics_native_v1.json','logs/e296_finite_points_20261014/finite_point_outputs_v1.npz']:
        b=next(b for b in archived['bindings'] if b['path']==path);p.require(p.snapshot(path)['binding']==b,'Frozen prior finite raw and metrics')
    proposal=json.loads((ROOT/'logs/e305_restoration_proposal_20261015/proposal_review_v1.json').read_bytes())
    plan=json.loads((ROOT/'logs/e305_restoration_proposal_20261015/offline_plan_v1.json').read_bytes())
    p.require(proposal['saved_squared_displacement_norm']>0 and proposal['saved_CFM_backward_product']<0 and proposal['saved_joint_backward_product']<0 and proposal['full_coordinate_checks']==156042224,'Actual projected map and descent already reviewed')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU review')
    # Re-read the complete saved displacement actually consumed by the native actor.
    stream_bindings=proposal['input_bindings']+[proposal['proposal_binding']]
    for b in stream_bindings:p.require(p.snapshot(b['path'])['binding']==b,'Exact complete consumed projection map/gradients')
    files=[(ROOT/b['path']).open('rb') for b in stream_bindings];sums=[];coordinate_error=0.;coordinates=0
    try:
        for start_index in range(0,156042224,65536):
            total_budget();count=min(65536,156042224-start_index);xs=[np.fromfile(file,dtype=np.float64,count=count) for file in files]
            p.require(all(x.size==count and np.isfinite(x).all() for x in xs),'All consumed projection coordinates')
            a=np.stack(xs[:9]);v=xs[9];expected=a[8]+np.einsum('i,ij->j',np.asarray(proposal['raw_merit_coefficients']),a[:6]);coordinate_error=max(coordinate_error,float(np.abs(v-expected).max()));coordinates+=count
            sums.append(np.r_[a@v,float(v@v)])
        p.require(all(f.read(1)==b'' for f in files),'Every complete projection input EOF')
    finally:
        for file in files:file.close()
    products=[math.fsum(float(x[i]) for x in sums) for i in range(10)]
    p.require(coordinates==156042224 and coordinate_error<=1e-12,'Complete independently derived projection equation')
    for i,g in enumerate(proposal['groups']):p.require(math.isclose(products[i],proposal['saved_merit_products'][g],abs_tol=1e-10,rel_tol=1e-8),'Every full activity product from saved file')
    p.require(math.isclose(products[6],proposal['saved_CFM_backward_product'],abs_tol=1e-10,rel_tol=1e-8) and math.isclose(products[6]+.125*products[7],proposal['saved_joint_backward_product'],abs_tol=1e-10,rel_tol=1e-8) and math.isclose(products[9],proposal['saved_squared_displacement_norm'],abs_tol=1e-10,rel_tol=1e-8),'Saved full loss products and norm')
    file_products=dict(merit_at_anchor={g:products[i] for i,g in enumerate(proposal['groups'])},CFM_loss=products[6],joint_loss=products[6]+.125*products[7],squared_norm=products[9])
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/raw_binding['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    p.require(set(raw)=={'restored_proposed_point'} and protocol['baseline_reused_from_archive'] and not protocol['new_baseline_inference'],'One newly evaluated point only')
    with np.load(ROOT/mats['raw_B1'],allow_pickle=False) as z:raw['baseline_B1']=z['ordinary_B1'].copy()
    anchor=p.load('protocol_v1.json');prior=json.loads((ROOT/'logs/e306_restored_finite_20261015/progress_1.json').read_bytes())
    p.require(prior['point']=='baseline_B1' and prior['original_source_restored'] and all(v==800 for v in prior['counts'].values()),'Previously completed exact B1 baseline')
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh physical conversion leaves')
        m=types.ModuleType(package);m.__package__=package;m.__path__=[]
        m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path]);m.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Bound actual conversion source');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.experimental_rollout_pair_quality_v1 import compare_case,profile
    gt=bank['gt_normalized'][0,:60][None].astype(np.float64);target=torch.from_numpy(gt)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    metrics={}
    for point,v in raw.items():
        p.require(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all(),'Actual full finite native output')
        metrics[point]=compute_rollout_objectives(torch.from_numpy(v),target,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics']
    previous=json.loads((ROOT/'logs/e296_finite_points_20261014/metrics_native_v1.json').read_bytes())['metrics']
    p.require(metrics['baseline_B1']==previous['baseline_B1'],'Full CPU baseline metric parity with archived source')
    candidate=metrics['restored_proposed_point']
    comparisons={label:compare_case(reference,candidate) for label,reference in (
        ('restored_vs_unmoved_B1',metrics['baseline_B1']),('restored_vs_archived_CFM',previous['CFM_proposed_point']),
        ('restored_vs_archived_joint',previous['joint_proposed_point']))}
    p.require(all(c['profile_metric_count']==173 for c in comparisons.values()),'All original complete finite physical comparisons')
    physical={}
    for point,m in metrics.items():
        A=m['full_unit_amplitude'];kind='gesture_pairwise_rms_radians';amp=A['prediction'][kind]['right_fingers'];GT=A['target'][kind]['right_fingers']
        physical[point]=dict(right_fingers_energy=amp*amp,right_fingers_amplitude=amp,right_fingers_amplitude_over_GT=amp/GT,
            right_fingers_amplitude_error=abs(amp-GT),pose_MSE=m['component_mse']['gesture_pose']['full']['all'])
    from scipy.spatial.transform import Rotation
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);gestures={k:v for k,v in gestures.items() if k!='all'};faces={k:v for k,v in faces.items() if k!='face'}
    independent=[];scipy_amplitudes={}
    for point,v in dict(raw,GT=gt).items():
        rot=Rotation.from_rotvec((v[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)
        face=v[...,141:]*bank['face_std']+bank['face_mean']
        ref=metrics['baseline_B1'] if point=='GT' else metrics[point];side='target' if point=='GT' else 'prediction'
        for a,b in [(0,60)]+[(s,s+10) for s in range(0,60,10)]:
            rr=rot[:,a:b];pairs=rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:]
            w=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(1,b-a,b-a,47,3)
            squared=(w*w).sum(-1);ff=face[:,a:b];var=np.square(ff-ff.mean(axis=1,keepdims=True))
            scope=ref['full_unit_amplitude'][side] if (a,b)==(0,60) else ref['amplitude'][side][a//10]
            for group,ids in {**gestures,**faces}.items():
                kind='gesture_pairwise_rms_radians' if group in gestures else 'face_temporal_std_coefficients'
                amp=math.sqrt(float((squared if group in gestures else var)[...,ids].mean()));native=scope[kind][group]
                p.require(math.isclose(amp,native,abs_tol=1e-12,rel_tol=1e-9),'Independent physical amplitude parity')
                key=f'{group}/{a}:{b}';scipy_amplitudes.setdefault(point,{})[key]=amp
                independent.append(dict(point=point,key=key,amplitude=amp,native=native,error=abs(amp-native)))
    p.require(len(independent)==126,'All three physical amplitude rows')
    intervals=[]
    for key,A in scipy_amplitudes['restored_proposed_point'].items():
        A0=scipy_amplitudes['baseline_B1'][key];G=scipy_amplitudes['GT'][key];e0=abs(A0-G);e1=abs(A-G)
        intervals.append(dict(key=key,baseline_error=e0,candidate_error=e1,error_increase=e1-e0,
            status='PASS' if e1<=e0 else 'ABOVE_UPPER' if A>G else 'BELOW_LOWER'))
    counts={k:sum(r['status']==k for r in intervals) for k in ('PASS','ABOVE_UPPER','BELOW_LOWER')}
    base=physical['baseline_B1'];end=physical['restored_proposed_point'];finite=[]
    native_intervals=json.loads((ROOT/mats['native_intervals']).read_bytes())['intervals']
    for group in proposal['groups']:
        kind='face_temporal_std_coefficients' if group in ('mouth_jaw','other_face') else 'gesture_pairwise_rms_radians'
        A0=metrics['baseline_B1']['full_unit_amplitude']['prediction'][kind][group];A=candidate['full_unit_amplitude']['prediction'][kind][group];truth=candidate['full_unit_amplitude']['target'][kind][group]
        interval=native_intervals[group+'/0:60'];finite.append(dict(group=group,baseline_energy=A0*A0,prediction_energy=A*A,energy_lower=interval['lower_energy'],energy_upper=interval['upper_energy'],actual_energy_change=A*A-A0*A0,finite_amplitude_error_gate_pass=bool(abs(A-truth)<=abs(A0-truth))))
    restoration_merits={}
    for group in proposal['groups']:
        value=0.
        for key,interval in native_intervals.items():
            if key.startswith(group+'/'):
                P=scipy_amplitudes['restored_proposed_point'][key]**2
                value+=max(0.,P-interval['upper_energy'])**2+max(0.,interval['lower_energy']-P)**2
        restoration_merits[group]=dict(anchor=proposal['actual_merits'][group],corrected=value,strictly_reduced=bool(value<proposal['actual_merits'][group]))
    acceptance=counts['PASS']==42 and all(comparisons[k]['status']!='LOCAL_REGRESSION_STOP' for k in ('restored_vs_unmoved_B1','restored_vs_archived_CFM'))
    total_budget()
    publish('metrics_native_v1.json',dict(metrics=metrics,profiles={k:profile(v) for k,v in metrics.items()},physical=physical))
    result=dict(status='SAVED_OUTPUT_LOCAL_QUALITY_REVIEW_REQUIRED' if acceptance else 'SAVED_OUTPUT_LOCAL_REGRESSION_STOP',
        source_binding=p.snapshot('assets/audit_e308_saved_output_cpu_v1.py')['binding'],raw_binding=raw_binding,
        original_worker_exit=exit_fact,physical=physical,finite_full_group_constraints=finite,
        saved_proposal_full_coordinates=coordinates,saved_proposal_coordinate_max_error=coordinate_error,
        saved_proposal_file_products=file_products,
        original_complete_quality_comparisons=comparisons,independent_amplitude_rows=independent,
        independent_amplitude_checks=len(independent),independent_amplitude_max_error=max(r['error'] for r in independent),
        all_original_full_and_block_activity_intervals=intervals,interval_counts=counts,
        frozen_finite_gate_accepted=False,saved_output_gate_accepted=acceptance,original_producer_completed=False,end_to_end_execution_admitted=False,new_GPU_calls=0,all42_grouped_merit_constraints=True,individual_block_parameter_maps_exported=False,restoration_merits=restoration_merits,
        full_parameter_displacement_evaluated=True,projection_activated=True,inference_scale_fixed=1.0,
        actual_model_calls=800,baseline_reused_from_archived_B1=True,new_baseline_inference=False,optimizer_updates=0,committed_model_updates=0,candidate_checkpoints_written=False,
        cumulative_prior_actual_updates=6,quality='NOT_EVALUATED',training_admitted=False,independent_researcher=False,
        CPU_review_seconds=time.monotonic()-start)
    p.require(not torch.cuda.is_initialized(),'CPU only review')
    print(json.dumps(dict(status=result['status'],finite=finite,interval_counts=counts,
        comparison_counts={k:dict(regressions=v['regression_count'],continuity_improvements=v['continuity_improvements']) for k,v in comparisons.items()},
        binding=publish('author_review_v1.json',result))))
if __name__=='__main__':main()
