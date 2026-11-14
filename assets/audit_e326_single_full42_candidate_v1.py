"""Fresh CPU review of the actual E325 candidate output, original42 and173."""
from pathlib import Path
import importlib.abc,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e326_single_full42_candidate_v1 as p

def main():
    start=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json')
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    clock=qpc.clock_module().NativeQPC();descriptor=p.load('pipeline_deadline_v1.json')['descriptor']
    def budget():
        p.require(qpc.require_domain(descriptor,clock.sample())<descriptor['owner_deadline_tick'] and time.monotonic()-start<plan['CPU_seconds'],'Original10min total and CPU120sec')
        p.require(not (p.OUT/'STOP.json').exists(),'Owned STOP')
    budget();p.require(p.snapshot('assets/audit_e326_single_full42_candidate_v1.py')['binding']==plan['source_binding'],'Frozen CPU review source')
    o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json');p.require(o['status']=='COMPLETE_ONE_ALL42_RESTORED_FINITE_POINT_INFERENCE_NO_COMMIT' and not o['errors'],'Actual full GPU point complete')
    cleanup=o['owned_cleanup'];p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Original GPU resources closed before CPU')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(r)
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800) and len(r['records'])==1 and r['records'][0]['original_source_restored'],'One actual full point,800 fields')
    p.require(r['state_hash_before']==r['state_hash_after'] and r['execution_hash_before']==r['execution_hash_after'] and not r['committed_model_updates'] and not r['optimizer_step_called'],'Model bytes/options/RNG restored, zero updates')
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify(dict(binding=row['binding'],identity=row['identity']),budget)
    p.require(p.snapshot(r['raw_binding']['path'],budget)['binding']==r['raw_binding'],'Exact actual candidate raw output')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};old=json.loads((ROOT/mats['candidate_review']).read_bytes());summary=json.loads((ROOT/mats['candidate_summary']).read_bytes())
    consumed=next(x['binding'] for x in protocol['materials'] if x['role']=='full_group_delta');p.require(consumed==old['candidate_binding']==summary['candidate_binding'],'Exactly the independently CPU-reviewed complete E325 vector consumed')
    parity=json.loads((ROOT/mats['baseline_parity']).read_bytes());p.require(parity['point']=='baseline_B1' and parity['original_source_restored'] and all(v==800 for v in parity['counts'].values()),'Existing exact baseline parity reused')
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU-only metric review')
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    p.require(set(raw)=={'restored_proposed_point'},'One newly evaluated point only')
    with np.load(ROOT/mats['raw_B1'],allow_pickle=False) as z:raw['baseline_B1']=z['ordinary_B1'].copy()
    # Import the same frozen real physical conversion modules used previously.
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh real metric leaves');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path],budget);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Only frozen real conversion sources');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.experimental_rollout_pair_quality_v1 import compare_case,profile
    gt=bank['gt_normalized'][0,:60][None].astype(np.float64);target=torch.from_numpy(gt);stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std']);metrics={}
    for name,v in raw.items():
        budget();p.require(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all(),'Original real native output shape/dtype')
        metrics[name]=compute_rollout_objectives(torch.from_numpy(v),target,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics']
    previous=json.loads((ROOT/mats['quality_reference']).read_bytes())['metrics'];p.require(metrics['baseline_B1']==previous['baseline_B1'],'All recomputed baseline metrics exactly match archived reference')
    candidate=metrics['restored_proposed_point'];comparisons={name:compare_case(ref,candidate) for name,ref in [('vs_unmoved_B1',previous['baseline_B1']),('vs_original_CFM',previous['CFM_proposed_point']),('vs_original_joint',previous['joint_proposed_point'])]}
    p.require(all(x['profile_metric_count']==173 and x['comparison_tolerance']==0 for x in comparisons.values()),'All original173 strict criteria, no new tolerance')
    from scipy.spatial.transform import Rotation
    gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);gestures={k:v for k,v in gestures.items() if k!='all'};faces={k:v for k,v in faces.items() if k!='face'}
    checks=[];amplitudes={}
    for point,v in dict(raw,GT=gt).items():
        budget();rot=Rotation.from_rotvec((v[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3);face=v[...,141:]*bank['face_std']+bank['face_mean'];ref=metrics['baseline_B1'] if point=='GT' else metrics[point];side='target' if point=='GT' else 'prediction'
        for a,b in [(0,60)]+[(s,s+10) for s in range(0,60,10)]:
            rr=rot[:,a:b];pairs=rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:];w=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(1,b-a,b-a,47,3);squared=(w*w).sum(-1);ff=face[:,a:b];var=np.square(ff-ff.mean(axis=1,keepdims=True));scope=ref['full_unit_amplitude'][side] if (a,b)==(0,60) else ref['amplitude'][side][a//10]
            for group,ids in {**gestures,**faces}.items():
                kind='gesture_pairwise_rms_radians' if group in gestures else 'face_temporal_std_coefficients';amp=math.sqrt(float((squared if group in gestures else var)[...,ids].mean()));native=scope[kind][group]
                p.require(math.isclose(amp,native,abs_tol=1e-12,rel_tol=1e-9),'Independent SciPy vs native amplitude conversion')
                key=f'{group}/{a}:{b}';amplitudes.setdefault(point,{})[key]=amp;checks.append(dict(point=point,key=key,amplitude=amp,native=native,error=abs(amp-native)))
    p.require(len(checks)==126,'126 independent amplitude checks')
    anchor={x['region']:x for x in summary['regions']};intervals=json.loads((ROOT/mats['native_intervals']).read_bytes())['intervals'];rows=[]
    for key,A in amplitudes['restored_proposed_point'].items():
        base=amplitudes['baseline_B1'][key];truth=amplitudes['GT'][key];e0=abs(base-truth);e1=abs(A-truth);row=anchor[key];actual=A*A;lo=intervals[key]['lower_energy'];hi=intervals[key]['upper_energy']
        rows.append(dict(region=key,baseline_amplitude_error=e0,candidate_amplitude_error=e1,error_increase=e1-e0,status='PASS' if e1<=e0 else ('ABOVE_UPPER' if A>truth else 'BELOW_LOWER'),
            anchor_legal=row['anchor_legal'],anchor_energy=row['anchor_energy'],actual_energy=actual,original_lower=lo,original_upper=hi,actual_energy_change=actual-row['anchor_energy'],predicted_energy_change=row['linearized_change'],nonlinear_remainder=actual-row['linearized_energy']))
    p.require(len(rows)==42,'All42 original regions')
    counts={k:sum(x['status']==k for x in rows) for k in ('PASS','ABOVE_UPPER','BELOW_LOWER')};new_failures=[x['region'] for x in rows if x['anchor_legal'] and x['status']!='PASS'];repaired=[x['region'] for x in rows if not x['anchor_legal'] and x['status']=='PASS']
    acceptance=counts['PASS']==42 and all(comparisons[k]['status']!='LOCAL_REGRESSION_STOP' for k in ('vs_unmoved_B1','vs_original_CFM'))
    budget();p.save('metrics_native_v1.json',dict(metrics=metrics,profiles={k:profile(v) for k,v in metrics.items()}))
    result=dict(status='PASS_FINITE_POINT_CPU_REVIEW_LOCAL_GATE_REQUIRES_INDEPENDENT_CONFIRMATION' if acceptance else 'PASS_FINITE_POINT_CPU_REVIEW_CANDIDATE_REGRESSION_STOP',
        source_binding=p.snapshot('assets/audit_e326_single_full42_candidate_v1.py')['binding'],raw_binding=r['raw_binding'],consumed_candidate_binding=consumed,original_worker_exit=exited,
        actual_model_calls=800,full_parameter_coordinates=156042224,original_complete_quality_comparisons=comparisons,all_original_activity_regions=rows,interval_counts=counts,
        initial_anchor_failures=23,remaining_activity_failures=42-counts['PASS'],repaired_anchor_regions=repaired,new_activity_failures=new_failures,independent_amplitude_checks=126,independent_amplitude_max_error=max(x['error'] for x in checks),independent_amplitude_rows=checks,
        frozen_finite_gate_accepted=acceptance,scientific_tolerance=0,baseline_reused=True,source_state_and_objects_restored=True,original_GPU_resources_closed=True,
        original_173_quality_metrics_evaluated=True,new_GPU_calls=0,new_VJPs=0,new_parameter_solutions=0,optimizer_updates=0,committed_model_updates=0,new_candidate_checkpoints=0,training_authorized=False,paper_files_edited=False,
        quality='LOCAL_GATE_PASS_NOT_GENERALIZATION' if acceptance else 'LOCAL_REGRESSION_STOP',CPU_review_seconds=time.monotonic()-start)
    p.require(not torch.cuda.is_initialized(),'No CUDA initialization during CPU review');budget()
    print(json.dumps(dict(status=result['status'],interval_counts=counts,regressions={k:v['regression_count'] for k,v in comparisons.items()},binding=p.save('author_review_v1.json',result))),flush=True)

if __name__=='__main__':main()
