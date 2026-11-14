# -*- coding: utf-8 -*-
"""Freeze and review actual parameter finite differences against archived maps."""
from pathlib import Path
import ast,importlib.abc,importlib.machinery,importlib.util,json,math,os,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e312_parameter_direction_v1 as p
SOURCE='assets/audit_e312_parameter_direction_v1.py'
COMPLETE='COMPLETE_PARAMETER_DIRECTION_FOUR_POINTS_NO_COMMIT'
def validate_raw_point(raw,point,np):
    y=raw[point+'_committed'];p.require(y.shape==(1,60,192) and y.dtype==np.float64 and np.isfinite(y).all(),'Original full60 trajectory')
    windows=[raw[point+'_window_'+str(i)] for i in range(4)]
    for i,v in enumerate(windows):
        prefix=raw[point+'_prefix_'+str(i)];mask=raw[point+'_mask_'+str(i)]
        p.require(v.shape==prefix.shape==mask.shape==(1,34,192) and v.dtype==np.float64
            and prefix.dtype==(np.float32 if i==0 else np.float64) and mask.dtype==np.bool_
            and np.isfinite(v).all() and np.isfinite(prefix).all(),'Original window and mixed initial-prefix dtype contract')
        expected=np.zeros_like(prefix);expectedmask=np.zeros_like(mask)
        if i:expected[:,:20]=windows[i-1][:,10:30];expectedmask[:,:20]=True
        p.require(np.array_equal(prefix,expected) and np.array_equal(mask,expectedmask)
            and np.array_equal(v[mask],prefix[mask]),'Original full generated-prefix identity')
    p.require(np.array_equal(y,np.concatenate([windows[0][:,:30]]+[v[:,20:30] for v in windows[1:]],axis=1)),'Original committed stitching')
    return y
def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'CPU plan fixed before GPU execution')
    for r in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:r[k] for k in ('binding','identity')})
    source=(ROOT/p.SOURCE).read_text(encoding='utf8');tree=ast.parse(source)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
    p.require(not any(isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','grad','Adam','SGD','add_') for n in calls),'No new parameter VJP or optimizer update')
    substitutions=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='_reparametrize_module']
    p.require(len(substitutions)==1 and {k.arg:ast.literal_eval(k.value) for k in substitutions[0].keywords}==dict(tie_weights=True,strict=True),'Original strict parameter substitution')
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    jobcalls=[n for n in ast.walk(functions['run']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='create_owned_job']
    p.require(len(jobcalls)==1 and 'cleanup_original' in source and "torch.no_grad()" in source,'Single original owned Job and inference-only points')
    previous=(ROOT/'assets/probe_e311_single_region_cost_v1.py').read_text(encoding='utf8')
    expected=previous[previous.index('def run():'):previous.index('def worker():')]
    expected=expected.replace('ONE_REGION_TWO_REAL_PARAMETER_PATHS_TOTAL_1200_SECONDS','ONE_REGION_ONE_DIRECTION_FOUR_PARAMETER_PROBES_TOTAL_1200_SECONDS').replace('Direct user20min one-region cost authorization','Direct user20min four-point parameter numerical authorization')
    expected=expected.replace('collector_field_calls=3200,maximum_finite_field_calls=0','collector_field_calls=0,maximum_finite_field_calls=3200').replace('COMPLETE_ONE_REGION_TWO_PATH_PARAMETER_COST_ZERO_UPDATE',COMPLETE).replace('FAIL_ONE_REGION_TWO_PATH_PARAMETER_COST_ZERO_UPDATE','FAIL_PARAMETER_DIRECTION_FOUR_POINTS_NO_COMMIT')
    p.require(source[source.index('def run():'):source.index('def worker():')]==expected,'Original successful owner deadline/STOP/close implementation preserved')
    forward="result=run_stage0_rollout(sampler,ActualFloat64Field(model),features,"
    p.require(forward in source and "shape=(1,34,192),branch='cold_start',mode='normal'" in source
        and "(anchor[n]+spec['epsilon']*direction[n]).to(opt.device)" in source
        and "digest(anchor)==protocol['temporary_anchor_hash']" in source,'Real four-window source and exactly anchored signed points')
    os.environ['OPENBLAS_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    materials={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/materials['prior_raw'],allow_pickle=False) as f:raw={k:f[k].copy() for k in f.files}
    a=validate_raw_point(raw,'complete_condition_ordinary',np);b=validate_raw_point(raw,'complete_condition_checkpoint',np)
    p.require(np.array_equal(a,b),'Actual saved source normal/checkpoint anchor identity')
    compile((ROOT/SOURCE).read_bytes(),SOURCE,'exec')
    plan=dict(status='FROZEN_ONE_REGION_PARAMETER_NUMERICAL_REVIEW',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        CPU_seconds=180,CPU_RSS_bytes=2<<30,total_original_case_seconds=1200,shared_QPC_schema='development_sampling_owned_qpc_clock_e279_1200_v1',
        CPU_requires_fresh_process=True,CPU_requires_closed_successful_GPU=True,
        expected_raw_arrays=52,expected_new_points=4,expected_parameter_VJPs=0,expected_checks=3,
        native_independent_energy_abs=1e-12,native_independent_energy_rel=1e-9,
        derivative_abs=1e-7,derivative_rel=1e-4,new_updates=0,no_adaptive_numerical_step=True)
    binding=p.save('CPU_review_plan_v1.json',plan)
    p.save('prepared_review_v1.json',dict(status='PASS_PREPARED_FOUR_POINT_PARAMETER_NUMERICAL_PROBE',CPU_plan_binding=binding,
        original_owner_preserved=True,strict_original_reparameterization=True,no_optimizer_or_VJP=True,
        archived_actual_forward_schema_checks=8,initial_prefix_float32_preserved=True,
        new_actual_model_calls=0,new_parameter_points=0,execution_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_FOUR_POINT_PARAMETER_NUMERICAL_PROBE',binding=binding)))

def main():
    p.common.framework_free()
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    pipeline=p.load('pipeline_deadline_v1.json');clock=qpc.clock_module().NativeQPC()
    def total_budget():p.require(qpc.require_domain(pipeline['descriptor'],clock.sample())<pipeline['descriptor']['owner_deadline_tick'],'Same original whole20min deadline')
    total_budget();start=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json')
    p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'] and p.snapshot(p.NS+'/protocol_v1.json')['binding']==plan['protocol_binding'],'Frozen reviewer and complete protocol')
    o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');cleanup=o['owned_cleanup']
    p.require(o['status']==w['status']==COMPLETE and not o['errors'] and cleanup['job_empty'] and cleanup['job_close']['closed']
        and not cleanup['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Successful original GPU exit and resource closure')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(w)
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')},total_budget)
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),3200) and [x['point'] for x in w['records']]==protocol['point_order']
        and w['actual_parameter_VJPs']==0 and w['optimizer_updates']==w['model_parameter_updates']==w['new_parameter_solutions']==0
        and w['source_state_before']==w['source_state_after']==protocol['derived_encoder_hash'] and w['execution_before']==w['execution_after']
        and all(x['source_restored'] and x['original_objects_restored'] for x in w['records']),'Every exact point/call and original source/objects/RNG restoration')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    pairing=json.loads((ROOT/mats['pairing_review']).read_bytes());prior=json.loads((ROOT/mats['prior_review']).read_bytes())
    p.require(pairing['direction_binding']==protocol['direction_binding'] and pairing['anchor_hash']==protocol['temporary_anchor_hash']==prior['temporary_anchor_hash'],'Exact full direction and archived gradient anchor')
    p.require(p.snapshot(w['raw_binding']['path'],total_budget)['binding']==w['raw_binding'],'All original actual output bytes')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        total_budget();peak=max(peak,process.memory_info().rss)
        p.require(time.monotonic()-start<180 and peak<2<<30 and not torch.cuda.is_initialized(),'CPU180sec/2GiB, no CUDA initialization')
    bound={r['binding']['path']:r for r in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh native physical source leaves')
        m=types.ModuleType(package);m.__path__=[];m.__package__=package;m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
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
            p.require(name in leaves and target is None,'Bound original physical conversion');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from assets.individual_activity_intervals_e310_v1 import individual_activity_energies
    from utils.rollout_objectives import _groups,CANONICAL_SPINE_NECK_141_JOINTS
    with np.load(ROOT/mats['bank'],allow_pickle=False) as f:bank={k:f[k].copy() for k in f.files}
    with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as f:raw={k:f[k].copy() for k in f.files}
    suffix=['committed']+[kind+'_'+str(i) for i in range(4) for kind in ('window','prefix','mask')]
    p.require(set(raw)=={point+'_'+s for point in protocol['point_order'] for s in suffix},'All52 actual original raw arrays')
    with np.load(ROOT/mats['prior_raw'],allow_pickle=False) as f:anchor=f['complete_condition_ordinary_committed'].copy()
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as f:p.require(np.array_equal(anchor,f['six_full_group_proposed_point']),'Exact archived finite/real gradient anchor output')
    points={'archived_anchor':anchor};schema_checks=0
    for point in protocol['point_order']:
        budget();points[point]=validate_raw_point(raw,point,np);schema_checks+=4
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    gestures,_=_groups(CANONICAL_SPINE_NECK_141_JOINTS);energy={};parity=[]
    for point,v in points.items():
        budget()
        with torch.no_grad():native=float(individual_activity_energies(torch.from_numpy(v),stats)[protocol['selected_region']])
        aa=(v[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(1,60,47,3)[:,:,gestures['left_fingers']]
        rot=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(1,60,len(gestures['left_fingers']),3,3)
        logs=Rotation.from_matrix((rot[:,:,None].swapaxes(-1,-2)@rot[:,None,:]).reshape(-1,3,3)).as_rotvec();independent=float(np.square(logs).sum(-1).mean())
        p.require(math.isclose(native,independent,abs_tol=1e-12,rel_tol=1e-9),'Native original physical energy and independent SciPy identity')
        energy[point]=independent;parity.append(dict(point=point,native=native,independent=independent,error=abs(native-independent)))
    exact=pairing['bank_parameter_directional_product'];D={tag:(energy['joint_Adam_'+tag+'_plus']-energy['joint_Adam_'+tag+'_minus'])/(2*h) for tag,h in [('h',1e-4),('half_h',5e-5)]}
    tol=1e-7+1e-4*abs(exact);checks=[dict(kind=tag+'_vs_parameter',numeric=value,parameter_dot=exact,error=abs(value-exact),tolerance=tol,passed=abs(value-exact)<=tol) for tag,value in D.items()]
    mutualtol=1e-7+1e-4*max(map(abs,D.values()));checks.append(dict(kind='two_resolution_agreement',error=abs(D['h']-D['half_h']),tolerance=mutualtol,passed=abs(D['h']-D['half_h'])<=mutualtol))
    passed=sum(x['passed'] for x in checks);budget();end=clock.sample();whole=(qpc.require_domain(pipeline['descriptor'],end)-pipeline['descriptor']['owner_start_tick'])/end['frequency_hz']
    report=dict(status='PASS_ONE_REGION_ONE_DIRECTION_PARAMETER_NUMERICAL_DIAGNOSTICS_ONLY' if passed==3 else 'ONE_REGION_PARAMETER_NUMERICAL_DERIVATIVE_UNRESOLVED',
        source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=plan['protocol_binding'],raw_binding=w['raw_binding'],selected_region=protocol['selected_region'],
        parameter_direction='joint_Adam',parameter_anchor_hash=protocol['temporary_anchor_hash'],parameter_directional_product=exact,
        central_derivatives=D,numerical_checks=checks,passed_checks=passed,total_checks=3,independent_energy_parity=parity,raw_history_schema_checks=schema_checks,
        new_actual_parameter_points=4,new_field_calls_per_network=3200,new_parameter_VJPs=0,new_solutions=0,new_updates=0,
        original_source_state_and_objects_restored=True,native_resources_closed=True,native_worker_exit=exit_fact,actual_point_costs=w['records'],
        actual_GPU_parent_seconds=o['outer_elapsed_seconds'],actual_whole_case_seconds=whole,CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,
        GPU_peak_allocated_bytes=w['CUDA_peak_allocated_bytes'],parent_peak_RSS_bytes=o['peak_tree_RSS_bytes'],
        only_one_parameter_direction_and_one_region=True,strict_derivative_error_bound_available=False,all42_parameter_maps_completed=False,
        old_quality_STOP_retained=True,quality='NOT_EVALUATED',training_admitted=False,independent_review=False)
    total_budget();print(json.dumps(dict(status=report['status'],passed=passed,binding=p.save('author_review_v1.json',report))))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
    else:print('DESCRIBE_ONLY_FOUR_POINT_PARAMETER_NUMERICAL_REVIEW')
