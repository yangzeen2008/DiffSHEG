"""CPU nested-resolution calibration of six full physical group derivatives."""
from pathlib import Path
import importlib.abc,importlib.machinery,importlib.util,json,math,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e302_nested_physical_r2 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live

def main():
    started=time.monotonic();plan=p.load('CPU_review_plan_v1.json');p.require(p.snapshot('assets/audit_e302_nested_physical_r2.py')['binding']==plan['source_binding'],'Frozen higher-order numerical review')
    protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_result_v1.json')
    p.require(o['status']=='COMPLETE_NESTED_QUARTER_LAYER_NUMERICAL_PROBE_NO_COMMIT' and not o['errors'],'All new seven actual parameter points complete')
    c=o['owned_cleanup'];p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Owned native resources closed')
    exit_fact=not_live(r)
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),5600) and len(r['records'])==7 and [x['point'] for x in r['records']]==protocol['point_order'] and all(x['original_source_restored'] for x in r['records']) and r['state_hash_before']==r['state_hash_after']==protocol['derived_encoder_hash'] and r['execution_hash_before']==r['execution_hash_after'] and r['optimizer_updates']==r['committed_model_updates']==0 and not r['optimizer_step_called'],'Exact source states/counts and no learning')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch;import psutil
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU review only');proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);p.require(time.monotonic()-started<180 and peak<2<<30,'Bounded CPU numerical scalar review')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'Bound new native outputs')
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:new={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['old_outputs'],allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['raw_B1'],allow_pickle=False) as z:archived=z['ordinary_B1'].copy()
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    p.require(set(new)==set(protocol['point_order']) and len(new)==7 and len(old)==13 and np.array_equal(new['baseline_B1'],old['baseline_B1']) and np.array_equal(new['baseline_B1'],archived),'Every new point and exact archived baseline')
    group_review=json.loads((ROOT/mats['group_review']).read_bytes());p.require(group_review['status']=='MULTIGROUP_PHYSICAL_DERIVATIVE_CONTRACT_UNRESOLVED' and sum(group_review['passed_group_checks'].values())==32,'Old32/36 scientific status preserved')
    bound={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh physical source leaves');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in bound:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(bound[path]);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Bound native conversion source');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives,_groups,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.experimental_rollout_pair_quality_v1 import profile
    from scipy.spatial.transform import Rotation
    gesture,facegroups=_groups(CANONICAL_SPINE_NECK_141_JOINTS);groups=list(protocol['groups']);gt=torch.from_numpy(bank['gt_normalized'][0,:60][None].astype(np.float64));stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    oldmetrics=json.loads((ROOT/mats['old_metrics']).read_bytes())['metrics'];native={};energies={};parity=[];points=dict(old,**new)
    p.require(len(points)==19,'All old/new distinct actual parameter points')
    for point,v in points.items():
        budget();p.require(v.shape==(1,60,192) and v.dtype==np.float64 and np.isfinite(v).all(),'Every actual complete trajectory')
        metrics=oldmetrics[point] if point in oldmetrics else compute_rollout_objectives(torch.from_numpy(v),gt,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics']
        if point in new:native[point]=metrics
        rr=Rotation.from_rotvec((v[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3);face=v[...,141:]*bank['face_std']+bank['face_mean'];energy={}
        for group in groups:
            if group in gesture:
                a=rr[:,:,gesture[group]];w=Rotation.from_matrix((a[:,:,None].swapaxes(-1,-2)@a[:,None,:]).reshape(-1,3,3)).as_rotvec();e=float(np.square(w).sum(-1).mean());kind='gesture_pairwise_rms_radians'
            else:
                a=face[:,:,facegroups[group]];e=float(np.square(a-a.mean(axis=1,keepdims=True)).mean());kind='face_temporal_std_coefficients'
            original=metrics['full_unit_amplitude']['prediction'][kind][group]**2;p.require(math.isclose(e,original,abs_tol=1e-12,rel_tol=1e-9),'Every independent physical energy matches native full metric');energy[group]=e;parity.append(dict(point=point,group=group,independent=e,native=original,error=abs(e-original)))
        energies[point]=energy
    # Recompute baseline native metrics rather than relying on the archived object.
    baseline=compute_rollout_objectives(torch.from_numpy(new['baseline_B1']),gt,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics'];p.require(baseline==oldmetrics['baseline_B1'],'Every native baseline quality value exact');native['baseline_B1']=baseline
    checks=[];rows=[];quarter_checks=[]
    for item in group_review['full_maps']:
        group=item['group'];p.require(mats['physical_'+group]==item['binding']['path'],'Same complete group gradient map')
        for j,direction in enumerate(item['direction_order']):
            a=item['directional_products'][j];D={}
            for tag,h in [('h',1e-4),('half_h',5e-5),('quarter_h',2.5e-5)]:D[tag]=(energies[f'{direction}_{tag}_plus'][group]-energies[f'{direction}_{tag}_minus'][group])/(2*h)
            for tag in ('h','half_h'):
                original=next(x['numerical'] for x in group_review['physical_directional_derivative_checks'] if (x['group'],x['direction'],x['resolution'])==(group,direction,tag));p.require(math.isclose(D[tag],original,abs_tol=1e-10,rel_tol=1e-8),'All old numerical derivative values retained')
            coarse=math.fsum((4*D['half_h'],-D['h']))/3;fine=math.fsum((4*D['quarter_h'],-D['half_h']))/3;tol=protocol['higher_order_abs']+protocol['higher_order_rel']*abs(a);agreement_tol=protocol['higher_order_abs']+protocol['higher_order_rel']*max(abs(coarse),abs(fine))
            row=dict(group=group,direction=direction,physical_parameter_dot=a,central_derivatives=D,higher_order_coarse=coarse,higher_order_fine=fine,coarse_error=abs(coarse-a),fine_error=abs(fine-a),agreement_error=abs(coarse-fine),parameter_tolerance=tol,agreement_tolerance=agreement_tol);rows.append(row)
            for kind,error,tolerance in [('coarse_parameter',row['coarse_error'],tol),('fine_parameter',row['fine_error'],tol),('higher_order_agreement',row['agreement_error'],agreement_tol)]:checks.append(dict(group=group,direction=direction,kind=kind,error=error,tolerance=tolerance,pass_check=bool(error<=tolerance)))
            quarter_checks.append(dict(group=group,direction=direction,error=abs(D['quarter_h']-a),tolerance=tol,pass_check=bool(abs(D['quarter_h']-a)<=tol)))
    p.require(len(rows)==18 and len(checks)==54 and len(parity)==114 and len(native)==7,'Every six-group/three-direction/new point higher-order check')
    passed=sum(z['pass_check'] for z in checks);p.save('metrics_native_v1.json',dict(metrics=native,profiles={k:profile(v) for k,v in native.items()},all19_independent_group_energies=energies))
    budget();p.require(not torch.cuda.is_initialized(),'No CPU CUDA initialization')
    result=dict(status='PASS_NESTED_SIX_GROUP_HIGHER_ORDER_DIAGNOSTICS_ONLY' if passed==54 else 'NESTED_HIGHER_ORDER_PHYSICAL_DERIVATIVE_UNRESOLVED',source_binding=plan['source_binding'],plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],raw_binding=r['raw_binding'],original_worker_exit=exit_fact,baseline_full_raw_and_metrics_exact=True,original_group_review_binding=p.snapshot(mats['group_review'])['binding'],old32_of36_status_preserved=True,old_four_quality_scale_failures_preserved=True,independent_group_energy_parity=parity,higher_order_rows=rows,higher_order_checks=checks,passed_higher_order_checks=passed,total_higher_order_checks=54,new_quarter_central_checks=quarter_checks,passed_quarter_checks=sum(z['pass_check'] for z in quarter_checks),new_actual_model_calls=5600,actual_new_points=7,new_parameter_VJPs=0,new_candidates_created=False,existing_projection_plan_consumed=False,optimizer_updates=0,committed_model_updates=0,cumulative_prior_actual_updates=6,shared_numerical_points_NOT_independent_samples=True,strict_derivative_error_bound_available=False,all_parameter_direction_or_unseen_generalization_claim=False,training_admitted=False,quality='NOT_EVALUATED',independent_researcher=False,CPU_seconds=time.monotonic()-started,peak_CPU_RSS_bytes=peak)
    print(json.dumps(dict(status=result['status'],passed=passed,quarter_passed=result['passed_quarter_checks'],failed=[z for z in checks if not z['pass_check']],binding=p.save('author_review_v1.json',result))))

if __name__=='__main__':main()
