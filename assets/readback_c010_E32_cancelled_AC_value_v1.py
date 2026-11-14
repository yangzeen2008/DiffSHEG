"""Independent saved-value arithmetic and SciPy jerk check; no Torch or labels."""
import ast
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    start=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    out=ROOT/'logs/c010_E32_cancelled_AC_value_CPU_20261026'
    read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
    p=read(out/'frozen_plan_v1.json');r=read(out/'local_value_result_v1.json');evaluations=read(out/'virtual_metric_evaluations_v1.json')['metrics']
    for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Frozen sources before readback')
    require(file_binding(r['direction_binding']['path'])==r['direction_binding'],'Bound direction')
    h=p['points'][1];checks=0;max_error=0.
    def equal(a,b,atol=1e-12):
        nonlocal checks,max_error
        checks+=1;err=abs(a-b);max_error=max(max_error,err)
        require(err<=atol+1e-11*abs(b),'Independent saved arithmetic')
    domains=('native173','segment_errors','world_hand_errors')
    names=['anchor','plus_h','minus_h','plus_half','minus_half']
    cost=[{d+'/'+k:float(v) for d in domains for k,v in evaluations[n][d].items()} for n in names]
    def primary(m):
        v={}
        for side in ['left_arm','right_arm']:
            key='gesture_jerk/interior/'+side;v[key]=math.sqrt(m['self_motion'][key]['prediction_energy'])
            key='amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+side;v[key]=m['native173'][key]
        v['combined_arm_pose_RMS']=math.sqrt(math.fsum(m['native173']['component_mse/gesture_pose/full/'+a] for a in ['left_arm','right_arm'])/2)
        return v
    core=[primary(evaluations[n]) for n in names]
    for row,maps in [(x,cost) for x in r['costs']]+[(x,core) for x in r['core']]:
        v=[m[row['metric']] for m in maps]
        equal(math.fsum([v[1],-v[2]])/(2*h),row['central_h'])
        equal(math.fsum([v[3],-v[4]])/h,row['central_half_h'])
        equal(math.fsum([v[1],-v[0]]),row['positive_h_change'])
        equal(math.fsum([v[3],-v[0]]),row['positive_half_h_change'])
    with np.load(p['capture_binding']['path'],allow_pickle=False) as f:x=f['candidate_committed'][0].astype(np.float64)
    with np.load(r['direction_binding']['path'],allow_pickle=False) as f:u=f['unit_direction'];restoration=f['restoration_direction']
    arm=p['arm_coordinates'];other=[i for i in range(192) if i not in arm]
    require(not np.any(u[:,other]),'All non-arm coordinates protected')
    equal(math.sqrt(math.fsum(float(a)*float(a) for a in u[:,arm].ravel())/(60*24)),1.)
    # Rebuild the frozen direction from the real stage response, without labels.
    with np.load(p['derived_binding']['path'],allow_pickle=False) as f:
        for w,(a,b) in enumerate([(0,30),(30,40),(40,50),(50,60)]):
            response=f[f'w{w}_response'].sum(axis=0);expected=-(response-response.mean(axis=0,keepdims=True))
            require(np.array_equal(restoration[a:b,arm],expected),'Exact predeclared restoration direction')
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    source=ROOT/'assets/analyze_v5_physical_motion_spectrum.py'
    functions=[n for n in ast.parse(source.read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name in ['axis_angle_rotations','velocity']]
    require(len(functions)==2,'Original SciPy physical helpers')
    ns=dict(np=np,Rotation=Rotation,math=math)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(source),'exec'),ns)
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    joint_names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    ids={side:[j for j,name in enumerate(joint_names) if 3*j in arm and name.startswith(prefix)] for side,prefix in [('left_arm','L'),('right_arm','R')]}
    ends=np.arange(3,60);seam=np.array([any(t-3<s<=t for s in [30,40,50]) for t in ends])
    masks=dict(full=np.ones(57,dtype=bool),interior=~seam,seam=seam)
    scipy_values={};physical_errors=[]
    for name,alpha in zip(names,p['points']):
        point=x+alpha*u;rot=ns['axis_angle_rotations'](point[:,:141],mean,std)
        jerk=np.diff(ns['velocity'](rot)*math.pi/180*15,n=2,axis=0)*15**2
        scipy_values[name]={}
        for side,joints in ids.items():
            for region,mask in masks.items():
                key='gesture_jerk/'+region+'/'+side
                energy=float(np.mean(np.sum(jerk[mask][:,joints]**2,axis=-1)))
                expected=evaluations[name]['self_motion'][key]['prediction_energy'];error=abs(energy-expected)
                require(error<1e-7+1e-9*abs(expected),'Independent SciPy versus original Torch jerk')
                physical_errors.append(error);scipy_values[name][key]=math.sqrt(energy)
    jerk_rows=[]
    for key in scipy_values['anchor']:
        a=scipy_values['anchor'][key];ph=scipy_values['plus_h'][key];mh=scipy_values['minus_h'][key]
        pp=scipy_values['plus_half'][key];mm=scipy_values['minus_half'][key]
        fine=(pp-mm)/h;coarse=(ph-mh)/(2*h)
        original_fine=(math.sqrt(evaluations['plus_half']['self_motion'][key]['prediction_energy'])-math.sqrt(evaluations['minus_half']['self_motion'][key]['prediction_energy']))/h
        require(abs(fine-original_fine)<p['FD_atol']+p['FD_rtol']*max(abs(fine),abs(original_fine)),'Independent jerk slope')
        jerk_rows.append(dict(metric=key,anchor=a,coarse_slope=coarse,fine_slope=fine,positive_h_change=ph-a,
            positive_half_h_change=pp-a,sign='increase' if fine>0 and ph>a and pp>a else 'decrease' if fine<0 and ph<a and pp<a else 'unresolved'))
    increases=[x for x in r['costs'] if x['sign']=='increase']
    require('torch' not in sys.modules and not any(k.split('.')[0] in ['models','trainers'] for k in sys.modules),'No framework/model in readback')
    for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Inputs retained')
    require(time.monotonic()-start<90,'Scalar/geometry reader90s cap')
    result=dict(status='SAVED_E32_RESTORATION_LOCAL_TRADEOFF_READBACK_PASS',arithmetic_checks=checks,
        maximum_arithmetic_difference=max_error,physical_energy_checks=len(physical_errors),maximum_physical_energy_absolute_difference=max(physical_errors),
        own_jerk_RMS_directions=jerk_rows,explicit_seam_cost_increases=sum('/seam/' in x['metric'] for x in increases),
        other_scope_cost_increases=sum('/seam/' not in x['metric'] for x in increases),
        native_amplitude_cost_increases=[x for x in increases if 'native173/amplitude_absolute_error/' in x['metric']],
        CPU_seconds=time.monotonic()-start,new_model_calls=0,new_sampling=0,model_AD=0,endpoint_math_AD=0,updates=0,label_payload_reads=0,
        inference_or_parameter_realizability='NOT_ESTABLISHED',no_quality_admission=True,queued_actions=[],
        bindings=[file_binding(out/n) for n in ['frozen_plan_v1.json','local_value_result_v1.json','virtual_metric_evaluations_v1.json','direction_v1.npz']]+[file_binding(Path(__file__))])
    bounded_json(out/'independent_readback_v1.json',result)
    print(json.dumps({k:result[k] for k in ['status','arithmetic_checks','physical_energy_checks','maximum_physical_energy_absolute_difference','own_jerk_RMS_directions','CPU_seconds']},ensure_ascii=False))


if __name__=='__main__':main()
