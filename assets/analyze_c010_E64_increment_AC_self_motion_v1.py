"""GT-free local self-motion readout of the newly learned E32-to64 AC.

Two fixed symmetric numerical resolutions, no gain search or model candidate.
This does not repeat the old E32 -AC(parent-response) restoration experiment.
Only the new learned direct term and actual context response are inspected.
"""
import ast
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
RUN=ROOT/'logs/c010_E64_shadow_observation_single_20261026T201329Z'
ACCOUNT=ROOT/'logs/c010_E64_shadow_difference_accounting_CPU_20261027'
QUALITY=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT=ROOT/'logs/c010_E64_new_learning_AC_self_motion_CPU_20261027'
H=1e-5


def read(p):
    path=Path(p);require(path.stat().st_size<8<<20,'Bounded saved metadata only')
    return json.loads(path.read_text('utf8'))


def main():
    require(not OUT.exists(),'Exclusive new learned-AC local readout');start=time.monotonic()
    p=read(RUN/'enabled_protocol_v1.json');g=read(RUN/'actual_run/generation_result_v1.json')
    account=read(ACCOUNT/'result_v1.json');checked=read(ACCOUNT/'scalar_readback_v1.json')
    require(g['failure'] is None and g['arrays_equal_to_original']==34 and g['same_hidden_checks']==800
        and account['identity']==p['case']['identity'] and checked['scalar_checks']==7240,
        'Actual new64 bridge and accepted saved-path account')
    spectrum=ROOT/'assets/analyze_v5_physical_motion_spectrum.py'
    sign_source=ROOT/'assets/analyze_c010_E32_cancelled_AC_value_v1.py'
    stats=read(QUALITY/'enabled_protocol_v1.json')['stats']
    paths=[Path(__file__),RUN/'enabled_protocol_v1.json',RUN/'actual_run/completion_v1.json',
        RUN/'actual_run/generation_result_v1.json',RUN/'actual_run/capture/capture_arrays_v1.npz',
        ACCOUNT/'result_v1.json',ACCOUNT/'scalar_readback_v1.json',ACCOUNT/'derived_difference_accounting_v1.npz',
        QUALITY/'actual_run/metrics_v1.json',spectrum,sign_source,ROOT/'datasets/beat_bvh_layout.py']
    bindings=[file_binding(x) for x in paths]+list(stats.values())
    for b in bindings:require(file_binding(b['path'])==b,'Freeze original numerical inputs')
    OUT.mkdir(exist_ok=False)
    plan=dict(status='NEW_LEARNED_INCREMENT_AND_CONTEXT_AC_SELF_MOTION_ONLY',identity=p['case']['identity'],
        bindings=bindings,anchor='actual observed E64 committed output',
        directions=['positive AC of learned direct E32-to64 head integral','positive AC of actual head-input plus parent-context integrals'],
        segments=[[0,30],[30,40],[40,50],[50,60]],points=[0,H,-H,H/2,-H/2],
        FD_atol=1e-6,FD_rtol=1e-5,sign_atol=1e-8,sign_metric_rtol=1e-7,
        CPU_seconds=60,RSS_bytes=256<<20,output_bytes=8<<20,
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_GT_or_label_reads=0,
        parameter_direction_realizability='NOT_ESTABLISHED',history_not_replayed=True,
        virtual_motion_or_animation_export=False,gain_selection=False,quality_gate_changed=False,
        amplitude_pose_costs_not_evaluated=True,real_quality_admission=False)
    bounded_json(OUT/'plan_v1.json',plan)
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    def check():require(time.monotonic()-start<60 and psutil.Process().memory_info().rss<256<<20,'CPU60s/256MiB bound')
    tree=ast.parse(spectrum.read_text('utf8'))
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('axis_angle_rotations','velocity')]
    require(len(functions)==2,'Exact original physical rotation and velocity helpers')
    ns=dict(np=np,Rotation=Rotation,math=math)
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(spectrum),'exec'),ns)
    describe=next(n for n in ast.parse(sign_source.read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='describe')
    signs=dict(H=H);exec(compile(ast.fix_missing_locations(ast.Module(body=[describe],type_ignores=[])),str(sign_source),'exec'),signs)
    with np.load(RUN/'actual_run/capture/capture_arrays_v1.npz',allow_pickle=False) as z:x=z['candidate_committed'][0].astype(np.float64)
    mean=np.load(stats['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(stats['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    layout=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    names=ast.literal_eval(next(n.value for n in layout.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    arm=p['arm_coordinates'];groups={side:[j for j,name in enumerate(names) if 3*j in arm and name.startswith(prefix)]
        for side,prefix in [('left_arm','L'),('right_arm','R')]}
    seam=np.array([any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    masks=dict(full=np.ones(57,dtype=bool),interior=~seam,seam=seam)
    def evaluate(point,independent=False):
        check()
        if independent:
            # Equivalent relative rotation via quaternion composition, rather
            # than the original matrix-product implementation.
            aa=(point[:,:141]*std+mean).reshape(60,47,3)
            left=Rotation.from_rotvec(aa[:-1].reshape(-1,3));right=Rotation.from_rotvec(aa[1:].reshape(-1,3))
            velocity=(left.inv()*right).as_rotvec().reshape(59,47,3)*15
        else:
            matrices=ns['axis_angle_rotations'](point[:,:141],mean,std)
            velocity=ns['velocity'](matrices)*math.pi/180*15
        jerk=np.diff(velocity,n=2,axis=0)*15**2
        return {'gesture_jerk/'+region+'/'+side:math.sqrt(float(np.mean(np.sum(jerk[mask][:,ids]**2,axis=-1))))
            for side,ids in groups.items() for region,mask in masks.items()}
    anchor=evaluate(x);independent_anchor=evaluate(x,True)
    old=read(QUALITY/'actual_run/metrics_v1.json')['recipes']['E'][0]
    require({k:old[k] for k in p['case']['identity']}==p['case']['identity'],'Original exact case identity')
    parity=[]
    for name,value in anchor.items():
        expected=math.sqrt(old['candidate']['self_motion'][name]['prediction_energy'])
        error=abs(value-expected);require(error<1e-7+1e-9*abs(expected),'Original saved self-motion parity')
        require(abs(value-independent_anchor[name])<1e-9,'Independent quaternion/matrix anchor parity')
        parity.append(error)
    derived={};results={};independent_checks=[]
    with np.load(ACCOUNT/'derived_difference_accounting_v1.npz',allow_pickle=False) as z:
        for direction,keylist in [('learned_direct_AC',['learned']),('actual_context_AC',['head_response','parent_response'])]:
            v=np.zeros((60,192),dtype=np.float64)
            for w,(a,b) in enumerate(plan['segments']):
                delta=sum(z['w'+str(w)+'_'+key].sum(axis=0) for key in keylist)
                v[a:b,arm]=delta-delta.mean(axis=0)
            scale=math.sqrt(float(np.mean(v[:,arm]**2)));require(scale>0,'Nonzero observed fixed direction')
            u=v/scale
            require(not np.any(u[:,[j for j in range(192) if j not in arm]])
                and all(np.max(np.abs(u[a:b,arm].mean(axis=0)))<1e-12 for a,b in plan['segments']),
                'Same per-segment zero-mean24-coordinate direction only')
            evaluations={};secondary={}
            for name,alpha in [('anchor',0.),('plus_h',H),('minus_h',-H),('plus_half',H/2),('minus_half',-H/2)]:
                if alpha==0:values,other=anchor,independent_anchor
                else:values,other=evaluate(x+alpha*u),evaluate(x+alpha*u,True)
                evaluations[name]=values;secondary[name]=other
                for metric,value in values.items():
                    error=abs(value-other[metric]);require(error<1e-9,'Independent quaternion/matrix probe parity')
                    independent_checks.append(error)
            rows=[]
            for metric in anchor:
                def describe(values):return signs['describe'](metric,values['anchor'][metric],values['plus_h'][metric],values['minus_h'][metric],values['plus_half'][metric],values['minus_half'][metric],plan)
                row=describe(evaluations);alternative=describe(secondary)
                require(row['sign']==alternative['sign'],'Same directional classification with independent physical representation')
                rows.append(row)
            results[direction]=dict(raw_direction_RMS=scale,metrics=rows,virtual_metric_evaluations=evaluations,
                positive_direction='as observed, not a restoration sign or selected gain')
            derived[direction+'_unit_vector']=u
    with (OUT/'analysis_directions_v1.npz').open('xb') as f:np.savez_compressed(f,**derived)
    for b in bindings:require(file_binding(b['path'])==b,'Saved originals and old scoring unchanged')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No model, optimizer, autodiff or checkpoint reader')
    check()
    result=dict(status='NEW_LEARNED_AND_CONTEXT_AC_LOCAL_SELF_MOTION_READOUT_NOT_CANDIDATE_QUALITY',
        identity=plan['identity'],directions=results,anchor_original_parity_max_error=max(parity),
        independent_physical_value_checks=len(independent_checks),independent_physical_max_error=max(independent_checks),
        matrix_quaternion_direction_signs_identical=True,amplitude_pose_and_GT_costs='NOT_EVALUATED',
        no_joint_quality_admission=True,no_gain_or_candidate_selected=True,history_not_replayed=True,
        no_new_physics_or_quality_definition=True,new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        automatic_extension=False,queued_actions=[],CPU_seconds=time.monotonic()-start,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(OUT/'plan_v1.json'),file_binding(OUT/'analysis_directions_v1.npz')])
    bounded_json(OUT/'result_v1.json',result)
    print(json.dumps(dict(status=result['status'],directions={name:{r['metric']:r['sign'] for r in data['metrics']} for name,data in results.items()},
        original_parity_error=max(parity),independent_max_error=max(independent_checks),new_models=0,new_updates=0,new_labels=0),ensure_ascii=False))


if __name__=='__main__':main()
