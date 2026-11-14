"""Joint-level pose attribution on the completed R/A/K/P case; no new motion.

Exactly one already-opened development label, after a bound plan. No oracle
optimization, pose directions, teacher selection, full producer or model calls.
"""
import io
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
PILOT=ROOT/'logs/c010_bounded_temporal_backtracking_CPU_20261031'
OUT=ROOT/'logs/c010_saved_pose_reference_cost_CPU_20261031'


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive saved-pose attribution'
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    from utils.c010_es_bound_inputs import checked_bytes,DATA
    start=time.monotonic()
    def budget():assert time.monotonic()-start<60 and psutil.Process().memory_info().rss<512<<20
    gen,sources,headers,names,stats,mean,std,fk,C=context()
    case=gen['cases'][0];identity=case['identity'];source=sources[identity['clip']]
    kg=read(FINITE/'generation_result_v1.json')['cases'][0]
    pg=read(PILOT/'result_v1.json');quality=read(PILOT/'quality_readout_v1.json')
    assert kg['identity']==pg['identity']==quality['identity']==identity
    assert quality['status']=='SINGLE_CASE_JOINT_COST_STOP'
    row=next(r for r in read(RUN/'enabled_protocol_v1.json')['data']['development'] if r['clip']==identity['clip'])
    labels=[b for b in row['label_bindings_copied_from_manifest'] if b['identity']==identity]
    assert len(labels)==1;label_binding=labels[0]
    paths=[Path(__file__),RUN/'enabled_protocol_v1.json',RUN/'actual_run/generation_result_v1.json',
        RUN/'actual_run/case_00_metrics_v1.json',FINITE/'generation_result_v1.json',FINITE/'case_00_metrics_v1.json',
        PILOT/'result_v1.json',PILOT/'case_00_metrics_v1.json',PILOT/'quality_readout_v1.json',
        PILOT/'final_handoff_v1.json',ROOT/'utils/rollout_objectives.py',ROOT/'assets/localize_c010_reported_motion_v1.py']
    inputs=[binding(p) for p in paths]+list(stats.values())+[case['arrays_binding'],kg['output'],pg['output']]
    for b in inputs:budget();verified(b)
    OUT.mkdir()
    save('plan_v1.json',dict(status='SAVED_R_A_K_P_JOINT_POSE_REFERENCE_ATTRIBUTION',identity=identity,
        inputs=inputs,label_bindings=[label_binding],label_role='same previously-opened development label, diagnostic only',
        tracks=['R','A','K','P'],joints='both Shoulder/Arm/Arm1/Hand, all8; no selection',
        metrics='local SO3 squared geodesic pose errors, full60/interior57/seam3; eight-joint mean equals original combined-arm MSE',
        decomposition='A-to-K and K-to-P joint deltas divided by8; exact combined-MSE sum',
        reference_readout='actual source-FK world hand orientation and position to GT; plus fixed-reference-parent virtual GT-arm hand pose',
        no_causal_factor_intervention=True,no_new_candidate=True,no_label_based_output_adjustment=True,
        no_pose_gradient_or_direction_export=True,no_oracle_solve=True,no_full_rescore=True,
        CPU_seconds=60,RSS_bytes=512<<20,output_bytes=4<<20,new_models=0,AD=0,updates=0,labels_max=1,queued_actions=[]))
    raw=checked_bytes(label_binding,root=DATA/'scoring',cap=1<<20,check_budget=budget)
    label=json.loads(raw);assert label['identity']==identity and label['origin']=='prospective_capture'
    assert label['source']['nodes']==source['nodes'] and label['source']['joint_nodes']==source['joint_nodes']
    lm=np.asarray(label['statistics']['aa_mean'],dtype=np.float64)
    ls=np.maximum(np.asarray(label['statistics']['aa_std'],dtype=np.float64),.01)
    assert np.array_equal(lm,mean) and np.array_equal(ls,std)
    target=np.asarray(label['target'],dtype=np.float64);assert target.shape==(60,192)
    with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:
        arrays=dict(R=z['reference_committed'][0],A=z['composite_committed'][0])
    for name,b in [('K',kg['output']),('P',pg['output'])]:
        with np.load(io.BytesIO(verified(b)),allow_pickle=False) as z:arrays[name]=z['repaired_committed' if name=='K' else 'offline_committed']
    physical=lambda x:(x[:,:141].astype(np.float64)*ls+lm).reshape(60,47,3)
    gt=physical(target);gtrot=Rotation.from_rotvec(gt.reshape(-1,3))
    gl,gw,gp=fk(gt,source)
    old=read(RUN/'actual_run/case_00_metrics_v1.json')['tracks']
    saved=dict(R=old['reference'],A=old['composite'],K=read(FINITE/'case_00_metrics_v1.json')['metrics'],
               P=read(PILOT/'case_00_metrics_v1.json')['metrics'])
    assert len({m['target_sha256'] for m in saved.values()})==1
    masks=dict(full=np.ones(60,dtype=bool),seam=np.isin(np.arange(60),[30,40,50]),interior=~np.isin(np.arange(60),[30,40,50]))
    ids={s:[names.index(s+n) for n in ('Shoulder','Arm','Arm1','Hand')] for s in ('L','R')}
    rl,rw,rp=fk(physical(arrays['R']),source);virtual=[]
    for side,joints in ids.items():
        nodes=[source['joint_nodes'][j] for j in joints]
        rotation=rw[:,source['nodes'][nodes[0]]['parent']].copy();point=rp[:,nodes[0]].copy()
        for j,node in enumerate(nodes):
            if j:
                offset=C@np.asarray(source['nodes'][node]['offset'])/100
                point+=np.einsum('tij,j->ti',rotation,offset)
            rotation=rotation@(C@gl[:,node]@C.T)
        orientation=Rotation.from_matrix(rw[:,nodes[-1]].swapaxes(-1,-2)@rotation).magnitude()
        distance=np.linalg.norm(point-rp[:,nodes[-1]],axis=-1)*100
        virtual.append(dict(side=side,meaning='GT arm locals under fixed R parent versus R hand; not a candidate',
            hand_orientation_RMS_degrees=float(np.rad2deg(np.sqrt(np.mean(orientation**2)))),
            hand_position_RMS_cm=float(np.sqrt(np.mean(distance**2)))))
    allids=ids['L']+ids['R'];errors={};joint_rows=[];geometry=[];checks=[]
    for track,array in arrays.items():
        budget();aa=physical(array);rot=Rotation.from_rotvec(aa.reshape(-1,3))
        rel=gtrot.inv()*rot;angle=rel.magnitude().reshape(60,47)
        q=rel.as_quat().reshape(60,47,4)
        explicit=2*np.arctan2(np.linalg.norm(q[:,:,:3],axis=-1),np.abs(q[:,:,3]))
        assert np.max(np.abs(angle-explicit))<1e-12
        e=angle**2;errors[track]=e
        for side,joints in ids.items():
            name='left_arm' if side=='L' else 'right_arm'
            for region,mask in masks.items():
                value=float(np.mean(e[mask][:,joints]));expected=saved[track]['native173']['component_mse/gesture_pose/'+region+'/'+name]
                assert math.isclose(value,expected,rel_tol=1e-10,abs_tol=1e-12)
                checks.append(dict(track=track,side=side,region=region,absolute_error=abs(value-expected)))
                for joint in joints:
                    joint_rows.append(dict(track=track,side=side,joint=names[joint],region=region,
                        MSE=float(np.mean(e[mask,joint])),combined_MSE_contribution=float(np.mean(e[mask,joint]))/8))
        local,world,pos=fk(aa,source)
        for side,joints in ids.items():
            hand=source['joint_nodes'][joints[-1]]
            ori=Rotation.from_matrix(gw[:,hand].swapaxes(-1,-2)@world[:,hand]).magnitude()
            pe=np.linalg.norm(pos[:,hand]-gp[:,hand],axis=-1)*100
            geometry.append(dict(track=track,side=side,world_hand_orientation_GT_RMS_degrees=float(np.rad2deg(np.sqrt(np.mean(ori**2)))),
                world_hand_position_GT_RMS_cm=float(np.sqrt(np.mean(pe**2)))))
    transitions=[]
    for before,after in [('R','A'),('A','K'),('K','P'),('R','P')]:
        for region,mask in masks.items():
            total=float(np.mean(errors[after][mask][:,allids])-np.mean(errors[before][mask][:,allids]))
            contributions=[]
            for joint in allids:
                delta=(errors[after]-errors[before])[:,joint]
                value=float(np.mean(delta[mask]))/8;contributions.append(value)
                transitions.append(dict(before=before,after=after,region=region,joint=names[joint],
                    combined_MSE_delta_contribution=value,positive_frame_count=int(np.sum(delta[mask]>0)),frame_count=int(mask.sum()),
                    whole_transition_combined_MSE_delta=total))
            assert math.isclose(math.fsum(contributions),total,rel_tol=1e-10,abs_tol=1e-12)
    full={t:dict(combined_arm_pose_MSE=float(np.mean(e[:,allids])),combined_arm_pose_RMS=float(np.sqrt(np.mean(e[:,allids])))) for t,e in errors.items()}
    target_cost=.95**2*full['R']['combined_arm_pose_MSE']
    gap=full['P']['combined_arm_pose_MSE']-target_cost
    for b in inputs:budget();verified(b)
    assert 'torch' not in sys.modules and len(checks)==24 and len(joint_rows)==96
    result=dict(status='SAVED_FINITE_POSE_REFERENCE_ATTRIBUTION_COMPLETE',identity=identity,combined_pose=full,
        original_five_percent_R_MSE_threshold=target_cost,P_excess_MSE_over_threshold=gap,
        joint_pose=joint_rows,transitions=transitions,world_hand_reference_errors=geometry,
        virtual_GT_arm_under_R_parent_reference_errors=virtual,
        original_pose_scalar_checks=checks,quaternion_log_readback=True,labels_read=1,
        label_payload_digest=label_binding['sha256'],new_models=0,AD=0,model_parameter_updates=0,
        new_candidates=0,full_producer_calls=0,CPU_seconds=time.monotonic()-start,queued_actions=[])
    save('result_v1.json',result)
    print(json.dumps(dict(status=result['status'],pose=full,remaining_MSE_gap=gap,
        A_to_K=[r for r in transitions if r['before']=='A' and r['region']=='full'],
        K_to_P=[r for r in transitions if r['before']=='K' and r['region']=='full'],geometry=geometry,virtual=virtual),ensure_ascii=False))


if __name__=='__main__':main()
