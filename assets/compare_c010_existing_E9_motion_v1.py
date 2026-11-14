# -*- coding: utf-8 -*-
"""CPU comparison of one frozen exposed source; consume existing outputs only."""
from pathlib import Path
import hashlib,json,runpy,sys,time
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_existing_E9_motion_comparison_20261021';OUT=ROOT/NS
PLAN='logs/c010_existing_baseline_support_retry1_20261021/selected_existing_E9_comparison_plan_v1.json';START=time.monotonic()


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    f=ROOT/p
    return dict(path=p,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def budget():
    assert time.monotonic()-START<120 and not (OUT/'STOP.json').exists()
    assert psutil.Process().memory_info().rss<512<<20


def load(binding,keys):
    check(binding)
    with np.load(ROOT/binding['path'],allow_pickle=False) as z:
        return {k:z[k].copy() for k in keys}


def main():
    assert not OUT.exists() and psutil.virtual_memory().available>512<<20
    plan=read(PLAN);check(plan['selection_binding']);assert plan['source_index']==6 and plan['physical_frames15']==[100,160]
    source_plan='logs/c010_all_pair_layout_audit_retry1_20261021/integration_plan_v1.json'
    old_card='logs/e170_solver_expansion_preparation_20261011/expanded6_cpu_bank_v1/data_card_v1.json'
    current_meta='logs/c010_existing_pairing_readiness_retry1_20261021/CPU_plan_v1.json'
    helper_path='assets/diagnose_c010_temporal_motion_v1.py';prior_path='logs/c010_all_existing_temporal_motion_20261021/result_v1.json'
    inputs=[bind(p) for p in ('assets/compare_c010_existing_E9_motion_v1.py',PLAN,source_plan,old_card,current_meta,helper_path,prior_path)]
    inputs += [plan['selection_binding']]+[plan[k] for k in ('old_archive_binding','old_input_bank_binding','current_generation_bank_binding','current_stats_binding')]
    inputs += [c['binding'] for c in plan['current_capture_bindings']]
    for b in inputs:check(b)
    old=load(plan['old_input_bank_binding'],('aa_mean','aa_std','face_mean','face_std','mel','hubert','speaker','target_joined','raw_gt_axis_angle','raw_gt_face'))
    cur=load(plan['current_generation_bank_binding'],('aa_mean','aa_std','face_mean','face_std','aud_feat','pretrain_aud_feat','id','indices'))
    stats=load(plan['current_stats_binding'],('aa_mean','aa_std','face_mean','face_std','gt_normalized'))
    meta=read(current_meta);card=read(old_card)
    assert meta['canonical_BVH_channels']==card['identity']['bvh_channels']
    assert meta['face_channels']==card['identity']['facial_names']
    for k in ('aa_mean','face_mean','face_std'):
        assert np.array_equal(old[k],cur[k]) and np.array_equal(cur[k],stats[k]),k
    assert np.array_equal(old['aa_std'],np.maximum(stats['aa_std'],.01))
    assert np.array_equal(cur['aa_std'],stats['aa_std'])
    feature_checks=[]
    for a,b in (('mel','aud_feat'),('hubert','pretrain_aud_feat'),('speaker','id')):
        assert np.array_equal(old[a][1,:4],cur[b][6]),a
        feature_checks.append(dict(old_key=a,current_key=b,shape=list(cur[b][6].shape),bitwise_equal=True))
    assert cur['indices'][6].tolist()==[28776,28777,28778,28779]
    ref_normal=stats['gt_normalized'][6,:60].astype(float)
    mean=stats['aa_mean'].astype(float);std=np.maximum(stats['aa_std'].astype(float),.01)
    ref_aa=(ref_normal[:,:141]*std+mean).reshape(60,47,3)
    ref_face=ref_normal[:,141:]*stats['face_std'].astype(float)+stats['face_mean'].astype(float)
    old_ref_aa=old['raw_gt_axis_angle'][1,:60].reshape(60,47,3);old_ref_face=old['raw_gt_face'][1,:60]
    error_degrees=float(np.rad2deg((Rotation.from_rotvec(ref_aa.reshape(-1,3)).inv()*Rotation.from_rotvec(old_ref_aa.reshape(-1,3))).magnitude()).max())
    face_error=float(np.max(np.abs(ref_face-old_ref_face)))
    assert error_degrees<.001 and face_error<1e-6
    # Verify both bank-normalized and raw physical GT, never use a decoded prediction as reference.
    normalized_old_ref=old['target_joined'][1,:60].astype(float)
    bank_aa=(normalized_old_ref[:,:141]*old['aa_std'].astype(float)+old['aa_mean'].astype(float)).reshape(-1,3)
    bank_error=float(np.rad2deg((Rotation.from_rotvec(bank_aa).inv()*Rotation.from_rotvec(old_ref_aa.reshape(-1,3))).magnitude()).max())
    assert bank_error<.001
    OUT.mkdir()
    save('input_identity_v1.json',dict(status='PASS_BEFORE_QUALITY_COMPARISON',input_bindings=inputs,
        clip=plan['clip'],physical_frame_range=[100,160],fps=15,feature_checks=feature_checks,
        canonical141_channel_order_equal=True,face51_order_equal=True,mean_and_face_statistics_bitwise_equal=True,
        raw_AA_std_equal=bool(np.array_equal(old['aa_std'],stats['aa_std'])),
        effective_AA_std_bitwise_equal=True,AA_std_note='Old bank stores the existing0.01 floor; current scoring bank stores raw std. Effective normalization is identical.',
        old_raw_GT_vs_current_max_rotation_error_degrees=error_degrees,old_raw_GT_vs_current_max_face_error=face_error,
        old_normalized_GT_vs_raw_max_rotation_error_degrees=bank_error,identity_tolerance_degrees=.001,face_identity_tolerance=1e-6,
        identity_tolerances_are_not_quality_thresholds=True,nominal_seeds_match=True,initial_noise_tensors_matched=False,
        old_batch_size=2,current_batch_size=8))
    archive=load(plan['old_archive_binding'],(plan['old_output_key'],))[plan['old_output_key']]
    assert list(archive.shape)==plan['old_output_expected_shape'] and archive.dtype==np.float32 and np.isfinite(archive).all()
    assert np.array_equal(archive[:,:,1:,:20],archive[:,:,:-1,10:30])
    helper=runpy.run_path(str(ROOT/helper_path));fk=helper['fk'];metric=helper['metric']
    source=read(source_plan)['sources'][6];indices={n['name']:i for i,n in enumerate(source['nodes'])}
    assert source['clip']==plan['clip'];observed=('Head','LeftHand','RightHand')
    sequences=[dict(group='GT',seed=None,aa=ref_aa,face=ref_face)]
    for i,seed in enumerate(plan['old_seed_axis_order']):
        joined=np.concatenate([archive[i,1,w,a:b] for w,(a,b) in enumerate(plan['commit_slices'])]).astype(float)
        assert joined.shape==(60,192)
        aa=(joined[:,:141]*old['aa_std'].astype(float)+old['aa_mean'].astype(float)).reshape(60,47,3)
        face=joined[:,141:]*old['face_std'].astype(float)+old['face_mean'].astype(float)
        sequences.append(dict(group='E9_existing',seed=seed,aa=aa,face=face))
    for c in plan['current_capture_bindings']:
        budget();a=load(c['binding'],('committed',))['committed'][6].astype(float)
        assert a.shape==(60,192) and np.isfinite(a).all()
        sequences.append(dict(group=c['recipe'],seed=c['seed'],aa=(a[:,:141]*std+mean).reshape(60,47,3),
            face=a[:,141:]*stats['face_std'].astype(float)+stats['face_mean'].astype(float)))
    assert len(sequences)==9 and len({(s['group'],s['seed']) for s in sequences})==9
    metrics=[];rotations=[];fidelity=[];trajectories={};labels=[];old_current_replay=[];prior=read(prior_path)
    for seq in sequences:
        budget();group,seed=seq['group'],seq['seed'];label=group+('_'+str(seed) if seed else '')
        local,world,pos=fk(seq['aa'],source);labels.append(dict(label=label,group=group,seed=seed))
        trajectories[label]=pos[:,[indices[n] for n in observed]]
        for joint in observed:
            m=metric(pos[:,indices[joint]]);metrics.append(dict(group=group,seed=seed,joint=joint,**m))
            if group in ('x0','velocity','zero'):
                previous=next(x for x in prior['position_metrics'] if x['recipe']==group and x['seed']==seed and x['source_index']==6 and x['joint']==joint)
                err=max(abs(m[k]-previous[k]) for k in ('median_step_m','max_step_m','rms_acceleration_m_s2'));assert err<1e-12;old_current_replay.append(err)
        for joint in ('Spine','Neck','Head','LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand'):
            for space,ms in (('local_rotation',local[:,indices[joint]]),('global_rotation',world[:,indices[joint]])):
                rot=Rotation.from_matrix(ms);steps=np.rad2deg((rot[:-1].inv()*rot[1:]).magnitude())
                rotations.append(dict(group=group,seed=seed,joint=joint,space=space,median_step_degrees=float(np.median(steps)),max_step_degrees=float(steps.max())))
        refrot=Rotation.from_rotvec(ref_aa.reshape(-1,3));predrot=Rotation.from_rotvec(seq['aa'].reshape(-1,3))
        angle=np.rad2deg((refrot.inv()*predrot).magnitude())
        anchor=np.broadcast_to(seq['aa'][0:1],seq['aa'].shape).copy()
        amp=np.rad2deg((Rotation.from_rotvec(anchor.reshape(-1,3)).inv()*predrot).magnitude())
        fidelity.append(dict(group=group,seed=seed,pose_rotation_RMS_degrees=float(np.sqrt(np.mean(angle**2))),
            face_RMSE_original_coefficients=float(np.sqrt(np.mean((seq['face']-ref_face)**2))),
            local_rotation_amplitude_RMS_from_first_frame_degrees=float(np.sqrt(np.mean(amp**2)))))
    summary=[]
    for group in ('GT','E9_existing','x0','velocity','zero'):
        for joint in observed:
            rows=[r for r in metrics if r['group']==group and r['joint']==joint];assert len(rows)==(1 if group=='GT' else 2)
            fields=('median_step_m','max_step_m','off_seam_median_step_m','rms_acceleration_m_s2','path_length_m','reversals_over_90deg_both_steps_over_1cm','eligible_pairs')
            summary.append(dict(group=group,joint=joint,trajectories=len(rows),mean_of_sequence_descriptors={k:float(np.mean([r[k] for r in rows])) for k in fields}))
    pooled=[]
    for group in ('GT','E9_existing','x0','velocity','zero'):
        rows=[r for r in fidelity if r['group']==group]
        pooled.append(dict(group=group,trajectories=len(rows),**{k:float(np.sqrt(np.mean([r[k]**2 for r in rows]))) for k in ('pose_rotation_RMS_degrees','face_RMSE_original_coefficients','local_rotation_amplitude_RMS_from_first_frame_degrees')}))
    for b in inputs:check(b)
    assert not any(k in sys.modules for k in ('torch','models','trainers'))
    with (OUT/'trajectories_v1.npz').open('xb') as f:np.savez(f,**trajectories)
    save('result_v1.json',dict(status='COMPLETE_ONE_SOURCE_EXISTING_E9_MOTION_COMPARISON',input_bindings=inputs,
        identity_binding=bind(NS+'/input_identity_v1.json'),source_index=6,clip=source['clip'],frames=60,fps=15,physical_frame_range=[100,160],
        trajectory_labels=labels,position_metrics=metrics,rotation_metrics=rotations,fidelity_metrics=fidelity,
        descriptor_group_summary=summary,pooled_fidelity_and_amplitude=pooled,current_descriptor_replay_max_error=max(old_current_replay),
        output_binding=bind(NS+'/trajectories_v1.npz'),inputs_unchanged=True,elapsed_seconds=time.monotonic()-START,RSS_bytes=psutil.Process().memory_info().rss,
        limitations=['One source, two nominal generation seeds; not independent source replication or a matched-noise comparison.',
                     'Existing E9 and short pilots differ in training history, batch layout, potentially runtime and historical conditioning behavior. No causal training attribution.',
                     'Lower step/acceleration can mean less movement; read amplitude, path and fidelity alongside continuity. No human naturalness verdict.',
                     'Fixed-root original-skeleton kinematics; no new character render or default promotion.'],
        new_model_calls=0,new_updates=0,weights_loaded=0,GPU=False,render_calls=0,human_ratings=0,sealed_holdout_outputs_read=False))
    print(json.dumps(dict(status='COMPLETE_ONE_SOURCE_EXISTING_E9_MOTION_COMPARISON',summary=summary,fidelity=pooled,seconds=time.monotonic()-START)))


if __name__=='__main__':main()
