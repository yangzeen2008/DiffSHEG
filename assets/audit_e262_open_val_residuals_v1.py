# -*- coding: utf-8 -*-
"""Author scalar-energy and independent quaternion audit of all8 saved pairs."""
from pathlib import Path
import importlib.util,json,math,time
ROOT=Path(__file__).absolute().parents[1]
s=importlib.util.spec_from_file_location('e262_saved_analysis',ROOT/'assets/analyze_e262_open_val_residuals_v1.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)
def main():
    start=time.monotonic();p=c.load(c.NS+'/protocol_v1.json');d=c.load(c.NS+'/residual_metrics_v1.json');render=c.load(c.NS+'/render_receipt_v1.json')
    import numpy as np
    from scipy.spatial.transform import Rotation
    for x in p['inputs']+p['sources']:c.r.verify(x)
    bank,data=c.read_data(p);names=c.literals('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');arm=[i for i,n in enumerate(names) if n in {side+part for side in ('R','L') for part in ('Shoulder','Arm','Arm1','Hand')}];finger=[i for i,n in enumerate(names) if n.startswith(('RHand','LHand')) and n not in ('RHand','LHand')];groups=dict(arm=arm,finger=finger)
    def principal_increment(q):
        first,last=q[:-1],q[1:];v=first[...,3,None]*last[...,:3]-last[...,3,None]*first[...,:3]-np.cross(first[...,:3],last[...,:3]);w=np.sum(first*last,axis=-1);length=np.linalg.norm(v,axis=-1);angle=2*np.arctan2(length,np.abs(w));scale=np.zeros_like(angle);np.divide(angle,length,out=scale,where=length>0);return v*np.where(w<0,-1.,1.)[...,None]*scale[...,None]
    checks=[];pair_gaps=[]
    mask=np.asarray([any(i<=edge<i+3 for edge in p['seam_edges']) for i in range(177)]);assert int(mask.sum())==45
    for pair in p['pairs']:
        seed=pair['seed']
        for ci,clip in enumerate(p['clips']):
            case=next(x for x in d['case_rows'] if x['clip']==clip and x['seed']==seed)
            poses={v:data[v,seed]['aa'][ci] for v in ('reference','candidate')};poses['GT']=bank['raw_gt_axis_angle'][ci,:180].reshape(180,47,3)
            for variant,pose in poses.items():
                q=Rotation.from_rotvec(pose.reshape(-1,3)).as_quat().reshape(180,47,4);inc=principal_increment(q);jerk=np.diff(inc*15,n=2,axis=0)*15**2
                for group,idx in groups.items():
                    energy=np.sum(jerk[:,idx]**2,axis=-1);total=math.fsum(float(x) for x in energy.ravel());seam=math.fsum(float(x) for x in energy[mask].ravel());rms=math.sqrt(total/(177*len(idx)));old=case['groups'][group][variant]
                    assert abs(rms-old['jerk_proxy_rms'])<1e-8 and abs(seam/total-old['seam_stencil_jerk_energy_fraction'])<1e-12
                    checks.append(dict(clip=clip,seed=seed,group=group,variant=variant,jerk_RMS=rms,seam_energy=seam,total_energy=total,seam_fraction=seam/total))
            gap=np.rad2deg((Rotation.from_rotvec(poses['reference'].reshape(-1,3)).inv()*Rotation.from_rotvec(poses['candidate'].reshape(-1,3))).magnitude()).reshape(180,47)
            pair_gaps.append(dict(clip=clip,seed=seed,arm_gap_RMS_deg=math.sqrt(math.fsum(float(x*x) for x in gap[:,arm].ravel())/(180*len(arm))),finger_gap_RMS_deg=math.sqrt(math.fsum(float(x*x) for x in gap[:,finger].ravel())/(180*len(finger)))))
            for group,idx in groups.items():
                total=case['groups'][group]['signed_pose_SSE_candidate_minus_reference']
                blocks=[x[group+'_signed_pose_SSE_delta'] for x in d['commit_block_rows'] if x['clip']==clip and x['seed']==seed];frames=[x[group+'_signed_pose_SSE_delta'] for x in d['per_frame_rows'] if x['clip']==clip and x['seed']==seed];joints=[x['signed_pose_SSE_delta'] for x in d['joint_rows'] if x['clip']==clip and x['seed']==seed and x['joint'] in [names[i] for i in idx]]
                assert all(abs(math.fsum(x)-total)<1e-7 for x in (blocks,frames,joints))
    weighted={}
    for group in groups:
        weighted[group]={}
        for variant in ('GT','reference','candidate'):
            rows=[x for x in checks if x['group']==group and x['variant']==variant];weighted[group][variant]=dict(seam_energy_fraction=math.fsum(x['seam_energy'] for x in rows)/math.fsum(x['total_energy'] for x in rows),jerk_RMS=math.sqrt(math.fsum(x['total_energy'] for x in rows)/(8*177*len(groups[group]))))
            if variant!='GT':
                rows=[x['groups'][group][variant] for x in d['case_rows']]
                weighted[group][variant].update(first_frame_pose_RMS_deg=math.sqrt(math.fsum(x['first_frame_pose_RMS_deg']**2 for x in rows)/8),relative_to_own_first_motion_RMS_error_deg=math.sqrt(math.fsum(x['relative_to_own_first_frame_motion_RMS_error_deg']**2 for x in rows)/8))
    gap_summary={group:math.sqrt(math.fsum(x[group+'_gap_RMS_deg']**2 for x in pair_gaps)/8) for group in groups}
    ranked=[]
    for group in groups:
        positive=sum(max(0,x['groups'][group]['signed_pose_SSE_candidate_minus_reference']) for x in d['case_rows']);worst=max(d['case_rows'],key=lambda x:x['groups'][group]['signed_pose_SSE_candidate_minus_reference'])
        topjoints=sorted([x for x in d['joint_rows'] if x['clip']==worst['clip'] and x['seed']==worst['seed'] and x['joint'] in [names[i] for i in groups[group]]],key=lambda x:x['signed_pose_SSE_delta'],reverse=True)
        topblocks=sorted([x for x in d['commit_block_rows'] if x['clip']==worst['clip'] and x['seed']==worst['seed']],key=lambda x:x[group+'_signed_pose_SSE_delta'],reverse=True)
        ranked.append(dict(group=group,clip=worst['clip'],seed=worst['seed'],signed_pose_SSE_delta=worst['groups'][group]['signed_pose_SSE_candidate_minus_reference'],share_of_positive_case_SSE=worst['groups'][group]['signed_pose_SSE_candidate_minus_reference']/positive if positive else None,top_joint_rows=topjoints,all16_sorted_block_rows=topblocks,ranking_posthoc_no_sample_removed=True))
    assert len(d['case_rows'])==8 and len(d['commit_block_rows'])==128 and len(d['joint_rows'])==376 and len(d['per_frame_rows'])==1440 and len(checks)==48 and len(render['preview_rows'])==8
    for row in render['preview_rows']:
        assert row['full_audio_video_decode_passed'] and row['video_frames']==180 and row['fps']==15 and row['GT_BVH_alignment_max_deg']<.001 and row['same_camera_across_methods_and_seeds']
        for key in ('video_binding','silent_binding','poster_binding'):assert c.r.snapshot(row[key]['path'])['binding']==row[key]
    for x in p['inputs']+p['sources']:c.r.verify(x)
    assert time.monotonic()-start<30 and c.rss()<2<<30 and 'torch' not in __import__('sys').modules
    result=dict(status='PASS_AUTHOR_ALL8_RESIDUAL_AND_PREVIEW_AUDIT',source_snapshot=c.r.snapshot('assets/audit_e262_open_val_residuals_v1.py'),protocol_binding=c.r.snapshot(c.NS+'/protocol_v1.json')['binding'],diagnosis_binding=c.r.snapshot(c.NS+'/residual_metrics_v1.json')['binding'],render_binding=c.r.snapshot(c.NS+'/render_receipt_v1.json')['binding'],author_is_reviewer=True,independent_review=False,blocking_findings=[],independent_quaternion_scalar_energy_checks=checks,weighted_all8_metrics=weighted,all8_reference_candidate_gap_rows=pair_gaps,pooled_reference_candidate_gap_RMS_deg=gap_summary,posthoc_ranked_residual_cases=ranked,seam_stencil_fraction=45/177,all_signed_frame_block_joint_SSE_sums_verified=True,visual_QA=dict(two_all4_contact_sheets_and_all8_arm_timeline_viewed=True,full_video_frames_and_audio_decoded=True,all8_videos_manually_watched=False,no_face_mesh_or_perception_score=True),quality_metric_is_GT_fidelity_not_a_perceptual_acceptance_test=True,no_parameter_or_threshold_selection=True,model_calls=0,cuda_calls=0,optimizer_updates=0,training_admission='NO_GO',elapsed_seconds=time.monotonic()-start,peak_rss_bytes=c.rss())
    print(json.dumps(dict(status=result['status'],binding=c.save('residual_author_audit_v1.json',result),weighted_metrics=weighted,reference_candidate_gap=gap_summary,top_case=[{k:x[k] for k in ('group','clip','seed','share_of_positive_case_SSE')} for x in ranked])))
if __name__=='__main__':main()
