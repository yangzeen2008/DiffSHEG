"""CPU local modality-history responses, including exact directional consistency."""
from pathlib import Path
import ast,importlib.util,json,math,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e254_runner',ROOT/'assets/probe_e254_modality_history_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def names(path,symbol):
    tree=ast.parse((ROOT/path).read_bytes());return list(ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==symbol for t in n.targets))))
def main():
    start=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=r.load('protocol_v1.json');a=r.load('actual_outcome_v1.json');r.check_sources(p)
    r.require(a['status']=='PASS_MODALITY_HISTORY_GENERATION' and a['field_calls']==400 and a['errors']==[] and all(x['corner_bitwise_verified'] for x in a['results'][:2]),'Complete real factorial and bitwise joint-history corners')
    for row in p['materials']+list(p['history_inputs'].values())+list(p['corner_inputs'].values()):r.verify(dict(binding=row['binding'],identity=row['identity']))
    bankrow=next(x for x in p['materials'] if x['role']=='bank')
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:bank={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    joints=names('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');facial=names('utils/deployment_contract.py','FACIAL_CHANNELS')
    arm=[i for i,n in enumerate(joints) if n in {s+b for s in ('R','L') for b in ('Shoulder','Arm','Arm1','Hand')}];mouth=[i for i,n in enumerate(facial) if n.startswith(('mouth','jaw'))]
    r.require(len(arm)==8 and len(mouth)==27,'Canonical physical regions')
    def angles(x,y):return ((Rotation.from_rotvec(x.reshape(-1,3)).inv()*Rotation.from_rotvec(y.reshape(-1,3))).magnitude()*180/math.pi).reshape(x.shape[:-1])
    rows=[];channel_rows=[];joint_rows=[];cells={};raws={}
    old=json.loads((ROOT/'logs/e253_cross_history_20261013/cross_history_metrics_v1.json').read_bytes())
    for result in a['results']:
        ph,fh=result['pose_history_steps'],result['face_history_steps'];b=result['output_binding'];r.require(r.snapshot(b['path'])['binding']==b,'Actual output bound')
        raw=np.load(ROOT/b['path'],allow_pickle=False);r.require(raw.shape==(4,34,192) and raw.dtype==np.float32,'Exact full single window');raws[(ph,fh)]=raw
        x=raw[:,20:30].astype(np.float64);pose=(x[:,:,:141]*bank['aa_std']+bank['aa_mean']).reshape(4,10,47,3);face=x[:,:,141:]*bank['face_std']+bank['face_mean'];cells[(ph,fh)]=dict(pose=pose,face=face)
        pe=angles(bank['raw_gt_axis_angle'][:,90:100].reshape(4,10,47,3),pose)**2;fe=(face-bank['raw_gt_face'][:,90:100])**2
        for ci,clip in enumerate(p['clips']):
            arm_sse=math.fsum(float(pe[ci,t,k]) for t in range(10) for k in arm);mouth_sse=math.fsum(float(fe[ci,t,k]) for t in range(10) for k in mouth)
            row=dict(clip=clip,solver_steps=25,pose_history_steps=ph,face_history_steps=fh,arm_SSE_deg2=arm_sse,arm_MSE_deg2=arm_sse/80,arm_RMS_deg=math.sqrt(arm_sse/80),mouth_SSE=mouth_sse,mouth_MSE=mouth_sse/270,mouth_RMSE=math.sqrt(mouth_sse/270),physical_frames=[90,100],arm_slots=80,mouth_slots=270)
            if ph==fh:
                ref=next(o for o in old['cell_rows'] if o['clip']==clip and o['solver_steps']==25 and o['history_steps']==ph)
                r.require(abs(row['mouth_RMSE']-ref['mouth_RMSE'])<1e-12 and abs(row['arm_RMS_deg']-ref['arm_RMS_deg'])<1e-9,'Previous joint-history corner quality replay')
            rows.append(row)
            for k,n in enumerate(facial):channel_rows.append(dict(clip=clip,pose_history_steps=ph,face_history_steps=fh,channel=n,is_mouth_jaw=k in mouth,SSE=math.fsum(float(fe[ci,t,k]) for t in range(10))))
            for k,n in enumerate(joints):joint_rows.append(dict(clip=clip,pose_history_steps=ph,face_history_steps=fh,joint=n,is_arm=k in arm,SSE_deg2=math.fsum(float(pe[ci,t,k]) for t in range(10))))
    contrasts=[];gaps=[];invariance=[]
    for ci,clip in enumerate(p['clips']):
        for region,key in (('mouth_jaw','mouth_MSE'),('arm','arm_MSE_deg2')):
            y={(x['pose_history_steps'],x['face_history_steps']):x[key] for x in rows if x['clip']==clip}
            pose_effect=y[(25,50)]-y[(50,50)];face_effect=y[(50,25)]-y[(50,50)];interaction=y[(25,25)]-y[(25,50)]-y[(50,25)]+y[(50,50)];total=y[(25,25)]-y[(50,50)]
            r.require(abs(total-pose_effect-face_effect-interaction)<1e-10,'Exact modality MSE decomposition')
            contrasts.append(dict(clip=clip,region=region,metric=key,total=total,pose_H25_minus_H50_at_F50=pose_effect,pose_H25_minus_H50_at_F25=y[(25,25)]-y[(50,25)],face_H25_minus_H50_at_P50=face_effect,face_H25_minus_H50_at_P25=y[(25,25)]-y[(25,50)],interaction=interaction,mean_pose_history_effect=(pose_effect+y[(25,25)]-y[(50,25)])/2,mean_face_history_effect=(face_effect+y[(25,25)]-y[(25,50)])/2))
        for label,left,right in (('pose_at_F50',(50,50),(25,50)),('pose_at_F25',(50,25),(25,25)),('face_at_P50',(50,50),(50,25)),('face_at_P25',(25,50),(25,25))):
            fd=cells[right]['face'][ci][:,mouth]-cells[left]['face'][ci][:,mouth];pd=angles(cells[left]['pose'][ci],cells[right]['pose'][ci])[:,arm]
            gaps.append(dict(clip=clip,comparison=label,mouth_output_gap_rmse=float(np.sqrt(np.mean(fd**2))),arm_output_gap_rms_deg=float(np.sqrt(np.mean(pd**2)))))
        for fh in (50,25):
            x=raws[(50,fh)][ci,20:34,141:];y=raws[(25,fh)][ci,20:34,141:]
            invariance.append(dict(clip=clip,fixed_face_history_steps=fh,scope=[20,34],includes_lookahead=True,raw_expression_bytes_identical=x.tobytes()==y.tobytes(),max_abs_normalized_expression_gap=float(np.max(np.abs(x-y)))))
    cpu_spec=importlib.util.spec_from_file_location('e252_cpu',ROOT/'assets/analyze_e252_solomon_drift_v1.py');cpu=importlib.util.module_from_spec(cpu_spec);cpu_spec.loader.exec_module(cpu)
    r.require(time.monotonic()-start<p['CPU_wall_seconds'] and cpu.rss()<p['CPU_host_rss_bytes'],'Observed bounded CPU scoring')
    selected=p['clips'][p['selected_clip_index']]
    report=dict(status='COMPLETE_LOCAL_MODALITY_HISTORY_SCORE',cell_rows=rows,channel_rows=channel_rows,joint_rows=joint_rows,contrast_rows=contrasts,output_gap_rows=gaps,face_invariance_checks=invariance,face_invariance_all_passed=all(x['raw_expression_bytes_identical'] for x in invariance),
        selected_case=dict(clip=selected,cell_rows=[x for x in rows if x['clip']==selected],contrast_rows=[x for x in contrasts if x['clip']==selected],output_gap_rows=[x for x in gaps if x['clip']==selected]),
        protocol_binding=r.snapshot(r.NS+'/protocol_v1.json')['binding'],actual_binding=r.snapshot(r.NS+'/actual_outcome_v1.json')['binding'],source_snapshot=r.snapshot('assets/score_e254_modality_history_v1.py'),
        all_four_clips_retained=True,corners_replayed=True,GT_only_posthoc_CPU=True,quality_commit_scope=[20,30],quality_GT_scope=[90,100],hard_history_and_lookahead_not_quality_scored=True,frame_slots_not_independent=True,
        interpretation='fixed RK4/25, selected local window, synthetic crossed pose/face prefixes; describes local modal response and checks frozen directed architecture, not deployed stabilization, chain-wide cause, novelty or generalization',
        elapsed_seconds=time.monotonic()-start,peak_rss_bytes=cpu.rss(),OS_hard_timeout=False,author_is_reviewer=True,independent_review=False,model_calls=0,cuda_calls=0,optimizer_updates=0,formal_margin='NOT_SET',training_admission='NO_GO')
    print(json.dumps(dict(status=report['status'],binding=r.save('modality_history_metrics_v1.json',report),face_invariance_all_passed=report['face_invariance_all_passed'],selected=report['selected_case'])))
if __name__=='__main__':main()
