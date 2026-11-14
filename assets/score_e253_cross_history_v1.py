"""CPU descriptive 2x2 local intervention scoring on committed free frames only."""
from pathlib import Path
import ast,hashlib,importlib.util,json,math,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e253_runner',ROOT/'assets/probe_e253_cross_history_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def names(path,symbol):
    tree=ast.parse((ROOT/path).read_bytes());return list(ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==symbol for t in n.targets))))
def main():
    start=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=r.load('protocol_v1.json');a=r.load('actual_outcome_v1.json');r.check_sources(p)
    r.require(a['status']=='PASS_CROSS_HISTORY_GENERATION' and a['field_calls']==600 and a['errors']==[] and all(x['diagonal_bitwise_verified'] for x in a['results'][:2]),'Four complete cells and exact original diagonal replays')
    for row in p['materials']+list(p['history_inputs'].values()):r.verify(dict(binding=row['binding'],identity=row['identity']))
    bankrow=next(x for x in p['materials'] if x['role']=='bank')
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:
        bank={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    joints=names('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');face_names=names('utils/deployment_contract.py','FACIAL_CHANNELS')
    arm=[i for i,n in enumerate(joints) if n in {s+b for s in ('R','L') for b in ('Shoulder','Arm','Arm1','Hand')}];mouth=[i for i,n in enumerate(face_names) if n.startswith(('mouth','jaw'))]
    r.require(len(arm)==8 and len(mouth)==27,'Actual canonical region order')
    def angles(x,y):return ((Rotation.from_rotvec(x.reshape(-1,3)).inv()*Rotation.from_rotvec(y.reshape(-1,3))).magnitude()*180/math.pi).reshape(x.shape[:-1])
    cells={};rows=[];channel_rows=[];joint_rows=[]
    old=json.loads((ROOT/'logs/e252_solomon_drift_20261013/drift_metrics_v1.json').read_bytes())
    for result in a['results']:
        steps,history=result['steps'],result['history_steps'];b=result['output_binding'];r.require(r.snapshot(b['path'])['binding']==b,'Bound actual output')
        raw=np.load(ROOT/b['path'],allow_pickle=False);r.require(raw.shape==(4,34,192) and raw.dtype==np.float32,'Exact saved single batch window')
        x=raw[:,20:30].astype(np.float64);pose=(x[:,:,:141]*bank['aa_std']+bank['aa_mean']).reshape(4,10,47,3);face=x[:,:,141:]*bank['face_std']+bank['face_mean']
        gtpose=bank['raw_gt_axis_angle'][:,90:100].reshape(4,10,47,3);gtface=bank['raw_gt_face'][:,90:100]
        pe=angles(gtpose,pose)**2;fe=(face-gtface)**2;cells[(steps,history)]=dict(pose=pose,face=face)
        for ci,clip in enumerate(p['clips']):
            arm_sse=math.fsum(float(pe[ci,t,k]) for t in range(10) for k in arm);mouth_sse=math.fsum(float(fe[ci,t,k]) for t in range(10) for k in mouth)
            row=dict(clip=clip,solver_steps=steps,history_steps=history,arm_SSE_deg2=arm_sse,arm_MSE_deg2=arm_sse/80,arm_RMS_deg=math.sqrt(arm_sse/80),mouth_SSE=mouth_sse,mouth_MSE=mouth_sse/270,mouth_RMSE=math.sqrt(mouth_sse/270),physical_frames=[90,100],arm_slots=80,mouth_slots=270)
            if steps==history:
                ref=next(o for o in old['commit_block_rows'] if o['seed']==144123 and o['clip']==clip and o['window_index']==7)
                r.require(abs(row['mouth_RMSE']-ref[f'mouth_RMSE{steps}'])<1e-12 and abs(row['arm_RMS_deg']-ref[f'arm_RMSE{steps}'])<1e-9,'Original E252 commit block score replay')
            rows.append(row)
            for k,n in enumerate(face_names):channel_rows.append(dict(clip=clip,solver_steps=steps,history_steps=history,channel=n,is_mouth_jaw=k in mouth,SSE=math.fsum(float(fe[ci,t,k]) for t in range(10))))
            for k,n in enumerate(joints):joint_rows.append(dict(clip=clip,solver_steps=steps,history_steps=history,joint=n,is_arm=k in arm,SSE_deg2=math.fsum(float(pe[ci,t,k]) for t in range(10))))
    contrasts=[];output_gaps=[]
    for ci,clip in enumerate(p['clips']):
        for region,key in (('mouth_jaw','mouth_MSE'),('arm','arm_MSE_deg2')):
            y={(row['solver_steps'],row['history_steps']):row[key] for row in rows if row['clip']==clip}
            solver50=y[(25,50)]-y[(50,50)];history50=y[(50,25)]-y[(50,50)];interaction=y[(25,25)]-y[(25,50)]-y[(50,25)]+y[(50,50)];total=y[(25,25)]-y[(50,50)]
            r.require(abs(total-solver50-history50-interaction)<1e-10,'Exact baseline + solver + history + interaction decomposition')
            contrasts.append(dict(clip=clip,region=region,metric=key,diagonal_total=total,solver_25_minus_50_at_H50=solver50,solver_25_minus_50_at_H25=y[(25,25)]-y[(50,25)],history_H25_minus_H50_at_S50=history50,history_H25_minus_H50_at_S25=y[(25,25)]-y[(25,50)],interaction=interaction,mean_solver_effect=(solver50+y[(25,25)]-y[(50,25)])/2,mean_history_effect=(history50+y[(25,25)]-y[(25,50)])/2))
        for label,left,right in (('solver_at_H50',(50,50),(25,50)),('solver_at_H25',(50,25),(25,25)),('history_at_S50',(50,50),(50,25)),('history_at_S25',(25,50),(25,25))):
            mouth_gap=cells[right]['face'][ci][:,mouth]-cells[left]['face'][ci][:,mouth];arm_gap=angles(cells[left]['pose'][ci],cells[right]['pose'][ci])[:,arm]
            output_gaps.append(dict(clip=clip,comparison=label,mouth_output_gap_rmse=float(np.sqrt(np.mean(mouth_gap**2))),arm_output_gap_rms_deg=float(np.sqrt(np.mean(arm_gap**2)))))
    selected=p['clips'][p['selected_clip_index']];selected_rows=[x for x in rows if x['clip']==selected];selected_contrasts=[x for x in contrasts if x['clip']==selected]
    # Observe this CPU process peak using the already frozen E252 pure helper.
    cpu_spec=importlib.util.spec_from_file_location('e252_cpu',ROOT/'assets/analyze_e252_solomon_drift_v1.py');cpu=importlib.util.module_from_spec(cpu_spec);cpu_spec.loader.exec_module(cpu)
    r.require(time.monotonic()-start<p['CPU_wall_seconds'] and cpu.rss()<p['CPU_host_rss_bytes'],'Observed CPU budgets')
    report=dict(status='COMPLETE_LOCAL_CROSS_HISTORY_DESCRIPTIVE_SCORE',cell_rows=rows,channel_rows=channel_rows,joint_rows=joint_rows,contrast_rows=contrasts,output_gap_rows=output_gaps,selected_case=dict(clip=selected,cell_rows=selected_rows,contrast_rows=selected_contrasts),
        protocol_binding=r.snapshot(r.NS+'/protocol_v1.json')['binding'],actual_binding=r.snapshot(r.NS+'/actual_outcome_v1.json')['binding'],source_snapshot=r.snapshot('assets/score_e253_cross_history_v1.py'),
        all_four_clips_retained=True,diagonal_scores_replayed=True,GT_only_posthoc_CPU=True,committed_free_frames_only=True,hard_history_and_lookahead_not_scored=True,
        frame_slots_not_independent=True,one_seed_one_outcome_selected_window=True,mean_solver_effect_definition='arithmetic average of the two conditional step effects in MSE',mean_history_effect_definition='arithmetic average of the two conditional saved-history effects in MSE',
        interpretation='local intervention with fixed conditions/noise/model; history intervention swaps the entire 20-frame joint pose-and-face prefix, not a face-only or body-only intervention; no whole-chain or population causal attribution',
        elapsed_seconds=time.monotonic()-start,peak_rss_bytes=cpu.rss(),OS_hard_timeout=False,author_is_reviewer=True,independent_review=False,model_calls=0,cuda_calls=0,optimizer_updates=0,formal_margin='NOT_SET',training_admission='NO_GO')
    print(json.dumps(dict(status=report['status'],binding=r.save('cross_history_metrics_v1.json',report),selected_cells=selected_rows,selected_contrasts=selected_contrasts)))
if __name__=='__main__':main()
