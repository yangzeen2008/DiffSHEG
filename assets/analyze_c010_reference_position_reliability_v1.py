"""Audit two-draw wrist agreement as a reliability cue, without fitting or new GT.

Reads only saved R arrays, hierarchy/statistics and original scalar scores.
Parallelogram identity separates disagreement and shared error energy; it does
not export a mean trajectory, pick a seed or reopen noise-averaging repair.
"""
import io
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,context,read,binding,verified
OUT=ROOT/'logs/c010_reference_position_reliability_CPU_20261031'


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive reference-position cue audit'
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    from scipy.stats import rankdata
    started=time.monotonic()
    def budget():assert time.monotonic()-started<60 and psutil.Process().memory_info().rss<512<<20
    gen,sources,headers,names,stats,mean,std,fk,C=context()
    inputs=[binding(p) for p in (Path(__file__),RUN/'actual_run/generation_result_v1.json',
        ROOT/'assets/repair_c010_reference_hand_pose_finite_v1.py',ROOT/'assets/localize_c010_reported_motion_v1.py',
        ROOT/'utils/c010_arm_screen_metrics.py')]
    inputs+=list(stats.values())+[c['arrays_binding'] for c in gen['cases']]
    inputs+=[binding(RUN/f'actual_run/case_{i:02d}_metrics_v1.json') for i in range(16)]
    for b in inputs:budget();verified(b)
    groups={}
    for i,case in enumerate(gen['cases']):groups.setdefault(case['identity']['clip'],[]).append((i,case))
    assert len(groups)==8 and all(len(v)==2 for v in groups.values())
    OUT.mkdir()
    save('plan_v1.json',dict(status='SAVED_TWO_DRAW_REFERENCE_POSITION_RELIABILITY_CUE_AUDIT',inputs=inputs,
        identities=[c['identity'] for c in gen['cases']],hierarchy_headers=headers,
        primary_cue='full60 RMS wrist-point separation d between fixed R seeds1234/4321; normalized by source arm reach for rank readout',
        label_role='reuse saved original full wrist-position RMS GT errors only; zero raw label reads',
        geometry_identity='average(e1^2,e2^2) = shared_error_energy + d^2/4, same target/statistics/skeleton digest required',
        shared_error_meaning='squared RMS error of algebraic pair center, scalar identity only; no center/mean trajectory constructed or exported',
        associations='Spearman ranks across8 sources per hand and ordering across the4 within-speaker source pairs; descriptive, no significance/calibration claim',
        no_new_mean_motion=True,no_seed_selection=True,no_reference_switch=True,no_confidence_threshold_or_fit=True,
        no_source_choice_from_GT=True,no_old_full_rescore=True,
        CPU_seconds=60,RSS_bytes=512<<20,output_bytes=4<<20,new_models=0,new_samples=0,AD=0,updates=0,labels=0,queued_actions=[]))
    def quaternion_positions(aa,source):
        local=[Rotation.identity(60) for node in source['nodes']]
        for j,node in enumerate(source['joint_nodes']):local[node]=Rotation.from_rotvec(aa[:,j])
        world=[];positions=[]
        for i,node in enumerate(source['nodes']):
            p=node['parent']
            if p<0:world.append(local[i]);positions.append(np.zeros((60,3)))
            else:
                world.append(world[p]*local[i])
                positions.append(positions[p]+world[p].apply(np.tile(np.asarray(node['offset'])/100,(60,1))))
        return np.stack(positions,axis=1)@C.T
    rows=[];max_fk_error=0
    for clip,items in groups.items():
        budget();items=sorted(items,key=lambda v:v[1]['identity']['seed'])
        assert [c['identity']['seed'] for i,c in items]==[1234,4321]
        source=sources[clip];pred=[];scores=[]
        for i,case in items:
            with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:R=z['reference_committed'][0]
            aa=(R[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            matrix_pos=fk(aa,source)[2];qpos=quaternion_positions(aa,source)
            err=float(np.max(np.abs(matrix_pos-qpos)));max_fk_error=max(max_fk_error,err)
            assert err<1e-12
            pred.append(qpos*100)
            packet=read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')
            assert packet['identity']==case['identity'];scores.append(packet['tracks']['reference'])
        assert scores[0]['target_sha256']==scores[1]['target_sha256'],'Same GT/statistics/source needed for pair identity'
        for side,label in (('L','LeftHand'),('R','RightHand')):
            joints=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')]
            nodes=[source['joint_nodes'][j] for j in joints];hand=nodes[-1]
            reach=sum(np.linalg.norm(source['nodes'][n]['offset']) for n in nodes[1:])
            d=float(np.sqrt(np.mean(np.sum((pred[0][:,hand]-pred[1][:,hand])**2,axis=-1))))
            errors=[s['world_hand_errors']['position_RMS_error_cm/full/'+label] for s in scores]
            assert abs(errors[0]-errors[1])<=d+1e-8 and d<=sum(errors)+1e-8
            average=math.fsum(e*e for e in errors)/2;dispersion=d*d/4;shared=average-dispersion
            assert shared>=-1e-8 and average>0 and reach>0
            shared=max(0.,shared)
            rows.append(dict(clip=clip,speaker_id=items[0][1]['identity']['source_speaker_id'],side=side,
                seeds=[1234,4321],target_digest=scores[0]['target_sha256'],reach_cm=float(reach),
                pair_separation_RMS_cm=d,half_separation_cm=d/2,
                original_position_errors_cm=errors,average_squared_error_cm2=average,
                disagreement_energy_cm2=dispersion,shared_error_energy_cm2=shared,
                average_error_RMS_cm=math.sqrt(average),algebraic_shared_error_RMS_cm=math.sqrt(shared),
                shared_error_fraction=shared/average,normalized_cue=d/reach,
                normalized_actual_error=math.sqrt(average)/reach))
    summary={}
    for side in ('L','R'):
        selected=[r for r in rows if r['side']==side]
        x=np.array([r['normalized_cue'] for r in selected]);y=np.array([r['normalized_actual_error'] for r in selected])
        spearman=float(np.corrcoef(rankdata(x),rankdata(y))[0,1])
        pairs=[]
        for speaker in sorted({r['speaker_id'] for r in selected}):
            pair=[r for r in selected if r['speaker_id']==speaker];assert len(pair)==2
            dx=pair[1]['normalized_cue']-pair[0]['normalized_cue'];dy=pair[1]['normalized_actual_error']-pair[0]['normalized_actual_error']
            pairs.append(dict(speaker_id=speaker,clips=[r['clip'] for r in pair],cue_difference=dx,error_difference=dy,
                concordant=bool(dx*dy>0),tie=bool(dx*dy==0)))
        fields=('pair_separation_RMS_cm','average_error_RMS_cm','algebraic_shared_error_RMS_cm','shared_error_fraction')
        summary[side]=dict(source_count=8,rank_spearman_descriptive=spearman,
            within_speaker_pairs=pairs,within_speaker_concordant=sum(p['concordant'] for p in pairs),
            ranges={field:dict(min=min(r[field] for r in selected),mean=float(np.mean([r[field] for r in selected])),
                max=max(r[field] for r in selected)) for field in fields})
    for b in inputs:budget();verified(b)
    assert len(rows)==16 and 'torch' not in sys.modules
    result=dict(status='REFERENCE_POSITION_TWO_DRAW_CUE_AUDIT_COMPLETE_NOT_CALIBRATED',rows=rows,summary=summary,
        independent_FK_cases=16,max_matrix_quaternion_FK_difference_m=max_fk_error,
        no_new_reference_or_threshold=True,labels_read=0,new_models=0,new_samples=0,AD=0,updates=0,
        mean_motion_exports=0,old_metric_producer_calls=0,CPU_seconds=time.monotonic()-started,queued_actions=[])
    save('result_v1.json',result)
    print(json.dumps(dict(status=result['status'],summary=summary,seconds=result['CPU_seconds']),ensure_ascii=False))


if __name__=='__main__':main()
