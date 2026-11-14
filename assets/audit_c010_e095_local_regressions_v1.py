"""Independent quaternion FK and unordered-pair Gram audit of local costs."""
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_local_regressions_CPU_20261102'
PREV=ROOT/'logs/c010_e095_direction_cost_CPU_20261102'
STEP=ROOT/'logs/c010_e095_step_accumulation_CPU_20261102'
DEFS=ROOT/'logs/c010_e095_regional_jerk_20261102/region_definition_v1.json'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=read(OUT/'plan_v1.json');result=read(OUT/'local_regression_result_v1.json')
    for b in p['inputs']:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    save('audit_plan_v1.json',dict(status='FROZEN_BEFORE_QUATERNION_GEOMETRY_READBACK',
        inputs=[binding(Path(__file__)),binding(OUT/'local_cells_v1.json'),binding(OUT/'world_bone_gram_v1.json'),binding(OUT/'local_regression_result_v1.json')],
        scope='All4 geometries,all56 hand/spans,all28 comparison cells,all18 position partitions and150 original regressions',
        method='Quaternion-chain FK instead of matrix FK; unordered-pair bone differences instead of centered-covariance Gram; direct quaternion local pose/amplitude/jerk',
        label_scope='Same single existing source, one additional structured parse for independent audit; raw digest reads separate',
        model_calls=0,new_metric_producer_calls=0,new_sampling=0,parameter_updates=0,seconds_cap=120,queued_actions=[]))
    label=read(p['label_binding']['path']);assert label['identity']==p['case'];defs=read(DEFS);names=defs['joint_names']
    stats={k:np.asarray(v,dtype=np.float64) for k,v in label['statistics'].items()};target=np.asarray(label['target'],dtype=np.float64)
    with np.load(STEP/'actual_nodes_v1.npz',allow_pickle=False) as z:motions={m:np.concatenate((z[m][0,50,:30],*[z[m][w,50,20:30] for w in (1,2,3)]),axis=0).astype(np.float64) for m in ('e9','control','low_lr')}
    motions['gt']=target;source=label['source'];mapping={node:i for i,node in enumerate(source['joint_nodes'])}
    aa=lambda v:(v[:,:141]*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
    quats={m:Rotation.from_rotvec(aa(v).reshape(-1,3)).as_quat().reshape(60,47,4) for m,v in motions.items()}
    positions={};bones={};count=0;maximum=0.;FK_count=0;FK_max=0.
    def verify(a,b):
        nonlocal count,maximum
        av=np.asarray(a,dtype=np.float64);bv=np.asarray(b,dtype=np.float64);gap=float(np.max(np.abs(av-bv)))
        count+=av.size;maximum=max(maximum,gap);assert np.allclose(av,bv,rtol=2e-9,atol=2e-8),(gap,av,bv)
    for m,q in quats.items():
        world=[];pos=[];edge=[]
        for i,node in enumerate(source['nodes']):
            local=Rotation.from_quat(q[:,mapping[i]]) if i in mapping else Rotation.identity(60)
            parent=node['parent']
            if parent<0:world.append(local);pos.append(np.zeros((60,3)));edge.append(np.zeros((60,3)))
            else:
                world.append(world[parent]*local);v=world[parent].apply(np.broadcast_to(np.asarray(node['offset'],dtype=np.float64)/100,(60,3)))
                edge.append(v);pos.append(pos[parent]+v)
        convert=lambda x:np.stack((x[...,0],-x[...,2],x[...,1]),axis=-1)
        positions[m]=convert(np.stack(pos,axis=1));bones[m]=convert(np.stack(edge,axis=1))
    with np.load(OUT/'world_positions_and_bones_v1.npz',allow_pickle=False) as z:
        for m in motions:
            for arr,key in ((positions[m],m),(bones[m],m+'_bones')):
                diff=float(np.max(np.abs(arr-z[key])));FK_max=max(FK_max,diff);FK_count+=arr.size;verify(arr,z[key])
    grams=read(OUT/'world_bone_gram_v1.json')['records'];derived={};gram_checks=0;gram_max=0.
    for r in grams:
        m=r['model'];a,b=r['start'],r['stop'];nodes=r['nodes'];i,j=np.triu_indices(b-a,1)
        bone_delta=(bones[m][a+i][:,nodes]-bones[m][a+j][:,nodes])*100
        gram=np.einsum('pix,pjx->ij',bone_delta,bone_delta)/len(i)
        gap=float(np.max(np.abs(gram-np.asarray(r['gram']))));gram_max=max(gram_max,gap);gram_checks+=gram.size;verify(gram,r['gram'])
        pp=positions[m][a:b,nodes[-1]];dist=np.linalg.norm(pp[i]-pp[j],axis=-1)*100
        pair=float(np.sqrt(np.mean(dist*dist)))
        verify(r['diagonal_energy'],np.trace(gram));verify(r['cross_energy'],gram.sum()-np.trace(gram));verify(r['pairwise_energy'],pair*pair);verify(pair*pair,gram.sum())
        side='left_arm' if r['hand']=='LeftHand' else 'right_arm';ids=defs['groups'][side];q=quats[m][a:b];g=quats['gt'][a:b]
        ordered_i,ordered_j=np.indices((b-a,b-a));qp=q[:,ids]
        relative=(Rotation.from_quat(qp[ordered_i].reshape(-1,4)).inv()*Rotation.from_quat(qp[ordered_j].reshape(-1,4))).magnitude()
        angular=float(np.sqrt(np.mean(relative*relative)))
        pose=(Rotation.from_quat(q[:,ids].reshape(-1,4)).inv()*Rotation.from_quat(g[:,ids].reshape(-1,4))).magnitude()
        velocity=(Rotation.from_quat(q[:-1].reshape(-1,4)).inv()*Rotation.from_quat(q[1:].reshape(-1,4))).as_rotvec().reshape(b-a-1,47,3)
        jerk=(velocity[2:]-2*velocity[1:-1]+velocity[:-2])*15**3
        derived[m,side,a,b]=dict(angular_amplitude=angular,world_pairwise_RMS_cm=pair,world_max_pairwise_cm=float(dist.max()),
            local_pose_MSE=float(np.mean(pose*pose)),local_jerk_energy=float(np.mean(np.sum(jerk[:,ids]**2,axis=-1))))
    cell_rows=read(OUT/'local_cells_v1.json')['records'];cells=0
    for r in cell_rows:
        a,b=r['start'],r['stop'];side=r['side'];values=[derived[m,side,a,b] for m in ('e9',r['model'],'gt')]
        for tag,expected in zip(('baseline','candidate','target'),values):
            for k,v in expected.items():verify(r[tag][k],v);cells+=1
        base,cand,gt=values;ae=lambda v:abs(v['angular_amplitude']-gt['angular_amplitude']);we=lambda v:abs(v['world_pairwise_RMS_cm']-gt['world_pairwise_RMS_cm'])
        for k,v in dict(angular_error_baseline=ae(base),angular_error_candidate=ae(cand),world_error_baseline=we(base),world_error_candidate=we(cand)).items():verify(r[k],v)
        assert r['angular_error_increased']==(ae(cand)>ae(base)) and r['world_error_increased']==(we(cand)>we(base)) and r['local_jerk_decreased']==(cand['local_jerk_energy']<base['local_jerk_energy'])
        for side_key,member in (('baseline',base),('candidate',cand)):
            assert r['angular_over_GT_'+side_key]==(member['angular_amplitude']>gt['angular_amplitude'])
            assert r['world_over_GT_'+side_key]==(member['world_pairwise_RMS_cm']>gt['world_pairwise_RMS_cm'])
    for r in read(OUT/'position_error_partition_v1.json')['records']:
        m=r['model'];hand=r['hand'];node=source['joint_nodes'][names.index('LHand' if hand=='LeftHand' else 'RHand')]
        mask=np.ones(60,dtype=bool) if r['region']=='full' else np.isin(np.arange(60),(30,40,50))
        if r['region']=='interior':mask=~mask
        delta=(positions[m]-positions['gt'])[mask,node]*100;mean=delta.mean(0);total=float(np.mean(np.sum(delta*delta,axis=-1)));bias=float(np.sum(mean*mean))
        verify(r['total_error_energy_cm2'],total);verify(r['mean_residual_energy_cm2'],bias);verify(r['centered_residual_energy_cm2'],np.sum(np.var(delta,axis=0)))
        verify(total,bias+r['centered_residual_energy_cm2'])
    old=read(PREV/'all_original_cost_comparisons_v1.json')['records'];classified=read(OUT/'classified_original_regressions_v1.json')['records']
    assert len(classified)==150 and len(old)==578
    bykey={(r['model'],r['family'],r['metric']):r for r in old if r['increased']};counts={m:Counter() for m in ('control','low_lr')}
    for r in classified:
        assert {k:r[k] for k in bykey[r['model'],r['family'],r['metric']]}==bykey[r['model'],r['family'],r['metric']]
        suffix=r['metric'].split('/')[-1]
        cat='world_hand' if r['family']=='world_hand_errors' else 'direct_arm' if suffix in ('left_arm','right_arm') else 'mixed_all_gesture' if suffix=='all' else 'face_or_fingers'
        assert cat==r['category'];counts[r['model']][cat]+=1
    assert {m:dict(v) for m,v in counts.items()}==result['regression_counts']
    for m in counts:
        rows=[r for r in cell_rows if r['model']==m and r['stop']-r['start']==10]
        expected=dict(native_block_cells=len(rows),angular_regressions=sum(r['angular_error_increased'] for r in rows),
            angular_regressions_with_jerk_decrease=sum(r['angular_error_increased'] and r['local_jerk_decreased'] for r in rows),
            world_RMS_regressions=sum(r['world_error_increased'] for r in rows),world_RMS_regressions_with_jerk_decrease=sum(r['world_error_increased'] and r['local_jerk_decreased'] for r in rows),
            world_regression_with_angular_improvement=sum(r['world_error_increased'] and not r['angular_error_increased'] for r in rows))
        assert expected==result['cooccurrence'][m]
    for b in p['inputs']:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    assert time.monotonic()-began<120
    receipt=dict(status='PASS',scalar_checks=count,maximum_absolute_difference=maximum,independent_FK_scalars=FK_count,independent_FK_max_meters=FK_max,
        unordered_pair_Gram_scalar_checks=gram_checks,unordered_pair_Gram_max_difference=gram_max,local_cell_scalar_checks=cells,
        original_regression_rows=150,structured_label_payload_parses=1,unique_existing_label_sources=1,
        seconds=time.monotonic()-began,new_model_calls=0,new_metric_producer_calls=0,new_sampling=0,parameter_updates=0,queued_actions=[])
    save('independent_readback_v1.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':main()
