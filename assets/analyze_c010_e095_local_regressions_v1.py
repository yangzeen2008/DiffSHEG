"""Localize saved E14 costs and angular/world-motion co-occurrence, CPU only."""
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT/'logs/c010_e095_direction_cost_CPU_20261102'
STEP=ROOT/'logs/c010_e095_step_accumulation_CPU_20261102'
DEFS=ROOT/'logs/c010_e095_regional_jerk_20261102/region_definition_v1.json'
OUT=ROOT/'logs/c010_e095_local_regressions_CPU_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def category(r):
    key=r['metric']
    if r['family']=='world_hand_errors':return 'world_hand'
    suffix=key.split('/')[-1]
    if suffix in ('left_arm','right_arm'):return 'direct_arm'
    if suffix=='all':return 'mixed_all_gesture'
    if suffix in ('left_fingers','right_fingers','face','mouth_jaw','other_face'):return 'face_or_fingers'
    raise ValueError('Unclassified old regression '+key)


def main():
    assert not OUT.exists(),'Exclusive saved-regression localization'
    began=time.monotonic()
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    assert read(PREV/'independent_readback_v1.json')['status']=='PASS'
    oldplan=read(PREV/'plan_v1.json');label_binding=oldplan['label_binding']
    profiles=read(PREV/'saved_output_profiles_v1.json')['profiles'];costs=read(PREV/'all_original_cost_comparisons_v1.json')['records']
    paths=[Path(__file__),DEFS,PREV/'plan_v1.json',PREV/'saved_output_profiles_v1.json',PREV/'all_original_cost_comparisons_v1.json',
        PREV/'amplitude_reference_readback_v1.json',PREV/'independent_readback_v1.json',PREV/'final_handoff_v1.json',STEP/'actual_nodes_v1.npz',
        ROOT/'paper-workbench/records/2026-11-02-c010-position-protection-tradeoff.md',ROOT/'paper-workbench/records/2026-10-31-c010-reference-position-reliability.md']
    bindings=[binding(p) for p in paths]+[label_binding]
    for b in bindings:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    OUT.mkdir()
    save('plan_v1.json',dict(status='FROZEN_BEFORE_NEW_LOCAL_GEOMETRY',inputs=bindings,case=oldplan['case'],label_binding=label_binding,
        scope='All3 fixed models,all6 native10-frame blocks plus full60,both arms/hands; all old578 comparisons retained',
        primary=dict(model='low_lr',hand='RightHand',span='40:50',reason='Previously exposed largest world RMS amplitude error increase; not a blind selection'),
        classification='Preserve old53 lowLR and97 control strict regressions; classify direct arms,face/fingers,all-gesture aggregate,world hands without merging them into independent cases',
        local_context='Within each native10-frame span, local SO3 jerk uses7 wholly internal stencils, not the old whole60 interior support or actual-window mask; per-block pose and raw angular/world amplitudes retained',
        geometry='Original fixed-zero-root/unmodeled-identity skeleton. World hand origin is sum of incoming bone vectors on root-to-hand path; no joint substitutions or candidate motion.',
        amplitude_identity='Unique unordered Euclidean pair RMS squared = 2*n/(n-1)*mean||p-mean(p)||^2. Centered bone-vector Gram diagonal/cross terms sum to this energy; each world bone vector depends on its ancestors, not a joint-causal effect.',
        position_context='Existing pose error partitioned as squared mean residual plus centered residual, all original full/interior/seam masks. Descriptive, no new confidence or reference switch.',
        old_metric_parity='Check42 angular amplitudes and156 old world-hand fields from original3 profiles, do not call old metric producer or re-evaluate the full quality gate',
        label_scope='Same one already-open label source: one structured read in main and one in independent audit; hash-byte reads separate. No new sources or training labels.',
        model_calls=0,new_sampling=0,new_metric_producer_calls=0,parameter_updates=0,CPU_seconds=120,RSS_cap_bytes=2<<30,output_bytes_cap=16<<20,queued_actions=[]))
    def budget():assert time.monotonic()-began<120 and psutil.Process().memory_info().rss<2<<30
    classified=[dict(r,category=category(r)) for r in costs if r['increased']]
    counts={m:dict(Counter(r['category'] for r in classified if r['model']==m)) for m in ('control','low_lr')}
    assert sum(counts['low_lr'].values())==53 and sum(counts['control'].values())==97
    with np.load(STEP/'actual_nodes_v1.npz',allow_pickle=False) as z:
        motions={m:np.concatenate((z[m][0,50,:30],*[z[m][w,50,20:30] for w in (1,2,3)]),axis=0).astype(np.float64) for m in ('e9','control','low_lr')}
    # First structured label parse only after frozen selection and fixed outputs.
    label=read(label_binding['path']);assert label['identity']==oldplan['case']
    target=np.asarray(label['target'],dtype=np.float64);stats={k:np.asarray(v,dtype=np.float64) for k,v in label['statistics'].items()}
    definitions=read(DEFS);names=definitions['joint_names'];groups={side:definitions['groups'][side] for side in ('left_arm','right_arm')}
    aa=lambda x:(x[:,:141]*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
    rotations={m:Rotation.from_rotvec(aa(x).reshape(-1,3)).as_matrix().reshape(60,47,3,3) for m,x in dict(motions,gt=target).items()}
    source=label['source'];mapping={node:i for i,node in enumerate(source['joint_nodes'])};C=np.array([[1.,0,0],[0,0,-1],[0,1.,0]])
    positions={};bones={};paths={}
    for hand,canonical in (('LeftHand','LHand'),('RightHand','RHand')):
        node=source['joint_nodes'][names.index(canonical)];path=[]
        while source['nodes'][node]['parent']>=0:path.append(node);node=source['nodes'][node]['parent']
        paths[hand]=list(reversed(path))
    for m,rot in rotations.items():
        local=np.broadcast_to(np.eye(3),(60,len(source['nodes']),3,3)).copy();local[:,source['joint_nodes']]=rot
        world=np.empty_like(local);pos=np.zeros((60,len(source['nodes']),3));edge=np.zeros_like(pos)
        for i,node in enumerate(source['nodes']):
            parent=node['parent']
            if parent<0:world[:,i]=local[:,i]
            else:
                world[:,i]=world[:,parent]@local[:,i];edge[:,i]=np.einsum('tij,j->ti',world[:,parent],np.asarray(node['offset'],dtype=np.float64)/100)
                pos[:,i]=pos[:,parent]+edge[:,i]
        positions[m]=pos@C.T;bones[m]=edge@C.T
        for hand,path in paths.items():assert np.max(np.abs(bones[m][:,path].sum(axis=1)-positions[m][:,path[-1]]))<1e-12
    spans=[(s,s+10) for s in range(0,60,10)]+[(0,60)]
    amplitudes={};cells=[];gram_rows=[];position_rows=[];parity=[]
    def close(a,b):
        parity.append(abs(float(a)-float(b)));assert math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-8),(a,b)
    def angular_amplitude(rot,start,stop,ids):
        r=rot[start:stop][:,ids];rel=np.swapaxes(r[:,None],-1,-2)@r[None,:]
        angle=Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude();return float(np.sqrt(np.mean(angle*angle)))
    def local_jerk(rot):
        relative=np.swapaxes(rot[:-1],-1,-2)@rot[1:];v=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(len(rot)-1,47,3)
        return np.diff(v,n=2,axis=0)*15**3
    for m in ('e9','control','low_lr','gt'):
        for side,hand in (('left_arm','LeftHand'),('right_arm','RightHand')):
            ids=groups[side];node=paths[hand][-1]
            for start,stop in spans:
                n=stop-start;pp=positions[m][start:stop,node];centered=pp-pp.mean(0,keepdims=True);i,j=np.triu_indices(n,1)
                distances=np.linalg.norm(pp[i]-pp[j],axis=-1)*100;pair_rms=float(np.sqrt(np.mean(distances*distances)));max_pair=float(distances.max())
                factor=2*n/(n-1)*10000;path=paths[hand];v=bones[m][start:stop][:,path];v=v-v.mean(axis=0,keepdims=True)
                gram=np.einsum('tix,tjx->ij',v,v)/n*factor
                assert math.isclose(gram.sum(),pair_rms**2,rel_tol=1e-10,abs_tol=1e-10)
                gtaa=rotations['gt'][start:stop][:,ids];pred=rotations[m][start:stop][:,ids]
                rel=np.swapaxes(pred,-1,-2)@gtaa;angle=Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude()
                jj=local_jerk(rotations[m][start:stop]);jenergy=float(np.mean(np.sum(jj[:,ids]**2,axis=-1)))
                aamp=angular_amplitude(rotations[m],start,stop,ids)
                amplitudes[m,side,start,stop]=dict(angular_amplitude=aamp,world_pairwise_RMS_cm=pair_rms,world_max_pairwise_cm=max_pair,
                    local_pose_MSE=float(np.mean(angle*angle)),local_jerk_energy=jenergy)
                gram_rows.append(dict(model=m,hand=hand,start=start,stop=stop,nodes=path,
                    incoming_bones=[dict(node=k,name=source['nodes'][k]['name'],parent=source['nodes'][source['nodes'][k]['parent']]['name']) for k in path],
                    gram=gram.tolist(),diagonal_energy=float(np.trace(gram)),cross_energy=float(gram.sum()-np.trace(gram)),pairwise_energy=pair_rms**2))
                if m!='gt':
                    gtamp=angular_amplitude(rotations['gt'],start,stop,ids);family='full' if stop-start==60 else 'block'
                    close(abs(aamp-gtamp),profiles[m]['native173'][f'amplitude_absolute_error/{family}/{start}:{stop}/gesture_pairwise_rms_radians/{side}'])
            if m!='gt':
                pp=positions[m][:,node];gg=positions['gt'][:,node]
                for region in ('full','seam','interior'):
                    mask=np.ones(60,dtype=bool) if region=='full' else np.isin(np.arange(60),(30,40,50))
                    if region=='interior':mask=~mask
                    residual=(pp-gg)[mask]*100;bias=residual.mean(0);center=residual-bias;total=float(np.mean(np.sum(residual*residual,axis=-1)))
                    bias2=float(np.dot(bias,bias));center2=float(np.mean(np.sum(center*center,axis=-1)))
                    assert abs(total-bias2-center2)<1e-9
                    close(math.sqrt(total),profiles[m]['world_hand_errors'][f'position_RMS_error_cm/{region}/{hand}'])
                    position_rows.append(dict(model=m,hand=hand,region=region,total_error_energy_cm2=total,mean_residual_energy_cm2=bias2,centered_residual_energy_cm2=center2))
        budget()
    for m in ('control','low_lr'):
        for side,hand in (('left_arm','LeftHand'),('right_arm','RightHand')):
            for start,stop in spans:
                a=amplitudes['e9',side,start,stop];b=amplitudes[m,side,start,stop];g=amplitudes['gt',side,start,stop]
                angular_error=lambda v:abs(v['angular_amplitude']-g['angular_amplitude'])
                world_error=lambda v:abs(v['world_pairwise_RMS_cm']-g['world_pairwise_RMS_cm'])
                row=dict(model=m,side=side,hand=hand,start=start,stop=stop,baseline=a,candidate=b,target=g,
                    angular_error_baseline=angular_error(a),angular_error_candidate=angular_error(b),world_error_baseline=world_error(a),world_error_candidate=world_error(b),
                    angular_error_increased=angular_error(b)>angular_error(a),world_error_increased=world_error(b)>world_error(a),local_jerk_decreased=b['local_jerk_energy']<a['local_jerk_energy'],
                    angular_over_GT_baseline=a['angular_amplitude']>g['angular_amplitude'],angular_over_GT_candidate=b['angular_amplitude']>g['angular_amplitude'],
                    world_over_GT_baseline=a['world_pairwise_RMS_cm']>g['world_pairwise_RMS_cm'],world_over_GT_candidate=b['world_pairwise_RMS_cm']>g['world_pairwise_RMS_cm'])
                cells.append(row)
                for quantity,tag in (('world_pairwise_RMS_cm','pairwise_RMS_absolute_GT_error_cm'),('world_max_pairwise_cm','max_pairwise_absolute_GT_error_cm')):
                    for model,val in (('e9',a),(m,b)):
                        close(abs(val[quantity]-g[quantity]),profiles[model]['world_hand_errors'][f'{tag}/{start}:{stop}/{hand}'])
    # Preserve all original world derivative costs too; do not replace old scores.
    for m in ('e9','control','low_lr'):
        for hand in paths:
            node=paths[hand][-1];a=positions[m][:,node];b=positions['gt'][:,node]
            for order,tag in ((1,'speed_RMS_absolute_GT_error_m_s'),(2,'acceleration_RMS_absolute_GT_error_m_s2'),(3,'jerk_RMS_absolute_GT_error_m_s3')):
                da=np.diff(a,n=order,axis=0)*15**order;db=np.diff(b,n=order,axis=0)*15**order;end=np.arange(order,60)
                seam=np.zeros(len(end),dtype=bool)
                for boundary in (30,40,50):seam|=(end-order<boundary)&(end>=boundary)
                for region,mask in (('full',np.ones_like(seam)),('seam',seam),('interior',~seam)):
                    error=abs(np.sqrt(np.mean(np.sum(da[mask]**2,axis=-1)))-np.sqrt(np.mean(np.sum(db[mask]**2,axis=-1))))
                    close(error,profiles[m]['world_hand_errors'][f'{tag}/{region}/{hand}'])
    assert len(cells)==28 and len(gram_rows)==56 and len(position_rows)==18
    overlaps={}
    for m in ('control','low_lr'):
        local=[r for r in cells if r['model']==m and r['stop']-r['start']==10]
        overlaps[m]=dict(native_block_cells=len(local),angular_regressions=sum(r['angular_error_increased'] for r in local),
            angular_regressions_with_jerk_decrease=sum(r['angular_error_increased'] and r['local_jerk_decreased'] for r in local),
            world_RMS_regressions=sum(r['world_error_increased'] for r in local),world_RMS_regressions_with_jerk_decrease=sum(r['world_error_increased'] and r['local_jerk_decreased'] for r in local),
            world_regression_with_angular_improvement=sum(r['world_error_increased'] and not r['angular_error_increased'] for r in local))
    np.savez_compressed(OUT/'world_positions_and_bones_v1.npz',**{m:positions[m] for m in positions},**{m+'_bones':bones[m] for m in bones})
    save('classified_original_regressions_v1.json',dict(records=classified,counts=counts));save('local_cells_v1.json',dict(records=cells))
    save('world_bone_gram_v1.json',dict(records=gram_rows));save('position_error_partition_v1.json',dict(records=position_rows))
    result=dict(status='COMPLETE_SAVED_LOCAL_COST_AND_GEOMETRY_LOCALIZATION_NOT_CAUSAL_REPAIR',regression_counts=counts,cooccurrence=overlaps,
        old_scalar_parity_checks=len(parity),old_scalar_parity_max=max(parity),seconds=time.monotonic()-began,
        structured_label_payload_parses=1,unique_existing_label_sources=1,new_model_calls=0,new_metric_producer_calls=0,new_sampling=0,parameter_updates=0,queued_actions=[])
    save('local_regression_result_v1.json',result)
    for b in bindings:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<16<<20
    print(json.dumps(dict(result=result,lowLR_cells=[r for r in cells if r['model']=='low_lr' and r['stop']-r['start']==10],primary_gram=[r for r in gram_rows if r['hand']=='RightHand' and r['start']==40 and r['stop']==50]),ensure_ascii=False))


if __name__=='__main__':main()
