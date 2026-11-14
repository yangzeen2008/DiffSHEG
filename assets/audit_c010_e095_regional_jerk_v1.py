"""Independent saved-capture quaternion readback and fixed saved-path alignment.

CPU only. No model, dataset bank, fitting, default change, or original full
quality profile. Freeze alignment support before loading old motion payloads.
"""
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_regional_jerk_20261102'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
MODELS=('e9','control','low_lr')
FIELDS=('paired_error_energy','prediction_self_energy','target_self_energy','cross_alignment')


def read(p):return json.loads(p.read_text('utf8'))


def binding(p):
    raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    import psutil
    protocol=read(OUT/'protocol_v1.json');worker=read(OUT/'worker_result_v1.json')
    definitions=read(OUT/'region_definition_v1.json');owner=read(OUT/'owner_result_v1.json')
    assert owner['exit_code']==0 and owner['worker_tree_exited'] and worker['model_calls']==192
    report=read(OLD/'report.json')
    files=[OLD/(m+'_'+mode+'.npy') for m in MODELS for mode in ('teacher','rolling')]
    bindings=[binding(p) for p in files]
    for b in bindings:
        stem=Path(b['path']).stem;m,mode=stem.rsplit('_',1)
        assert b['sha256']==report['evaluation'][m]['outputs'][mode]
    save('saved_path_alignment_plan_v1.json',dict(status='FROZEN_BEFORE_SAVED_MOTION_PAYLOADS',
        inputs=bindings+[binding(Path(__file__)),binding(OLD/'report.json')],
        support='All5 existing sources, first4 of20 windows, all3 models, both already-open teacher and rolling arrays; no selection by results',
        bridge_draws='All8 old times and both old seeds; cold window0 no_prefix; later windows GT20_std002',
        common_target='Recover original unperturbed normalized target from no_prefix captures; no label-bank reload',
        primary='Committed-window endpoint mask: cold jerk endpoints3..29, later endpoints20..29; original temporal weights retained',
        descriptive='Also original 34-frame endpoint support including4 lookahead frames; no time/weight search',
        regions=list(definitions['groups']),
        readouts=list(FIELDS),
        aggregation='Within path/source/window average all available bridge draws, then equal4 windows and equal5 sources; no original .2/.8 mixture in this alignment',
        seed_boundary='Old sampler batch5 seed1234+window offset is not matched to bridge seeds; teacher GT prefix is unperturbed, bridge GT20 has original .02 noise',
        history_boundary='Rolling uses each model own previous[10:30]; teacher uses GT; neither is a causal intervention with trajectories/states fixed',
        quaternion_audit_absolute=1e-5,quaternion_audit_relative=.002,
        seconds_cap=120,RSS_cap_bytes=2<<30,new_model_calls=0,new_label_bank_reads=0,parameter_updates=0,queued_actions=[]))
    mean=np.asarray(definitions['mean'],dtype=np.float32);std=np.asarray(definitions['std'],dtype=np.float32)
    jw=np.asarray(definitions['original_joint_weights'],dtype=np.float64)
    groups=definitions['groups']
    def budget():
        assert time.monotonic()-began<120 and psutil.Process().memory_info().rss<2<<30
    def jerk(value):
        # Match the exported float32 normalization, then use an independent
        # quaternion product/log implementation instead of Torch matrix log.
        aa=(value.astype(np.float32)*std+mean).astype(np.float64)
        shape=aa.shape[:-1]+(47,)
        q=Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(shape+(4,))
        a=q[...,:-1,:,:].copy();a[...,:3]*=-1
        b=q[...,1:,:,:]
        v=a[...,3,None]*b[...,:3]+b[...,3,None]*a[...,:3]+np.cross(a[...,:3],b[...,:3])
        w=a[...,3]*b[...,3]-np.sum(a[...,:3]*b[...,:3],axis=-1)
        sign=np.where(w<0,-1.,1.);v*=sign[...,None];w*=sign
        n=np.linalg.norm(v,axis=-1)
        scale=np.full_like(n,2.)
        np.divide(2*np.arctan2(n,w),n,out=scale,where=n>1e-12)
        velocity=v*scale[...,None]
        return np.diff(velocity,n=2,axis=-3)
    def values(jp,jt,weights,ids):
        weight=weights/weights.sum()
        dot=lambda a,b:float(np.sum(np.mean(np.sum(a[:,ids]*b[:,ids],axis=-1),axis=-1)*weight))
        error=jp-jt
        return dict(paired_error_energy=dot(error,error),prediction_self_energy=dot(jp,jp),
                    target_self_energy=dot(jt,jt),cross_alignment=dot(jp,jt))
    rows=read(OUT/'regional_rows_v1.json')['records']
    key=lambda r:tuple(r[k] for k in ('model','cache_index','stratum','seed','flow_time','region'))
    source_rows={key(r):r for r in rows};assert len(source_rows)==11520
    maximum={f:0. for f in FIELDS+('original_weighted_regional_loss','contribution_to_original_loss','original_full_jerk_loss')}
    independent=[];targets={};captured=[];scalar_count=0
    for cap in worker['captures']:
        budget();p=Path(cap['output']['path']);assert binding(p)==cap['output']
        with np.load(p,allow_pickle=False) as bank:
            x=bank['predicted_gesture'];gt=bank['target_gesture'];weights=bank['frame_weights'];indices=bank['indices']
        jp,jt=jerk(x),jerk(gt)
        for i,index in enumerate(indices.tolist()):
            base=dict(model=cap['model'],cache_index=index,source_axis=index//1000,window_axis=index%1000,
                      stratum=cap['stratum'],seed=cap['seed'],flow_time=cap['flow_time'])
            if cap['stratum']=='no_prefix':
                if index in targets:assert np.array_equal(targets[index],gt[i])
                else:targets[index]=gt[i].copy()
            error=(jp[i]-jt[i])**2
            norm=weights[i]/weights[i].sum()
            full=float(np.sum((error.sum(-1)*jw).sum(-1)/jw.sum()*norm)*100/3)
            for region,ids in groups.items():
                val=values(jp[i],jt[i],weights[i],ids)
                regional=float(np.sum((error[:,ids].sum(-1)*jw[ids]).sum(-1)/jw[ids].sum()*norm)*100/3)
                val.update(original_weighted_regional_loss=regional,contribution_to_original_loss=regional*jw[ids].sum()/jw.sum(),original_full_jerk_loss=full)
                old=source_rows[key(dict(**base,region=region))]
                for f,v in val.items():
                    gap=abs(v-old[f]);maximum[f]=max(maximum[f],gap);scalar_count+=1
                    assert gap<=1e-5+.002*abs(old[f]),(base,region,f,v,old[f])
                assert abs(val['paired_error_energy']-(val['prediction_self_energy']+val['target_self_energy']-2*val['cross_alignment']))<1e-10
                independent.append(dict(**base,region=region,**val))
            if (base['window_axis']==0 and cap['stratum']=='no_prefix') or (base['window_axis']>0 and cap['stratum']=='GT20_std002'):
                captured.append((base,x[i].copy(),weights[i].copy()))
    assert len(targets)==20 and len(captured)==960
    save('independent_regional_rows_v1.json',dict(records=independent))
    save('independent_physical_readback_v1.json',dict(status='PASS',compared_scalars=scalar_count,
        predictions=1920,region_rows=11520,maximum_absolute_difference=maximum,
        method='SciPy rotvec to quaternion, explicit Hamilton product and atan2 log, ordinary frame differences; no Torch/model',
        scalar_tolerance='abs1e-5 + rel.002, frozen before this audit',new_model_calls=0,parameter_updates=0))
    tracks={}
    for m in MODELS:
        for mode in ('teacher','rolling'):
            arr=np.load(OLD/(m+'_'+mode+'.npy'),mmap_mode='r',allow_pickle=False)
            assert arr.shape==(5,20,34,192)
            tracks[m,mode]=arr[:,:4,:,:141].copy()
    aligned=[]
    def append(base,path,x,weight):
        jp=jerk(x);jt=jerk(targets[base['cache_index']])
        for scope in ('committed','full34'):
            mask=weight.copy()
            if scope=='committed':mask[27:]=0 # jerk index k ends at frame k+3
            assert mask.sum()>0
            for region,ids in groups.items():
                aligned.append(dict(**base,path=path,scope=scope,region=region,**values(jp,jt,mask,ids)))
    for base,x,weights in captured:
        budget();append(base,'GT_bridge',x,weights)
    for m in MODELS:
        for mode in ('teacher','rolling'):
            for s in range(5):
                for w in range(4):
                    # Identical temporal weights to the saved selected bridge.
                    found=next(t for b,x,t in captured if b['model']==m and b['source_axis']==s and b['window_axis']==w)
                    append(dict(model=m,cache_index=s*1000+w,source_axis=s,window_axis=w,stratum='cold' if w==0 else mode),
                           mode,tracks[m,mode][s,w],found)
    means=lambda v:math.fsum(v)/len(v)
    grouped=defaultdict(list)
    for r in aligned:grouped[tuple(r[k] for k in ('model','source_axis','window_axis','path','scope','region'))].append(r)
    cells={k:{f:means([r[f] for r in v]) for f in FIELDS} for k,v in grouped.items()}
    assert len(cells)==2160 and all(len(v)==(16 if k[3]=='GT_bridge' else 1) for k,v in grouped.items())
    source={}
    for m,s,w,path,scope,region in cells:
        k=(m,s,path,scope,region)
        if k not in source:source[k]={f:means([cells[m,s,i,path,scope,region][f] for i in range(4)]) for f in FIELDS}
    def compare(a,b):
        assert a['target_self_energy']==b['target_self_energy']
        return {f:dict(baseline=a[f],candidate=b[f],delta=b[f]-a[f],percent_change=100*(b[f]/a[f]-1) if a[f] else None) for f in FIELDS}
    comparisons=[];pooled=[]
    for candidate in MODELS[1:]:
        for path in ('GT_bridge','teacher','rolling'):
            for scope in ('committed','full34'):
                for region in groups:
                    for s in range(5):comparisons.append(dict(candidate=candidate,path=path,scope=scope,region=region,source_axis=s,
                        readouts=compare(source['e9',s,path,scope,region],source[candidate,s,path,scope,region])))
                    average=lambda m:{f:means([source[m,s,path,scope,region][f] for s in range(5)]) for f in FIELDS}
                    pooled.append(dict(candidate=candidate,path=path,scope=scope,region=region,readouts=compare(average('e9'),average(candidate))))
    for b in bindings:assert binding(Path(b['path']))==b
    assert len(aligned)==12960
    save('saved_path_alignment_rows_v1.json',dict(records=aligned))
    save('saved_path_alignment_result_v1.json',dict(status='SAVED_PATH_SAME_REGION_SUPPORT_READOUT_COMPLETE_NOT_CAUSAL_ISOLATION',
        pooled=pooled,sources=comparisons,rows=len(aligned),comparisons=len(comparisons),seconds=time.monotonic()-began,
        new_model_calls=0,new_label_bank_reads=0,parameter_updates=0,queued_actions=[]))
    print(json.dumps(dict(status='PASS',seconds=time.monotonic()-began,scalar_checks=scalar_count,
        arm_committed=[r for r in pooled if r['region']=='arms' and r['scope']=='committed']),ensure_ascii=False))


if __name__=='__main__':main()
