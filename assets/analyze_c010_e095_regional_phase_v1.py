"""Fixed boundary/interior split of the new same-region saved-path comparison."""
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
FIELDS=('paired_error_energy','prediction_self_energy','target_self_energy','cross_alignment')


def read(p):return json.loads(p.read_text('utf8'))


def binding(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    started=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    worker=read(OUT/'worker_result_v1.json');d=read(OUT/'region_definition_v1.json')
    prior=read(OUT/'saved_path_alignment_result_v1.json');assert prior['new_model_calls']==0
    bound=read(OUT/'saved_path_alignment_plan_v1.json')['inputs'][:6]
    for b in bound:assert binding(Path(b['path']))==b
    save('phase_plan_v1.json',dict(status='FROZEN_BEFORE_PHASE_PAYLOADS',inputs=bound+[binding(Path(__file__))],
        scope='Same3 models/5 sources/first4 windows/8t/2noise and3 paths as completed alignment; no selection',
        phases=dict(cold_committed='window0 jerk indices0:27, endpoints3..29',
            conditioned_boundary='windows1..3 indices17:20, endpoints20..22 crossing prefix/new frames',
            conditioned_interior='windows1..3 indices20:27, endpoints23..29 wholly inside new10 frames'),
        exact_recomposition='Committed energy = .25*cold + .75*(12/19*conditioned_boundary + 7/19*conditioned_interior)',
        units='same local SO3 vector frame-jerk energy, equal region joints, common unperturbed target',
        no_stitched_output_claim=True,no_new_quality_gate=True,new_model_calls=0,new_label_bank_reads=0,
        parameter_updates=0,seconds_cap=60,queued_actions=[]))
    mean=np.asarray(d['mean'],dtype=np.float32);std=np.asarray(d['std'],dtype=np.float32)
    def jerk(x):
        aa=(x.astype(np.float32)*std+mean).astype(np.float64).reshape(34,47,3)
        q=Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(34,47,4)
        rot=Rotation.from_quat(q[:-1].reshape(-1,4)).inv()*Rotation.from_quat(q[1:].reshape(-1,4))
        return np.diff(rot.as_rotvec().reshape(33,47,3),n=2,axis=0)
    targets={};items=[]
    for cap in worker['captures']:
        assert time.monotonic()-started<60
        path=Path(cap['output']['path']);assert binding(path)==cap['output']
        with np.load(path,allow_pickle=False) as z:
            for i,index in enumerate(z['indices'].tolist()):
                if cap['stratum']=='no_prefix':
                    if index not in targets:targets[index]=z['target_gesture'][i].copy()
                    else:assert np.array_equal(targets[index],z['target_gesture'][i])
                if (index%1000==0)==(cap['stratum']=='no_prefix'):
                    items.append(dict(model=cap['model'],source=index//1000,window=index%1000,path='GT_bridge',
                        draw=[cap['seed'],cap['flow_time']],motion=z['predicted_gesture'][i].copy()))
    for m in ('e9','control','low_lr'):
        for path in ('teacher','rolling'):
            x=np.load(OLD/(m+'_'+path+'.npy'),mmap_mode='r',allow_pickle=False)
            for s in range(5):
                for w in range(4):items.append(dict(model=m,source=s,window=w,path=path,draw=None,motion=x[s,w,:,:141].copy()))
    assert len(items)==1080 and len(targets)==20
    target_j={i:jerk(x) for i,x in targets.items()};rows=[]
    for item in items:
        assert time.monotonic()-started<60
        jp=jerk(item['motion']);jt=target_j[item['source']*1000+item['window']]
        phases=[('cold_committed',slice(0,27))] if item['window']==0 else [
            ('conditioned_boundary',slice(17,20)),('conditioned_interior',slice(20,27))]
        for phase,sl in phases:
            for region,ids in d['groups'].items():
                a=jp[sl][:,ids];b=jt[sl][:,ids]
                rows.append({k:v for k,v in item.items() if k!='motion'}|dict(phase=phase,region=region,
                    paired_error_energy=float(np.mean(np.sum((a-b)**2,axis=-1))),
                    prediction_self_energy=float(np.mean(np.sum(a*a,axis=-1))),
                    target_self_energy=float(np.mean(np.sum(b*b,axis=-1))),cross_alignment=float(np.mean(np.sum(a*b,axis=-1)))))
    avg=lambda v:math.fsum(v)/len(v)
    bywindow=defaultdict(list)
    for r in rows:bywindow[tuple(r[k] for k in ('model','source','window','path','phase','region'))].append(r)
    cells={k:{f:avg([r[f] for r in v]) for f in FIELDS} for k,v in bywindow.items()}
    source={}
    for m,s,w,path,phase,region in cells:
        k=(m,s,path,phase,region)
        if k not in source:
            windows=(0,) if phase=='cold_committed' else (1,2,3)
            source[k]={f:avg([cells[m,s,i,path,phase,region][f] for i in windows]) for f in FIELDS}
    comparisons=[];pooled=[]
    for candidate in ('control','low_lr'):
        for path in ('GT_bridge','teacher','rolling'):
            for phase in ('cold_committed','conditioned_boundary','conditioned_interior'):
                for region in d['groups']:
                    def compare(a,b):
                        return {f:dict(baseline=a[f],candidate=b[f],delta=b[f]-a[f],percent_change=100*(b[f]/a[f]-1) if a[f] else None) for f in FIELDS}
                    for s in range(5):comparisons.append(dict(candidate=candidate,path=path,phase=phase,region=region,source=s,
                        readouts=compare(source['e9',s,path,phase,region],source[candidate,s,path,phase,region])))
                    average=lambda m:{f:avg([source[m,s,path,phase,region][f] for s in range(5)]) for f in FIELDS}
                    pooled.append(dict(candidate=candidate,path=path,phase=phase,region=region,readouts=compare(average('e9'),average(candidate))))
    prior_rows=read(OUT/'saved_path_alignment_rows_v1.json')['records'];check_count=0;maximum=0.
    prior_cells=defaultdict(list)
    for r in prior_rows:
        if r['scope']=='committed':prior_cells[tuple(r[k] for k in ('model','source_axis','window_axis','path','region'))].append(r)
    for (m,s,w,path,region),values in prior_cells.items():
        for f in FIELDS:
            a=avg([v[f] for v in values])
            if w==0:b=cells[m,s,w,path,'cold_committed',region][f]
            else:b=(12*cells[m,s,w,path,'conditioned_boundary',region][f]+7*cells[m,s,w,path,'conditioned_interior',region][f])/19
            maximum=max(maximum,abs(a-b));check_count+=1
            assert math.isclose(a,b,rel_tol=2e-6,abs_tol=3e-8),(m,s,w,path,region,f,a,b)
    save('phase_rows_v1.json',dict(records=rows))
    save('phase_result_v1.json',dict(status='COMPLETE_SAVED_PHASE_SPLIT',pooled=pooled,sources=comparisons,
        rows=len(rows),recomposition_checks=check_count,recomposition_max_difference=maximum,
        seconds=time.monotonic()-started,new_model_calls=0,new_label_bank_reads=0,parameter_updates=0,queued_actions=[]))
    print(json.dumps(dict(status='PASS',seconds=time.monotonic()-started,recomposition_checks=check_count,
        arms=[dict(candidate=r['candidate'],path=r['path'],phase=r['phase'],
            error=r['readouts']['paired_error_energy']['percent_change'],self=r['readouts']['prediction_self_energy']['percent_change']) for r in pooled if r['region']=='arms']),ensure_ascii=False))


if __name__=='__main__':main()
