"""Decimal direction readback and independent SO3/quaternion-FK output costs."""
import hashlib
import json
import math
import os
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_direction_cost_CPU_20261102'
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
    plan=read(OUT/'plan_v1.json');result=read(OUT/'direction_cost_result_v1.json');directions=read(OUT/'direction_result_v1.json')
    profiles=read(OUT/'saved_output_profiles_v1.json')['profiles'];definitions=read(DEFS)
    for b in plan['inputs']:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    save('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_DIRECTION_COST_AUDIT',
        inputs=[binding(Path(__file__)),binding(OUT/'direction_cost_result_v1.json'),binding(OUT/'saved_output_profiles_v1.json'),binding(DEFS)],
        scope='All saved direction normalizations/blocks/comparisons and578 cost differences; same single old label reread once for independent arm pose/amplitude/jerk and all52 world-hand costs of all3 fixed outputs',
        no_metric_producer_calls=True,no_model_or_trainer_import=True,label_payload_reads=1,unique_new_label_sources=0,seconds_cap=120,parameter_updates=0,queued_actions=[]))
    count=0;maximum=0.
    def verify(a,b,atol=2e-11,rtol=2e-9):
        nonlocal count,maximum
        a=float(a);b=float(b);count+=1;maximum=max(maximum,abs(a-b));assert math.isclose(a,b,abs_tol=atol,rel_tol=rtol),(a,b)
    step_rows=json.loads((STEP/'step_energy_identity_v1.json').read_text('utf8'),parse_float=Decimal)['records']
    nodes=json.loads((STEP/'node_energies_v1.json').read_text('utf8'),parse_float=Decimal)['records']
    nl={tuple(r[k] for k in ('model','window','phase','region','node')):r['energy'] for r in nodes}
    sl={tuple(r[k] for k in ('model','window','phase','region','step')):r for r in step_rows}
    normal=read(OUT/'normalized_step_rows_v1.json')['records'];blocks=read(OUT/'normalized_blocks_v1.json')['records'];bl={}
    with localcontext() as ctx:
        ctx.prec=48
        for r in normal:
            k=tuple(r[k] for k in ('model','window','phase','region'));i=r['step'];a=nl[k+(i-1,)];b=nl[k+(i,)];ss=sl[k+(i,)]['jerk_increment_self'];t=sl[k+(i,)]['jerk_increment_alignment']/2
            for tag,v in dict(energy_before=a,energy_after=b,increment_energy=ss,dot=t,relative_increment=(ss/a).sqrt(),cosine=t/(a*ss).sqrt(),normalized_energy_change=(b-a)/a).items():verify(r[tag],v)
        for r in blocks:
            k=tuple(r[k] for k in ('model','window','phase','region'));lo=r['start_step'];hi=r['stop_step']
            a=sum((nl[k+(i-1,)] for i in range(lo,hi+1)),Decimal(0));ss=sum((sl[k+(i,)]['jerk_increment_self'] for i in range(lo,hi+1)),Decimal(0));t=sum((sl[k+(i,)]['jerk_increment_alignment']/2 for i in range(lo,hi+1)),Decimal(0))
            change=sum((nl[k+(i,)]-nl[k+(i-1,)] for i in range(lo,hi+1)),Decimal(0))/a
            for tag,v in dict(before_energy_sum=a,increment_energy_sum=ss,dot_sum=t,relative_increment=(ss/a).sqrt(),cosine=t/(a*ss).sqrt(),normalized_energy_change=change).items():verify(r[tag],v)
            bl[k+(lo,)]=r
        for r in directions['comparisons']:
            k=r['window'],r['phase'],r['region'],r['start_step'];a=bl[('e9',)+k];b=bl[(r['model'],)+k]
            for tag,v in dict(baseline_relative_increment=a['relative_increment'],candidate_relative_increment=b['relative_increment'],relative_increment_delta=b['relative_increment']-a['relative_increment'],
                baseline_cosine=a['cosine'],candidate_cosine=b['cosine'],cosine_delta=b['cosine']-a['cosine'],baseline_normalized_energy_change=a['normalized_energy_change'],candidate_normalized_energy_change=b['normalized_energy_change']).items():verify(r[tag],v)
    normalized_checks=count
    # Label read only after validating completed output/profile identities.
    label=read(plan['label_binding']['path']);assert label['identity']==plan['case']
    target=np.asarray(label['target'],dtype=np.float64);stats={k:np.asarray(v,dtype=np.float64) for k,v in label['statistics'].items()}
    with np.load(STEP/'actual_nodes_v1.npz',allow_pickle=False) as z:
        committed={m:np.concatenate((z[m][0,50,:30],*[z[m][w,50,20:30] for w in (1,2,3)]),axis=0).astype(np.float64) for m in ('e9','control','low_lr')}
    groups={k:definitions['groups'][k] for k in ('left_arm','right_arm')}
    physical_count=0;physical_max=0.;amp_rows=[]
    def physical(a,b):
        nonlocal physical_count,physical_max
        physical_count+=1;physical_max=max(physical_max,abs(float(a)-float(b)));verify(a,b,atol=2e-8,rtol=2e-9)
    def physical_aa(x):return (x[:,:141]*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
    gt=physical_aa(target);grot=Rotation.from_rotvec(gt.reshape(-1,3)).as_quat().reshape(60,47,4)
    def support(order,region):
        endpoints=np.arange(order,60);seam=np.zeros(len(endpoints),dtype=bool)
        for boundary in (30,40,50):seam|=(endpoints==boundary) if order==0 else ((endpoints-order<boundary)&(endpoints>=boundary))
        return np.ones_like(seam) if region=='full' else (seam if region=='seam' else ~seam)
    def angular_jerk(aa):
        first=Rotation.from_rotvec(aa[:-1].reshape(-1,3));last=Rotation.from_rotvec(aa[1:].reshape(-1,3))
        velocity=(first.inv()*last).as_rotvec().reshape(59,47,3)*15
        return (velocity[2:]-2*velocity[1:-1]+velocity[:-2])*225
    def amplitude(quat,start,stop,ids):
        q=quat[start:stop][:,ids];n=len(q)
        a=np.broadcast_to(q[:,None],(n,n,len(ids),4)).reshape(-1,4);b=np.broadcast_to(q[None,:],(n,n,len(ids),4)).reshape(-1,4)
        angles=(Rotation.from_quat(a).inv()*Rotation.from_quat(b)).magnitude()
        return float(np.sqrt(np.mean(angles*angles)))
    def positions(aa):
        src=label['source'];mapping={node:i for i,node in enumerate(src['joint_nodes'])};world=[];pos=[]
        for i,node in enumerate(src['nodes']):
            local=Rotation.from_rotvec(aa[:,mapping[i]]) if i in mapping else Rotation.identity(60)
            parent=node['parent']
            if parent<0:world.append(local);pos.append(np.zeros((60,3)))
            else:world.append(world[parent]*local);pos.append(pos[parent]+world[parent].apply(np.broadcast_to(np.asarray(node['offset'],dtype=np.float64)/100,(60,3))))
        return np.stack(pos,axis=1)@np.array([[1.,0,0],[0,0,-1],[0,1.,0]]).T
    gp=positions(gt);gj=angular_jerk(gt)
    for model,x in committed.items():
        aa=physical_aa(x);q=Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(60,47,4);profile=profiles[model]
        relative=(Rotation.from_quat(q.reshape(-1,4)).inv()*Rotation.from_quat(grot.reshape(-1,4))).magnitude().reshape(60,47)
        aj=angular_jerk(aa)
        for region,ids in groups.items():
            physical(np.mean(relative[:,ids]**2),profile['native173']['component_mse/gesture_pose/full/'+region])
            physical(np.mean(np.sum(aj[support(3,'interior')][:,ids]**2,axis=-1)),profile['self_motion']['gesture_jerk/interior/'+region]['prediction_energy'])
            physical(np.mean(np.sum(gj[support(3,'interior')][:,ids]**2,axis=-1)),profile['self_motion']['gesture_jerk/interior/'+region]['target_energy'])
            for start,stop in [(i,i+10) for i in range(0,60,10)]+[(0,60)]:
                pred=amplitude(q,start,stop,ids);truth=amplitude(grot,start,stop,ids);error=abs(pred-truth)
                family='full' if stop-start==60 else 'block';key=f'amplitude_absolute_error/{family}/{start}:{stop}/gesture_pairwise_rms_radians/{region}'
                physical(error,profile['native173'][key]);amp_rows.append(dict(model=model,region=region,start=start,stop=stop,prediction_amplitude=pred,target_amplitude=truth,absolute_error=error))
        pp=positions(aa)
        for hand,canonical in (('LeftHand','LHand'),('RightHand','RHand')):
            node=label['source']['joint_nodes'][definitions['joint_names'].index(canonical)];a=pp[:,node];b=gp[:,node]
            for region in ('full','seam','interior'):physical(np.sqrt(np.mean(np.sum((a[support(0,region)]-b[support(0,region)])**2,axis=-1)))*100,profile['world_hand_errors'][f'position_RMS_error_cm/{region}/{hand}'])
            for order,tag in ((1,'speed_RMS_absolute_GT_error_m_s'),(2,'acceleration_RMS_absolute_GT_error_m_s2'),(3,'jerk_RMS_absolute_GT_error_m_s3')):
                da=np.diff(a,n=order,axis=0)*15**order;db=np.diff(b,n=order,axis=0)*15**order
                for region in ('full','seam','interior'):
                    m=support(order,region);v=abs(np.sqrt(np.mean(np.sum(da[m]**2,axis=-1)))-np.sqrt(np.mean(np.sum(db[m]**2,axis=-1))))
                    physical(v,profile['world_hand_errors'][f'{tag}/{region}/{hand}'])
            for start,stop in [(i,i+10) for i in range(0,60,10)]+[(0,60)]:
                i,j=np.triu_indices(stop-start,1);pd=np.linalg.norm(a[start+i]-a[start+j],axis=-1)*100;td=np.linalg.norm(b[start+i]-b[start+j],axis=-1)*100
                physical(abs(np.sqrt(np.mean(pd*pd))-np.sqrt(np.mean(td*td))),profile['world_hand_errors'][f'pairwise_RMS_absolute_GT_error_cm/{start}:{stop}/{hand}'])
                physical(abs(pd.max()-td.max()),profile['world_hand_errors'][f'max_pairwise_absolute_GT_error_cm/{start}:{stop}/{hand}'])
        assert time.monotonic()-began<120
    allcost=read(OUT/'all_original_cost_comparisons_v1.json')['records'];assert len(allcost)==578
    counts={model:Counter() for model in ('control','low_lr')}
    for r in allcost:
        b=profiles['e9'][r['family']][r['metric']];c=profiles[r['model']][r['family']][r['metric']]
        verify(r['baseline'],b);verify(r['candidate'],c);verify(r['delta'],c-b);assert r['increased']==(c>b)
        if c>b:counts[r['model']][r['family']]+=1
    assert {m:dict(v) for m,v in counts.items()}==result['strict_cost_increases']
    for r in result['core']:
        m=r['model'];name=r['metric']
        if name.startswith('jerk_RMS_'):
            side=name[len('jerk_RMS_'):];get=lambda k:math.sqrt(profiles[k]['self_motion']['gesture_jerk/interior/'+side]['prediction_energy'])
        elif name.startswith('amplitude_absolute_GT_error_'):
            side=name[len('amplitude_absolute_GT_error_'):];get=lambda k:profiles[k]['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'+side]
        else:get=lambda k:math.sqrt(sum(profiles[k]['native173']['component_mse/gesture_pose/full/'+s] for s in groups)/2)
        a,b=get('e9'),get(m);verify(r['baseline'],a);verify(r['candidate'],b);verify(r['percent_change'],100*(b/a-1));assert r['old5percent_benefit']==(a>0 and b<=.95*a)
    for b in plan['inputs']:assert binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')}
    save('amplitude_reference_readback_v1.json',dict(records=amp_rows,analysis='Raw values needed for independent verification of original absolute errors; no new quality rule'))
    receipt=dict(status='PASS',normalized_direction_scalar_checks=normalized_checks,independent_physical_checks=physical_count,
        independent_world_hand_checks=156,maximum_physical_absolute_difference=physical_max,total_scalar_checks=count,maximum_arithmetic_absolute_difference=maximum,
        original_cost_comparisons=578,audit_label_payload_reads=1,unique_existing_label_sources=1,new_metric_producer_calls=0,new_model_calls=0,
        seconds=time.monotonic()-began,parameter_updates=0,new_sampling=0,queued_actions=[])
    save('independent_readback_v1.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':main()
