"""Independent JSON arithmetic, capture identities and quaternion position audit.

No new labels, optimizer, model or metric producer. Audits the narrowed contrast
without converting the stopped two-factor study into a completed study.
"""
import io
import json
import math
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
OUT=ROOT/'logs/c010_position_anchor_contrast_CPU_20261031'
OLD=ROOT/'logs/c010_hand_factor_panel_CPU_20261031'


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    plan=read(OUT/'plan_v1.json');g=read(OUT/'generation_result_v1.json');s=read(OUT/'scoring_result_v1.json');r=read(OUT/'result_v1.json')
    for b in plan['inputs']:verified(b)
    assert len(g['cases'])==len(s['cases'])==16 and s['labels']==15 and s['new_metrics']==15
    assert (OLD/'generation_failure_v1.json').exists() and not (OLD/'generation_result_v1.json').exists()
    assert not list(OLD.glob('case_*/scoring_result_v1.json'))
    assert [c['index'] for c in g['cases'] if c['reused']]==list(range(8))
    gen,sources,headers,names,stats,mean,std,unused,C=context();expected=[];physical=[];pose=[]
    ids={side:[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')] for side in ('L','R')}
    active=[3*j+k for side in ids for j in ids[side] for k in range(3)];protected=np.setdiff1d(np.arange(192),active)
    def qfk(aa,source):
        local=[Rotation.identity(60) for n in source['nodes']]
        for j,node in enumerate(source['joint_nodes']):local[node]=Rotation.from_rotvec(aa[:,j])
        world=[];pos=[]
        for i,n in enumerate(source['nodes']):
            parent=n['parent']
            if parent<0:world.append(local[i]);pos.append(np.zeros((60,3)))
            else:
                world.append(world[parent]*local[i]);pos.append(pos[parent]+world[parent].apply(np.tile(np.asarray(n['offset'])/100,(60,1))))
        return world,np.stack(pos,axis=1)
    energy=lambda m:math.fsum(m['native173']['component_mse/gesture_pose/full/'+side] for side in ('left_arm','right_arm'))/2
    old_metrics=[];new_metrics=[]
    for i,(case,score) in enumerate(zip(g['cases'],s['cases'])):
        assert case['identity']==score['identity']==gen['cases'][i]['identity']
        with np.load(io.BytesIO(verified(gen['cases'][i]['arrays_binding'])),allow_pickle=False) as z:R=z['reference_committed'][0]
        with np.load(io.BytesIO(verified(case['output'])),allow_pickle=False) as z:O=z['offline_committed']
        assert np.array_equal(R[:,protected],O[:,protected])
        aa=lambda x:(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        source=sources[case['identity']['clip']];wr,pr=qfk(aa(R),source);wo,po=qfk(aa(O),source)
        m=score['metrics'];header=json.dumps(dict(shape=list(O.shape),dtype='float64-le'),sort_keys=True).encode('ascii')
        assert m['capture_sha256']==hashlib.sha256(header+O.astype('<f8').tobytes(order='C')).hexdigest()
        old=read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')['tracks'];k=read(FINITE/f'case_{i:02d}_metrics_v1.json')['metrics']
        assert m['target_sha256']==old['reference']['target_sha256']==k['target_sha256']
        for side,joints in ids.items():
            hand=source['joint_nodes'][joints[-1]];d=np.linalg.norm(po[:,hand]-pr[:,hand],axis=-1)*100
            a=(wr[hand].inv()*wo[hand]).magnitude();assert a.max()<=1e-9
            physical.append(dict(index=i,clip=case['identity']['clip'],seed=case['identity']['seed'],side=side,
                wrist_position_RMS_to_R_cm=float(np.sqrt(np.mean(d*d))),max_wrist_position_to_R_cm=float(d.max()),
                max_orientation_to_R_rad=float(a.max())))
        for profile in ('native173','segment_errors','world_hand_errors'):
            for field,v in old['reference'][profile].items():
                b=m[profile][field];expected.append(dict(clip=case['identity']['clip'],seed=case['identity']['seed'],metric=profile+'/'+field,baseline=v,candidate=b,delta=b-v))
        actual=r['cases'][i]
        vals=dict(R=energy(old['reference']),A=energy(old['composite']),K=energy(k),O=energy(m))
        assert all(math.isclose(vals[key],actual['pose_MSE'][key],rel_tol=1e-14) for key in vals)
        assert math.isclose(vals['K']-vals['O'],actual['adding_position_given_orientation_MSE'],abs_tol=1e-14)
        pose.append(vals);old_metrics.append(old['reference']);new_metrics.append(m)
    dif=read(OUT/'all_original_R_cost_differences_v1.json')
    assert len(expected)==4624 and expected==dif['all_cost_differences']
    assert [d for d in expected if d['delta']>0]==dif['regressions']
    core_checks=0
    for c in r['orientation_control_R_quality_readout']['core']:
        key=c['metric']
        def value(metrics):
            if key.startswith('gesture_jerk/'):
                return math.sqrt(math.fsum(m['self_motion'][key]['prediction_energy'] for m in metrics)/16)
            if key=='combined_arm_pose_RMS':return math.sqrt(math.fsum(energy(m) for m in metrics)/16)
            return math.fsum(m['native173'][key] for m in metrics)/16
        a,b=value(old_metrics),value(new_metrics)
        assert math.isclose(a,c['baseline'],rel_tol=1e-14) and math.isclose(b,c['candidate'],rel_tol=1e-14)
        assert c['passed']==(a>0 and b<=.95*a);core_checks+=2
    for source in r['sources']:
        rows=[x for x in r['cases'] if x['identity']['clip']==source['clip']];assert len(rows)==2
        d=[x['adding_position_given_orientation_MSE'] for x in rows]
        assert source['position_hurts_both_seeds']==all(v>0 for v in d)
        assert source['position_helps_both_seeds']==all(v<0 for v in d)
        assert source['opposite_signs']==(d[0]*d[1]<0)
    assert sum(v['K']>v['O'] for v in pose)==r['summary']['position_hurts_cases']==14
    assert 'torch' not in sys.modules
    result=dict(status='ALL16_NARROWED_CONTRAST_INDEPENDENT_READBACK_PASS',cost_coordinate_checks=4624,
        core_value_checks=core_checks,capture_digest_checks=16,protected_value_checks=16*60*168,
        orientation_frame_checks=16*2*60,wrist_position_shifts=physical,
        position_shift_by_side={side:dict(case_RMS_min_cm=min(p['wrist_position_RMS_to_R_cm'] for p in physical if p['side']==side),
            case_RMS_mean_cm=math.fsum(p['wrist_position_RMS_to_R_cm'] for p in physical if p['side']==side)/16,
            case_RMS_max_cm=max(p['wrist_position_RMS_to_R_cm'] for p in physical if p['side']==side),
            frame_max_cm=max(p['max_wrist_position_to_R_cm'] for p in physical if p['side']==side)) for side in ('L','R')},
        stopped_full_factorial_preserved=True,new_labels=0,metric_producer_calls=0,new_models=0,queued_actions=[])
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],position_shift=result['position_shift_by_side'],core_value_checks=core_checks),ensure_ascii=False))


if __name__=='__main__':main()
