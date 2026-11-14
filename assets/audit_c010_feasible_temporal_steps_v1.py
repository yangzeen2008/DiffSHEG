"""Read back every exported accepted prefix, including a later stopped probe.

No optimizing or selecting a best step. Reports all exported steps and preserves
the four-step protocol's stop; quaternion FK/derivatives only, no labels/models.
"""
import io
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
OUT=ROOT/'logs/c010_feasible_temporal_steps_CPU_20261031'


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    start=time.monotonic();plan=read(OUT/'plan_v1.json')
    for b in plan['input_bindings']:verified(b)
    stopped=(OUT/'failure_v1.json').exists()
    envelope=read(OUT/('failure_v1.json' if stopped else 'result_v1.json'))
    gen,sources,headers,names,stats,mean,std,unused,C=context()
    case=gen['cases'][0];assert case['identity']==plan['identity'] and plan['side']=='L'
    source=sources[case['identity']['clip']]
    with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:
        R,A=(z[t+'_committed'][0] for t in ('reference','composite'))
    kb=read(FINITE/'generation_result_v1.json')['cases'][0]['output']
    with np.load(io.BytesIO(verified(kb)),allow_pickle=False) as z:K=z['repaired_committed']
    aa=lambda x:(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
    ids=[names.index('L'+n) for n in ('Shoulder','Arm','Arm1','Hand')]
    active=[3*j+k for j in ids for k in range(3)];protected=np.setdiff1d(np.arange(192),active)
    assert len(protected)==180
    def fk_quaternion(a):
        local=[Rotation.identity(60) for n in source['nodes']]
        for j,node in enumerate(source['joint_nodes']):local[node]=Rotation.from_rotvec(a[:,j])
        w=[];p=[]
        for i,node in enumerate(source['nodes']):
            parent=node['parent']
            if parent<0:w.append(local[i]);p.append(np.zeros((60,3)))
            else:
                w.append(w[parent]*local[i])
                p.append(p[parent]+w[parent].apply(np.tile(np.asarray(node['offset'])/100,(60,1))))
        return w,np.stack(p,axis=1)
    hand=source['joint_nodes'][ids[-1]];desc=[]
    for node in source['joint_nodes']:
        ancestor=node
        while ancestor>=0 and ancestor!=hand:ancestor=source['nodes'][ancestor]['parent']
        if ancestor==hand:desc.append(node)
    assert len(desc)==19
    rcap=fk_quaternion(aa(R))
    spans=[(i,i+10) for i in range(0,60,10)]+[(0,60)]
    endpoints=np.arange(3,60);seam=np.logical_or.reduce([(endpoints-3<b)&(endpoints>=b) for b in (30,40,50)])
    def measure(a):
        qs=Rotation.from_rotvec(a[:,ids].reshape(-1,3)).as_quat().reshape(60,4,4)
        def logs(i,j):
            av,aw=-qs[i,:,:3],qs[i,:,3:];bv,bw=qs[j,:,:3],qs[j,:,3:]
            v=aw*bv+bw*av+np.cross(av,bv);w=aw*bw-np.sum(av*bv,axis=-1,keepdims=True)
            sign=np.where(w<0,-1.,1.);v*=sign;w*=sign
            n=np.linalg.norm(v,axis=-1,keepdims=True)
            scale=np.divide(2*np.arctan2(n,w),n,out=np.full_like(n,2.),where=n>1e-15)
            return v*scale
        amps=[]
        for lo,hi in spans:
            i,j=np.triu_indices(hi-lo,1);v=logs(lo+i,lo+j)
            amps.append((v*v).sum(axis=(0,2))*2/(hi-lo)**2)
        jerk=np.diff(logs(np.arange(59),np.arange(1,60))*15,n=2,axis=0)*225
        energies={g:float(np.mean(np.sum(jerk[m]**2,axis=-1))) for g,m in
                  [('full',np.ones(57,dtype=bool)),('interior',~seam),('seam',seam)]}
        return np.array(amps),energies
    ampK,energyK=measure(aa(K));_,energyR=measure(aa(R));_,energyA=measure(aa(A))
    localA=Rotation.from_rotvec(aa(A)[:,ids].reshape(-1,3))
    localR=Rotation.from_rotvec(aa(R)[:,ids].reshape(-1,3))
    budget=float(np.square((localA.inv()*localR).magnitude()).sum())
    exported=[];previous=energyK['full']
    for receipt in envelope['steps']:
        step=receipt['step']
        assert read(OUT/f'step_{step:02d}_receipt_v1.json')==receipt
        path=OUT/f'step_{step:02d}_accepted_v1.npz'
        if not receipt['accepted']:
            assert not path.exists()
            continue
        declaration=read(OUT/f'step_{step:02d}_output_binding_v1.json')
        with np.load(io.BytesIO(verified(declaration['output'])),allow_pickle=False) as z:
            assert z.files==['offline_committed'];P=z['offline_committed']
        assert P.shape==(60,192) and P.dtype==np.float64 and np.isfinite(P).all()
        assert np.array_equal(P[:,protected],K[:,protected])
        a=aa(P);ampP,energyP=measure(a);w,p=fk_quaternion(a)
        pe=max(float(np.linalg.norm(p[:,n]-rcap[1][:,n],axis=-1).max()) for n in desc)
        re=max(float((rcap[0][n].inv()*w[n]).magnitude().max()) for n in desc)
        ae=float(np.max(np.abs(ampP-ampK)))
        pose=float(np.square((localA.inv()*Rotation.from_rotvec(a[:,ids].reshape(-1,3))).magnitude()).sum())
        assert pe<=1e-9 and re<=1e-9 and ae<=1e-8 and pose/budget<=1+1e-8
        assert energyP['full']<=previous*(1+1e-9)
        assert np.isclose(energyP['full']/energyK['full'],receipt['after_energy_ratio_K'],rtol=1e-10,atol=1e-12)
        previous=energyP['full']
        exported.append(dict(step=step,output=declaration['output'],max_subtree_position_m=pe,max_subtree_angle_rad=re,
            amplitude_squared_max_error=ae,geometric_distance_to_A_fraction_R=pose/budget,energies=energyP,
            RMS_reduction_vs_K={g:1-np.sqrt(energyP[g]/energyK[g]) for g in energyK},
            RMS_reduction_vs_R={g:1-np.sqrt(energyP[g]/energyR[g]) for g in energyR}))
    assert len(exported)==len(list(OUT.glob('step_*_accepted_v1.npz')))
    assert [r['step'] for r in exported]==list(range(1,len(exported)+1))
    for b in plan['input_bindings']:verified(b)
    assert 'torch' not in sys.modules
    result=dict(status='ALL_EXPORTED_PREFIX_STEPS_QUATERNION_READBACK_PASS',original_four_step_protocol='STOP' if stopped else 'COMPLETE',
        accepted_prefix_length=len(exported),steps=exported,control_energies=dict(R=energyR,A=energyA,K=energyK),
        amplitude_equalities_checked=28*len(exported),protected_value_checks=60*180*len(exported),
        subtree_frame_checks=60*19*len(exported),best_iterate_selection=False,
        quality='NOT_EVALUATED',naturalness='NOT_MEASURED',new_models=0,labels=0,solver_calls=0,
        CPU_seconds=time.monotonic()-start,queued_actions=[])
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
