"""CPU/quaternion readback of one completed temporal pilot; never optimize or read GT."""
import io
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import context,binding,verified,read,OUT as FINITE
OUT=ROOT/'logs/c010_amplitude_matched_temporal_pilot_CPU_20261031'


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    start=time.monotonic()
    assert not (OUT/'failure_v1.json').exists(),'Failed pilot is not a completed finite effect'
    result=read(OUT/'result_v1.json');plan=read(OUT/'plan_v1.json')
    for b in plan['input_bindings']:verified(b)
    gen,sources,headers,names,stats,mean,std,unused,C=context()
    identity=gen['cases'][0]['identity'];assert identity==result['identity']==plan['identity']
    source=sources[identity['clip']]
    kcase=read(FINITE/'generation_result_v1.json')['cases'][0]
    with np.load(io.BytesIO(verified(kcase['output'])),allow_pickle=False) as z:K=z['repaired_committed']
    with np.load(io.BytesIO(verified(result['output'])),allow_pickle=False) as z:
        assert z.files==['offline_committed'];P=z['offline_committed']
    assert P.shape==K.shape==(60,192) and P.dtype==np.float64 and np.isfinite(P).all()
    aa=[(x[:,:141]*std+mean).reshape(60,47,3) for x in (K,P)]
    active=[3*names.index(s+n)+k for s in ('L','R') for n in ('Shoulder','Arm','Arm1','Hand') for k in range(3)]
    protected=np.setdiff1d(np.arange(192),active);assert np.array_equal(P[:,protected],K[:,protected])
    spans=[(i,i+10) for i in range(0,60,10)]+[(0,60)]
    def fk_quaternion(a):
        local=[Rotation.identity(60) for _ in source['nodes']]
        for j,node in enumerate(source['joint_nodes']):local[node]=Rotation.from_rotvec(a[:,j])
        world=[];pos=[]
        for i,node in enumerate(source['nodes']):
            p=node['parent']
            if p<0:world.append(local[i]);pos.append(np.zeros((60,3)))
            else:
                world.append(world[p]*local[i])
                pos.append(pos[p]+world[p].apply(np.tile(np.asarray(node['offset'])/100,(60,1))))
        return world,np.stack(pos,axis=1)
    captures=[fk_quaternion(a) for a in aa]
    e=np.arange(3,60);seam=np.logical_or.reduce([(e-3<b)&(e>=b) for b in (30,40,50)])
    rows={}
    for side in ('L','R'):
        ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')]
        rotations=[Rotation.from_rotvec(a[:,ids].reshape(-1,3)) for a in aa]
        amplitudes=[];energies=[]
        for rot in rotations:
            qs=rot.as_quat().reshape(60,4,4)
            def rel(i,j):
                av,aw=-qs[i,:,:3],qs[i,:,3:];bv,bw=qs[j,:,:3],qs[j,:,3:]
                v=aw*bv+bw*av+np.cross(av,bv);w=aw*bw-np.sum(av*bv,axis=-1,keepdims=True)
                sign=np.where(w<0,-1.,1.);v,w=v*sign,w*sign
                norm=np.linalg.norm(v,axis=-1,keepdims=True)
                scale=np.divide(2*np.arctan2(norm,w),norm,out=np.full_like(norm,2.),where=norm>1e-15)
                return v*scale
            amps=[]
            for a,b in spans:
                i,j=np.triu_indices(b-a,1);rv=rel(i+a,j+a)
                amps.append(np.sum(rv*rv,axis=(0,2))*2/(b-a)**2)
            amplitudes.append(np.array(amps))
            j=np.diff(rel(np.arange(59),np.arange(1,60))*15,n=2,axis=0)*225
            energies.append({g:float(np.mean(np.sum(j[m]**2,axis=-1))) for g,m in
                [('full',np.ones(57,dtype=bool)),('interior',~seam),('seam',seam)]})
        err=float(np.max(np.abs(amplitudes[1]-amplitudes[0])))
        assert err<=1e-8
        hand=source['joint_nodes'][ids[-1]];desc=[]
        for n in source['joint_nodes']:
            ancestor=n
            while ancestor>=0 and ancestor!=hand:ancestor=source['nodes'][ancestor]['parent']
            if ancestor==hand:desc.append(n)
        assert len(desc)==19
        pe=max(float(np.linalg.norm(captures[1][1][:,n]-captures[0][1][:,n],axis=-1).max()) for n in desc)
        re=max(float((captures[0][0][n].inv()*captures[1][0][n]).magnitude().max()) for n in desc)
        # K itself matches R to6.2e-13m; compare P-K independently here.
        assert pe<=1.001e-9 and re<=1.001e-9
        for g in energies[0]:
            assert np.isclose(energies[0][g],result['independent_SciPy_readback'][side]['K_energies'][g],rtol=1e-10)
            assert np.isclose(energies[1][g],result['independent_SciPy_readback'][side]['pilot_energies'][g],rtol=1e-10)
        rows[side]=dict(amplitude_squared_max_error=err,subtree_max_position_m=pe,subtree_max_angle_rad=re,
            K_energy=energies[0],pilot_energy=energies[1],
            RMS_reduction={g:1-np.sqrt(energies[1][g]/energies[0][g]) for g in energies[0]})
    assert 'torch' not in sys.modules
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:
        json.dump(dict(status='FIXED_PILOT_QUATERNION_READBACK_PASS',rows=rows,amplitude_equalities=56,
            protected_values=60*168,hand_subtree_frames=2*19*60,labels=0,new_models=0,
            optimizer_calls=0,CPU_seconds=time.monotonic()-start),f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(status='QUATERNION_READBACK_PASS',rows=rows),ensure_ascii=False))


if __name__=='__main__':main()
