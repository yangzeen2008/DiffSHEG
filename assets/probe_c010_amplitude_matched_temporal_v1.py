"""One fixed offline source/seed pilot: temporal optimization at K-matched amplitude.

Motion-coordinate AD only; no models, learning, labels, weight search or retry.
This mechanism probe is deliberately NOT a full joint-quality candidate.
"""
import io
import json
import os
from pathlib import Path
import sys
import time

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN, OUT as FINITE, context, binding, verified, read
OUT = ROOT/'logs/c010_amplitude_matched_temporal_pilot_CPU_20261031'


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(), 'Exclusive first-case pilot, no automatic retry'
    import numpy as np
    import psutil
    import torch
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from datasets.rotation_converter import axis_angle_to_matrix, matrix_to_axis_angle
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    start = time.monotonic()
    peak = 0
    def budget():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        assert time.monotonic()-start < 180 and peak < 1 << 30, 'CPU180s/RSS1GiB'
    gen,sources,headers,names,stats,mean,std,fk,C = context()
    old = read(FINITE/'generation_result_v1.json')
    case,kcase = gen['cases'][0],old['cases'][0]
    assert case['identity'] == kcase['identity'] and len(gen['cases']) == 16
    source = sources[case['identity']['clip']]
    paths=[Path(__file__),FINITE/'generation_result_v1.json',FINITE/'quality_result_v1.json',
           ROOT/'datasets/rotation_converter.py',ROOT/'assets/repair_c010_reference_hand_pose_finite_v1.py']
    inputs=[binding(p) for p in paths]+list(stats.values())+[case['arrays_binding'],kcase['output']]
    for b in inputs:
        budget();verified(b)
    OUT.mkdir()
    save('plan_v1.json',dict(status='ONE_FIXED_AMPLITUDE_MATCHED_TEMPORAL_MECHANISM_PILOT',input_bindings=inputs,
        identity=case['identity'],selection='original case0, fixed before any pilot result; both sides',
        objective='minimize full60-frame arm body-log jerk energy, normalized by K energy',
        variables='60x3 upper arm joints x3 right-exponential coordinates relative to R;540 per side',
        hand_orientation='analytic wrist-local compensation to R world hand orientation',
        hard_constraints=dict(hand_position='R at every frame',
            amplitude='K per-joint ordered/self-inclusive mean squared SO3 pair distances in six10-frame blocks and full60;28 equalities per side',
            total_distance_to_A='no larger than R total squared local distance to A; geometric budget, not a GT pose guarantee',
            chart_box='each component in [-pi/2,pi/2]; not anatomical bounds'),
        initialization='saved K, independent sides, no temporal warm-start trials',
        solver=dict(method='SLSQP',maxiter=48,ftol=1e-10,retries=0,weight_sweep=False),
        acceptance=dict(final_iterate_only=True,allowed_termination_codes=[0,9],
            code9='iteration limit, feasible finite effect only; no convergence/optimality claim',
            position_m=1e-9,orientation_rad=1e-9,amplitude_squared_rad2=1e-8,
            normalized_pose_budget_violation=1e-8,full_jerk_no_worse_relative=1e-9),
        derivative_readback=dict(case=0,sides=['L','R'],coordinates=[0,103,209,315,419,539],
            central_epsilon=1e-6,scaled_absolute_tolerance=1e-5),
        mechanism_effect='report full and interior RMS change versus K separately;5-percent reduction each is a pilot effect-size readout, not original quality admission',
        original_joint_quality='NOT_EVALUATED; K amplitude errors retained, no naturalness/GT pose improvement claim',
        CPU_seconds=180,RSS_bytes=1 << 30,output_bytes=4 << 20,
        new_models=0,new_fields=0,model_parameter_updates=0,labels=0,model_AD=0,
        motion_coordinate_AD=True,default_change=False,queued_actions=[]))
    with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:
        R,A = (z[t+'_committed'][0] for t in ('reference','composite'))
    with np.load(io.BytesIO(verified(kcase['output'])),allow_pickle=False) as z:
        K=z['repaired_committed']
    aas=[(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3) for x in (R,A,K)]
    captures=[fk(aa,source) for aa in aas]
    repaired_aa=aas[2].copy()
    results,derivatives=[],[]
    def hat(v):
        x,y,z=np.moveaxis(v,-1,0)
        out=np.zeros(v.shape[:-1]+(3,3))
        out[...,0,1]=-z;out[...,0,2]=y;out[...,1,0]=z
        out[...,1,2]=-x;out[...,2,0]=-y;out[...,2,1]=x
        return out
    def jr(v):
        t=np.linalg.norm(v,axis=-1);safe=np.maximum(t,1e-8);H=hat(v)
        a=np.where(t<1e-4,.5-t*t/24+t**4/720,(1-np.cos(t))/safe**2)
        b=np.where(t<1e-4,1/6-t*t/120+t**4/5040,(t-np.sin(t))/safe**3)
        return np.eye(3)-a[...,None,None]*H+b[...,None,None]*(H@H)
    try:
        for side in ('L','R'):
            budget()
            ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')]
            nodes=[source['joint_nodes'][j] for j in ids]
            ref,desired,initial=[C@cap[0][:,nodes]@C.T for cap in captures]
            parent=source['nodes'][nodes[0]]['parent']
            parentrot=captures[0][1][:,parent]
            origin=captures[0][2][:,nodes[0]]
            targetp=captures[0][2][:,nodes[-1]]
            targetrot=captures[0][1][:,nodes[-1]]
            offsets=np.array([C@np.asarray(source['nodes'][n]['offset'])/100 for n in nodes[1:]])
            length=np.linalg.norm(offsets,axis=-1).sum()
            x0=Rotation.from_matrix((ref[:,:3].swapaxes(-1,-2)@initial[:,:3]).reshape(-1,3,3)).as_rotvec().ravel()
            T=lambda a:torch.tensor(a,dtype=torch.float64)
            rt,at,pt,wt,ot=map(T,(ref[:,:3],desired,parentrot,targetrot,offsets))
            spans=[(i,i+10) for i in range(0,60,10)]+[(0,60)]
            pairs=[(torch.tensor(np.triu_indices(b-a,1)[0]+a),torch.tensor(np.triu_indices(b-a,1)[1]+a),b-a) for a,b in spans]
            def full_t(x):
                upper=rt@axis_angle_to_matrix(x.reshape(60,3,3))
                w0=pt@upper[:,0];w1=w0@upper[:,1];w2=w1@upper[:,2]
                wrist=w2.transpose(-1,-2)@wt
                return torch.cat((upper,wrist[:,None]),dim=1)
            def amp_t(full):
                values=[]
                for i,j,n in pairs:
                    rv=matrix_to_axis_angle(full[i].transpose(-1,-2)@full[j])
                    # ordered pairs including self: two*sum_unordered / n**2
                    values.append(rv.square().sum(-1).sum(0)*2/(n*n))
                return torch.stack(values).ravel()
            def jerk_t(full):
                velocity=matrix_to_axis_angle(full[:-1].transpose(-1,-2)@full[1:])*15
                jerk=torch.diff(torch.diff(velocity,dim=0),dim=0)*225
                return jerk.square().sum(-1).mean()
            with torch.no_grad():
                full0=full_t(T(x0));amp0=amp_t(full0);base_energy=float(jerk_t(full0))
                posebudget=float(matrix_to_axis_angle(at.transpose(-1,-2)@T(ref)).square().sum())
            assert base_energy>0 and posebudget>0
            ampscale=torch.maximum(amp0,torch.full_like(amp0,1e-4))
            def objective(x):
                xx=T(x).requires_grad_(True)
                val=jerk_t(full_t(xx))/base_energy
                grad=torch.autograd.grad(val,xx)[0]
                return float(val.detach()),grad.detach().numpy()
            def amp_pose_t(xx):
                full=full_t(xx)
                amp=(amp_t(full)-amp0)/ampscale
                pose=matrix_to_axis_angle(at.transpose(-1,-2)@full).square().sum()
                return torch.cat((amp,(1-pose/posebudget).reshape(1)))
            cached={}
            def amp_pose(x):
                if not cached or not np.array_equal(x,cached['x']):
                    xx=T(x).requires_grad_(True)
                    vals=amp_pose_t(xx)
                    jac=torch.autograd.functional.jacobian(amp_pose_t,xx,vectorize=True)
                    cached.update(x=x.copy(),values=vals.detach().numpy(),jac=jac.detach().numpy())
                return cached['values'],cached['jac']
            def position(x):
                delta=x.reshape(60,3,3)
                U=ref[:,:3]@Rotation.from_rotvec(delta.reshape(-1,3)).as_matrix().reshape(60,3,3,3)
                W=[];points=[origin];rot=parentrot
                for j in range(3):
                    rot=rot@U[:,j];W.append(rot)
                    points.append(points[-1]+np.einsum('tij,j->ti',rot,offsets[j]))
                jac=np.zeros((60,3,60,9))
                for j in range(3):
                    body=np.cross(W[j].swapaxes(-1,-2),(points[-1]-points[j])[:,None]).swapaxes(-1,-2)/length
                    jac[np.arange(60),:,np.arange(60),3*j:3*j+3]=body@jr(delta[:,j])
                return ((points[-1]-targetp)/length).ravel(),jac.reshape(180,540)
            obj0=objective(x0)[0]
            ap0=amp_pose(x0)[0]
            assert np.max(np.abs(position(x0)[0]))<1e-9 and np.max(np.abs(ap0[:28]))<1e-8 and ap0[-1]>=-1e-8
            for k in (0,103,209,315,419,539):
                d=np.eye(540)[k]*1e-6
                oe=abs((objective(x0+d)[0]-objective(x0-d)[0])/2e-6-objective(x0)[1][k])
                # Read only values for central checks; avoid extra AD Jacobians.
                ap=lambda xx:amp_pose_t(T(xx)).detach().numpy()
                ae=float(np.max(np.abs((ap(x0+d)-ap(x0-d))/2e-6-amp_pose(x0)[1][:,k])))
                pe=float(np.max(np.abs((position(x0+d)[0]-position(x0-d)[0])/2e-6-position(x0)[1][:,k])))
                derivatives.append(dict(side=side,coordinate=k,objective=oe,amplitude_pose=ae,position=pe))
                assert max(oe,ae,pe)<1e-5,derivatives[-1]
            iterations=0
            def callback(x):
                nonlocal iterations
                budget();iterations+=1
                if iterations%8==0:
                    print(json.dumps(dict(side=side,iteration=iterations,seconds=round(time.monotonic()-start,2))),flush=True)
            sol=minimize(lambda x:objective(x),x0,jac=True,method='SLSQP',bounds=[(-np.pi/2,np.pi/2)]*540,
                constraints=[dict(type='eq',fun=lambda x:position(x)[0],jac=lambda x:position(x)[1]),
                    dict(type='eq',fun=lambda x:amp_pose(x)[0][:28],jac=lambda x:amp_pose(x)[1][:28]),
                    dict(type='ineq',fun=lambda x:amp_pose(x)[0][28:],jac=lambda x:amp_pose(x)[1][28:])],
                callback=callback,options=dict(maxiter=48,ftol=1e-10,disp=False))
            budget()
            with torch.no_grad():
                full=full_t(T(sol.x)).numpy();amp_final=amp_t(T(full)).numpy()
            pos_error=float(np.max(np.linalg.norm(position(sol.x)[0].reshape(60,3),axis=-1))*length)
            amp_error=float(np.max(np.abs(amp_final-amp0.numpy())))
            pose_slack=float(amp_pose(sol.x)[0][-1]);energy_ratio=objective(sol.x)[0]
            row=dict(side=side,solver_success=bool(sol.success),status=int(sol.status),message=str(sol.message),
                iterations=int(sol.nit),max_position_m=pos_error,max_amplitude_squared_rad2=amp_error,
                normalized_pose_budget_slack=pose_slack,full_jerk_energy_ratio_K=energy_ratio,
                squared_amplitude_targets=amp0.numpy().tolist(),squared_amplitude_final=amp_final.tolist())
            results.append(row)
            assert sol.status in (0,9) and np.isfinite(sol.x).all(),row
            assert pos_error<=1e-9 and amp_error<=1e-8 and pose_slack>=-1e-8 and energy_ratio<=1+1e-9,row
            repaired_aa[:,ids]=Rotation.from_matrix((C.T@full@C).reshape(-1,3,3)).as_rotvec().reshape(60,4,3)
            print(json.dumps(row,ensure_ascii=False),flush=True)
        output=K.copy()
        active=[3*names.index(s+n)+k for s in ('L','R') for n in ('Shoulder','Arm','Arm1','Hand') for k in range(3)]
        protected=np.setdiff1d(np.arange(192),active)
        output[:,active]=((repaired_aa.reshape(60,141)-mean)/std)[:,active]
        assert np.array_equal(output[:,protected],K[:,protected])
        _,world,pos=fk((output[:,:141]*std+mean).reshape(60,47,3),source)
        endpoint=np.arange(3,60);seam=np.logical_or.reduce([(endpoint-3<b)&(endpoint>=b) for b in (30,40,50)])
        readback={}
        def numpy_amplitude(m):
            out=[]
            for a,b in spans:
                i,j=np.triu_indices(b-a,1)
                rv=Rotation.from_matrix((m[a+i].swapaxes(-1,-2)@m[a+j]).reshape(-1,3,3)).as_rotvec().reshape(len(i),4,3)
                out.append(np.sum(rv**2,axis=(0,2))*2/(b-a)**2)
            return np.array(out).ravel()
        def numpy_jerk(m):
            v=Rotation.from_matrix((m[:-1].swapaxes(-1,-2)@m[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,4,3)*15
            j=np.diff(v,n=2,axis=0)*225
            return {r:float(np.mean(np.sum(j[mask]**2,axis=-1))) for r,mask in
                    [('full',np.ones(57,dtype=bool)),('interior',~seam),('seam',seam)]}
        for side,row in zip(('L','R'),results):
            ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')]
            hand=source['joint_nodes'][ids[-1]]
            pe=float(np.linalg.norm(pos[:,hand]-captures[0][2][:,hand],axis=-1).max())
            re=float(Rotation.from_matrix(captures[0][1][:,hand].swapaxes(-1,-2)@world[:,hand]).magnitude().max())
            assert pe<=1e-9 and re<=1e-9
            matrices=[Rotation.from_rotvec(a[:,ids].reshape(-1,3)).as_matrix().reshape(60,4,3,3) for a in (aas[2],repaired_aa)]
            e0,e1=map(numpy_jerk,matrices)
            amp_error=float(np.max(np.abs(numpy_amplitude(matrices[0])-numpy_amplitude(matrices[1]))))
            assert amp_error<=1e-8 and np.isclose(e1['full']/e0['full'],row['full_jerk_energy_ratio_K'],rtol=1e-9)
            readback[side]=dict(max_position_m=pe,max_orientation_rad=re,max_amplitude_squared_rad2=amp_error,
                K_energies=e0,pilot_energies=e1,RMS_reduction_from_K={g:1-np.sqrt(e1[g]/e0[g]) for g in e0})
        np.savez_compressed(OUT/'case_00_temporal_pilot_v1.npz',offline_committed=output)
        for b in inputs:
            budget();verified(b)
        assert not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules)
        save('result_v1.json',dict(status='FIXED_AMPLITUDE_TEMPORAL_PILOT_FINITE_COMPLETE_NOT_JOINT_QUALITY',
            identity=case['identity'],solvers=results,derivative_readback=derivatives,independent_SciPy_readback=readback,
            output=binding(OUT/'case_00_temporal_pilot_v1.npz'),CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak,
            original_joint_quality='NOT_EVALUATED',naturalness='NOT_MEASURED',new_models=0,new_fields=0,
            model_parameter_updates=0,model_AD=0,motion_coordinate_AD=True,labels=0,full_rescores=0,
            default_inference_change=False,queued_actions=[]))
        print(json.dumps(dict(status='FINITE_PILOT_COMPLETE',readback=readback,seconds=time.monotonic()-start),ensure_ascii=False))
    except Exception as exc:
        save('failure_v1.json',dict(status='PILOT_STOP_NO_INFEASIBILITY_CLAIM',error=repr(exc),solvers=results,
            derivative_readback=derivatives,CPU_seconds=time.monotonic()-start,labels=0,new_models=0,
            model_parameter_updates=0,retries=0,queued_actions=[]))
        raise


if __name__=='__main__':
    main()
