"""Fixed four-step feasible motion-space descent; one saved left-arm pilot only.

Reuses the preceding pilot's objective/constraints, changes its numerical method.
No models, labels, training, line search, retry or model-parameter projection.
"""
import io
import json
import os
from pathlib import Path
import sys
import time
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import RUN,OUT as FINITE,context,read,binding,verified
PREVIOUS=ROOT/'logs/c010_amplitude_matched_temporal_pilot_CPU_20261031'
OUT=ROOT/'logs/c010_feasible_temporal_steps_CPU_20261031'


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive changed-method pilot, no retry'
    import numpy as np
    import psutil
    import torch
    from scipy.linalg import lstsq
    from scipy.spatial.transform import Rotation
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from datasets.rotation_converter import axis_angle_to_matrix,matrix_to_axis_angle
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    start=time.monotonic();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        assert time.monotonic()-start<120 and peak<1<<30,'CPU120s/RSS1GiB'
    gen,sources,headers,names,stats,mean,std,fk,C=context()
    case=gen['cases'][0];kc=read(FINITE/'generation_result_v1.json')['cases'][0]
    assert case['identity']==kc['identity']==read(PREVIOUS/'plan_v1.json')['identity']
    prior=read(PREVIOUS/'failure_v1.json');assert prior['solvers'][0]['status']==9
    inputs=[binding(p) for p in (Path(__file__),ROOT/'datasets/rotation_converter.py',
        ROOT/'assets/repair_c010_reference_hand_pose_finite_v1.py',
        PREVIOUS/'plan_v1.json',PREVIOUS/'failure_v1.json',FINITE/'generation_result_v1.json')]
    inputs+=list(stats.values())+[case['arrays_binding'],kc['output']]
    for b in inputs:budget();verified(b)
    OUT.mkdir()
    save('plan_v1.json',dict(status='FIXED_FOUR_FEASIBLE_MOTION_STEPS_NOT_FULL_QUALITY',
        identity=case['identity'],side='L',selection='same fixed case0/left as previous stopped pilot',input_bindings=inputs,
        initial='saved feasible K; not previous failed endpoint',
        unchanged_math='same full-body-log arm jerk objective, per-frame R hand pose,28 K amplitude-square equalities and total-distance-to-A budget as previous pilot',
        method=dict(outer_steps=4,component_max_predictor_radians=.01,
            direction='negative objective gradient projected to equality tangent using minimum-norm least-squares',
            retraction='Newton minimum-norm equality restoration, at most6 corrections per step',
            least_squares_driver='gelsy',relative_rank_cutoff=1e-12,
            line_search=False,step_halving=False,retries=0,
            stop='any infeasible/non-descent step; no fallback or best-iterate selection'),
        acceptance=dict(position_m=1e-9,orientation_rad=1e-9,amplitude_squared_rad2=1e-8,
            normalized_pose_budget_slack=-1e-8,chart_component_bound='pi/2',
            each_accepted_step_full_jerk_no_worse_relative=1e-9,
            all_four_steps_required_for_complete=True),
        checks='reused math initial targets versus prior bound28 targets; tangent linear closure; actual finite constraints after every step; independent quaternion readback after completion',
        exports='save each accepted step, not trial or failed endpoint; no automatic promotion of a partial run',
        effect_readout='full/interior/seam RMS versus K; no full quality or naturalness conclusion',
        CPU_seconds=120,RSS_bytes=1<<30,output_bytes=4<<20,new_models=0,new_fields=0,
        model_AD=0,model_parameter_updates=0,motion_coordinate_AD=True,labels=0,full_rescores=0,
        default_change=False,queued_actions=[]))
    with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:R,A=(z[t+'_committed'][0] for t in ('reference','composite'))
    with np.load(io.BytesIO(verified(kc['output'])),allow_pickle=False) as z:K=z['repaired_committed']
    aa=[(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3) for x in (R,A,K)]
    source=sources[case['identity']['clip']];caps=[fk(a,source) for a in aa]
    ids=[names.index('L'+n) for n in ('Shoulder','Arm','Arm1','Hand')];nodes=[source['joint_nodes'][j] for j in ids]
    ref,desired,initial=[C@cap[0][:,nodes]@C.T for cap in caps]
    parentrot=caps[0][1][:,source['nodes'][nodes[0]]['parent']]
    origin=caps[0][2][:,nodes[0]];targetp=caps[0][2][:,nodes[-1]];targetrot=caps[0][1][:,nodes[-1]]
    offsets=np.array([C@np.asarray(source['nodes'][n]['offset'])/100 for n in nodes[1:]])
    length=np.linalg.norm(offsets,axis=-1).sum()
    x=Rotation.from_matrix((ref[:,:3].swapaxes(-1,-2)@initial[:,:3]).reshape(-1,3,3)).as_rotvec().ravel()
    T=lambda a:torch.tensor(a,dtype=torch.float64)
    rt,at,pt,wt=map(T,(ref[:,:3],desired,parentrot,targetrot))
    spans=[(i,i+10) for i in range(0,60,10)]+[(0,60)]
    pairs=[(torch.tensor(np.triu_indices(b-a,1)[0]+a),torch.tensor(np.triu_indices(b-a,1)[1]+a),b-a) for a,b in spans]
    def full_t(xx):
        u=rt@axis_angle_to_matrix(xx.reshape(60,3,3))
        w=pt@u[:,0]@u[:,1]@u[:,2]
        return torch.cat((u,(w.transpose(-1,-2)@wt)[:,None]),dim=1)
    def amp_t(full):
        return torch.stack([matrix_to_axis_angle(full[i].transpose(-1,-2)@full[j]).square().sum(-1).sum(0)*2/(n*n)
                            for i,j,n in pairs]).ravel()
    def jerk_t(full):
        v=matrix_to_axis_angle(full[:-1].transpose(-1,-2)@full[1:])*15
        j=torch.diff(torch.diff(v,dim=0),dim=0)*225
        return j.square().sum(-1).mean()
    with torch.no_grad():
        initial_full=full_t(T(x));amp0=amp_t(initial_full);base=float(jerk_t(initial_full))
        posebudget=float(matrix_to_axis_angle(at.transpose(-1,-2)@T(ref)).square().sum())
    assert np.allclose(amp0.numpy(),prior['solvers'][0]['squared_amplitude_targets'],rtol=1e-12,atol=1e-14)
    ampscale=torch.maximum(amp0,torch.full_like(amp0,1e-4))
    def ap_t(xx):
        f=full_t(xx)
        return torch.cat(((amp_t(f)-amp0)/ampscale,
            (1-matrix_to_axis_angle(at.transpose(-1,-2)@f).square().sum()/posebudget).reshape(1)))
    def objective(xx):
        t=T(xx).requires_grad_(True);v=jerk_t(full_t(t))/base
        return float(v.detach()),torch.autograd.grad(v,t)[0].detach().numpy()
    def hat(v):
        a,b,c=np.moveaxis(v,-1,0);h=np.zeros(v.shape[:-1]+(3,3))
        h[...,0,1]=-c;h[...,0,2]=b;h[...,1,0]=c;h[...,1,2]=-a;h[...,2,0]=-b;h[...,2,1]=a
        return h
    def position(xx):
        d=xx.reshape(60,3,3);u=ref[:,:3]@Rotation.from_rotvec(d.reshape(-1,3)).as_matrix().reshape(60,3,3,3)
        w=[];p=[origin];rot=parentrot
        for j in range(3):
            rot=rot@u[:,j];w.append(rot);p.append(p[-1]+np.einsum('tij,j->ti',rot,offsets[j]))
        t=np.linalg.norm(d,axis=-1);safe=np.maximum(t,1e-8);h=hat(d)
        a=np.where(t<1e-4,.5-t*t/24+t**4/720,(1-np.cos(t))/safe**2)
        b=np.where(t<1e-4,1/6-t*t/120+t**4/5040,(t-np.sin(t))/safe**3)
        jr=np.eye(3)-a[...,None,None]*h+b[...,None,None]*(h@h)
        jac=np.zeros((60,3,60,9))
        for j in range(3):
            body=np.cross(w[j].swapaxes(-1,-2),(p[-1]-p[j])[:,None]).swapaxes(-1,-2)/length
            jac[np.arange(60),:,np.arange(60),3*j:3*j+3]=body@jr[:,j]
        return ((p[-1]-targetp)/length).ravel(),jac.reshape(180,540)
    def constraints(xx,with_jac=True):
        t=T(xx);ap=ap_t(t).detach().numpy();pv,pj=position(xx)
        err=np.r_[pv,ap[:28]]
        jac=None
        if with_jac:
            aj=torch.autograd.functional.jacobian(ap_t,t,vectorize=True).detach().numpy()
            jac=np.concatenate((pj,aj[:28]),axis=0)
        state=dict(position_m=float(np.linalg.norm(pv.reshape(60,3),axis=-1).max()*length),
            amplitude_squared_error=float(np.max(np.abs(ap[:28]*ampscale.numpy()))),
            pose_budget_slack=float(ap[-1]),chart_max=float(np.max(np.abs(xx))))
        return err,jac,state
    def feasible(s):
        return s['position_m']<=1e-9 and s['amplitude_squared_error']<=1e-8 and s['pose_budget_slack']>=-1e-8 and s['chart_max']<=np.pi/2
    steps=[]
    try:
        _,_,initial_state=constraints(x,False);assert feasible(initial_state)
        previous_energy=objective(x)[0]
        for step in range(1,5):
            budget();c,J,state=constraints(x);energy,g=objective(x)
            lam,_,_,_=lstsq(J.T,g,cond=1e-12,lapack_driver='gelsy')
            tangent=g-J.T@lam
            assert np.isfinite(tangent).all() and np.max(np.abs(tangent))>1e-14
            direction=-tangent*(.01/np.max(np.abs(tangent)))
            closure=float(np.max(np.abs(J@direction)))
            assert closure<1e-8,'Equality tangent solve did not close'
            trial=x+direction;corrections=[]
            for k in range(7):
                budget();res,jac,st=constraints(trial,with_jac=(k<6))
                corrections.append(dict(index=k,**st))
                if feasible(st):break
                if k==6:break
                correction,_,_,_=lstsq(jac,-res,cond=1e-12,lapack_driver='gelsy')
                assert np.isfinite(correction).all()
                trial=trial+correction
            final_energy=objective(trial)[0]
            row=dict(step=step,tangent_max_scaled_residual=closure,restoration=corrections,
                before_energy_ratio_K=energy,after_energy_ratio_K=final_energy,
                accepted=bool(feasible(st) and final_energy<=previous_energy*(1+1e-9)))
            steps.append(row);save(f'step_{step:02d}_receipt_v1.json',row)
            assert row['accepted'],'Fixed step failed feasibility or descent; no halving/retry'
            x=trial;previous_energy=final_energy
            with torch.no_grad():f=full_t(T(x)).numpy()
            repaired=aa[2].copy();repaired[:,ids]=Rotation.from_matrix((C.T@f@C).reshape(-1,3,3)).as_rotvec().reshape(60,4,3)
            output=K.copy();active=[3*j+k for j in ids for k in range(3)]
            output[:,active]=((repaired.reshape(60,141)-mean)/std)[:,active]
            _,world,positions=fk((output[:,:141]*std+mean).reshape(60,47,3),source)
            pe=float(np.linalg.norm(positions[:,nodes[-1]]-targetp,axis=-1).max())
            re=float(Rotation.from_matrix(targetrot.swapaxes(-1,-2)@world[:,nodes[-1]]).magnitude().max())
            assert pe<=1e-9 and re<=1e-9
            path=OUT/f'step_{step:02d}_accepted_v1.npz';np.savez_compressed(path,offline_committed=output)
            save(f'step_{step:02d}_output_binding_v1.json',dict(output=binding(path),export_position_m=pe,export_orientation_rad=re))
            print(json.dumps(dict(step=step,energy_ratio_K=final_energy,position_m=pe,amplitude_squared_error=st['amplitude_squared_error'],corrections=len(corrections)-1,seconds=round(time.monotonic()-start,3))),flush=True)
        for b in inputs:budget();verified(b)
        assert not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules)
        save('result_v1.json',dict(status='FOUR_FEASIBLE_TEMPORAL_STEPS_COMPLETE_NOT_FULL_QUALITY',identity=case['identity'],
            side='L',steps=steps,initial_feasible=initial_state,final_output=read(OUT/'step_04_output_binding_v1.json'),
            CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak,motion_coordinate_AD=True,
            new_models=0,new_fields=0,model_AD=0,model_parameter_updates=0,labels=0,full_rescores=0,
            original_quality='NOT_EVALUATED',naturalness='NOT_MEASURED',queued_actions=[]))
        assert sum(p.stat().st_size for p in OUT.iterdir())<4<<20
    except Exception as exc:
        save('failure_v1.json',dict(status='FEASIBLE_STEP_PROBE_STOP_NO_INFEASIBILITY_CLAIM',error=repr(exc),
            steps=steps,CPU_seconds=time.monotonic()-start,new_models=0,model_parameter_updates=0,
            labels=0,retries=0,queued_actions=[]))
        raise


if __name__=='__main__':main()
