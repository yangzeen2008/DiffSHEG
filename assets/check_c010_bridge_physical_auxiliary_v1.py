"""Synthetic CPU check of the new reconstruction and exact existing auxiliary block."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def require(ok,message):
    if not ok:raise AssertionError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve()
    require(out.suffix=='.json' and out.is_relative_to((ROOT/'logs').resolve()) and not out.exists(),'Fresh logs JSON')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and sys.flags.isolated==sys.flags.no_site==1,'Isolated CPU child')
    start=time.monotonic()
    def audit(event,values):
        require(event not in ('subprocess.Popen','socket.__new__'),'No worker children/network')
        if event=='import':require(values[0].split('.')[0] not in ('models','trainers'),'No model/trainer module import')
        if event=='open' and isinstance(values[0],(str,bytes,os.PathLike)):
            require(Path(os.fsdecode(values[0])).suffix.lower() not in ('.pt','.pth','.bin','.tar','.npz','.npy','.lmdb'),'No weights/real arrays')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT))
    from assets.worker_platform_cache_e390_v1 import install
    platform_path=ROOT/'logs/e433_saved_output_proxy_preparation_20261019/platform_metadata_v1.json'
    install(json.loads(platform_path.read_text(encoding='utf-8'))['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import math
    import numpy as np
    import torch
    import psutil
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
    route_dataset_leaves()
    from assets.c010_endpoint_bridge_tensor_v1 import bridge,recover_clean,ALPHA
    from assets.c010_bridge_auxiliary_fixture_v1 import load_auxiliary_methods,validate_profile
    from utils.prefix_conditioning import anchor_known_prefix,future_derivative_mask,prediction_frame_mask
    Auxiliary,closure=load_auxiliary_methods()
    torch.set_num_threads(1)
    process=psutil.Process();peak=0;checks=[]
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        require(time.monotonic()-start<50 and peak<2<<30,'50s/2GiB cooperative bounds')
        require(not torch.cuda.is_initialized(),'No CUDA initialization')
        require(not (out.parent/'STOP.json').exists(),'CPU fixture stopped')
    def passed(name):budget();checks.append(name)
    b,n,d=4,34,192;dtype=torch.float64
    grid=torch.arange(b*n*d,dtype=dtype).reshape(b,n,d)
    clean=.08*torch.sin(grid/97)+.1*torch.cos(grid/121)
    noise=torch.sin(grid/19)+torch.cos(grid/7)/3
    known=torch.zeros((b,n,d),dtype=torch.bool);known[1:3,:20]=True;known[3]=True
    valid=torch.ones((b,n),dtype=dtype);valid[2,32:]=0
    history=torch.where(known,clean+.01*torch.cos(grid/13),torch.zeros_like(clean)).requires_grad_()
    condition=dict(gt=history,outpainting_mask=known)
    truth=torch.where(known,history.detach(),clean).detach()
    times=torch.tensor([.2,.35,.6,.8],dtype=dtype)
    raw_std=torch.linspace(.001,.04,141,dtype=dtype)
    axis_std=raw_std.clamp_min(.01);axis_mean=torch.linspace(-.003,.004,141,dtype=dtype)
    face_std=torch.linspace(.002,.008,51,dtype=dtype)
    # All auxiliary weights are 1 solely to exercise each original component.
    # These are test-fixture settings, not a new training recipe or a weight search.
    opt=SimpleNamespace(split_pos=141,rot_6d=False,dataset_name='beat',sem_rep=None,
        flow_matching=True,fm_prefix_condition=True,fm_prefix_loss_free_only=True,
        add_vel_loss=True,vel_loss_start=0,expression_only=False,gesCondition_expression_only=False,
        beat_cache_name='beat_4english_15_141',temporal_arm_weight=1.,temporal_forearm_weight=1.,
        temporal_free_tail_frames=0,temporal_free_tail_weight=1.,temporal_boundary_prefix_frames=20,
        temporal_boundary_radius=2,temporal_boundary_weight=1.,temporal_tail_loss_weight=0.,
        vel_loss_weight=1.,acc_loss_weight=1.,jerk_loss_weight=1.,x0_rec_weight=1.,
        fm_joint_expression_temporal=True,expression_vel_loss_weight=1.,
        expression_acc_loss_weight=1.,expression_jerk_loss_weight=1.)
    names=('loss_vel_rec','loss_acc_rec','loss_jerk_rec','loss_expression_vel',
           'loss_expression_acc','loss_expression_jerk','loss_x0_rec')
    def evaluate(pred,cond=condition,*,validate=True):
        if validate:validate_profile(cond['outpainting_mask'],valid)
        obj=Auxiliary();obj.opt=opt;obj.epoch=1;obj.fake_x0=pred;obj.real_x0=truth
        obj.fm_prefix_condition=cond;obj.src_mask=valid;obj.axis_angle_std=axis_std;obj.axis_angle_mean=axis_mean
        obj.face_std=face_std;obj.mse_criterion=lambda p,t:(p-t).square();obj.final_loss=pred.sum()*0
        obj.evaluate_auxiliary()
        terms={name:getattr(obj,name) for name in names}
        return terms,obj.final_loss
    state,target_field=bridge(truth,noise,times,known)
    exact=recover_clean(state,target_field,times,known).requires_grad_()
    exact_terms,_=evaluate(exact)
    require(max(abs(t.item()) for t in exact_terms.values())<1e-22,'Accurate new target must give zero auxiliary errors')
    passed('oracle new target gives zero existing physical/face/Huber auxiliaries')
    masks={}
    for order in (1,2,3):
        actual=future_derivative_mask(valid,condition,order=order)
        expected=torch.zeros((b,n-order),dtype=dtype)
        for row in range(b):
            for end in range(order,n):
                expected[row,end-order]=float(bool(valid[row,end-order] and valid[row,end] and not known[row,end].all()))
        require(torch.equal(actual,expected),'Endpoint support differs from fixed physical contract')
        require(actual[1,20-order].item()==1,'First free endpoint must include known/free boundary')
        masks[str(order)]=dict(counts=actual.sum(1).tolist(),endpoints=[[i+order for i,x in enumerate(row) if x] for row in actual.tolist()])
    require(prediction_frame_mask(valid,condition,free_only=True).sum(1).tolist()==[34.,14.,12.,0.],'Frame prediction support')
    passed('three derivative orders preserve boundary endpoints and exclude all-known/padded endpoints')
    perturb=.05*torch.cos(grid/39)
    field_a=(target_field+perturb).detach().requires_grad_()
    field_b=field_a.detach().clone().requires_grad_()
    prediction_a=recover_clean(state,field_a,times,known)
    # A separate dense solve, using an incidence matrix rather than the tensor adapter.
    incidence=torch.zeros((b,n-1,n),dtype=dtype)
    for row in range(b):
        for i in range(n-1):
            if not known[row,i].all() and not known[row,i+1].all():
                incidence[row,i,i]=-1;incidence[row,i,i+1]=1
    L=incidence.transpose(-1,-2)@incidence/4;I=torch.eye(n,dtype=dtype)[None]
    tt=times[:,None,None]
    M=I-ALPHA*(1-tt).square()*L;C=I-ALPHA*(1-2*tt)*L;B=tt*(I-ALPHA*(1-tt)*L)
    body=torch.linalg.solve(M,C@state[...,:141]-B@field_b[...,:141])
    prediction_b=torch.cat((body,state[...,141:]-tt*field_b[...,141:]),-1)
    terms_a,total_a=evaluate(prediction_a);terms_b,total_b=evaluate(prediction_b)
    parity=[]
    for name in names:
        ga=torch.autograd.grad(terms_a[name],field_a,retain_graph=True)[0]
        gb=torch.autograd.grad(terms_b[name],field_b,retain_graph=True)[0]
        value_error=abs(terms_a[name].item()-terms_b[name].item())
        gradient_error=(ga-gb).abs().max().item()
        require(value_error<2e-12 and gradient_error<2e-10,'Original auxiliary dense composition mismatch: '+name)
        require(bool(torch.isfinite(ga).all()) and ga[known].abs().max().item()==0,'Known-field gradient must be zero: '+name)
        parity.append(dict(term=name,value=terms_a[name].item(),value_error=value_error,field_gradient_error=gradient_error))
    require(torch.autograd.grad(total_a,history,allow_unused=True,retain_graph=True)[0] is None,'Known condition must remain detached')
    passed('seven original auxiliary values and field gradients match dense reconstruction; known coordinates have zero gradient')
    # SciPy/NumPy forward values; training kinematics are per frame, not per second.
    anchored=anchor_known_prefix(prediction_a,truth,condition).detach().numpy();truth_np=truth.numpy()
    def angular(arr):
        aa=(arr[...,:141]*axis_std.numpy()+axis_mean.numpy()).reshape(b,n,47,3)
        R=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(b,n,47,3,3)
        v=Rotation.from_matrix((np.swapaxes(R[:,:-1],-1,-2)@R[:,1:]).reshape(-1,3,3)).as_rotvec().reshape(b,n-1,47,3)
        return [v,np.diff(v,axis=1),np.diff(v,n=2,axis=1)]
    def reduction(values,weights):
        den=weights.sum(1);good=den>0
        return float(np.mean(((values*weights).sum(1)/np.maximum(den,1))[good])) if np.any(good) else 0.
    ap,at=angular(anchored),angular(truth_np);independent={}
    for order,name in enumerate(names[:3],1):
        weights=future_derivative_mask(valid,condition,order=order).numpy()
        independent[name]=reduction(np.mean((ap[order-1]-at[order-1])**2,axis=(-1,-2)),weights)
    for order,name in enumerate(names[3:6],1):
        diff=np.diff(anchored[...,141:]*face_std.numpy(),n=order,axis=1)-np.diff(truth_np[...,141:]*face_std.numpy(),n=order,axis=1)
        independent[name]=reduction(np.mean(diff**2,-1),future_derivative_mask(valid,condition,order=order).numpy())
    difference=np.abs(prediction_a.detach().numpy()-truth_np)
    huber=np.where(difference<.1,.5*difference**2/.1,difference-.05).mean(-1)
    independent['loss_x0_rec']=reduction(huber,prediction_frame_mask(valid,condition,free_only=True).numpy())
    independent_errors={k:abs(v-terms_a[k].item()) for k,v in independent.items()}
    require(max(independent_errors.values())<2e-12,'Independent physical/face/Huber forward mismatch')
    passed('seven SciPy/NumPy forward values with gesture std floor and exact small face std')
    # Total-loss directional finite differences through the exact physical helpers.
    grad=torch.autograd.grad(total_a,field_a,retain_graph=True)[0];directions=[]
    for label,selection in [('body',slice(0,141)),('face',slice(141,192)),('known_only',slice(0,192))]:
        direction=torch.zeros_like(field_a);direction[...,selection]=torch.sin(grid[...,selection]/29)
        direction=direction*known if label=='known_only' else direction*(~known)
        direction=direction/direction.norm().clamp_min(1)
        h=1e-5
        lo=evaluate(recover_clean(state,field_a.detach()-h*direction,times,known))[1].item()
        hi=evaluate(recover_clean(state,field_a.detach()+h*direction,times,known))[1].item()
        fd=(hi-lo)/(2*h);ad=(grad*direction).sum().item()
        require(abs(fd-ad)<1e-9+1e-5*abs(fd),'Physical chain directional derivative: '+label)
        directions.append(dict(direction=label,finite_difference=fd,autodiff=ad,absolute_error=abs(fd-ad)))
    passed('body, face and known-only directional derivatives through physical auxiliary composition')
    changed_gt=torch.where(known,history.detach(),torch.full_like(history,1000))
    alt_terms,_=evaluate(prediction_a,dict(gt=changed_gt,outpainting_mask=known))
    require(all(torch.equal(terms_a[k],alt_terms[k]) for k in names),'Unobserved GT condition leaked into auxiliary loss')
    known_only=(truth+known*.2).detach().requires_grad_();known_terms,_=evaluate(known_only)
    require(max(abs(v.item()) for v in known_terms.values())==0,'Known-only direct prediction must be ignored/anchored')
    passed('unknown condition values ignored; known-only reconstruction perturbation has zero auxiliary loss')
    # Existing Huber frame masking is not a coordinate mask. Document, do not hide,
    # this counterexample; the isolated adapter rejects such input before evaluation.
    partial=known.clone();partial[1,20,0]=True
    pcond=dict(gt=truth,outpainting_mask=partial)
    bad_prediction=truth.clone();bad_prediction[1,20,0]+=.2;bad_prediction.requires_grad_()
    unsafe_terms,_=evaluate(bad_prediction,pcond,validate=False)
    unsafe_grad=torch.autograd.grad(unsafe_terms['loss_x0_rec'],bad_prediction)[0][1,20,0].item()
    require(unsafe_grad>0,'Partial-coordinate counterexample should expose Huber frame masking')
    invalid=[(partial,valid)]
    holes=known.clone();holes[0,10]=True;invalid.append((holes,valid))
    vholes=valid.clone();vholes[0,5]=0;invalid.append((known,vholes))
    for km,vm in invalid:
        try:validate_profile(km,vm)
        except ValueError:pass
        else:raise AssertionError('Unsupported auxiliary mask profile admitted')
    passed('partial-coordinate Huber counterexample recorded; partial/known-hole/valid-hole profiles rejected')
    budget()
    paths=['assets/c010_bridge_auxiliary_fixture_v1.py','assets/check_c010_bridge_physical_auxiliary_v1.py',
        'assets/c010_endpoint_bridge_tensor_v1.py','trainers/ddpm_beat_trainer.py','utils/prefix_conditioning.py',
        'utils/temporal_training.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py',
        'assets/e580_paired_recipe_methods_v1.py','assets/worker_platform_cache_e390_v1.py']
    bindings=[]
    for path in paths:
        data=(ROOT/path).read_bytes();bindings.append(dict(path=path,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    result=dict(status='PASS_SYNTHETIC_PHYSICAL_AUXILIARY_INTERFACE_RESTRICTED_TO_FRAME_PREFIX',
        checks=checks,shape=[b,n,d],dtype='float64',source_AST_closure=closure,
        synthetic_weights='All seven auxiliary weights=1; no recommendation or search. Tail/diversity/6D/semantic options not included.',
        masks=masks,component_parity=parity,independent_forward_errors=independent_errors,
        directional_derivatives=directions,partial_coordinate_Huber_known_gradient=unsafe_grad,
        accepted_profile='Full-frame contiguous known prefix with contiguous valid frames only.',
        angular_units='Per-frame principal SO(3) body-log vectors; no dt multiplication, no transport.',
        runtime_seconds=time.monotonic()-start,peak_sampled_RSS_bytes=peak,
        CUDA_initialized=torch.cuda.is_initialized(),model_or_trainer_modules=[k for k in sys.modules if k.split('.')[0] in ('models','trainers')],
        model_calls=0,optimizer_updates=0,real_data_reads=0,new_quality_scores=0,
        quality='NOT_EVALUATED',production_integration=False,gradient_attenuation_risk_unchanged=True,
        evidence_bindings=bindings)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','runtime_seconds','peak_sampled_RSS_bytes','partial_coordinate_Huber_known_gradient','quality')}))


if __name__=='__main__':main()
