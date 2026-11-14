"""Only new live range composition: saved TRAIN endpoints, no model/GPU work."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_forearm_range_live_CPU_20261026'


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    import numpy as np
    import torch
    from utils import c010_forearm_cross_range_torch_v1 as L
    read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
    base=ROOT/'logs/c010_forearm_cross_range_design_20261026'
    h=read(base/'final_handoff_v1.json');assessment=read(base/'assessment_result_v1.json')
    for b in h['bindings']:require(file_binding(b['path'])==b,'Frozen12-feature design')
    quality=read(ROOT/'logs/c010_W544_quality_real_20261025T181929Z/enabled_protocol_v1.json')
    endpoint=ROOT/'logs/c010_conditional_endpoint_real_pair_20261025/pair_endpoints_v1.npz'
    inputs=[file_binding(x) for x in (Path(__file__),ROOT/'utils/c010_forearm_cross_range_torch_v1.py',base/'final_handoff_v1.json',base/'assessment_result_v1.json',endpoint)]+list(quality['stats'].values())
    bounded_json(OUT/'plan_v1.json',dict(scope='New range loss composition only, no old interface/model tests',input_bindings=inputs,
        endpoint_FD_step=1e-5,atol=1e-6,rtol=1e-5,CPU_seconds=60,real_model_calls=0,training_labels_read=0))
    torch.set_num_threads(2)
    mean=np.load(quality['stats']['aa_mean']['path'],allow_pickle=False);std=np.load(quality['stats']['aa_std']['path'],allow_pickle=False)
    checks=[];measure=[];AD=0
    with np.load(endpoint,allow_pickle=False) as z:
        for i in (1,2):
            x=torch.tensor(z['candidate_'+str(i)],dtype=torch.float64,requires_grad=True)
            target=assessment['training_probe'][i-1]['target_feature']
            loss,f,margin=L.range_loss(x,mean,std,target)
            require(np.allclose(f.detach().numpy(),assessment['training_probe'][i-1]['feature'],atol=1e-10,rtol=1e-9),'New torch feature matches frozen NumPy statistic')
            require(abs(float(loss)-assessment['training_probe'][i-1]['raw_auxiliary_loss'])<1e-9,'Same raw range loss')
            g=torch.autograd.grad(loss,x)[0];AD+=1
            require(torch.isfinite(g).all() and x.grad is None,'Finite endpoint derivative, no grad buffers')
            indices,_=L.physical_arm_rotations.__globals__['_physical_helpers']()
            arms=L.ARM_ORDER;selected=[indices[arms.index(j)]*3+k for j in L.FOREARMS for k in range(3)]
            other=[j for j in range(192) if j not in selected]
            require(torch.count_nonzero(g[:,:,other])==0,'Direct new loss support only six forearm AA channels')
            gen=torch.Generator().manual_seed(261026+i);d=torch.randn(x.shape,generator=gen,dtype=torch.float64);d=d/d.square().mean().sqrt()
            step=1e-5
            with torch.no_grad():fd=(L.range_loss(x+step*d,mean,std,target)[0]-L.range_loss(x-step*d,mean,std,target)[0])/(2*step)
            ad=(g*d).sum();err=abs(float(fd-ad));require(err<=1e-6+1e-5*max(abs(float(fd)),abs(float(ad))),'New loss endpoint directional derivative FD')
            require(float(margin)>1e-4,'Observed cross-distance branch margin')
            # Actual FP32 endpoint computation, without a second derivative test.
            with torch.no_grad():l32,f32,_=L.range_loss(x.float(),mean,std,target)
            require(abs(float(l32)-float(loss))<2e-5+2e-5*abs(float(loss)),'FP32 range values consistent')
            checks.extend([f'draw{i}_feature_parity',f'draw{i}_loss_parity',f'draw{i}_finite_derivative',f'draw{i}_local_support',f'draw{i}_new_FD',f'draw{i}_branch_margin',f'draw{i}_FP32'])
            measure.append(dict(draw=i,loss=float(loss),gradient_L2=float(g.norm()),AD_slope=float(ad),FD_slope=float(fd),FD_error=err,branch_margin=float(margin)))
    static=torch.zeros((1,60,192),dtype=torch.float64,requires_grad=True)
    value,_,_=L.range_loss(static,mean,std,np.zeros((2,6)));grad=torch.autograd.grad(value,static)[0];AD+=1
    require(torch.isfinite(grad).all() and abs(float(value))<1e-20 and float(grad.norm())<1e-12,'New energy loss static-cell finite zero limit')
    checks.append('static_cell_finite_zero_limit')
    require(not torch.cuda.is_initialized() and time.monotonic()-start<60,'Bounded CPU-only new loss verification')
    for b in inputs:require(file_binding(b['path'])==b,'CPU inputs unchanged')
    result=dict(status='NEW_LIVE_RANGE_ENDPOINT_MATH_CPU_PASS_NOT_MODEL_VJP',checks=checks,check_count=len(checks),measurements=measure,
        CPU_seconds=time.monotonic()-start,endpoint_AD_calls=AD,numerical_endpoint_perturbations=4,model_calls=0,model_VJPs=0,updates=0,label_payload_reads=0,
        source_binding=file_binding(ROOT/'utils/c010_forearm_cross_range_torch_v1.py'),plan_binding=file_binding(OUT/'plan_v1.json'),queued_actions=[])
    bounded_json(OUT/'CPU_result_v1.json',result);print(dict(status=result['status'],checks=len(checks),AD=AD,seconds=result['CPU_seconds']))


if __name__=='__main__':main()
