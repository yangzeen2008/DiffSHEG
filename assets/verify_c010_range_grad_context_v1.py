"""Regression for actual loader-disabled grad mode, using saved W544 endpoints.

No loader/model/GPU replay, labels reopened, parameter VJP or candidate.
Five CPU endpoint derivatives are context checks, not model directions.
"""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
from assets.run_c010_forearm_range_parameter_v3 import read
SOURCE=ROOT/'logs/c010_forearm_range_parameter_v3_real_20261025T204925Z/actual_run'
OUT=ROOT/'logs/c010_forearm_range_grad_context_CPU_20261026'


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False)
    import numpy as np
    import torch
    from utils import c010_forearm_cross_range_torch_v1 as L
    w=read(SOURCE/'worker_failure_v1.json');f=read(SOURCE/'forward_complete_v1.json')
    require(w['model_VJP_attempts']==1 and w['attempted_fields']==1600 and w['label_payload_reads']==1
        and w['failure']['message']=='element 0 of tensors does not require grad and does not have a grad_fn','Exact observed ambient-context failure')
    require(file_binding(f['endpoint_binding']['path'])==f['endpoint_binding'],'Exact saved actual W544 target/output arrays')
    inputs=[file_binding(x) for x in (Path(__file__),ROOT/'utils/c010_forearm_cross_range_torch_v1.py',ROOT/'utils/c010_repeat_parent_loader_v1.py',SOURCE/'worker_failure_v1.json',SOURCE/'forward_complete_v1.json')]+[f['endpoint_binding']]
    bounded_json(OUT/'plan_v1.json',dict(scope='New loss graph context regression only; loader grad-off state simulated, no loader replay',input_bindings=inputs,
        new_model_calls=0,new_label_file_reads=0,archived_target_arrays_reused=1,CPU_seconds=60,updates=0))
    torch.set_num_threads(2);checks=[];gout={};values={};was=torch.is_grad_enabled()
    with np.load(f['endpoint_binding']['path'],allow_pickle=False) as z:
        x=torch.tensor(z['candidate'],dtype=torch.float64,requires_grad=True)
        target=torch.tensor(z['target'],dtype=torch.float64);mean=torch.tensor(z['mean'],dtype=torch.float64);std=torch.tensor(z['std'],dtype=torch.float64)
    with torch.no_grad():
        broken,_=L.observables(x,target,mean,std)
        require(all(not a.requires_grad and a.grad_fn is None for a in broken.values()),'Reproduce five scalar constants under actual loader ambient mode');checks.append('ambient_disabled_reproduces_all_five_constant_scalars')
        with torch.enable_grad():
            scalars,_=L.observables(x,target,mean,std)
            require(all(a.requires_grad and a.grad_fn is not None for a in scalars.values()),'Explicit scope connects all five new scalar graphs');checks.append('explicit_scope_connects_all_five_scalars')
            for i,name in enumerate(L.OBSERVABLES):
                value=float(scalars[name].detach());original=f['scalar_values'][name]
                require(abs(value-original)<2e-4+2e-5*abs(value),'Saved actual scalar value unchanged');checks.append('same_actual_value_'+name)
                g=torch.autograd.grad(scalars[name],x,retain_graph=i<4)[0]
                require(g.shape==x.shape and torch.isfinite(g).all(),'Finite new endpoint derivative');checks.append('finite_endpoint_derivative_'+name)
                gout[name]=g.detach().numpy().copy();values[name]=dict(CPU_value=value,original_FP32_value=original,endpoint_gradient_L2=float(g.norm()))
            require(x.grad is None and target.grad is None,'No grad buffers or target derivatives');checks.append('no_grad_buffers_or_target_derivatives')
        require(not torch.is_grad_enabled(),'Explicit scope restores caller disabled mode');checks.append('caller_disabled_mode_restored')
    require(torch.is_grad_enabled()==was,'Outer CPU context restored');checks.append('outer_context_restored')
    require(not torch.cuda.is_initialized() and time.monotonic()-start<60,'CPU-only bounded context regression');checks.append('CPU_only_no_CUDA_or_model')
    for b in inputs:require(file_binding(b['path'])==b,'Saved inputs unchanged')
    path=OUT/'endpoint_derivatives_v1.npz'
    with path.open('xb') as stream:np.savez_compressed(stream,**gout)
    result=dict(status='EXPLICIT_GRAD_SCOPE_CPU16_PASS_NOT_MODEL_PARAMETER_VJP',check_count=len(checks),checks=checks,values=values,
        failure_cause='Frozen parent loader sets grad mode False. Rollout locally enables its graph then restores False. New scalar construction must use explicit enable_grad.',
        source_binding=file_binding(Path(__file__)),plan_binding=file_binding(OUT/'plan_v1.json'),endpoint_derivatives_binding=file_binding(path),
        CPU_seconds=time.monotonic()-start,endpoint_AD_calls=5,new_model_calls=0,model_VJPs=0,new_sampling=0,new_label_file_reads=0,archived_target_arrays_reused=1,
        updates=0,parameter_direction_measured=False,queued_actions=[])
    require(len(checks)==16,'Exactly16 new context checks')
    bounded_json(OUT/'CPU_result_v1.json',result);print(dict(status=result['status'],checks=len(checks),endpoint_AD=5,model_VJPs=0,seconds=result['CPU_seconds']))


if __name__=='__main__':main()
