"""Only two newly selected span parities, synthetic motions, no AD/model."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
import numpy as np
from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
route_dataset_leaves()
from utils.rollout_objectives import _amplitude
from utils.c010_conditional_endpoint_pair import physical_arm_rotations
from utils.c010_certificate_left_cost_v1 import cost,numpy_cost
from utils.c010_range_finite_readback_v1 import layout
from utils.c010_es_owned_process import require,bounded_json,file_binding


def main():
    torch.set_num_threads(2);out=ROOT/'logs/c010_certificate_spans_CPU_20261026';out.mkdir(exist_ok=False)
    x=torch.zeros((1,60,192),dtype=torch.float64);names,_=layout();t=torch.arange(60,dtype=torch.float64)
    for j,n in enumerate(names):
        if n in ('LShoulder','LArm','LArm1','LHand'):x[0,:,3*j+2]=(t*.006+.015*torch.sin(t*.4))*(1+j/47)
        if n in ('RShoulder','RArm','RArm1','RHand'):x[0,:,3*j]=.2*torch.sin(t*.5)
    target=x*.4;mean=torch.zeros(141,dtype=torch.float64);std=torch.ones(141,dtype=torch.float64)
    groups={'left_arm':(4,5,6,7)};amplitudes={}
    for tag,motion in [('prediction',x),('target',target)]:
        rows=_amplitude(physical_arm_rotations(motion,mean,std),motion[...,141:],groups,{},10,1/15)
        amplitudes[tag]={(r['start'],r['stop']):r['gesture_pairwise_rms_radians']['left_arm'] for r in rows}
    cases=[]
    for span in ((20,30),(0,10)):
        expected=abs(amplitudes['prediction'][span]-amplitudes['target'][span]);value,_=cost(x,target,mean,std,span)
        independent=numpy_cost(x.numpy(),target.numpy(),mean.numpy(),std.numpy(),span)['error']
        require(abs(float(value)-expected)<1e-12 and abs(independent-expected)<1e-12,'Correct left-arm span vs original native amplitude')
        cases.append(dict(span=span,original=expected,Torch=float(value),NumPy=independent))
    require(not torch.cuda.is_initialized(),'Synthetic CPU only')
    bounded_json(out/'CPU_result_v1.json',dict(status='TWO_NEW_CERTIFICATE_SPANS_ORIGINAL_NATIVE_PARITY_PASS',checks=2,cases=cases,model_calls=0,AD=0,
        target_payload_reads=0,updates=0,source_bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_certificate_left_cost_v1.py'),file_binding(ROOT/'utils/rollout_objectives.py')]))
    print(dict(status='TWO_NEW_SPANS_CPU_PASS',cases=cases))


if __name__=='__main__':main()
