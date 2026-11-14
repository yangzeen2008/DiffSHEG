# -*- coding: utf-8 -*-
"""Independent physical seam mouth/jaw jerk and its output cotangent."""
import ast
from pathlib import Path

def mouth_indices(root):
    for n in ast.parse((Path(root)/'utils/deployment_contract.py').read_bytes()).body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FACIAL_CHANNELS' for t in n.targets):
            names=ast.literal_eval(n.value);return [i for i,name in enumerate(names) if name.startswith(('mouth','jaw'))]
    raise ValueError('Bound real facial-channel layout required')

def physical_jerk(np,output,target,bank,ids,*,cotangent=False):
    dt=1/15;face=(output[...,141:]-target[...,141:])*bank['face_std'];error=np.diff(face,n=3,axis=1)/dt**3;endpoints=np.arange(3,60);mask=np.logical_or.reduce([(endpoints-3<b)&(endpoints>=b) for b in (30,40,50)])
    selected=error[:,mask][:,:,ids];value=float(np.square(selected).mean())
    if not cotangent:return value
    adjoint=np.zeros_like(error);adjoint[:,mask]=0.;selected_error=np.zeros_like(error);selected_error[:,:,ids]=error[:,:,ids];selected_error[:,~mask]=0.;adjoint=2*selected_error/(int(mask.sum())*len(ids))
    gradient=np.zeros_like(output);physical=np.zeros_like(output[...,141:])
    for offset,coefficient in enumerate((-1.,3.,-3.,1.)):physical[:,offset:offset+57]+=coefficient*adjoint/dt**3
    gradient[...,141:]=physical*bank['face_std'];return value,gradient
