"""Live twelve-feature range loss; pure endpoint math, no sampler or update.

Same frozen statistic as numpy_v1. Reuses original physical rotation leaves.
Diagnostics are cotangent targets, never a new quality/admission rule.
"""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import torch
from utils.c010_es_owned_process import require
from utils.c010_conditional_endpoint_pair import physical_arm_rotations,ROTATION_SHA
from utils.c010_conditional_energy_score import ARM_ORDER

ROOT=Path(__file__).resolve().parents[1]
SEGMENTS=((0,30),(30,40),(40,50),(50,60))
CELLS=tuple((s,t) for s in range(4) for t in range(s+1,4))
FOREARMS=('LArm1','RArm1')
OBSERVABLES=('range','jerk_left','jerk_right','jerk_right_hand','arm_pose')


@lru_cache(maxsize=1)
def rotation_leaf():
    path=ROOT/'datasets/rotation_converter.py'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==ROTATION_SHA,'Original rotation leaf unchanged')
    spec=importlib.util.spec_from_file_location('_c010_range_rotation_leaf',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def features_from_rotations(R):
    ids=torch.tensor([ARM_ORDER.index(j) for j in FOREARMS],device=R.device)
    F=R.index_select(2,ids);values=[];margins=[]
    for s,t in CELLS:
        a,b=SEGMENTS[s];u,v=SEGMENTS[t]
        rel=F[:,a:b,None].transpose(-1,-2)@F[:,None,u:v]
        log=rotation_leaf().matrix_to_axis_angle(rel)
        values.append(log.square().sum(-1).mean((1,2))[0]);margins.append(torch.pi-torch.linalg.vector_norm(log,dim=-1).max())
    return torch.stack(values,dim=-1),torch.stack(margins).min().detach()


def range_loss(motion,mean,std,target_features):
    R=physical_arm_rotations(motion,mean,std);f,margin=features_from_rotations(R)
    target=torch.as_tensor(target_features,device=motion.device,dtype=motion.dtype)
    require(target.shape==(2,6) and not target.requires_grad and torch.isfinite(target).all() and (target>=0).all(),'Constant paired TRAIN target12')
    weights=motion.new_tensor((.25,.25,.25,1/12,1/12,1/12))
    return .5*((f-target).square()*weights).sum(),f,margin


def observables(motion,target_motion,mean,std):
    """Five fixed scalars on one live complete60 own-history trajectory."""
    require(not target_motion.requires_grad and target_motion.shape==motion.shape,'Loss-side constant training motion')
    R=physical_arm_rotations(motion,mean,std)
    with torch.no_grad():target_R=physical_arm_rotations(target_motion,mean,std);target_f,_=features_from_rotations(target_R)
    f,margin=features_from_rotations(R);weights=motion.new_tensor((.25,.25,.25,1/12,1/12,1/12))
    log=rotation_leaf().matrix_to_axis_angle
    velocity=log(R[:,:-1].transpose(-1,-2)@R[:,1:])*15
    jerk=torch.diff(velocity,n=2,dim=1)*225
    mask=torch.tensor([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)],device=motion.device)
    energy=jerk[:,mask].square().sum(-1)
    def rms(ids):return energy[:,:,ids].mean().sqrt()
    left=[i for i,n in enumerate(ARM_ORDER) if n.startswith('L')];right=[i for i,n in enumerate(ARM_ORDER) if n.startswith('R')]
    pose=log(target_R.transpose(-1,-2)@R).square().sum(-1).mean().sqrt()
    values=dict(range=.5*((f-target_f).square()*weights).sum(),jerk_left=rms(left),jerk_right=rms(right),
        jerk_right_hand=rms([ARM_ORDER.index('RHand')]),arm_pose=pose)
    require(tuple(values)==OBSERVABLES and all(x.shape==() and torch.isfinite(x) for x in values.values()),'Fixed finite observable scalars')
    return values,dict(predicted_features=f,target_features=target_f,range_branch_margin=margin)
