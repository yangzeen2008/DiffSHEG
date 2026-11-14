# -*- coding: utf-8 -*-
"""Real metric expressions on saved outputs, plus independent SciPy scalars."""
import math

def differentiable_values(x,target,stats):
    import torch
    from utils.rollout_objectives import compute_rollout_objectives,_physical,_groups,_rotation_log,rollout_support,CANONICAL_SPINE_NECK_141_JOINTS
    native=compute_rollout_objectives(x,target,unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)
    values={f'component_mse/{component}/{scope}/{group}':value for component,scopes in native['group_losses'].items() for scope,groups in scopes.items() for group,value in groups.items()}
    rotation,face=_physical(x,**stats);unused,truth_face=_physical(target,**stats);gestures,faces=_groups(CANONICAL_SPINE_NECK_141_JOINTS);meta={}
    for begin,end in [(0,60)]+[(j,j+10) for j in range(0,60,10)]:
        r=rotation[:,begin:end];energy=_rotation_log(r[:,:,None].transpose(-1,-2)@r[:,None,:]).square().sum(-1).mean()
        label='full' if (begin,end)==(0,60) else 'block';key=f'amplitude_absolute_error/{label}/{begin}:{end}/gesture_pairwise_rms_radians/all';values[key]=energy
    angular=_rotation_log(rotation[:,:-1].transpose(-1,-2)@rotation[:,1:]);angles=torch.linalg.vector_norm(angular,dim=-1);supports=rollout_support('cold_start',1)
    for scope,mask in supports['masks'].items():
        for group,ids in gestures.items():
            key=f'max_adjacent_angle_radians/{scope}/{group}';part=angles[:,mask][:,:,ids].reshape(-1);value=part.max();values[key]=value
            ordered=torch.sort(part.detach()).values;meta[key]=dict(exact_active_count=int((part.detach()==value.detach()).sum()),runner_up_gap=float(ordered[-1]-ordered[-2]),differentiable_active_branch=bool(ordered[-1]>ordered[-2]))
    for group,ids in faces.items():
        for edge in ('min','max'):
            key=f'face_range_absolute_error/{group}/{edge}';part=face[:,:,ids].reshape(-1);truth=truth_face[:,:,ids].reshape(-1);value=part.min() if edge=='min' else part.max();target_edge=truth.min() if edge=='min' else truth.max();values[key]=(value-target_edge).abs()
            ordered=torch.sort(part.detach()).values;gap=float(ordered[1]-ordered[0]) if edge=='min' else float(ordered[-1]-ordered[-2]);error_gap=float((value-target_edge).abs().detach())
            meta[key]=dict(exact_active_count=int((part.detach()==value.detach()).sum()),runner_up_gap=gap,absolute_error_gap=error_gap,differentiable_active_branch=gap>0 and error_gap>0)
    return values,native['metrics'],meta

class IndependentScalars:
    """SciPy/NumPy definitions; never calls the Torch metric expressions."""
    def __init__(self,np,Rotation,bank,target,gestures,faces):
        self.np=np;self.Rotation=Rotation;self.bank=bank;self.gestures=gestures;self.faces=faces;self.target_rotation=self.rotation(target);self.target_face=self.face(target);self.dt=1/15
        self.target_angular=self.log(self.target_rotation[:,:-1].swapaxes(-1,-2)@self.target_rotation[:,1:])/self.dt
    def face(self,value):return value[...,141:]*self.bank['face_std']+self.bank['face_mean']
    def rotation(self,value):
        aa=(value[...,:141]*self.np.maximum(self.bank['aa_std'].astype(self.np.float64),.01)+self.bank['aa_mean']).reshape(-1,3)
        return self.Rotation.from_rotvec(aa).as_matrix().reshape(value.shape[0],value.shape[1],47,3,3)
    def log(self,value):return self.Rotation.from_matrix(value.reshape(-1,3,3)).as_rotvec().reshape(value.shape[:-2]+(3,))
    def mask(self,order,scope):
        endpoints=self.np.arange(order,60);seam=self.np.zeros(len(endpoints),dtype=bool)
        for boundary in (30,40,50):seam|=(endpoints==boundary) if order==0 else ((endpoints-order<boundary)&(endpoints>=boundary))
        return self.np.ones(len(endpoints),dtype=bool) if scope=='full' else seam if scope=='seam' else ~seam
    def scalar(self,metric,value):
        np=self.np;parts=metric.split('/')
        if parts[0]=='amplitude_absolute_error':
            begin,end=map(int,parts[2].split(':'));r=self.rotation(value[:,begin:end]);pairs=r[:,:,None].swapaxes(-1,-2)@r[:,None,:];return float(np.square(self.log(pairs)).sum(-1).mean())
        if parts[0]=='component_mse':
            component,scope,group=parts[1:];order={'pose':0,'reconstruction':0,'velocity':1,'acceleration':2,'jerk':3}[component.split('_',1)[1]]
            if component.startswith('face_'):
                f=self.face(value);truth=self.target_face
                for unused in range(order):f=np.diff(f,axis=1)/self.dt;truth=np.diff(truth,axis=1)/self.dt
                error=np.square(f-truth);return float(error[:,self.mask(order,scope)][:,:,self.faces[group]].mean())
            r=self.rotation(value)
            if order==0:error=np.square(self.log(r.swapaxes(-1,-2)@self.target_rotation)).sum(-1)
            else:
                angular=self.log(r[:,:-1].swapaxes(-1,-2)@r[:,1:])/self.dt;truth=self.target_angular
                for unused in range(order-1):angular=np.diff(angular,axis=1)/self.dt;truth=np.diff(truth,axis=1)/self.dt
                error=np.square(angular-truth).sum(-1)
            return float(error[:,self.mask(order,scope)][:,:,self.gestures[group]].mean())
        if parts[0]=='max_adjacent_angle_radians':
            r=self.rotation(value);angle=np.linalg.norm(self.log(r[:,:-1].swapaxes(-1,-2)@r[:,1:]),axis=-1)
            return float(angle[:,self.mask(1,parts[1])][:,:,self.gestures[parts[2]]].max())
        if parts[0]=='face_range_absolute_error':
            face=self.face(value)[:,:,self.faces[parts[1]]];target=self.target_face[:,:,self.faces[parts[1]]];edge=parts[2]
            return abs(float(face.min()-target.min())) if edge=='min' else abs(float(face.max()-target.max()))
        raise ValueError('Original primitive family required')
