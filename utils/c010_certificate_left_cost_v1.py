"""One original native amplitude cost, left arm two frozen certificate spans; no weight or update API."""
from utils.c010_es_owned_process import require


def cost(motion,target,mean,std,span):
    require(tuple(span) in ((20,30),(0,10)),'Exactly the two named certificate spans');start,stop=span
    import torch
    from utils.c010_conditional_endpoint_pair import physical_arm_rotations
    from utils.c010_forearm_cross_range_torch_v1 import rotation_leaf,ARM_ORDER
    require(tuple(ARM_ORDER[4:8])==('LShoulder','LArm','LArm1','LHand'),'Original four-joint left arm')
    require(target.shape==motion.shape and not target.requires_grad,'Constant paired TRAIN target')
    def amplitude(x):
        r=physical_arm_rotations(x,mean,std)[:,start:stop,4:8]
        log=rotation_leaf().matrix_to_axis_angle(r[:,:,None].transpose(-1,-2)@r[:,None,:])
        return log.square().sum(-1).mean().sqrt(),(torch.pi-torch.linalg.vector_norm(log,dim=-1).max()).detach()
    a,margin=amplitude(motion)
    with torch.no_grad():truth,_=amplitude(target)
    loss=(a-truth).abs()
    require(loss.shape==() and torch.isfinite(loss),'Finite original left_arm40:50 amplitude error')
    return loss,dict(predicted_amplitude=a,target_amplitude=truth,absolute_gap=loss.detach(),pi_margin=margin)


def numpy_cost(motion,target,mean,std,span):
    require(tuple(span) in ((20,30),(0,10)),'Exactly the two named certificate spans');start,stop=span
    import numpy as np
    from scipy.spatial.transform import Rotation
    from utils.c010_range_finite_readback_v1 import layout
    names,_=layout();ids=[names.index(n) for n in ('LShoulder','LArm','LArm1','LHand')]
    def amplitude(x):
        require(x.shape==(1,60,192),'Complete original normalized motion')
        aa=(x[0,:,:141].astype(np.float64)*np.maximum(np.asarray(std,dtype=np.float64),.01)+np.asarray(mean,dtype=np.float64)).reshape(60,47,3)
        r=Rotation.from_rotvec(aa[start:stop,ids].reshape(-1,3)).as_matrix().reshape(10,4,3,3)
        log=Rotation.from_matrix((r[:,None].swapaxes(-1,-2)@r[None,:]).reshape(-1,3,3)).as_rotvec()
        return float(np.sqrt(np.mean(np.sum(log*log,axis=-1))))
    a,b=amplitude(motion),amplitude(target)
    return dict(error=abs(a-b),predicted_amplitude=a,target_amplitude=b)
