"""Standalone training-loss statistic prototype, never a trainer or inference edit.

Twelve physical squared-distance features: two forearms x six unordered pairs
of the original four commit segments. Target is paired training motion only.
No torch/model/optimizer imports. Feature cotangent is not a model derivative.
"""
import numpy as np

SEGMENTS=((0,30),(30,40),(40,50),(50,60))
CELLS=tuple((s,t) for s in range(4) for t in range(s+1,4))
FOREARMS=('LArm1','RArm1')
WEIGHTS=np.array([2*(SEGMENTS[s][1]-SEGMENTS[s][0])*(SEGMENTS[t][1]-SEGMENTS[t][0])/2400 for s,t in CELLS],dtype=np.float64)


def features(pair_squared_angles,joint_names):
    """Cross-cell mean squared SO(3) distances, rad^2, shape[2,6]."""
    p=np.asarray(pair_squared_angles)
    if p.shape!=(60,60,len(joint_names)) or len(set(joint_names))!=len(joint_names):
        raise ValueError('Exactly60 unique committed frames and explicit joint names')
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p,p.swapaxes(0,1),atol=1e-12,rtol=1e-12):
        raise ValueError('Finite nonnegative symmetric physical squared angles required')
    ids=[tuple(joint_names).index(j) for j in FOREARMS]
    return np.array([[float(p[SEGMENTS[s][0]:SEGMENTS[s][1],SEGMENTS[t][0]:SEGMENTS[t][1],j].mean())
        for s,t in CELLS] for j in ids],dtype=np.float64)


def paired_training_discrepancy(prediction,target):
    """Raw auxiliary loss in rad^4, with its twelve-feature cotangent.

No coefficient, baseline hinge, metric replacement or parameter update. This
is per-realization supervision, not a proper score for a motion distribution.
Squared energy mismatch avoids differentiating sqrt at a static cell.
"""
    a,b=(np.asarray(x,dtype=np.float64) for x in (prediction,target))
    if a.shape!=(2,6) or b.shape!=(2,6) or not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any():
        raise ValueError('Two finite nonnegative physical feature matrices required')
    d=a-b
    return dict(loss=float(.5*np.sum(WEIGHTS[None,:]*d*d)),feature_cotangent=WEIGHTS[None,:]*d,
        feature_units='rad^2',loss_units='rad^4',model_derivatives=0,parameter_updates=0)


def training_pair2(motion,aa_mean,aa_std,canonical_names):
    """Geometry of saved training outputs/target, with original AA floor."""
    from scipy.spatial.transform import Rotation
    x=np.asarray(motion,dtype=np.float64)
    if x.shape==(1,60,192):x=x[0]
    mean=np.asarray(aa_mean,dtype=np.float64);std=np.maximum(np.asarray(aa_std,dtype=np.float64),.01)
    if x.shape!=(60,192) or mean.shape!=std.shape or mean.shape!=(141,) or not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError('Saved normalized60-frame motion and original141-AA statistics required')
    ids=[tuple(canonical_names).index(j) for j in FOREARMS]
    aa=(x[:,:141]*std+mean).reshape(60,47,3)[:,ids]
    R=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,2,3,3)
    rel=np.swapaxes(R[:,None],-1,-2)@R[None,:]
    v=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(60,60,2,3)
    return np.sum(v*v,axis=-1)
