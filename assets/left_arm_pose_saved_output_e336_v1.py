# -*- coding: utf-8 -*-
"""Independent SciPy native left-arm pose error on three cold-start seam frames."""
import ast
from pathlib import Path

def joint_ids():
    path=Path(__file__).absolute().parents[1]/'datasets/beat_bvh_layout.py'
    for n in ast.parse(path.read_bytes()).body:
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets):
            names=ast.literal_eval(n.value);return [names.index(k) for k in ('LShoulder','LArm','LArm1','LHand')]
    raise ValueError('Original47-joint layout required')

def physical_pose(np,output,bank):
    from scipy.spatial.transform import Rotation
    ids=joint_ids();frames=[30,40,50];std=np.maximum(bank['aa_std'].astype(np.float64),.01);target=bank['gt_normalized'][0,:60][None].astype(np.float64)
    def rotation(x):
        aa=(x[...,:141]*std+bank['aa_mean']).reshape(1,60,47,3)[:,frames][:,:,ids]
        return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix()
    difference=rotation(output).swapaxes(-1,-2)@rotation(target);log=Rotation.from_matrix(difference).as_rotvec()
    return float(np.square(log).sum(-1).mean())

def output_checks(np,anchor,bank,q):
    mask=np.zeros_like(q,dtype=bool)
    for frame in (30,40,50):
        for joint in joint_ids():mask[:,frame,joint*3:joint*3+3]=True
    if mask.sum()!=36 or np.any(q[~mask]) or np.linalg.norm(q)==0:raise ValueError('Exact three-frame four-joint pose gradient support')
    direction=np.zeros_like(q);direction[mask]=np.random.RandomState(335).normal(size=int(mask.sum()));direction/=np.linalg.norm(direction);checks=[]
    for name,d in (('fixed_support_direction',direction),('own_output_covector',q/np.linalg.norm(q))):
        exact=float(np.sum(q*d))
        for h in (1e-4,5e-5):
            numeric=(physical_pose(np,anchor+h*d,bank)-physical_pose(np,anchor-h*d,bank))/(2*h);tol=1e-7+1e-4*abs(exact);checks.append(dict(direction=name,h=h,numeric=numeric,covector_product=exact,error=abs(numeric-exact),tolerance=tol,passed=abs(numeric-exact)<=tol))
    if not all(x['passed'] for x in checks):raise ValueError('Independent pose output finite differences')
    return checks
