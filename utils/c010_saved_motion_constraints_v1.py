"""CPU motion-coordinate problem reused from the fixed feasible-step pilot.

No model or label loading. Importing this module does not initialize torch.
"""
import numpy as np
from scipy.spatial.transform import Rotation


class MotionProblem:
    def __init__(self,side,*,source,names,C,captures):
        import torch
        from datasets.rotation_converter import axis_angle_to_matrix,matrix_to_axis_angle
        self.torch=torch;self.exp=axis_angle_to_matrix;self.log=matrix_to_axis_angle
        self.ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')]
        nodes=[source['joint_nodes'][j] for j in self.ids];self.hand=nodes[-1]
        self.C=C
        self.ref,self.desired,self.initial=[C@c[0][:,nodes]@C.T for c in captures]
        self.parent=captures[0][1][:,source['nodes'][nodes[0]]['parent']]
        self.origin=captures[0][2][:,nodes[0]];self.targetp=captures[0][2][:,nodes[-1]]
        self.targetrot=captures[0][1][:,nodes[-1]]
        self.offsets=np.array([C@np.asarray(source['nodes'][n]['offset'])/100 for n in nodes[1:]])
        self.length=np.linalg.norm(self.offsets,axis=-1).sum()
        self.x0=Rotation.from_matrix((self.ref[:,:3].swapaxes(-1,-2)@self.initial[:,:3]).reshape(-1,3,3)).as_rotvec().ravel()
        self.rt,self.at,self.pt,self.wt=map(self.T,(self.ref[:,:3],self.desired,self.parent,self.targetrot))
        self.spans=[(i,i+10) for i in range(0,60,10)]+[(0,60)]
        self.pairs=[(torch.tensor(np.triu_indices(b-a,1)[0]+a),torch.tensor(np.triu_indices(b-a,1)[1]+a),b-a) for a,b in self.spans]
        with torch.no_grad():
            f=self.full(self.T(self.x0));self.amp0=self.amp(f);self.base=float(self.jerk(f))
            self.posebudget=float(self.log(self.at.transpose(-1,-2)@self.T(self.ref)).square().sum())
        self.ampscale=torch.maximum(self.amp0,torch.full_like(self.amp0,1e-4))

    def T(self,a):return self.torch.tensor(a,dtype=self.torch.float64)

    def full(self,x):
        u=self.rt@self.exp(x.reshape(60,3,3));w=self.pt@u[:,0]@u[:,1]@u[:,2]
        return self.torch.cat((u,(w.transpose(-1,-2)@self.wt)[:,None]),dim=1)

    def amp(self,f):
        return self.torch.stack([self.log(f[i].transpose(-1,-2)@f[j]).square().sum(-1).sum(0)*2/(n*n)
                                for i,j,n in self.pairs]).ravel()

    def jerk(self,f):
        v=self.log(f[:-1].transpose(-1,-2)@f[1:])*15
        j=self.torch.diff(self.torch.diff(v,dim=0),dim=0)*225
        return j.square().sum(-1).mean()

    def amp_pose(self,x):
        f=self.full(x)
        return self.torch.cat(((self.amp(f)-self.amp0)/self.ampscale,
            (1-self.log(self.at.transpose(-1,-2)@f).square().sum()/self.posebudget).reshape(1)))

    def objective(self,x,gradient=True):
        t=self.T(x).requires_grad_(gradient);v=self.jerk(self.full(t))/self.base
        return (float(v.detach()),self.torch.autograd.grad(v,t)[0].detach().numpy()) if gradient else float(v.detach())

    @staticmethod
    def hat(v):
        a,b,c=np.moveaxis(v,-1,0);h=np.zeros(v.shape[:-1]+(3,3))
        h[...,0,1]=-c;h[...,0,2]=b;h[...,1,0]=c;h[...,1,2]=-a;h[...,2,0]=-b;h[...,2,1]=a
        return h

    def position(self,x):
        d=x.reshape(60,3,3);u=self.ref[:,:3]@Rotation.from_rotvec(d.reshape(-1,3)).as_matrix().reshape(60,3,3,3)
        w=[];p=[self.origin];rot=self.parent
        for j in range(3):
            rot=rot@u[:,j];w.append(rot);p.append(p[-1]+np.einsum('tij,j->ti',rot,self.offsets[j]))
        t=np.linalg.norm(d,axis=-1);safe=np.maximum(t,1e-8);h=self.hat(d)
        a=np.where(t<1e-4,.5-t*t/24+t**4/720,(1-np.cos(t))/safe**2)
        b=np.where(t<1e-4,1/6-t*t/120+t**4/5040,(t-np.sin(t))/safe**3)
        jr=np.eye(3)-a[...,None,None]*h+b[...,None,None]*(h@h)
        jac=np.zeros((60,3,60,9))
        for j in range(3):
            body=np.cross(w[j].swapaxes(-1,-2),(p[-1]-p[j])[:,None]).swapaxes(-1,-2)/self.length
            jac[np.arange(60),:,np.arange(60),3*j:3*j+3]=body@jr[:,j]
        return ((p[-1]-self.targetp)/self.length).ravel(),jac.reshape(180,540)

    def constraints(self,x,with_jac=True):
        t=self.T(x);ap=self.amp_pose(t).detach().numpy();pv,pj=self.position(x)
        jac=None
        if with_jac:
            aj=self.torch.autograd.functional.jacobian(self.amp_pose,t,vectorize=True).detach().numpy()
            jac=np.concatenate((pj,aj[:28]),axis=0)
        state=dict(position_m=float(np.linalg.norm(pv.reshape(60,3),axis=-1).max()*self.length),
            amplitude_squared_error=float(np.max(np.abs(ap[:28]*self.ampscale.numpy()))),
            pose_budget_slack=float(ap[-1]),chart_max=float(np.max(np.abs(x))))
        return np.r_[pv,ap[:28]],jac,state

    @staticmethod
    def feasible(s):
        return s['position_m']<=1e-9 and s['amplitude_squared_error']<=1e-8 and s['pose_budget_slack']>=-1e-8 and s['chart_max']<=np.pi/2

    def physical(self,x):
        with self.torch.no_grad():f=self.full(self.T(x)).numpy()
        return Rotation.from_matrix((self.C.T@f@self.C).reshape(-1,3,3)).as_rotvec().reshape(60,4,3)


def scalar_readback(physical,spans):
    """SciPy counterpart of amplitude and original body-log jerk energy, no AD."""
    m=Rotation.from_rotvec(physical.reshape(-1,3)).as_matrix().reshape(60,4,3,3)
    amp=[]
    for a,b in spans:
        i,j=np.triu_indices(b-a,1)
        v=Rotation.from_matrix((m[a+i].swapaxes(-1,-2)@m[a+j]).reshape(-1,3,3)).as_rotvec().reshape(len(i),4,3)
        amp.append((v*v).sum(axis=(0,2))*2/(b-a)**2)
    v=Rotation.from_matrix((m[:-1].swapaxes(-1,-2)@m[1:]).reshape(-1,3,3)).as_rotvec().reshape(59,4,3)*15
    j=np.diff(v,n=2,axis=0)*225;e=np.arange(3,60)
    seam=np.logical_or.reduce([(e-3<b)&(e>=b) for b in (30,40,50)])
    energies={g:float(np.mean(np.sum(j[mask]**2,axis=-1))) for g,mask in
              [('full',np.ones(57,dtype=bool)),('interior',~seam),('seam',seam)]}
    return np.array(amp).ravel(),energies
