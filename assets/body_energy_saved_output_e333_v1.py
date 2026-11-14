# -*- coding: utf-8 -*-
"""Independent SciPy all47-joint pairwise rotation energy on frames10:20."""
def physical_energy(np,output,bank):
    from scipy.spatial.transform import Rotation
    aa=(output[:,10:20,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)
    r=Rotation.from_rotvec(aa).as_matrix().reshape(1,10,47,3,3)
    pairs=r[:,:,None].swapaxes(-1,-2)@r[:,None,:]
    log=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec()
    return float(np.square(log).sum(-1).mean())

def output_checks(np,anchor,bank,q):
    if np.any(q[:,:10]) or np.any(q[:,20:]) or np.any(q[...,141:]):raise ValueError('Exact10:20 rotation-only output support')
    direction=np.zeros_like(q);direction[:,10:20,:141]=np.random.RandomState(333).normal(size=(1,10,141));direction/=np.linalg.norm(direction)
    checks=[]
    for name,d in (('fixed_output_direction',direction),('own_output_covector',q/np.linalg.norm(q))):
        exact=float(np.sum(q*d))
        for h in (1e-4,5e-5):
            numeric=(physical_energy(np,anchor+h*d,bank)-physical_energy(np,anchor-h*d,bank))/(2*h);tol=1e-7+1e-4*abs(exact)
            checks.append(dict(direction=name,h=h,numeric=numeric,covector_product=exact,error=abs(numeric-exact),tolerance=tol,passed=abs(numeric-exact)<=tol))
    if not all(x['passed'] for x in checks):raise ValueError('Independent physical energy output finite differences')
    return checks
