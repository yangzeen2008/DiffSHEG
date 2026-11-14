"""Two measured parameter normals; exact active-set KKT, no coefficient search."""
import numpy as np
from utils.c010_es_owned_process import require


def project(u, normals):
    u=np.asarray(u,dtype=np.float64);raw=np.asarray(normals,dtype=np.float64)
    require(u.ndim==1 and raw.shape==(2,len(u)) and np.isfinite(u).all() and np.isfinite(raw).all(),'Two finite full parameter normals')
    norms=np.linalg.norm(raw,axis=1);require(np.all(norms>0),'Nonzero measured normals')
    n=raw/norms[:,None];gram=n@n.T
    require(np.linalg.eigvalsh(gram)[0]>1e-10,'Independent normals required; do not regularize a singular problem')
    tol=1e-12*max(1.,float(np.linalg.norm(u)));valid=[]
    # The four KKT active sets exhaust this two-inequality convex problem.
    # They are algebraic cases, never empirically tuned correction coefficients.
    for active in ((),(0,),(1,),(0,1)):
        lam=np.zeros(2,dtype=np.float64)
        if active:
            ids=list(active);lam[ids]=np.linalg.solve(gram[np.ix_(ids,ids)],n[ids]@u)
        p=u-n.T@lam;residual=n@p
        if np.min(lam)>=-tol and np.max(residual)<=tol and (not active or np.max(np.abs(residual[list(active)]))<=tol):
            stationarity=p-u+n.T@lam
            require(np.linalg.norm(stationarity)<=tol and np.max(np.abs(lam*residual))<=tol,'KKT stationarity and complementarity')
            valid.append((float(np.sum((p-u)**2)),active,p,lam,residual))
    require(bool(valid),'No numerically certified KKT active set')
    objective,active,p,lam,residual=min(valid,key=lambda x:x[0])
    require(np.linalg.norm(p)>tol,'Zero projected direction; no descent direction saved')
    return p,dict(active_constraints=list(active),normal_norms=norms.tolist(),normalized_Gram=gram.tolist(),
        Gram_condition=float(np.linalg.cond(gram)),normalized_multipliers=lam.tolist(),normalized_constraint_residuals=residual.tolist(),
        squared_distance=objective,numerical_KKT_tolerance=tol,formula='min_p ||p-u||^2 subject to c_right dot p <= 0 and c_left dot p <= 0; simultaneous two-normal KKT active sets',
        selected_margin=0,coefficient_scan=False,parameter_displacement_applied=False)
