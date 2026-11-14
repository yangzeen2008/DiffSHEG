"""Common descent from fixed measured rows; exact KKT active-set enumeration."""
from itertools import combinations
import numpy as np
from utils.c010_es_owned_process import require


def solve(gradients):
    g=np.asarray(gradients,dtype=np.float64)
    require(g.ndim==2 and 2<=len(g)<=10 and np.isfinite(g).all(),'Two to ten measured same-coordinate gradients')
    norms=np.linalg.norm(g,axis=1);require(np.all(norms>0),'Nonzero complete measured gradients')
    n=g/norms[:,None];gram=n@n.T
    try:np.linalg.cholesky(gram)
    except np.linalg.LinAlgError:
        return None,dict(status='UNKNOWN_NO_NUMERIC_POSITIVE_DEFINITE_GRAM',common_descent_infeasible=False)
    tol=1e-9;valid=[];cases=0
    # min ||p||^2/2 s.t. Np <= -1. Each active set is an algebraic
    # KKT case, not a sweep over candidate coefficients, radii or outputs.
    for width in range(1,len(g)+1):
        for active in combinations(range(len(g)),width):
            cases+=1;ids=list(active);lam=np.linalg.solve(gram[np.ix_(ids,ids)],np.ones(width))
            pair=gram[:,ids]@lam
            if np.min(lam)<-tol or np.min(pair)<1-tol:continue
            raw=-n[ids].T@lam;primal=n@raw+1
            if np.max(primal)>tol or np.max(np.abs(primal[ids]))>tol:continue
            full=np.zeros(len(g));full[ids]=lam
            stationarity=np.linalg.norm(raw+n.T@full)
            complementarity=np.max(np.abs(full*primal))
            if stationarity>tol*max(1.,np.linalg.norm(raw)) or complementarity>tol:continue
            valid.append((float(raw@raw),active,raw,full,primal))
    if not valid:
        return None,dict(status='UNKNOWN_NO_CERTIFIED_ACTIVE_SET',algebraic_active_sets_checked=cases,common_descent_infeasible=False)
    objective,active,raw,lam,residual=min(valid,key=lambda x:(x[0],len(x[1]),x[1]))
    length=float(np.linalg.norm(raw));direction=raw/length;slopes=g@direction;normalized=n@direction
    require(np.max(slopes)<0 and np.max(normalized)<0 and abs(np.linalg.norm(direction)-1)<1e-12,'Strict descent in every known row')
    return direction,dict(status='COMMON_UNIT_DIRECTION_FROM_CERTIFIED_KKT',
        criterion='maximize minimum_i[-unit(g_i).dot(d)] subject to ||d||<=1; equivalent min||p||^2/2 with Np<=-1, normalize once',
        gradient_norms=norms.tolist(),normalized_Gram=gram.tolist(),normalized_Gram_condition=float(np.linalg.cond(gram)),
        active_constraints=list(active),dual_multipliers=lam.tolist(),raw_squared_norm=objective,raw_norm=length,
        normalized_primal_residuals=residual.tolist(),numeric_KKT_tolerance=tol,
        physical_unit_slopes=slopes.tolist(),normalized_unit_slopes=normalized.tolist(),worst_normalized_descent=float(-normalized.max()),
        algebraic_active_sets_checked=cases,empirical_coefficient_or_radius_candidates_evaluated=0,
        multipliers_are_not_training_loss_weights=True,finite_quality_guaranteed=False,training_admitted=False)
