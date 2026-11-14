"""Small-matrix analysis of full, streamed parameter gradients; no proposals."""
import math
from fractions import Fraction


def analyze(np, G, merit_G, merit_cross, products, spec, interval_rows, plan, control):
    keys=spec['region_order'];norms=np.sqrt(np.diag(G))
    if not np.isfinite(G).all() or not np.all(norms>0):raise ValueError('Finite nonzero42 parameter rows')
    R=G/np.outer(norms,norms);R=(R+R.T)*.5
    if np.max(np.abs(np.diag(R)-1))>1e-10 or np.max(np.abs(R))>1+1e-10:raise ValueError('Actual normalized Gram/Cauchy checks')
    eig,U=np.linalg.eigh(R);threshold=plan['rank_rel']*float(eig[-1])
    if eig[0]<-threshold:raise ValueError('Significant negative Gram eigenvalue')
    rank=int(np.count_nonzero(eig>threshold));sensitivity={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in plan['rank_sensitivity']}
    chol_error=None
    if rank==42:
        L=np.linalg.cholesky(R);chol_error=float(np.linalg.norm(L@L.T-R,ord=np.inf))
        if chol_error>1e-10:raise ValueError('Independent positive-definite factorization')
    D=np.sqrt(np.diag(merit_G));R6=merit_G/np.outer(D,D);E=merit_cross/D[:,None]/norms[None,:]
    eig6=np.linalg.eigvalsh(R6)
    if eig6[0]<=1e-12*eig6[-1]:raise ValueError('Original six-merit span remains independent')
    z=np.linalg.solve(R6,E);z2=np.linalg.lstsq(R6,E,rcond=1e-12)[0]
    if not np.allclose(z,z2,atol=1e-10,rtol=1e-8):raise ValueError('Two old-span projection paths agree')
    projected=np.sum(E*z,axis=0);residual=1.-projected
    if np.min(residual)<-1e-8 or np.max(residual)>1+1e-8:raise ValueError('Orthogonal information fractions')
    idx=keys.index('left_fingers/0:60')
    if not math.isclose(float(residual[idx]),control['residual_squared_norm_fraction'],abs_tol=1e-7,rel_tol=1e-7):raise ValueError('Independent archived full-coordinate E316 control')
    rows={r['key']:r for r in interval_rows};signs=[];classified=[]
    for k in keys:
        r=rows[k];lo=r['lower_rhs'];hi=r['upper_rhs']
        if not math.isfinite(lo) or not math.isfinite(hi) or lo>hi:raise ValueError('Original finite ordered intervals')
        sign=1 if lo>0 else (-1 if hi<0 else 0);signs.append(sign)
        classified.append(dict(region=k,anchor_admissible=sign==0,required_energy_change='increase' if sign==1 else ('decrease' if sign==-1 else 'preserve_interval'),lower_rhs=lo,upper_rhs=hi,outside_six_merit_squared_norm_fraction=float(max(0.,residual[keys.index(k)]))))
    pairs=[];repair=[]
    for i in range(42):
        for j in range(i+1,42):
            value=float(R[i,j]);pairs.append(dict(first=keys[i],second=keys[j],cosine=value))
            if signs[i] and signs[j]:repair.append(dict(first=keys[i],second=keys[j],repair_cosine=signs[i]*signs[j]*value))
    # A check of the already existing Adam ray, never a selection of a new t.
    lower=[];upper=[];zero_infeasible=[]
    for k,d in zip(keys,products):
        lo,hi=rows[k]['lower_rhs'],rows[k]['upper_rhs']
        if d==0:
            if not lo<=0<=hi:zero_infeasible.append(k)
            continue
        a,b=Fraction.from_float(lo)/Fraction.from_float(float(d)),Fraction.from_float(hi)/Fraction.from_float(float(d))
        lower.append((min(a,b),k));upper.append((max(a,b),k))
    low=max(lower);high=min(upper);gap=high[0]-low[0]
    ray=dict(existing_direction='joint_Adam',affine_feasible=not zero_infeasible and gap>=0,lower_region=low[1],upper_region=high[1],necessary_lower_t=float(low[0]),necessary_upper_t=float(high[0]),zero_slope_infeasible_regions=zero_infeasible,exact_binary_scalar_gap=dict(numerator=str(gap.numerator),denominator=str(gap.denominator)),no_t_selected=True,nonlinear_claim=False)
    tolerance=plan['cosine_zero_tolerance']
    return dict(normalized_parameter_Gram=R.tolist(),parameter_Gram=G.tolist(),normalized_eigenvalues=eig.tolist(),numerical_row_rank=rank,rank_relative_threshold=plan['rank_rel'],rank_sensitivity=sensitivity,
        normalized_condition_number=float(eig[-1]/eig[0]) if eig[0]>0 else None,cholesky_reconstruction_error=chol_error,
        pair_count=len(pairs),negative_cosine_pairs=sum(r['cosine']<-tolerance for r in pairs),strongest_opposing_gradient_pairs=sorted(pairs,key=lambda r:r['cosine'])[:12],
        violating_regions=sum(s!=0 for s in signs),legal_regions=sum(s==0 for s in signs),repair_pair_count=len(repair),opposing_repair_pairs=sum(r['repair_cosine']<-tolerance for r in repair),strongest_repair_conflicts=sorted(repair,key=lambda r:r['repair_cosine'])[:12],
        region_rows=classified,outside_six_merit_squared_norm_fractions={k:float(max(0.,v)) for k,v in zip(keys,residual)},six_merit_normalized_eigenvalues=eig6.tolist(),archived_E316_residual_fraction_reproduced=float(residual[idx]),
        existing_Adam_ray=ray,unrestricted_linearized_activity_intervals_numerically_feasible=True if rank==42 else None,
        affine_conclusion_scope='Only42 frozen activity rows at theta1 and B1, unrestricted parameter tangent; full numerical row rank implies a surjective linear response map. No finite-step or173-quality certificate.',
        finite_step_feasibility_certified=False,original_173_quality_metrics_certified=False,new_parameter_solutions=0,new_parameter_points=0,new_updates=0,quality='NOT_EVALUATED',training_admitted=False)
