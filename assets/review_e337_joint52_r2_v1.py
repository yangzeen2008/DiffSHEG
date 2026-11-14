# -*- coding: utf-8 -*-
"""Independent physical-coordinate certificate of the single52-condition QP."""
import math

def review(np,get,G,F,lo,hi,alpha,scale,active_lower,active_upper,mu,primal_norm):
    prior=get('prior_certificate');new=get('new_review');originalG=np.asarray(prior['parameter_Gram44']);rebuilt=np.zeros((45,45));rebuilt[:44,:44]=originalG;rebuilt[:44,44]=new['old44_parameter_cross_products'];rebuilt[44,:44]=new['old44_parameter_cross_products'];rebuilt[44,44]=new['parameter_squared_norm']
    if not np.array_equal(G,rebuilt):raise ValueError('Independent actual45 parameter Gram reconstruction')
    mapping=np.zeros((52,45));mapping[:51,:44]=prior['constraint_mapping'];mapping[-1,-1]=1.
    if not np.array_equal(mapping,F):raise ValueError('All52 original gradient expressions independently reconstructed')
    K=np.r_[-mapping[active_lower],mapping[active_upper]];physical_b=np.r_[-lo[active_lower],hi[active_upper]];norms=np.sqrt(np.diag(mapping@G@mapping.T));active_indices=np.r_[np.flatnonzero(active_lower),np.flatnonzero(active_upper)];lam=scale*mu/norms[active_indices]
    response=mapping@G@alpha;primal=max(0.,float(np.max(lo-response)),float(np.max(response-hi)));remainder=alpha+K.T@lam;relative_stationarity=math.sqrt(max(0.,float(remainder@G@remainder)))/primal_norm;complement=float(np.max(np.abs(lam*(K@G@alpha-physical_b))));objective=.5*float(alpha@G@alpha);dual=float(-physical_b@lam-.5*lam@(K@G@K.T)@lam)
    if primal>1e-10 or relative_stationarity>1e-8 or complement>1e-12 or abs(objective-dual)>1e-12 or min(lam)<-1e-12:raise ValueError('Independent raw-coordinate primal/dual global optimality')
    original=np.asarray(get('old_proposal')['full_Gram_matrix']);joint=np.zeros(9);joint[6]=1.;joint[7]=.125
    radius=min(math.sqrt(original[8,8]),-.5*original[6,8]/math.sqrt(original[6,6]),-.5*float(joint@original[:,8])/math.sqrt(float(joint@original@joint)))
    if not math.isclose(radius,prior['original_radius'],abs_tol=1e-12):raise ValueError('Independently recomputed original radius')
    proposal=get('pose_proposal');cap=next(r for r in get('quality')['requirements'] if r['metric']==proposal['metric']);anchor=get('new_worker')['phase_receipts'][0]['metric_value'];bound=min(cap['original_B1_value'],cap['original_CFM_value'])
    if not math.isclose(hi[-1],bound-anchor,abs_tol=1e-12) or proposal['constraint']['scientific_tolerance']!=0:raise ValueError('Unchanged native pose-error constraint')
    normalized_diagonal=np.sqrt(np.diag(G));L=np.linalg.cholesky(G/np.outer(normalized_diagonal,normalized_diagonal));v=L.T@(alpha*normalized_diagonal)/scale
    if not math.isclose(float(v@v)*scale**2,2*objective,abs_tol=1e-12,rel_tol=1e-9):raise ValueError('Independent whitened norm equality')
    return dict(status='PASS_INDEPENDENT_RAW52_OPTIMALITY_RADIUS_AND_POSE_CAP',physical_primal_residual=primal,relative_parameter_stationarity=relative_stationarity,physical_complementarity=complement,physical_primal_objective=objective,physical_dual_objective=dual,physical_objective_gap=objective-dual,minimum_physical_dual=float(min(lam)),independently_recomputed_radius=radius,minimum_norm=primal_norm,within_original_radius=bool(primal_norm<=radius),pose_linear_prediction=anchor+float(response[-1]),original_pose_cap=bound,second_QP_solve_performed=False,finite_quality_certified=False,
        scope='Strong-duality certificate for exactly52 original linearized criteria in the full parameter space. Radius admission follows from the certified minimum norm. This is not a finite-point or full173-quality certificate.')
