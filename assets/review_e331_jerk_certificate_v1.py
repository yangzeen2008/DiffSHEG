# -*- coding: utf-8 -*-
"""Independent raw-unit KKT and original Cauchy-radius reconstruction."""
import math

def independently_review(np,plan,get,alpha,G,F,certificate,comparison):
    old=get('old_witness');rows=get('old_system')['known_energy_constraints'];a=get('new_review');oldG=np.asarray(get('Gram')['parameter_Gram']);cross=np.asarray(a['old42_parameter_cross_products'])
    rebuilt=np.zeros((43,43));rebuilt[:42,:42]=oldG;rebuilt[:42,42]=cross;rebuilt[42,:42]=cross;rebuilt[42,42]=a['parameter_squared_norm']
    if not np.array_equal(G,rebuilt):raise ValueError('Independent physical Gram reconstruction')
    indices={r['metric']:i for i,r in enumerate(rows)};signed=[];bounds=[];active_indices=[]
    for sign,names in ((-1.,old['active_lower']),(1.,old['active_upper'])):
        for name in names:
            i=indices[name];signed.append(sign*F[i]);bounds.append(sign*(rows[i]['lower_change'] if sign<0 else rows[i]['upper_change']));active_indices.append(i)
    K=np.asarray(signed);bounds=np.asarray(bounds);row_norms=np.sqrt(np.diag(F@G@F.T));lam=np.asarray(old['dual_multipliers'])*old['response_scale']/row_norms[active_indices]
    remainder=alpha+K.T@lam;station_relative=float(np.sqrt(max(0.,float(remainder@G@remainder)))/max(1e-30,np.sqrt(float(alpha@G@alpha))))
    responses=F@G@alpha;lo=np.array([r['lower_change'] for r in rows]);hi=np.array([r['upper_change'] for r in rows]);primal=max(0.,float((lo-responses[:49]).max()),float((responses[:49]-hi).max()));comp=float(np.max(np.abs(lam*(K@G@alpha-bounds))))
    obj=.5*float(alpha@G@alpha);dual=float(-bounds@lam-.5*lam@(K@G@K.T)@lam);gap=obj-dual
    if min(lam)<-1e-12 or station_relative>1e-8 or primal>plan['physical_tolerance'] or comp>1e-12 or abs(gap)>1e-12:raise ValueError('Independent raw-unit primal/dual certificate')
    # Recompute the bound from the original nine-covector geometry, without
    # trusting a copied radius in either the new report or the old witness.
    original=np.asarray(get('old_proposal')['full_Gram_matrix']);joint=np.zeros(9);joint[6]=1.;joint[7]=.125
    radius=min(math.sqrt(original[8,8]),-.5*original[6,8]/math.sqrt(original[6,6]),-.5*float(joint@original[:,8])/math.sqrt(float(joint@original@joint)))
    if not math.isclose(radius,old['maximum_existing_backward_preserving_norm'],abs_tol=1e-12) or math.sqrt(2*obj)>radius:raise ValueError('Original backward-preserving radius')
    metric=a['metric'];cap=next(x for x in get('quality')['requirements'] if x['metric']==metric);anchor=next(x for x in get('output_constraints')['constraints'] if x['metric']==metric)['anchor_value'];predicted=anchor+float(cross@alpha[:42])
    if alpha[-1]!=0 or predicted>min(cap['original_B1_value'],cap['original_CFM_value']):raise ValueError('Added jerk constraint must be strictly feasible with zero new coefficient')
    direct_station=np.linalg.solve(G/np.outer(np.sqrt(np.diag(G)),np.sqrt(np.diag(G))),G@alpha/np.sqrt(np.diag(G))/old['response_scale'])
    if not np.allclose(direct_station,alpha*np.sqrt(np.diag(G))/old['response_scale'],atol=1e-10,rtol=1e-8):raise ValueError('Independent43 response-coordinate solve')
    return dict(status='PASS_INDEPENDENT_RAW_UNIT_50_CONDITION_OPTIMALITY_AND_RADIUS',physical_primal_residual=primal,physical_complementarity=comp,physical_objective_gap=gap,relative_stationarity_norm=station_relative,primal_objective=obj,dual_objective=dual,original_radius_independently_recomputed=radius,jerk_linear_prediction=predicted,jerk_cap=min(cap['original_B1_value'],cap['original_CFM_value']),added_dual_multiplier=0.,new_optimizer_solves=0,
        minimum_norm_scope='Global minimum parameter norm for exactly these50 linearized conditions, certified by a feasible primal and nonnegative dual. This does not certify the remaining123 conditions or a finite model step.',old_candidate_nonlinear_remainder_is_not_a_new_point_error_bound=True)
