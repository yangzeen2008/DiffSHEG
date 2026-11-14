"""Independent reconstruction and raw-unit dual certificate; no second QP."""
import math

def review(np,get,G,F,lo,hi,alpha,scale,active_lower,active_upper,mu,norm):
    prior=get('joint52');new=get('new_review');floors=get('floors');cells=get('new_manifest')['additional_cells']
    rebuilt=np.zeros((48,48));rebuilt[:45,:45]=prior['parameter_Gram45'];cross=np.asarray(new['old45_parameter_cross_products']);H=np.asarray(new['new3_parameter_cross_products']);rebuilt[:45,45:]=cross;rebuilt[45:,:45]=cross.T;rebuilt[45:,45:]=(H+H.T)/2
    if not np.array_equal(G,rebuilt):raise ValueError('Independent actual48 Gram from prior45 and measured full-coordinate cross products')
    mapping=np.zeros((55,48));mapping[:52,:45]=prior['constraint_mapping'];mapping[52:,45:]=np.eye(3)
    if not np.array_equal(F,mapping):raise ValueError('Exactly unchanged52 rows plus three actual physical cell maps')
    original_lo=np.array([float('-inf') if x is None else x for x in prior['lower_changes']]);original_hi=np.array([float('inf') if x is None else x for x in prior['upper_changes']]);target=floors['target_minimum'];cap=floors['original_error_cap'];floor=target-cap
    if floor!=floors['required_raw_floor'] or target+cap!=floors['required_minimum_upper'] or len(floors['all_lower_floor_records'])!=1440:raise ValueError('Unchanged exact original min gate: all1440 floors plus existential upper')
    expected_lo=np.r_[original_lo,[floor-r['anchor_value'] for r in cells]];expected_hi=np.r_[original_hi,[float('inf')]*3]
    if not np.array_equal(lo,expected_lo) or not np.array_equal(hi,expected_hi):raise ValueError('All original52 bounds and three physical deficits unchanged; no replacement of existential upper by a fixed witness')
    caps={r['metric']:r for r in get('quality')['requirements']}
    if len(caps)!=173 or any(caps[k]['scientific_tolerance']!=0 or caps[k]['required_maximum']!=min(caps[k]['original_B1_value'],caps[k]['original_CFM_value']) for k in prior['metric_order']):raise ValueError('Every original threshold and all173 quality criteria preserved')
    K=np.r_[-mapping[active_lower],mapping[active_upper]];b=np.r_[-lo[active_lower],hi[active_upper]];indices=np.r_[np.flatnonzero(active_lower),np.flatnonzero(active_upper)];row_norm=np.sqrt(np.diag(mapping@G@mapping.T));lam=scale*mu/row_norm[indices]
    response=mapping@G@alpha;primal=max(0.,float(np.max(lo-response)),float(np.max(response-hi)));remainder=alpha+K.T@lam;stationarity=math.sqrt(max(0.,float(remainder@G@remainder)))/norm;complement=float(np.max(np.abs(lam*(K@G@alpha-b))));objective=.5*float(alpha@G@alpha);dual=float(-b@lam-.5*lam@(K@G@K.T)@lam)
    if primal>1e-10 or stationarity>1e-8 or complement>1e-12 or abs(objective-dual)>1e-12 or min(lam)<-1e-12:raise ValueError('Independent raw physical-unit primal/dual global optimality')
    original=np.asarray(get('old_proposal')['full_Gram_matrix']);joint=np.zeros(9);joint[6]=1.;joint[7]=.125
    radius=min(math.sqrt(original[8,8]),-.5*original[6,8]/math.sqrt(original[6,6]),-.5*float(joint@original[:,8])/math.sqrt(float(joint@original@joint)))
    if not math.isclose(radius,prior['original_radius'],abs_tol=1e-12):raise ValueError('Original correction radius independently reconstructed')
    norms=np.sqrt(np.diag(G));L=np.linalg.cholesky(G/np.outer(norms,norms));v=L.T@(alpha*norms)/scale
    if not math.isclose(float(v@v)*scale**2,2*objective,abs_tol=1e-12,rel_tol=1e-9):raise ValueError('Independent whitened/raw norm identity')
    predicted=[r['anchor_value']+float(response[52+i]) for i,r in enumerate(cells)];upper_witness=[i for i,value in enumerate(predicted) if value<=floors['required_minimum_upper']]
    return dict(status='PASS_INDEPENDENT_RAW52_PLUS_THREE_FLOORS_OPTIMALITY',physical_primal_residual=primal,relative_parameter_stationarity=stationarity,physical_complementarity=complement,physical_primal_objective=objective,physical_dual_objective=dual,physical_objective_gap=objective-dual,minimum_physical_dual=float(min(lam)),minimum_norm=norm,independently_recomputed_radius=radius,within_original_radius=bool(norm<=radius),three_physical_cell_linear_predictions=predicted,measured_cell_indices_meeting_linear_upper_guard=upper_witness,existential_upper_guard_checked_on_measured_linear_predictions_only=True,other1437_floor_predictions_not_checked=True,full1440_floor_gate_retained=True,second_QP_solve_performed=False,finite_quality_certified=False,scope='Global optimum for the fixed local55-row convex problem only. No bound on the other1437 cell responses or real nonlinear output is supplied.')
