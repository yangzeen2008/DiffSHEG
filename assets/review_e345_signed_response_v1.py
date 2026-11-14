"""Independent raw-unit certificate of the fixed signed-response CPU scenario."""
import math

def review(np,get,plan,G,F,lo,hi,r,gamma,lower,upper,alpha,al,au,mu,nu,scale,oldvnorm):
    from assets.review_e344_empirical_margin_v1 import reconstruct
    margins,contract=reconstruct(np,get,G,F,lo,hi);signed=np.asarray([x['native_remainder'] for x in contract['rows']]);old=get('solution');oldalpha=np.asarray(old['small_matrix_coefficients']);oldnorm2=float(oldalpha@G@oldalpha)
    if not np.array_equal(r,signed) or gamma!=plan['innovation_fraction'] or gamma!=.5:raise ValueError('Fixed measured signed residuals and predeclared50% sensitivity padding')
    intrinsic=lo.copy()
    for i,row in enumerate(get('contract')['rows']):
        if row['representation']=='native_squared_error':intrinsic[i]=max(intrinsic[i],-row['anchor_scalar'])
    if not np.array_equal(lower,intrinsic-r+gamma*margins) or not np.array_equal(upper,hi-r-gamma*margins):raise ValueError('Independently rebuilt signed-centered padded bands')
    # A rank-one empirical Hessian is specified, not identified by the one endpoint.
    # Its residual and derivative vanish at zero; projection q=1 restores r.
    oldresponse=F@G@oldalpha;calibration=[]
    for i,row in enumerate(get('contract')['rows']):calibration.append(abs(float(oldresponse[i]+r[i])-(row['actual_scalar']-row['anchor_scalar'])))
    cells=get('floors')['currently_violating_cells'];actual={(x['frame'],x['channel_index']):x['anchor_value'] for x in get('actual_gate')['full1440_floor_records']}
    for j,cell in enumerate(cells):calibration.append(abs(float(oldresponse[52+j]+r[52+j])-(actual[cell['frame'],cell['channel_index']]-cell['anchor_value'])))
    if len(calibration)!=55 or max(calibration)>1e-10:raise ValueError('All55 old endpoint interpolation identities')
    q=float(oldalpha@G@alpha)/oldnorm2;response=F@G@alpha;norm2=float(alpha@G@alpha);norm=math.sqrt(norm2)
    if abs(q-1)>1e-10:raise ValueError('Old direction projection equality')
    K=np.r_[-F[al],F[au]];b=np.r_[-lower[al],upper[au]];rn=np.sqrt(np.diag(F@G@F.T));indices=np.r_[np.flatnonzero(al),np.flatnonzero(au)];lam=scale*mu/rn[indices];eta=nu/oldvnorm
    covector=K.T@lam+eta*oldalpha;station=alpha+covector;relative_station=math.sqrt(max(0.,float(station@G@station)))/norm;primal=max(0.,float(np.max(lower-response)),float(np.max(response-upper)));eq=float(oldalpha@G@alpha)-oldnorm2;comp=float(np.max(np.abs(lam*(K@G@alpha-b))));obj=.5*norm2;dual=float(-b@lam-eta*oldnorm2-.5*covector@G@covector)
    if primal>1e-10 or abs(eq)>1e-12 or relative_station>1e-8 or comp>1e-12 or abs(obj-dual)>1e-12 or lam.min()<-1e-12:raise ValueError('Independent raw-unit inequality/equality minimum-norm KKT certificate')
    model=response+r*q*q;scenario_violation=max(0.,float(np.max(intrinsic+gamma*margins-model)),float(np.max(model-(hi-gamma*margins))))
    if scenario_violation>1e-10:raise ValueError('All55 padded empirical model responses')
    floorpred=[cell['anchor_value']+float(model[52+j]) for j,cell in enumerate(cells)];witness=[j for j,x in enumerate(floorpred) if x<=get('floors')['required_minimum_upper']]
    return dict(status='PASS_NATIVE_CONTRACT_MODEL_IDENTITIES_AND_RAW_KKT',original52_native_bounds_reconstructed_exactly=True,measured_Gram48_reconstructed=True,old_endpoint_interpolation_checks=55,old_endpoint_max_abs_interpolation_error=max(calibration),model_zero_step_change=0,model_zero_step_residual_derivative=0,model_anchor_derivative_equals_original_parameter_gradient=True,old_direction_projection=q,physical_primal_residual=primal,physical_equality_residual=eq,relative_parameter_stationarity=relative_station,physical_complementarity=comp,physical_primal_objective=obj,physical_dual_objective=dual,physical_objective_gap=obj-dual,minimum_inequality_dual=float(lam.min()),raw_inequality_duals=lam.tolist(),raw_equality_dual=eta,active_lower_indices=np.flatnonzero(al).tolist(),active_upper_indices=np.flatnonzero(au).tolist(),padded_model_max_violation=scenario_violation,three_model_floor_predictions=floorpred,measured_model_upper_guard_witness_indices=witness,other1437_floor_predictions_unknown=True,original_radius=old['original_radius'],within_original_radius=bool(norm<=old['original_radius']),empirical_quadratic_Hessian_not_identified=True,unknown_orthogonal_and_mixed_response_curvature=True,calibration_endpoints_are_not_independent_validation=True,gamma_not_a_measured_error_bound=True,full173_native_and1440_plus_upper_gate_retained=True,finite_quality_certified=False,new_optimizer_calls=0)
