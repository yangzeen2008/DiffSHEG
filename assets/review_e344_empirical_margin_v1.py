"""Native reconstruction and independent raw-unit convex certificates; no solve."""
import math

def reconstruct(np,get,G,F,lo,hi):
    from assets.saved_response_attribution_e343_v1 import amplitude,direct
    old=get('solution');measured=get('measured_review');manifest=get('known48');prior=get('prior45');contract=get('contract');gate=get('actual_gate');floors=get('floors')
    rebuilt=np.zeros((48,48));rebuilt[:45,:45]=prior['parameter_Gram45'];cross=np.asarray(measured['old45_parameter_cross_products']);H=np.asarray(measured['new3_parameter_cross_products']);rebuilt[:45,45:]=cross;rebuilt[45:,:45]=cross.T;rebuilt[45:,45:]=(H+H.T)/2
    if not np.array_equal(G,rebuilt) or not np.array_equal(G,np.asarray(manifest['parameter_Gram48'])):raise ValueError('Independent measured Gram48 reconstruction')
    mapping=np.zeros((55,48));mapping[:52,:45]=prior['constraint_mapping'];mapping[52:,45:]=np.eye(3)
    if not np.array_equal(F,mapping) or old['basis_labels']!=manifest['basis_labels']:raise ValueError('Original52 expression mapping plus three measured coordinates')
    caps={r['metric']:r for r in get('quality')['requirements']}
    if len(caps)!=173 or any(r['scientific_tolerance']!=0 or r['required_maximum']!=min(r['original_B1_value'],r['original_CFM_value']) for r in caps.values()):raise ValueError('All173 strict original quality caps')
    residuals=[];records=[]
    for i,row in enumerate(contract['rows']):
        key=old['constraint_order'][i];cap=caps[key]['required_maximum']
        if key!=row['metric'] or not row['contract_matches']:raise ValueError('Exact saved row order and validated native contract')
        if key.startswith('amplitude_absolute_error/'):
            target=amplitude(gate['metrics']['anchor_theta1'],key,'target');anchor=amplitude(gate['metrics']['anchor_theta1'],key)**2;actual=amplitude(gate['metrics']['fixed_candidate'],key)**2;lower=max(0.,target-cap)**2-anchor;upper=(target+cap)**2-anchor
        else:
            anchor=direct(gate['metrics']['anchor_theta1'],key);actual=direct(gate['metrics']['fixed_candidate'],key);lower=-np.inf;upper=cap-anchor
        if lower!=lo[i] or upper!=hi[i]:raise ValueError('Original native52 bounds reconstructed exactly')
        residual=actual-anchor-old['physical_responses'][i]
        if not math.isclose(residual,row['actual_minus_parameter_linear'],abs_tol=1e-10,rel_tol=1e-9):raise ValueError('Independent saved native endpoint residual')
        residuals.append(abs(residual));records.append(dict(label=key,native_remainder=residual,absolute_envelope=abs(residual)))
    if len(floors['all_lower_floor_records'])!=1440 or floors['required_raw_floor']!=floors['target_minimum']-floors['original_error_cap'] or floors['required_minimum_upper']!=floors['target_minimum']+floors['original_error_cap']:raise ValueError('Full original physical minimum gate')
    actual_cells={(r['frame'],r['channel_index']):r['anchor_value'] for r in gate['full1440_floor_records']}
    for j,cell in enumerate(floors['currently_violating_cells']):
        i=52+j;actual=actual_cells[cell['frame'],cell['channel_index']];residual=actual-cell['anchor_value']-old['physical_responses'][i]
        if lo[i]!=floors['required_raw_floor']-cell['anchor_value'] or hi[i]!=np.inf:raise ValueError('Three original physical cell deficits')
        if not math.isclose(residual,get('floor_residuals')['rows'][j]['nonlinear_remainder'],abs_tol=1e-12):raise ValueError('Independent physical residual')
        residuals.append(abs(residual));records.append(dict(label=old['constraint_order'][i],native_remainder=residual,absolute_envelope=abs(residual)))
    if len(records)!=55 or len(get('partition')['categories']['remaining119'])!=40:raise ValueError('55scalar scenario and40 unmodeled observed failures')
    return np.asarray(residuals),dict(status='PASS_NATIVE52_AND_THREE_FLOORS_EMPIRICAL_ENVELOPE',all52_original_bounds_reconstructed_exactly=True,measured_Gram48_reconstructed=True,all55_envelopes_independently_recomputed=True,rows=records,scientific_tolerance=0,empirical_not_a_curvature_bound=True,full173_and1440_plus_upper_acceptance_retained=True)

def review(np,get,G,F,lo,hi,margins,A,l,u,m,B,b,cost,x,lam,v,al,au,mu,target,scale,alpha):
    # LP dual gives an upper ceiling even with the norm constraint relaxed.
    primal=max(0.,float(np.max(B@x-b)));stat=float(np.max(np.abs(cost+B.T@lam)));comp=float(np.max(np.abs(lam*(B@x-b))));gap=float(cost@x+b@lam)
    if max(primal,stat,comp,abs(gap),max(0.,float(-lam.min())))>1e-8:raise ValueError('Independent LP global primal/dual certificate')
    # Reconstruct QP certificate directly in parameter coordinates and raw units.
    lower=lo+target*margins;upper=hi-target*margins;K=np.r_[-F[al],F[au]];q=np.r_[-lower[al],upper[au]];rn=np.sqrt(np.diag(F@G@F.T));indices=np.r_[np.flatnonzero(al),np.flatnonzero(au)];rawlam=scale*mu/rn[indices]
    response=F@G@alpha;obj=.5*float(alpha@G@alpha);dual=float(-q@rawlam-.5*rawlam@(K@G@K.T)@rawlam);r=alpha+K.T@rawlam;station=math.sqrt(max(0.,float(r@G@r)))/math.sqrt(2*obj);physical=max(0.,float(np.max(lower-response)),float(np.max(response-upper)));complement=float(np.max(np.abs(rawlam*(K@G@alpha-q))))
    if physical>1e-10 or station>1e-8 or complement>1e-12 or abs(obj-dual)>1e-12 or rawlam.min()<-1e-12:raise ValueError('Independent physical QP primal/dual minimum norm certificate')
    if not math.isclose(2*obj,float(v@v)*scale**2,abs_tol=1e-12,rel_tol=1e-9):raise ValueError('Independent whitened norm identity')
    if np.max(np.abs(response/rn/scale-A@v))>1e-8:raise ValueError('Independent raw/whitened response identity')
    return dict(status='PASS_LP_GLOBAL_UPPER_AND_RAW_QP_MINIMUM_NORM',LP_primal_residual=primal,LP_stationarity=stat,LP_complementarity=comp,LP_primal_dual_gap=gap,LP_minimum_dual=float(lam.min()),LP_dual_tau_upper=float(b@lam),LP_dual_multipliers=lam.tolist(),QP_physical_primal_residual=physical,QP_relative_parameter_stationarity=station,QP_physical_complementarity=complement,QP_primal_objective=obj,QP_dual_objective=dual,QP_objective_gap=obj-dual,QP_minimum_dual=float(rawlam.min()),QP_raw_dual_multipliers=rawlam.tolist(),QP_active_lower=np.flatnonzero(al).tolist(),QP_active_upper=np.flatnonzero(au).tolist(),finite_quality_certified=False,empirical_envelope_not_validated_for_new_direction=True,no_independent_optimizer_rerun=True)
