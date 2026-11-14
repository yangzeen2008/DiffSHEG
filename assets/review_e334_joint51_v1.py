# -*- coding: utf-8 -*-
"""Independent raw-unit stationarity, duality and original amplitude-band checks."""
import math

def review(np,get,G,F,alpha,lo,hi,predicted_energy):
    prior=get('prior_certificate');old=get('old_witness');rows=get('old_system')['known_energy_constraints'];new=get('new_review');jerk=get('jerk_review');Gram=np.asarray(get('old_Gram')['parameter_Gram'])
    rebuilt=np.zeros((44,44));rebuilt[:42,:42]=Gram;rebuilt[:42,42]=jerk['old42_parameter_cross_products'];rebuilt[42,:42]=jerk['old42_parameter_cross_products'];rebuilt[42,42]=jerk['parameter_squared_norm'];rebuilt[:43,43]=new['old43_parameter_cross_products'];rebuilt[43,:43]=new['old43_parameter_cross_products'];rebuilt[43,43]=new['parameter_squared_norm']
    if not np.array_equal(G,rebuilt):raise ValueError('Independent44 raw parameter Gram reconstruction')
    index={key:i for i,key in enumerate(prior['basis_labels'][:42])};mapping=np.zeros((51,44))
    for i,row in enumerate(rows):
        for key,value in row['terms'].items():mapping[i,index[key]]=value
    mapping[49,42]=1.;mapping[50,43]=1.
    if not np.array_equal(mapping,F):raise ValueError('Independent all51 constraint expressions')
    names={r['metric']:i for i,r in enumerate(rows)};signed=[];bounds=[];active_indices=[]
    for sign,active in ((-1.,old['active_lower']),(1.,old['active_upper'])):
        for key in active:
            i=names[key];signed.append(sign*mapping[i]);bounds.append(sign*(rows[i]['lower_change'] if sign<0 else rows[i]['upper_change']));active_indices.append(i)
    K=np.asarray(signed);bounds=np.asarray(bounds);rownorm=np.sqrt(np.diag(mapping@G@mapping.T));lam=np.asarray(old['dual_multipliers'])*old['response_scale']/rownorm[active_indices];remainder=alpha+K.T@lam
    response=mapping@G@alpha;primal=max(0.,float((lo-response).max()),float((response-hi).max()));station_relative=math.sqrt(max(0.,float(remainder@G@remainder)))/math.sqrt(float(alpha@G@alpha));comp=float(np.max(np.abs(lam*(K@G@alpha-bounds))));objective=.5*float(alpha@G@alpha);dual=float(-bounds@lam-.5*lam@(K@G@K.T)@lam)
    if primal>1e-10 or station_relative>1e-8 or comp>1e-12 or abs(objective-dual)>1e-12 or min(lam)<-1e-12:raise ValueError('Independent raw-unit51 primal/dual optimality')
    original=np.asarray(get('old_proposal')['full_Gram_matrix']);joint=np.zeros(9);joint[6]=1.;joint[7]=.125
    radius=min(math.sqrt(original[8,8]),-.5*original[6,8]/math.sqrt(original[6,6]),-.5*float(joint@original[:,8])/math.sqrt(float(joint@original@joint)))
    if math.sqrt(2*objective)>radius or not math.isclose(radius,prior['original_radius'],abs_tol=1e-12):raise ValueError('Independent original backward-preserving radius')
    proposal=get('new_proposal');metric=proposal['metric'];cap=next(r for r in get('quality')['requirements'] if r['metric']==metric);bound=min(cap['original_B1_value'],cap['original_CFM_value']);native=get('anchor_metrics')['metrics']['six_full_group_proposed_point'];target=native['amplitude']['target'][1]['gesture_pairwise_rms_radians']['all'];anchor=native['amplitude']['prediction'][1]['gesture_pairwise_rms_radians']['all']**2
    lower=max(0.,target-bound)**2;upper=(target+bound)**2
    if not math.isclose(lo[-1],lower-anchor,abs_tol=1e-12) or not math.isclose(hi[-1],upper-anchor,abs_tol=1e-12) or not lower<=predicted_energy<=upper or abs(math.sqrt(predicted_energy)-target)>bound or alpha[-1]!=0 or alpha[-2]!=0:raise ValueError('Original strict amplitude-error cap and zero added coefficients')
    return dict(status='PASS_INDEPENDENT_RAW51_KKT_AND_ORIGINAL_BAND_RADIUS',physical_primal_residual=primal,physical_complementarity=comp,relative_parameter_stationarity=station_relative,physical_primal_objective=objective,physical_dual_objective=dual,physical_objective_gap=objective-dual,minimum_dual_multiplier=float(min(lam)),original_radius_recomputed=radius,body_energy_lower=lower,body_energy_upper=upper,predicted_body_amplitude_error=abs(math.sqrt(predicted_energy)-target),original_body_amplitude_error_cap=bound,all51_original_thresholds_retained=True,new_QP_solves=0,finite_quality_certified=False,
        scope='Global minimum parameter norm for these51 linearized original conditions in the full parameter space, via explicit parameter-gradient stationarity and a matching feasible dual. Remaining122 conditions and finite quality remain unverified.')
