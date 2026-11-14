"""Original native evaluation plus actual E470 and current-affine diagnostics."""
from fractions import Fraction as F
import math


def review(*,np,torch,raw,physical,read,archive,model,baseline_details,
           E470_raw,registry,scalar_contract,budget,require):
    from assets.current28_native_gate_e375_v1 import evaluate
    from assets.saved_output_proxy_e433_v1 import primitive_values,review_primitive_values
    get=lambda k:read(physical['inputs'][k]['binding']['path'])
    bank=archive(physical['inputs']['bank']['binding']['path'])
    B1=archive(physical['inputs']['raw_B1']['binding']['path'])['ordinary_B1']
    anchor=archive(physical['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed']
    y=raw['fixed_candidate_committed']
    with torch.no_grad():
        native=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=y,baseline_B1=B1),
            get('quality_reference')['metrics'],get('quality_requirements'),get('full_floors'),
            get('native_intervals'),get('finite_contract'),get('quality_coverage'),budget,require)
        values=primitive_values(np,torch,y,bank,model,native['profiles']['fixed_candidate'],budget,require)
    guards=review_primitive_values(values,model)
    passed=bool(native['full_finite_gate_accepted'] and not guards['failed_physical_sides'] and guards['all_OR_passed'])
    prior=baseline_details['native']['profiles']['fixed_candidate']
    caps={g['metric']:g['original_native_cap'] for g in model['native173_original_direct_guards']}
    changes=[]
    for key in sorted(caps):
        old=prior[key];actual=native['profiles']['fixed_candidate'][key];cap=caps[key]
        changes.append(dict(metric=key,E470_value=old,actual_value=actual,original_cap=cap,
            E470_passed=old<=cap,actual_passed=actual<=cap,change=actual-old,worsened=actual>old,
            newly_failed=old<=cap<actual,resolved=old>cap>=actual))
    require(len(changes)==173 and sum(r['E470_passed'] for r in changes)==163,'All173 comparisons preserve actual163/173 E470 base')
    a=[F(x) for x in scalar_contract['exact_serialized_coefficients']]
    require(len(a)==13 and registry['point']['existing_direction_indices']==scalar_contract['current_existing_direction_indices'],
            'Fixed13 scalar direction order for diagnostics')
    comparisons=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        base=baseline_details['all5985_actual_values'][i]
        require(base['index']==i and base['key']==row['key'],'Every saved E470 primitive identity')
        prediction=F(base['value'])+sum(F(d)*c for d,c in zip(registry['primitive_plus_response_rows'][i],a))
        difference=F(values[i])-prediction
        comparisons.append(dict(index=i,key=row['key'],actual_value=values[i],
            serialized_current_affine_prediction_float=float(prediction),
            actual_minus_affine_float=float(difference),E470_value=base['value']))
    delta=y-E470_raw['fixed_candidate_committed']
    return dict(native=native,physical=guards,
        all5985_actual_values=[dict(index=i,key=r['key'],value=values[i]) for i,r in enumerate(model['primitive_rows'])],
        actual_point_all_original_gates_passed=passed,all173_actual_changes_from_E470=changes,
        E470_resolved_failed_metrics=[r for r in changes if r['resolved']],
        E470_newly_failed_metrics=[r for r in changes if r['newly_failed']],
        all173_numeric_worsenings_from_E470=[r for r in changes if r['worsened']],
        actual_E470_output_displacement=dict(maximum_absolute_coordinate_difference=float(np.max(np.abs(delta))),
            squared_coordinate_difference=float(np.sum(delta*delta)),is_output_change_not_prediction_error=True),
        all5985_actual_vs_serialized_current_affine=comparisons,
        maximum_absolute_primitive_affine_residual=max(abs(r['actual_minus_affine_float']) for r in comparisons),
        primitive_affine_residual_includes_parameter_product_sum_and_network_nonlinearity=True,
        not_a_pure_network_Hessian_measurement=True,no_scientific_tolerance_relaxation=True,
        training_authorized=False,checkpoint_promotion_authorized=False)
