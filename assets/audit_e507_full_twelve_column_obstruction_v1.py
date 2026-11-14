"""Independently verify original-bound proof with integer Bareiss cofactors."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from math import lcm,prod
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e507_twelve_current_column_feasibility_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def integer_det(rows):
    """Fraction-free Bareiss; every division is independently checked exact."""
    a=[r[:] for r in rows];n=len(a);previous=1;sign=1
    for k in range(n-1):
        pivot=next((i for i in range(k,n) if a[i][k]),None)
        if pivot is None:return 0
        if pivot!=k:a[k],a[pivot]=a[pivot],a[k];sign=-sign
        diagonal=a[k][k]
        for i in range(k+1,n):
            for j in range(k+1,n):
                numerator=a[i][j]*diagonal-a[i][k]*a[k][j]
                p.c.require(numerator%previous==0,'Independent Bareiss division is exact')
                a[i][j]=numerator//previous
            a[i][k]=0
        previous=diagonal
    return sign*a[-1][-1]


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for key in ('certificate_binding','selection_binding','coverage_binding','numerical_discovery_binding'):p.verify(result[key])
    proof=p.read(result['certificate_binding']['path']);registry=p.read(plan['registry_binding']['path'])
    model=p.read(plan['model_binding']['path']);data=p.read(plan['current_details_bindings'][-1]['path'])
    ids=proof['selected_original_side_indices'];g=[];slacks=[]
    p.c.require(len(ids)==len(proof['rows'])==13,'Actual proof has thirteen original sides')
    for side,row in zip(ids,proof['rows']):
        i=side//2;sign=-1 if side%2 else 1;bound='lower_exact' if side%2 else 'upper_exact'
        definition=model['primitive_rows'][i];actual=data['primitive_rows'][i]
        slack=sign*(F(Decimal(definition[bound]))-F(actual['value']))
        slopes=[-sign*F(x) for x in registry['primitive_plus_response_rows'][i]]
        p.c.require(row['original_side_index']==side and row['key']==definition['key']
                    and F(row['current_exact_slack'])==slack and row['failed']==(slack<0)
                    and [F(x) for x in row['exact_slack_derivatives']]==slopes,
                    'Original exact side and twelve current derivatives independently reconstructed')
        g.append(slopes);slacks.append(slack)
    scales=[lcm(*(x.denominator for x in row)) for row in g]
    integers=[[int(x*scale) for x in row] for row,scale in zip(g,scales)]
    raw=[F((-1)**i*integer_det([integers[j] for j in range(13) if j!=i]),
           prod(scales[j] for j in range(13) if j!=i)) for i in range(13)]
    if all(x<=0 for x in raw):raw=[-x for x in raw]
    p.c.require(all(x>0 for x in raw),'Thirteen signed12x12 exact cofactors have one positive orientation')
    weights=[x/sum(raw) for x in raw];weighted=sum(w*s for w,s in zip(weights,slacks))
    p.c.require(weights==[F(x) for x in proof['exact_nonnegative_multipliers']] and sum(weights)==1
                and all(sum(weights[i]*g[i][j] for i in range(13))==0 for j in range(12))
                and weighted==F(proof['exact_weighted_base_slack'])<0,
                'Independent integer cofactors match Fraction RREF, twelve exact zero residuals and negative base')
    passed=[side for side,s in zip(ids,slacks) if s>=0]
    p.c.require(passed==proof['currently_passed_sides_in_proof']==[14,29,72,98,111,156], 'All six currently passed protections in actual proof')
    lineages=[]
    for side in passed:
        definition=model['primitive_rows'][side//2];native_key=definition['lineage']['native']
        ni=registry['native_metric_order'].index(native_key);native=data['native_rows'][ni]
        guard=model['native173_original_direct_guards'][ni]
        bound='lower_exact' if side%2 else 'upper_exact'
        p.c.require(native['current_passed'] and native['original_cap']==guard['original_native_cap'],
                    'Original passed native metric and unchanged cap')
        if definition['family']=='amplitude_energy':
            amplitude='exact_real_lower_amplitude' if side%2 else 'exact_real_upper_amplitude'
            p.c.require(F(Decimal(definition[bound]))==F(Decimal(guard[amplitude]))**2,
                        'Original energy bound exactly traces to native amplitude cap')
        else:
            p.c.require(definition['family']=='MSE' and side==156 and side%2==0
                        and native_key==definition['key']=='component_mse/face_reconstruction/interior/mouth_jaw'
                        and F(Decimal(definition[bound]))==F(native['original_cap'])
                        and native['current_E470_value']==data['primitive_rows'][side//2]['value'],
                        'Original smooth component-MSE upper bound is exactly its native cap and value')
        lineages.append(dict(original_side_index=side,key=definition['key'],native_metric=native_key,
            side='lower' if side%2 else 'upper',current_native_value=native['current_E470_value'],
            original_native_cap=native['original_cap'],current_native_margin=native['original_cap']-native['current_E470_value'],
            exact_current_original_side_slack=str(slacks[ids.index(side)]),proof_multiplier_exact=str(weights[ids.index(side)]),
            current_passed=True,primitive_family=definition['family']))
    selection=p.read(result['selection_binding']['path']);old=p.arrays(plan['old_response_binding']['path'])['primitive_response'][1]
    projections=[]
    for j in range(23):
        value=sum(weights[k]*(1 if side%2 else -1)*F(old[(side//2)*23+j]) for k,side in enumerate(ids))
        projections.append(value)
        p.c.require(F(selection['all23_old_projections'][j]['old_anchor_weighted_slack_slope_exact'])==value,'All23 old measurement priorities independently recomputed')
    best=max((j for j in range(23) if j not in (6,21,9,20,1,13,2,10,4,22,0,16)),key=lambda j:abs(projections[j]))
    p.c.require(best==result['next_existing_direction_index']==selection['selected_existing_direction_index'],'Priority among only11 unknown current columns')
    discovery=p.read(result['numerical_discovery_binding']['path'])
    p.c.require(discovery['protocol']==plan['dual_protocol'] and discovery['new_solver_calls']==1
                and discovery['parameter_coordinate_variables']==0 and discovery['strictly_positive_support_indices']==ids,
                'Exactly one frozen numerical proof discovery, no parameter variables')
    outcome=p.read(p.NS+'/CPU_owned_outcome_v1.json');p.c.require(not outcome['errors'] and p.closed(outcome['owned_cleanup']),'Original owned CPU resources closed')
    proc=outcome['owned_cleanup']['popen_close']['original_process']
    exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    original=p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    p.save('independent_full_conjunction_certificate_readback_v1.json',dict(
        status='PASS_INDEPENDENT_INTEGER_BAREISS_THIRTEEN_COFACTORS_EXACT_TWELVE_COLUMN_PROOF_AND_SIX_NATIVE_LINEAGES',
        selected_original_side_indices=ids,exact_column_residuals=['0']*12,exact_weighted_base_slack=str(weighted),
        weighted_base_slack_float=float(weighted),currently_passed_sides_in_proof=passed,passed_native_lineages=lineages,
        if_selected_seven_failed_sides_repaired_at_least_one_of_six_passed_sides_must_fail_in_stored_affine_model=True,
        maximum_exact_weighted_sum_of_six_passed_affine_slacks_if_seven_failed_repaired=str(weighted),
        no_individual_passed_guard_necessarily_fails_claim=True,
        independent_determinant_algorithm='Positive row denominator clearing, thirteen signed12x12 integer Bareiss determinants, exact division checks, exact unscaling and normalization',
        CPU_original_process_exit_fact=exit_fact,next_existing_direction_index=best,
        true_network_derivative_error_bounds_certified=False,global_nonlinear_infeasibility_claim=False,
        original_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E507_THIRTEEN_SIDE_PROOF',passed_original_sides=passed,
        weighted_slack=float(weighted),next_existing_direction=best,exit_fact=exit_fact)))


if __name__=='__main__':main()
