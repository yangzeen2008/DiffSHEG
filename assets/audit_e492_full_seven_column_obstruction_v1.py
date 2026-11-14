"""Independently reconstruct the full-system certificate, without a numerical solver."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import permutations
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e492_seven_current_column_feasibility_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def determinant(rows):
    answer=F(0);n=len(rows)
    for perm in permutations(range(n)):
        term=F(-1 if sum(perm[i]>perm[j] for i in range(n) for j in range(i+1,n))%2 else 1)
        for i,j in enumerate(perm):term*=rows[i][j]
        answer+=term
    return answer


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for key in ('certificate_binding','selection_binding','coverage_binding','numerical_discovery_binding'):p.verify(result[key])
    proof=p.read(result['certificate_binding']['path']);registry=p.read(plan['registry_binding']['path'])
    model=p.read(plan['model_binding']['path']);data=p.read(plan['current_details_bindings'][-1]['path'])
    support=proof['selected_original_side_indices'];g=[];slacks=[]
    for side,row in zip(support,proof['rows']):
        i=side//2;sign=-1 if side%2 else 1;bound='lower_exact' if side%2 else 'upper_exact'
        definition=model['primitive_rows'][i];actual=data['primitive_rows'][i]
        slack=sign*(F(Decimal(definition[bound]))-F(actual['value']))
        slopes=[-sign*F(x) for x in registry['primitive_plus_response_rows'][i]]
        p.c.require(row['original_side_index']==side and row['key']==definition['key'] and F(row['current_exact_slack'])==slack
                    and row['failed']==(slack<0) and [F(x) for x in row['exact_slack_derivatives']]==slopes,'Every proof side independently reconstructed from original bound and current raw values')
        g.append(slopes);slacks.append(slack)
    p.c.require(len(support)==8,'Actual full-system proof has eight sides')
    raw=[F((-1)**i)*determinant([g[j] for j in range(8) if j!=i]) for i in range(8)]
    if all(x<=0 for x in raw):raw=[-x for x in raw]
    p.c.require(all(x>0 for x in raw),'Eight exact signed minors are strictly positive')
    weights=[x/sum(raw) for x in raw];weighted=sum(w*s for w,s in zip(weights,slacks))
    p.c.require(weights==[F(x) for x in proof['exact_nonnegative_multipliers']]
                and sum(weights)==1 and all(sum(weights[i]*g[i][j] for i in range(8))==0 for j in range(7))
                and weighted==F(proof['exact_weighted_base_slack'])<0, 'Independent5040-term minors agree with exact RREF refinement and prove infeasibility')
    passed=[side for side,s in zip(support,slacks) if s>=0]
    p.c.require(passed==proof['currently_passed_sides_in_proof']==[98],'Proof includes the original currently passed side98')
    k=support.index(98);forced_max=weighted/weights[k]
    # If all other seven affine slacks are >=0, their nonnegative weighted
    # contribution makes side98 slack <= this strictly negative value.
    p.c.require(forced_max<0,'Exact unavoidable original-protection regression in this affine model')
    i=98//2;definition=model['primitive_rows'][i];native_key=definition['lineage']['native']
    native_index=registry['native_metric_order'].index(native_key);native=data['native_rows'][native_index]
    guard=model['native173_original_direct_guards'][native_index]
    p.c.require(definition['key']=='face_temporal_std_coefficients/mouth_jaw/0:60'
                and native_key=='amplitude_absolute_error/full/0:60/face_temporal_std_coefficients/mouth_jaw'
                and native['current_passed'] and native['original_cap']==guard['original_native_cap']
                and F(Decimal(definition['upper_exact']))==F(Decimal(guard['exact_real_upper_amplitude']))**2,
                'Passed full mouth-jaw energy upper guard traces to unchanged original native amplitude cap')
    selection=p.read(result['selection_binding']['path']);old=p.arrays(plan['old_response_binding']['path'])['primitive_response'][1];projections=[]
    for j in range(23):
        value=sum(weights[k]*(1 if side%2 else -1)*F(old[(side//2)*23+j]) for k,side in enumerate(support));projections.append(value)
        p.c.require(F(selection['all23_old_projections'][j]['old_anchor_weighted_slack_slope_exact'])==value,'All23 old measurement priority projections independently agree')
    best=max((j for j in range(23) if j not in (6,21,9,20,1,13,2)),key=lambda j:abs(projections[j]))
    p.c.require(best==result['next_existing_direction_index']==selection['selected_existing_direction_index'],'Next priority uses only unknown existing columns')
    discovery=p.read(result['numerical_discovery_binding']['path'])
    p.c.require(discovery['protocol']==plan['dual_protocol'] and discovery['new_solver_calls']==1
                and discovery['parameter_coordinate_variables']==0 and discovery['strictly_positive_support_indices']==support, 'Frozen one-call proof search and no parameter variables')
    outcome=p.read(p.NS+'/CPU_owned_outcome_v1.json');p.c.require(not outcome['errors'] and p.closed(outcome['owned_cleanup']), 'CPU original Job and handles closed')
    proc=outcome['owned_cleanup']['popen_close']['original_process'];exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    original=p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    p.save('independent_full_conjunction_certificate_readback_v1.json',dict(
        status='PASS_INDEPENDENT5040_TERM_EXACT_FULL_CONJUNCTION_CERTIFICATE_AND_PASSED_GUARD_LINEAGE',
        selected_original_side_indices=support,exact_column_residuals=['0']*7,exact_weighted_base_slack=str(weighted),
        weighted_base_slack_float=float(weighted),currently_passed_guard_in_proof=98,passed_guard_key=definition['key'],
        passed_native_metric=native_key,current_native_value=native['current_E470_value'],original_native_cap=native['original_cap'],
        current_native_margin=native['original_cap']-native['current_E470_value'],
        exact_side98_maximum_affine_slack_if_other_seven_repaired=str(forced_max),
        minimum_side98_affine_energy_upper_violation_if_other_seven_repaired=float(-forced_max),
        implication_limited_to_selected_seven_repairs_in_stored_affine_model=True,
        CPU_original_process_exit_fact=exit_fact,next_existing_direction_index=best,
        true_network_derivative_error_bounds_certified=False,global_nonlinear_infeasibility_claim=False,
        original_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E492_FULL_EXACT_CERTIFICATE',weighted_slack=float(weighted),
        passed_guard=98,minimum_affine_energy_violation_if_other_seven_repaired=float(-forced_max),next_existing_direction=best,exit_fact=exit_fact)))


if __name__=='__main__':main()
