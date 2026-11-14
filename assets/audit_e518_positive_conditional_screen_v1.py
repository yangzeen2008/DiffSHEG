"""Positive dual-support audit; explicitly not a feasibility certificate."""
from pathlib import Path
from fractions import Fraction as F
from math import lcm,prod
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e518_empirical_reserve_screen_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def determinant(rows):
    a=[r[:] for r in rows];n=len(a);previous=1;sign=1
    for k in range(n-1):
        pivot=next((i for i in range(k,n) if a[i][k]),None)
        if pivot is None:return 0
        if pivot!=k:a[k],a[pivot]=a[pivot],a[k];sign=-sign
        diagonal=a[k][k]
        for i in range(k+1,n):
            for j in range(k+1,n):
                numerator=a[i][j]*diagonal-a[i][k]*a[k][j]
                p.c.require(numerator%previous==0,'Independent integer Bareiss division exact')
                a[i][j]=numerator//previous
            a[i][k]=0
        previous=diagonal
    return sign*a[-1][-1]


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.p.verify(b)
    p.p.verify(result['discovery_binding']);discovery=p.read(result['discovery_binding']['path'])
    p.c.require(result['status']=='UNDECIDED_NO_EXACT_CONDITIONAL_PROOF' and result['certificate_binding'] is None
                and discovery['solver_success'] and discovery['solver_status']==0 and discovery['objective_float']>0
                and discovery['protocol']==plan['protocol'] and result['new_solver_calls']==discovery['new_solver_calls']==1
                and discovery['parameter_coordinate_variables']==0 and not result['feasible_parameter_point_claim'],
                'One positive numerical proof-multiplier search is not exact feasibility admission')
    sides=p.read(plan['side_reserve_binding']['path'])['rows'];registry=p.read(plan['current_registry_binding']['path'])
    ids=discovery['support_indices'];p.c.require(len(ids)==14 and ids==sorted(set(ids)),'Exactly fourteen saved positive support rows')
    g=[[(1 if side%2 else -1)*F(v) for v in registry['primitive_plus_response_rows'][side//2]] for side in ids]
    scales=[lcm(*(v.denominator for v in row)) for row in g]
    integers=[[int(v*s) for v in row] for row,s in zip(g,scales)]
    raw=[F((-1)**i*determinant([integers[j] for j in range(14) if j!=i]),
           prod(scales[j] for j in range(14) if j!=i)) for i in range(14)]
    if all(x<=0 for x in raw):raw=[-x for x in raw]
    p.c.require(all(x>0 for x in raw),'Fourteen signed13x13 cofactors share one strictly positive orientation')
    weights=[x/sum(raw) for x in raw]
    p.c.require(all(sum(w*row[j] for w,row in zip(weights,g))==0 for j in range(13)),
                'Independent exact nonnegative dual kernel, thirteen zero residuals')
    original=sum(w*F(sides[i]['exact_original_base_slack']) for w,i in zip(weights,ids))
    reserved=sum(w*F(sides[i]['exact_reserved_base_slack']) for w,i in zip(weights,ids))
    normalizer=sum(w*F(sides[i]['exact_original_row_scale']) for w,i in zip(weights,ids))
    value=reserved/normalizer
    p.c.require(original>reserved>0 and value>0
                and abs(float(value)-discovery['objective_float'])<1e-12,
                'Positive exact dual-feasible objective agrees with numerical discovery; no negative certificate')
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'Original CPU resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    original_plan=p.read(plan['original_execution_plan_binding']['path'])
    for row in original_plan['sources']+original_plan['protected']+original_plan['small_inputs']:p.c.verify(row)
    p.save('independent_positive_support_readback_v1.json',dict(
        status='PASS_POSITIVE_DUAL_FEASIBLE_SUPPORT_ONLY_FULL_CONDITIONAL_FEASIBILITY_UNDECIDED',
        support_indices=ids,exact_unscaled_normalized_proof_weights=[str(x) for x in weights],
        exact_column_residuals=['0']*13,exact_original_weighted_base_slack=str(original),
        exact_reserved_weighted_base_slack=str(reserved),exact_positive_dual_feasible_objective=str(value),
        positive_dual_feasible_objective_float=float(value),
        independent_algorithm='Fourteen signed13x13 integer Bareiss cofactors with exact divisions and positive row denominator clearing',
        positive_dual_feasible_value_is_only_upper_bound_on_minimum=True,
        global_dual_optimality_exactly_certified=False,conditional_affine_feasibility_certified=False,
        original_model_infeasibility_claim=False,real_network_feasibility_or_infeasibility_claim=False,
        empirical_reserve_error_bound_certified=False,parameter_coefficients_computed=False,
        original_CPU_exit_fact=fact,original_sources_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        actual_quality='169/173_UNCHANGED_NOT_FULLY_ACCEPTED',new_solver_calls_this_audit=0,new_GPU_calls=0,
        new_parameter_points=0,new_output_points=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E518_POSITIVE_SUPPORT_UNDECIDED',
        positive_objective=float(value),support=ids,exit_fact=fact)))


from assets.finalize_e431_screen23_v1 import closed
if __name__=='__main__':main()
