"""Independent certificate audit using registry data and 120-term determinants."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import permutations,combinations
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e486_five_current_column_feasibility_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def determinant(rows):
    answer=F(0);dimension=len(rows)
    for perm in permutations(range(dimension)):
        term=F(-1 if sum(perm[i]>perm[j] for i in range(dimension) for j in range(i+1,dimension))%2 else 1)
        for i,j in enumerate(perm):term*=rows[i][j]
        answer+=term
    return answer


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    p.verify(result['certificate_binding']);p.verify(result['selection_binding'])
    certificate=p.read(result['certificate_binding']['path']);registry=p.read(plan['registry_binding']['path'])
    model=p.read(plan['model_binding']['path']);data=[p.read(b['path']) for b in plan['current_details_bindings']]
    failed={}
    for i,(definition,stored) in enumerate(zip(model['primitive_rows'],data[0]['primitive_rows'])):
        for offset,sign,bound in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            slack=sign*(F(Decimal(definition[bound]))-F(stored['value']))
            if slack<0:
                side=2*i+offset
                failed[side]=(slack,[-sign*F(x) for x in registry['primitive_plus_response_rows'][i]])
    p.c.require(len(failed)==11,'Independently rebuilt all failed sides from original bounds')
    expected=[]
    for ids in combinations(sorted(failed),6):
        rows=[failed[i][1] for i in ids]
        w=[F((-1)**i)*determinant([rows[j] for j in range(6) if j!=i]) for i in range(6)]
        if all(x<=0 for x in w):w=[-x for x in w]
        if all(x>=0 for x in w) and sum(w)>0:
            total=sum(w);w=[x/total for x in w]
            rhs=sum(w[k]*failed[i][0] for k,i in enumerate(ids))
            if rhs<0:expected.append((list(ids),w,rhs))
    saved=certificate['all_obstructing_six_side_certificates']
    p.c.require(len(expected)==len(saved)==22 and certificate['six_side_subsets_enumerated']==462,'All462 independent determinants and22 obstructions')
    for actual,(ids,w,rhs) in zip(saved,expected):
        p.c.require(actual['original_side_indices']==ids and [F(x) for x in actual['exact_nonnegative_multipliers']]==w
                    and sum(w)==1 and all(x>=0 for x in w)
                    and all(sum(w[k]*failed[i][1][j] for k,i in enumerate(ids))==0 for j in range(5))
                    and F(actual['exact_weighted_base_slack'])==rhs<0,'Every stored exact annihilator and negative base independently reconstructed')
    chosen=certificate['selected_certificate']
    p.c.require(chosen==saved[0] and chosen['original_side_indices']==expected[0][0], 'Fixed lexicographic selection respected')
    selection=p.read(result['selection_binding']['path']);old=p.arrays(plan['old_response_binding']['path'])['primitive_response'][1]
    ids,w,rhs=expected[0];projected=[]
    for j in range(23):
        v=sum(w[k]*(1 if side%2 else -1)*F(old[(side//2)*23+j]) for k,side in enumerate(ids));projected.append(v)
        row=selection['all23_old_projections'][j]
        p.c.require(row['existing_direction_index']==j and F(row['old_anchor_weighted_slack_slope_exact'])==v,'All23 old selection projections independently read back')
    best=max((j for j in range(23) if j not in (6,21,9,20,1)),key=lambda j:abs(projected[j]))
    p.c.require(best==selection['selected_existing_direction_index']==result['next_existing_direction_index'], 'No old column admitted as current; same deterministic next priority')
    outcome=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not outcome['errors'] and outcome['resources_closed'] and p.closed(outcome['owned_cleanup']), 'Original CPU proof resource closure')
    proc=outcome['owned_cleanup']['popen_close']['original_process'];exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    original=p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    p.save('independent_exact_obstruction_readback_v1.json',dict(
        status='PASS_ALL462_ONE_HUNDRED_TWENTY_TERM_CIRCUITS_ALL22_EXACT_CERTIFICATES_AND_OLD_PRIORITY',
        selected_original_side_indices=ids,exact_column_residuals=['0','0','0','0','0'],weighted_base_slack_float=float(rhs),
        current_existing_columns=[6,21,9,20,1],next_existing_direction_index=best,
        all11970_and7_OR_model_infeasible_because_necessary_subset_infeasible=True,
        independent_cpu_original_process_exit_fact=exit_fact,original_model_trainer_manuscript_and_inputs_preserved=True,
        claim_limited_to_stored_five_column_affine_model=True,global_nonlinear_infeasibility_claim=False,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E486_EXACT_CPU_OBSTRUCTION',selected_sides=ids,
        exact_column_residuals=['0','0','0','0','0'],weighted_base_slack=float(rhs),next_existing_direction=best,exit_fact=exit_fact)))


if __name__=='__main__':main()
