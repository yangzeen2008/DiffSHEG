"""Read back the current registry, exact determinant and native process exits."""
from pathlib import Path
from fractions import Fraction as F
import itertools,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e479_same_point_direction09_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed


def main():
    p.c.framework_free();comparison=p.load('three_current_columns_comparison_result_v1.json')
    for key,b in comparison.items():
        if key.endswith('_binding'):p.require(p.c.snapshot(b['path'])['binding']==b,'Exact frozen comparison')
    registry=p.read(comparison['registry_binding']['path']);extension=p.read(comparison['certificate_extension_binding']['path'])
    original=p.read(extension['certificate_binding']['path']);weights=[F(x) for x in original['exact_nonnegative_multipliers']]
    matrix=[];slacks=[]
    for row in original['rows']:
        side=row['original_side_index'];i=side//2;sign=1 if side%2 else -1
        slopes=[sign*F(x) for x in registry['primitive_plus_response_rows'][i]]
        p.require(registry['primitive_order'][i]==row['key'],'Exact row identity from primitive registry')
        matrix.append(slopes);slacks.append(F(row['exact_current_slack']))
    products=[]
    for perm in itertools.permutations(range(3)):
        inversions=sum(perm[i]>perm[j] for i in range(3) for j in range(i+1,3))
        term=F(-1 if inversions%2 else 1)
        for i,j in enumerate(perm):term*=matrix[i][j]
        products.append(term)
    determinant=sum(products)
    projected=[sum(weights[i]*matrix[i][j] for i in range(3)) for j in range(3)]
    p.require([str(x) for x in projected]==extension['exact_weighted_slack_derivatives']
              and str(determinant)==extension['exact_three_row_three_column_determinant']
              and projected[:2]==[F(0),F(0)] and determinant!=0
              and sum(weights[i]*slacks[i] for i in range(3))==F(extension['exact_weighted_base_slack']),
              'Independent registry-derived projection and six-term determinant')
    exits=[]
    for phase in ('GPU','CPU'):
        outcome=p.load(phase+'_owned_phase_outcome_v1.json')
        p.require(not outcome['errors'] and outcome['resources_closed'] and closed(outcome['owned_cleanup']), 'Original owned resources closed')
        proc=outcome['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    plan=p.load('execution_plan_v1.json')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    p.save('independent_three_column_extension_readback_v1.json',dict(
        status='PASS_INDEPENDENT_REGISTRY_PROJECTION_SIX_TERM_DETERMINANT_AND_NATIVE_EXITS',
        comparison_binding=p.c.snapshot(p.NS+'/three_current_columns_comparison_result_v1.json')['binding'],
        current_existing_direction_indices=[6,21,9],selected_three_rows_rank=3,
        current09_weighted_slack_slope=float(projected[2]),original_process_exit_facts=exits,
        original_protected_sources_and_inputs_preserved=True,all_original_guards_joint_feasibility_evaluated=False,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_THREE_COLUMN_READBACK',current09_weighted_slack_slope=float(projected[2]),exits=exits)))


if __name__=='__main__':main()
