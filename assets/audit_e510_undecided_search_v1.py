"""Independently classify the completed positive numerical proof search."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e510_thirteen_current_column_feasibility_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    discovery=p.read(result['numerical_discovery_binding']['path']);p.verify(result['numerical_discovery_binding'])
    p.verify(result['coverage_binding']);coverage=p.read(result['coverage_binding']['path'])
    p.c.require(result['status']=='UNDECIDED_NO_EXACT_FULL_CONJUNCTION_CERTIFICATE_NO_POINT'
                and result['full_model_feasible'] is None
                and discovery['solver_success'] and discovery['solver_status']==0
                and discovery['objective_float']>0 and discovery['protocol']==plan['dual_protocol']
                and discovery['new_solver_calls']==result['new_solver_calls']==1
                and discovery['parameter_coordinate_variables']==0
                and coverage['current_columns']==13 and coverage['conjunction_sides']==11970,
                'Successful positive numerical result is neither exact infeasibility nor feasibility admission')
    ids=discovery['strictly_positive_support_indices']
    p.c.require(len(ids)==14 and len(ids)==len(set(ids))
                and all(v>0 for v in discovery['support_multipliers'])
                and not (ROOT/p.NS/'exact_full_conjunction_thirteen_current_columns_obstruction_v1.json').exists(),
                'Fourteen saved positive numerical support rows, no exact negative certificate emitted')
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original numerical search resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    original=p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    p.save('independent_search_classification_v1.json',dict(
        status='PASS_POSITIVE_NUMERICAL_SEARCH_REMAINING_UNDECIDED_NO_EXACT_ADMISSION',
        numerical_objective=discovery['objective_float'],positive_support_indices=ids,
        current_columns=13,original_conjunctive_sides=11970,
        no_exact_negative_certificate=True,full_model_feasible=None,
        numerical_positive_optimum_not_exact_feasibility_certificate=True,
        original_CPU_exit_fact=fact,original_sources_and_fixed_inputs_preserved=True,
        new_solver_calls_this_audit=0,new_GPU_calls=0,new_parameter_points=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_E510_UNDECIDED_CLASSIFICATION',numerical_objective=discovery['objective_float'],exit_fact=fact)))


if __name__=='__main__':main()
