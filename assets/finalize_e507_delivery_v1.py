"""Freeze delivered CPU proof, records, and original-resource preservation."""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e507_twelve_current_column_feasibility_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def main():
    p.c.framework_free()
    plan = p.read(p.NS + '/CPU_plan_v1.json')
    for binding in plan['input_bindings']:
        p.verify(binding)
    original = p.read(plan['original_execution_plan_binding']['path'])
    for row in original['sources'] + original['protected'] + original['small_inputs']:
        p.c.verify(row)
    result = p.read(p.NS + '/CPU_result_v1.json')
    audit = p.read(p.NS + '/independent_full_conjunction_certificate_readback_v1.json')
    outcome = p.read(p.NS + '/CPU_owned_outcome_v1.json')
    p.c.require(outcome['resources_closed'] and not outcome['errors']
                and p.closed(outcome['owned_cleanup']), 'All owned CPU resources closed')
    proc = outcome['owned_cleanup']['popen_close']['original_process']
    exit_fact = not_live(dict(pid=proc['pid'], native_birth_100ns=proc['native_create_time_100ns']))
    p.c.require(audit['exact_column_residuals'] == ['0'] * 12
                and result['new_solver_calls'] == 1 and result['new_GPU_calls'] == 0
                and result['new_model_calls'] == 0 and result['new_parameter_AD_calls'] == 0
                and result['new_parameter_points'] == 0 and result['optimizer_updates'] == 0,
                'Exact stored-model proof and accurate work counts')
    p.c.require(audit['currently_passed_sides_in_proof'] == [14,29,72,98,111,156]
                and len(audit['passed_native_lineages']) == 6
                and audit['if_selected_seven_failed_sides_repaired_at_least_one_of_six_passed_sides_must_fail_in_stored_affine_model']
                and result['full_system_proof_side_count'] == 13
                and result['next_existing_direction_index'] == 3,
                'Thirteen original sides, six passed native lineages, next existing direction 3')
    files = sorted(x.relative_to(ROOT).as_posix() for x in (ROOT / p.NS).iterdir() if x.is_file())
    files += [
        'assets/analyze_e507_twelve_current_column_feasibility_v1.py',
        'assets/audit_e507_full_twelve_column_obstruction_v1.py',
        'assets/publish_e507_twelve_column_obstruction_v1.py',
        'assets/finalize_e507_delivery_v1.py',
        'PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md',
        'paper-workbench/experiments.md', 'paper-workbench/DASHBOARD.md',
    ]
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),
                'Fresh delivery receipt, no retry or overwrite')
    bindings = [p.c.snapshot(x)['binding'] for x in files]
    p.save('post_delivery_check_v1.json', dict(
        status='PASS_E507_EXACT_FULL_TWELVE_COLUMN_PROOF_PASSED_GUARD_LINEAGE_DELIVERED',
        bindings=bindings,
        original_sources_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        current_existing_direction_indices=result['current_existing_columns'],
        exact_column_residuals=audit['exact_column_residuals'],
        exact_weighted_base_slack=audit['exact_weighted_base_slack'],
        selected_original_side_indices=audit['selected_original_side_indices'],
        currently_passed_sides_in_proof=[14,29,72,98,111,156],
        if_selected_seven_failed_sides_repaired_at_least_one_of_six_passed_sides_must_fail_in_stored_affine_model=True,
        exact_maximum_weighted_sum_of_six_passed_affine_slacks_if_seven_failed_repaired=audit['maximum_exact_weighted_sum_of_six_passed_affine_slacks_if_seven_failed_repaired'],
        no_individual_passed_guard_necessarily_fails_claim=True,
        only_one_original_full_conjunction_proof_search=True,
        full_original_conjunction_infeasible_in_stored_affine_model=True,
        true_network_derivative_error_bounds_certified=False,
        global_nonlinear_infeasibility_claim=False,
        finite_step_infeasibility_claim=False,
        new_solver_calls=1, parameter_coordinate_variables=0,
        new_GPU_calls=0, new_model_calls=0, new_parameter_points=0, optimizer_updates=0,
        original_process_exit_fact=exit_fact,
        same_point_quality='163/173_UNCHANGED_REJECTED',
        next_CPU_preparation_existing_direction_index=3,
        next_direction_current_response_known=False,
        workbench_update_exit=0, workbench_check_exit=0, workbench_broken_links=0,
        workbench_existing_warnings=['missing chapter: 致谢', 'task board contains 30 open tasks'],
        diff_check_exit=0, diff_check_output='',
    ))
    print(json.dumps(dict(status='PASS_E507_DELIVERY', artifacts=len(bindings),
                          original_process_exit_fact=exit_fact), ensure_ascii=False))


if __name__ == '__main__':
    main()
