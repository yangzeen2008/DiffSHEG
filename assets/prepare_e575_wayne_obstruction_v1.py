"""Freeze original Wayne selection and actual isolated STOP/deadline preflight."""
from pathlib import Path
from fractions import Fraction as F
import ast, importlib.metadata, sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from assets import execute_e575_wayne_obstruction_v1 as p
from assets.e575_wayne_contract_v1 import select_wayne, require_wayne_support, CASE_ID
from assets.five_column_affine_proof_e571_v1 import refine_weights, verify_obstruction
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.derive_e575_wayne_executor_v1 import executor
SOURCE = 'assets/prepare_e575_wayne_obstruction_v1.py'
PREV = 'logs/e574_conditional_method_decision_20261020'


def main():
    p.c.framework_free()
    scope_path = PREV+'/next_CPU_Wayne_only_mechanism_screen_scope_v1.json'
    scope = p.read(scope_path)
    for b in scope['input_bindings']: p.check(b)
    design_path = PREV+'/one_CPU_Wayne_only_five_column_obstruction_design_v1.json'
    design = p.read(design_path); full_binding = design['full_joint_contract_binding']; p.check(full_binding)
    full = p.read(full_binding['path']); bank = select_wayne(full, full_binding)
    p.c.require(bank['columns'] == design['unchanged_column_roles'] and design['expected_case_id'] == CASE_ID
        and design['source_case_index'] == 1 and design['maximum_solver_calls'] == 1, 'Original bounded single-case question')
    rejections = []
    for label, old_ns in (('original_four_column', 'e563_four_column_necessary_obstruction_20261020'),
                           ('original_five_column', 'e571_five_column_necessary_obstruction_20261020')):
        proof = p.read('logs/'+old_ns+'/exact_necessary_conjunction_obstruction_v1.json')
        again = verify_obstruction(proof['support_rows'], refine_weights(proof['support_rows']))
        p.c.require(all(proof[k] == v for k, v in again.items()), label+' exact original proof reproduced')
        try: require_wayne_support(proof['support_rows'], full)
        except ValueError as exc: rejections.append(dict(check=label+'_cannot_be_relabelled_as_Wayne_only', reason=str(exc)))
        else: raise RuntimeError('Required cross-case support rejection failed')
    own = [(r, F(w)) for r, w in zip(proof['support_rows'], proof['proof_weights_exact']) if r['case_index'] == 1]
    own_total = sum(w for r, w in own)
    own_weights = [w/own_total for r, w in own]
    restricted_residuals = [sum((w*F(r['slack_derivatives_exact'][j]) for (r, unused), w in zip(own, own_weights)), F(0)) for j in range(5)]
    p.c.require(any(restricted_residuals), 'Original cross-case proof restriction is not a Wayne proof')
    try: verify_obstruction([r for r, w in own], own_weights)
    except ValueError as exc: rejections.append(dict(check='normalized_Wayne_restriction_fails_exact_cancellation', reason=str(exc)))
    else: raise RuntimeError('Invalid restricted proof incorrectly admitted')
    index = next(i for i, r in enumerate(bank['conjunction_rows']) if r['kind'] == 'physical')
    pair = bank['conjunction_rows'][index:index+2]; weights = refine_weights(pair)
    require_wayne_support(pair, full)
    p.c.require(weights == [F(1,2), F(1,2)] and all(sum(w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,pair)) == 0 for j in range(5)), 'Real complementary Wayne physical sides')
    try: verify_obstruction(pair, weights)
    except ValueError as exc: rejections.append(dict(check='positive_original_Wayne_physical_width_not_obstruction', reason=str(exc)))
    else: raise RuntimeError('Positive width incorrectly admitted')
    scott = [r for r in full['conjunction_rows'] if r['case_index'] == 0]
    p.c.require(len(scott) == 13585 and all(F(r['constant_exact']) >= 0 for r in scott), 'Existing Scott zero-displacement necessary baseline passes without a new point')
    p.c.require((ROOT/p.SOURCE).read_text('utf8') == executor(), 'Exact derived production lifecycle')
    tree = ast.parse((ROOT/p.SOURCE).read_text('utf8'))
    p.c.require(sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'linprog' for n in ast.walk(tree)) == 1, 'Exactly one solver call site')
    sources = [SOURCE, p.SOURCE, 'assets/derive_e575_wayne_executor_v1.py', 'assets/e575_wayne_contract_v1.py',
        'assets/execute_e571_five_column_obstruction_v1.py', 'assets/five_column_affine_proof_e571_v1.py',
        'assets/probe_e250_cold_sampling_cost_v2.py', 'assets/finalize_e431_screen23_v1.py', 'assets/worker_platform_cache_e390_v1.py']
    for path in sources: compile((ROOT/path).read_text('utf8'), path, 'exec')
    env = p.bind('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    old = p.read('logs/e540_two_column_first_order_contract_20261020/ready_one_CPU_obstruction_execution_plan_v1.json')
    protocol = dict(p.read('logs/e571_five_column_proof_preflight_20261020/ready_one_CPU_obstruction_execution_plan_v1.json')['protocol'])
    p.c.require(importlib.metadata.version('scipy') == protocol['scipy_version'] == '1.13.1' and protocol['options']['time_limit'] == 20, 'Frozen installed20s SciPy solver')
    protocol['selection'] = 'Only unchanged original case_index1 rows; proof variables, never correction coefficients.'
    (ROOT/p.PREP).mkdir(exist_ok=False)
    selected_binding = p.save(ROOT/p.PREP, 'unchanged_Wayne_five_column_necessary_contract_v1.json', bank)
    p.test_guard('STOP', p.read(env['path'])); p.test_guard('DEADLINE', p.read(env['path']))
    exits = []
    for mode, expected in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
        out = p.read(p.PREP+'/'+mode+'_owned_outcome_v1.json'); result = p.read(p.PREP+'/'+mode+'_guard_result_v1.json')
        p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']) and result['condition'] == expected and result['solver_calls'] == 0, 'Actual original CPU lifecycle passed')
        proc = out['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'], native_birth_100ns=proc['native_create_time_100ns'])))
    inputs = [p.bind(scope_path)] + scope['input_bindings'] + [full_binding, selected_binding, env, old['platform_binding']] + [p.bind(x) for x in sources]
    for b in inputs: p.check(b)
    save = lambda name, value: p.save(ROOT/p.PREP, name, value)
    ready = save('ready_one_CPU_obstruction_execution_plan_v1.json', dict(status='READY_ONE_WAYNE_FIVE_COLUMN_NECESSARY_SCREEN',
        input_bindings=inputs, exact_contract_binding=selected_binding, original_full_contract_binding=full_binding,
        environment_binding=env, platform_binding=old['platform_binding'], protocol=protocol,
        owner_seconds=120, worker_seconds=90, worker_watchdog_seconds=100, solver_seconds=20, host_RSS_bytes=2<<30,
        actual_STOP_and_deadline_preflight=True, no_GPU_or_parameter_coordinate_solution=True))
    reviewed = save('actual_CPU_preflight_v1.json', dict(status='PASS_E575_ORIGINAL_WAYNE_SELECTION_AND_CPU_LIFECYCLE',
        original_joint_AND=27168, selected_Wayne_AND=13583, selected_Wayne_aliases=42, selected_Wayne_OR_groups=7,
        selected_Wayne_OR_alternatives=13680, all_original_Wayne_rows_and_order_unchanged=True,
        original_four_and_five_column_proofs_reproduced=True, real_data_rejections=rejections,
        restricted_previous_proof_residuals_exact=list(map(str, restricted_residuals)),
        Scott_existing_zero_displacement_AND_passed=13585, new_parameter_points=0,
        actual_complementary_Wayne_weights=list(map(str,weights)), actual_guard_exit_facts=exits,
        guard_processes_closed=2, solver_calls=0, new_GPU_calls=0, execution_plan_binding=ready))
    save('next_one_CPU_obstruction_execution_scope_v1.json', dict(status='READY_ONE_E575_WAYNE_CPU_EXECUTION',
        plan_binding=ready, independent_binding=reviewed, input_bindings=[ready,reviewed]+inputs,
        maximum_solver_calls=1, maximum_support_rows=6, new_GPU_calls=0, new_coefficients=0, new_parameter_points=0))
    print('PASS_E575_PREFLIGHT: full unchanged Wayne selection; two actual guards closed; solver_calls=0')


if __name__ == '__main__': main()
