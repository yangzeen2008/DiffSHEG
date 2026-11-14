"""Validate real saved proof arithmetic and production CPU lifecycle, then arm one call."""
from pathlib import Path
from fractions import Fraction as F
import ast, importlib.metadata, json, sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from assets import execute_e571_five_column_obstruction_v1 as p
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets.five_column_affine_proof_e571_v1 import refine_weights, verify_obstruction
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE = 'assets/prepare_e571_five_column_obstruction_v1.py'
VERIFIER = 'assets/five_column_affine_proof_e571_v1.py'
PREV = 'logs/e570_five_column_joint_information_20261020'


def main():
    p.c.framework_free()
    scope_path = PREV+'/next_CPU_five_column_proof_execution_scope_v1.json'
    scope = p.read(scope_path)
    for b in scope['input_bindings']: p.check(b)
    receipt = p.read(PREV+'/post_delivery_check_v1.json')
    for b in receipt['bindings']:
        if b['path'].startswith(PREV+'/'): p.check(b)
    complete = p.read(PREV+'/CPU_completion_v1.json')
    bank = p.read(complete['contract_binding']['path'])
    p.c.require(len(bank['conjunction_rows']) == 27168 and len(bank['canonical_aliases']) == 84
        and len(bank['OR_groups']) == 14 and sum(len(g['alternatives']) for g in bank['OR_groups']) == 27360,
        'Full unchanged five-column contract')
    proof = p.read('logs/e563_four_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json')
    old = verify_obstruction(proof['support_rows'], refine_weights(proof['support_rows']))
    p.c.require(all(proof[k] == v for k, v in old.items()), 'General exact algebra reproduces actual four-column proof')
    rows = {r['row_id']: r for r in bank['conjunction_rows']}
    new_support = [rows[k] for k in proof['row_ids']]
    rejected = []
    for name, operation in (
        ('actual_old_weights_on_new_column', lambda: verify_obstruction(new_support, proof['proof_weights_exact'])),
        ('actual_five_row_rank5_support_has_no_annihilating_weights', lambda: refine_weights(new_support)),
    ):
        try:
            operation()
        except ValueError as exc:
            rejected.append(dict(check=name, reason=str(exc)))
        else:
            raise RuntimeError('Required real-data rejection failed '+name)
    index = next(i for i, r in enumerate(bank['conjunction_rows']) if r['kind'] == 'physical')
    complementary = bank['conjunction_rows'][index:index+2]
    weights = refine_weights(complementary)
    p.c.require(weights == [F(1, 2), F(1, 2)] and all(sum(w*F(r['slack_derivatives_exact'][j])
        for w, r in zip(weights, complementary)) == 0 for j in range(5)), 'Actual physical side cancellation in all five columns')
    try:
        verify_obstruction(complementary, weights)
    except ValueError as exc:
        rejected.append(dict(check='actual_positive_physical_width_not_obstruction', reason=str(exc)))
    else:
        raise RuntimeError('Positive physical width incorrectly admitted')
    tree = ast.parse((ROOT/p.SOURCE).read_text('utf8'))
    p.c.require(sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'linprog'
        for n in ast.walk(tree)) == 1, 'Exactly one solver call site')
    for path in (SOURCE, p.SOURCE, VERIFIER): compile((ROOT/path).read_text('utf8'), path, 'exec')
    env = p.bind('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    environment = p.read(env['path'])
    (ROOT/p.PREP).mkdir(exist_ok=False)
    p.test_guard('STOP', environment); p.test_guard('DEADLINE', environment)
    exits = []
    for mode, expected in (('STOP', 'CPU_PROOF_STOP'), ('DEADLINE', 'CPU_PROOF_OWNER_DEADLINE')):
        out = p.read(p.PREP+'/'+mode+'_owned_outcome_v1.json'); result = p.read(p.PREP+'/'+mode+'_guard_result_v1.json')
        p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup'])
            and result['condition'] == expected and result['solver_calls'] == 0, 'Actual production guard and cleanup')
        proc = out['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'], native_birth_100ns=proc['native_create_time_100ns'])))
    previous_plan = p.read('logs/e540_two_column_first_order_contract_20261020/ready_one_CPU_obstruction_execution_plan_v1.json')
    protocol = dict(previous_plan['protocol'])
    p.c.require(importlib.metadata.version('scipy') == protocol['scipy_version'] == '1.13.1', 'Installed frozen CPU solver version')
    protocol.update(variables='Nonnegative proof multipliers, never five correction coordinates.',equalities='Five weighted derivative columns zero; sum proof multipliers one.',
        column_scaling='max(1e-12, max absolute row-scaled column), for exactly5 measured columns.',
        row_scaling='max(1,abs(constant),abs(g0),abs(g1),abs(g2),abs(g3),abs(g4)); positive discovery scaling only.',
        candidate_support='Every strictly positive solver multiplier, no threshold; maximum6 rows or UNDECIDED.',
        exact_admission='Unique original unscaled Fraction proof weights; nonnegative, sum1, all5 residuals exactly0, negative constant.')
    source_paths = [SOURCE, p.SOURCE, VERIFIER, 'assets/derive_e571_five_column_proof_v1.py','assets/derive_e563_four_column_proof_v1.py',
        'assets/execute_e553_three_column_obstruction_v1.py','assets/prepare_e553_three_column_obstruction_v1.py',
        'assets/three_column_affine_proof_e553_v1.py', 'assets/probe_e250_cold_sampling_cost_v2.py',
        'assets/finalize_e431_screen23_v1.py', 'assets/worker_platform_cache_e390_v1.py']
    inputs = [p.bind(scope_path)]+scope['input_bindings']+[env, previous_plan['platform_binding']]+[p.bind(x) for x in source_paths]
    for b in inputs: p.check(b)
    save = lambda name, value: p.save(ROOT/p.PREP, name, value)
    ready = save('ready_one_CPU_obstruction_execution_plan_v1.json', dict(status='READY_ONE_FIVE_COLUMN_CPU_PROOF_CHECK',
        input_bindings=inputs, exact_contract_binding=complete['contract_binding'], environment_binding=env,
        platform_binding=previous_plan['platform_binding'], protocol=protocol,
        owner_seconds=120, worker_seconds=90, worker_watchdog_seconds=100, solver_seconds=20, host_RSS_bytes=2 << 30,
        actual_STOP_and_deadline_preflight=True, no_GPU_or_parameter_coordinate_solution=True))
    independent = save('actual_CPU_preflight_v1.json', dict(status='PASS_E571_REAL_SAVED_ARITHMETIC_AND_CPU_LIFECYCLE',
        old_actual_four_column_proof_reproduced=True, real_data_rejections=rejected,
        actual_complementary_five_column_weights=list(map(str, weights)), actual_CPU_guard_process_exit_facts=exits,
        guard_processes_closed=2, solver_calls=0, GPU_calls=0, execution_plan_binding=ready))
    save('next_one_CPU_obstruction_execution_scope_v1.json', dict(status='READY_ONE_E571_CPU_EXECUTION',
        plan_binding=ready, independent_binding=independent, input_bindings=[ready, independent]+inputs,
        maximum_solver_calls=1, maximum_support_rows=6, new_GPU_calls=0, new_coefficients=0, new_parameter_points=0))
    print(json.dumps(dict(status='PASS_E571_CPU_PREFLIGHT', actual_guard_processes_closed=2,
        actual_saved_arithmetic_rejections=len(rejected), solver_calls=0, ready_one_CPU_execution=True)))


if __name__ == '__main__': main()
