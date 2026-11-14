# -*- coding: utf-8 -*-
"""One owned CPU feasibility LP and minimum-displacement QP; metadata only."""
from pathlib import Path
import decimal
import json
import math
import os
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/solve_e373_current28_cpu_v1.py'
NS = 'logs/e373_current28_cpu_assessment_20261018'
OUT = ROOT / NS
PRE = 'logs/e372_correction_contract_20261018/'


def read(path):
    return json.loads((ROOT / path).read_bytes())


def load(name):
    return read(NS + '/' + name)


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    c.require(len(raw) < 4 << 20 and sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) + len(raw) < 16 << 20, 'Metadata output cap16MiB')
    with (OUT / name).open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return c.snapshot(NS + '/' + name)['binding']


def prepare():
    c.framework_free()
    c.require(not OUT.exists(), 'One fresh assessment namespace')
    s = read(PRE + 'execution_summary_20261018_v1.json')
    request = read(PRE + 'next_one_CPU_assessment_requirements_v1.json')
    post = read(PRE + 'post_delivery_checks_v1.json')
    c.require(post['status'] == 'PASS_E372_CPU_FIXED_CORRECTION_CONTRACT_DELIVERED'
              and s['feasibility_status'] == 'NOT_ASSESSED', 'Delivered fixed problem, no previous assessment')
    for key in ('problem_binding', 'assessment_contract_binding'):
        b = request[key]
        c.require(c.snapshot(b['path'])['binding'] == b, 'Exact accepted problem and assessment contract')
    contract = read(request['assessment_contract_binding']['path'])
    c.require(contract['maximum_feasibility_LP_solves'] == contract['maximum_minimum_norm_QP_solves'] == 1
              and contract['CPU_worker_seconds'] == 90 and contract['parent_total_seconds'] == 110, 'Original one-assessment budget')
    protocol = read('logs/e370_all_jerk_preparation_20261018/protocol_v1.json')
    mats = {r['role']: r['binding']['path'] for r in protocol['materials']}
    paths = dict(problem=request['problem_binding']['path'], contract=request['assessment_contract_binding']['path'],
                 request=PRE + 'next_one_CPU_assessment_requirements_v1.json', predecessor=PRE + 'execution_summary_20261018_v1.json',
                 predecessor_delivery=PRE + 'post_delivery_checks_v1.json',
                 manifest=read(request['problem_binding']['path'])['parameter_information_manifest_binding']['path'],
                 coverage='logs/e371_all_jerk_consolidation_20261018/current173_coverage_completed_failed_derivatives_v1.json',
                 amplitude='logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json',
                 quality=mats['quality_requirements'])
    c.require(all(c.plain(ROOT / path).st_size < 4 << 20 for path in paths.values()), 'Only bound small metadata')
    for row in protocol['protected']:
        c.verify(row)
    sources = [c.snapshot(path) for path in dict.fromkeys([SOURCE] + list(c.HELPERS))]
    OUT.mkdir()
    binding = save('CPU_plan_v1.json', dict(status='FROZEN_ONE_CURRENT28_CPU_LP_QP_AND_RAW_CERTIFICATE',
        sources=sources, protected=protocol['protected'], inputs={k: c.snapshot(v) for k, v in paths.items()},
        CPU_seconds=90, parent_total_seconds=110, CPU_RSS_bytes=1 << 30, output_bytes=16 << 20,
        maximum_LP_solves=1, maximum_QP_solves=1, LP_time_limit_seconds=30, LP_primal_tolerance=1e-9, LP_dual_tolerance=1e-9,
        QP_maxiter=1000, QP_ftol=1e-12, active_tolerance=1e-7, KKT_tolerance=1e-8,
        numerical_physical_scaled_tolerance=1e-8, actual_scientific_tolerance=0,
        algorithm='One HiGHS feasibility LP in norm-whitened coordinates; if numerically feasible, one SLSQP strictly convex norm QP. One same-active-face equality projection and algebraic dual certificate, no additional optimization or alternate problem.',
        authorization=dict(direct_human_reply_confirmed=True, direct_human_reply='好按方案进行',
            scope='One CPU90sec computation/parent110sec feasibility and minimum-displacement assessment of fixed28 rows; no full maps, full parameter vector, GPU or actual point.'),
        automatic_retries=0, automatic_sweeps=False, new_GPU_calls=0, new_parameter_points=0, training_authorized=False))
    print(json.dumps(dict(status='PASS_E373_PREPARED', binding=binding)), flush=True)


def independent_review(get, z, alpha, dual_rows, scale, declared_norm, budget, require):
    """Rebuild native responses and parameter-space dual certificate using Decimal60."""
    decimal.getcontext().prec = 60
    D = decimal.Decimal
    m, problem, coverage = get('manifest'), get('problem'), get('coverage')
    H = [[D(str(v)) for v in r] for r in m['current20_Gram']]
    W = [[D(str(v)) for v in r] for r in m['recovery28_from_current20']]
    metrics = m['current28_metrics']
    rows = {r['metric']: r for r in coverage['rows']}
    caps = {r['metric']: r['required_maximum'] for r in get('quality')['requirements']}
    require(problem['metric_order'] == metrics and len(z) == len(alpha) == 20, 'Independent original20 coordinates/28 rows')
    require(all(r['required_maximum'] == min(r['original_B1_value'], r['original_CFM_value']) and r['scientific_tolerance'] == 0 for r in get('quality')['requirements']), 'Unchanged strict173 original caps')
    f = [D(1)] * 28
    f[0] = D(1) / (2 * D(str(get('amplitude')['actual_amplitude'])))
    a = [D(str(v)) for v in alpha]
    for i in range(20):
        require(math.isclose(float(a[i] * H[i][i].sqrt()), z[i], rel_tol=1e-12, abs_tol=1e-12), 'Raw-gradient and unit-direction coefficient identity')
    raw_response = [sum((H[i][j] * a[j] for j in range(20)), D(0)) for i in range(20)]
    predictions, b_lo, b_hi = [], [], []
    primal = D(0)
    for i, k in enumerate(metrics):
        budget()
        cc, current = D(str(caps[k])), D(str(rows[k]['current_value']))
        lower = -current / cc
        upper = (cc - current) / cc if not rows[k]['current_passed'] else D(0)
        change = f[i] * sum((W[i][j] * raw_response[j] for j in range(20)), D(0))
        response = change / cc
        predicted = current + change
        target = cc if not rows[k]['current_passed'] else current
        lo_v, hi_v = max(D(0), lower - response), max(D(0), response - upper)
        primal = max(primal, lo_v, hi_v)
        b_lo.append(lower)
        b_hi.append(upper)
        predictions.append(dict(metric=k, role=problem['rows'][i]['role'], current_native_value=float(current),
            original_native_cap=float(cc), target_native_upper=float(target), predicted_native_change=float(change),
            predicted_native_value=float(predicted), predicted_native_value_Decimal60=str(predicted),
            lower_scaled_violation=float(lo_v), upper_scaled_violation=float(hi_v),
            strict_local_lower_passed=predicted >= 0, strict_local_upper_passed=predicted <= target,
            actual_output_evaluated=False))
    beta = [D(0)] * 20
    dual_linear, complement = D(0), D(0)
    for item in dual_rows:
        i, side, lam = item['row_index'], item['side'], D(str(item['raw_multiplier']))
        require(lam >= 0, 'Nonnegative raw dual multipliers')
        sign = D(-1) if side == 'lower' else D(1)
        bound = -b_lo[i] if side == 'lower' else b_hi[i]
        cc = D(str(caps[metrics[i]]))
        response = sign * f[i] / cc * sum((W[i][j] * raw_response[j] for j in range(20)), D(0))
        dual_linear += bound * lam
        complement = max(complement, abs(lam * (response - bound)))
        for j in range(20):
            beta[j] += lam * sign * f[i] / cc * W[i][j]
    def squared(v):
        return sum((v[i] * H[i][j] * v[j] for i in range(20) for j in range(20)), D(0))
    norm2 = squared(a)
    stationarity2 = squared([a[i] + beta[i] for i in range(20)])
    require(norm2 > 0 and stationarity2 >= 0, 'Positive physical displacement norm and stationarity metric')
    obj, dual_obj = norm2 / 2, -dual_linear - squared(beta) / 2
    relative_stationarity = (stationarity2 / norm2).sqrt()
    normalized_gap = abs(obj - dual_obj) / D(str(scale)) ** 2
    normalized_complementarity = complement / D(str(scale)) ** 2
    require(float(primal) <= 1e-8 and float(relative_stationarity) <= 1e-8
            and float(normalized_gap) <= 1e-8 and float(normalized_complementarity) <= 1e-8
            and math.isclose(float(norm2.sqrt()), declared_norm, rel_tol=1e-10, abs_tol=1e-12), 'Independent raw/native numerical convex optimum certificate')
    strict_rows = all(r['strict_local_lower_passed'] and r['strict_local_upper_passed'] for r in predictions)
    return dict(status='PASS_INDEPENDENT_DECIMAL60_NATIVE28_PARAMETER_OPTIMALITY_NUMERICAL',
        predictions=predictions, maximum_cap_scaled_primal_violation=float(primal),
        relative_parameter_stationarity=float(relative_stationarity), physical_primal_objective=float(obj), physical_dual_objective=float(dual_obj),
        physical_objective_gap=float(obj - dual_obj), scale_normalized_objective_gap=float(normalized_gap),
        scale_normalized_complementarity=float(normalized_complementarity), independently_recomputed_parameter_norm=float(norm2.sqrt()),
        strict_all28_local_rows_satisfied=strict_rows,
        rows_with_positive_roundoff_residual=[r['metric'] for r in predictions if not r['strict_local_lower_passed'] or not r['strict_local_upper_passed']],
        exact_feasibility_claimed=strict_rows, certificate_scope='Numerical global optimum for this fixed local20-dimensional convex problem only. Raw positive residuals are reported, never treated as an exact gate pass.',
        original173_actual_caps_and42_native_intervals_and1440_floors_upper_retained=True,
        actual_quality_not_evaluated=True, new_QP_solves=0, new_parameter_points=0, finite_quality_certified=False)


def worker():
    c.framework_free()
    began = time.monotonic()
    plan, consumed = load('CPU_plan_v1.json'), load('run_consumed_v1.json')
    c.require(os.environ.get('E373_NONCE') == consumed['nonce'] and os.getppid() == consumed['parent_pid'], 'Original owned CPU worker')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np
    import psutil
    from scipy.optimize import linprog, minimize, LinearConstraint
    process, peak = psutil.Process(), 0
    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        c.require(time.monotonic() - began < 90 and peak < 1 << 30 and not (OUT / 'STOP.json').exists(), 'CPU90sec/1GiB/STOP')
        c.require(not any(n.split('.')[0] in ('torch', 'models', 'trainers', 'datasets') for n in sys.modules), 'No model/CUDA import')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row, budget)
    get = lambda name: read(plan['inputs'][name]['binding']['path'])
    problem = get('problem')
    A, R = np.array(problem['cap_relative_response_matrix']), np.array(problem['unit_basis_parameter_Gram'])
    lo, hi = np.array(problem['lower_scaled_changes']), np.array(problem['upper_scaled_changes'])
    H = np.array(get('manifest')['current20_Gram'])
    d = np.sqrt(np.diag(H))
    c.require(A.shape == (28, 20) and R.shape == (20, 20) and np.all(lo <= hi), 'Frozen complete28-row interval problem')
    L = np.linalg.cholesky((R + R.T) / 2)
    T = np.linalg.solve(L, A.T).T
    rn = np.linalg.norm(T, axis=1)
    scale = float(np.max(np.maximum(0, -hi) / rn))
    c.require(scale > 0 and np.all(rn > 0), 'Positive algebraic whitening/row scaling; no changed constraints')
    C, lower, upper = T / rn[:, None], lo / rn / scale, hi / rn / scale
    budget()
    save('solver_ledger_v1.json', dict(LP_calls=1, QP_calls=0, automatic_retries=0, problem_binding=plan['inputs']['problem']['binding']))
    lp = linprog(np.zeros(20), A_ub=np.vstack([C, -C]), b_ub=np.r_[upper, -lower], bounds=[(None, None)] * 20,
                 method='highs-ds', options=dict(time_limit=min(30., 90 - (time.monotonic() - began)),
                                              primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9))
    budget()
    lp_info = dict(status=int(lp.status), success=bool(lp.success), message=str(lp.message), iterations=int(lp.nit),
                   infeasibility_certificate_verified=False, Farkas_witness_available=False)
    if not lp.success:
        save('author_review_v1.json', dict(status='UNKNOWN_STOP_LP_NO_VERIFIED_FEASIBILITY_OR_FARKAS_WITNESS', LP=lp_info,
            new_LP_solves=1, new_QP_solves=0, CPU_seconds=time.monotonic() - began, CPU_peak_RSS_bytes=peak,
            new_GPU_calls=0, new_parameter_points=0, new_updates=0, training_authorized=False))
        print('E373_UNKNOWN_STOP_NO_QP', flush=True)
        return
    lp_violation = max(0., float(np.max(lower - C @ lp.x)), float(np.max(C @ lp.x - upper)))
    c.require(lp_violation <= 1e-8, 'Single LP feasibility witness under declared numerical tolerance')
    save('LP_feasibility_receipt_v1.json', dict(status='NUMERICALLY_FEASIBLE_FIXED_PROBLEM', LP=lp_info,
        normalized_witness=lp.x.tolist(), maximum_normalized_bound_violation=lp_violation, exact_actual_quality_pass=False))
    def objective(v):
        budget()
        return .5 * float(v @ v), v
    save('QP_start_receipt_v1.json', dict(QP_calls=1, fixed_problem_binding=plan['inputs']['problem']['binding'],
        single_feasibility_LP_binding=c.snapshot(NS + '/LP_feasibility_receipt_v1.json')['binding'], no_alternate_constraints=True))
    qp = minimize(objective, lp.x, jac=True, method='SLSQP', constraints=[LinearConstraint(C, lower, upper)],
                  options=dict(maxiter=1000, ftol=1e-12))
    budget()
    save('QP_raw_result_v1.json', dict(success=bool(qp.success), status=int(qp.status), message=str(qp.message),
        iterations=int(qp.nit), objective=float(qp.fun), normalized_coefficients=qp.x.tolist(),
        maximum_normalized_bound_violation=max(0., float(np.max(lower - C @ qp.x)), float(np.max(C @ qp.x - upper)))))
    c.require(qp.success, 'Single SLSQP minimum-norm QP completed')
    response = C @ qp.x
    active_lower, active_upper = np.abs(response - lower) <= 1e-7, np.abs(response - upper) <= 1e-7
    c.require(not np.any(active_lower & active_upper), 'At most one active side per row')
    K, bound = np.vstack([-C[active_lower], C[active_upper]]), np.r_[-lower[active_lower], upper[active_upper]]
    c.require(len(K) > 0, 'Nonempty active constraint face')
    mu = np.linalg.lstsq(K @ K.T, -bound, rcond=1e-12)[0]
    c.require(float(np.min(mu)) >= -1e-8, 'Algebraic same-face dual nonnegativity, no dual optimization')
    mu = np.maximum(mu, 0.)
    v = -K.T @ mu
    cv = C @ v
    primal = max(0., float(np.max(lower - cv)), float(np.max(cv - upper)))
    obj, dual_obj = .5 * float(v @ v), float(-bound @ mu - .5 * np.square(K.T @ mu).sum())
    cert = dict(primal=primal, stationarity=float(np.abs(v + K.T @ mu).max()),
        complementarity=float(np.abs(mu * (K @ v - bound)).max()), objective_gap=obj - dual_obj,
        dual_nonnegativity=max(0., float(-mu.min())), primal_objective=obj, dual_objective=dual_obj)
    c.require(max(abs(cert[k]) for k in ('primal', 'stationarity', 'complementarity', 'objective_gap', 'dual_nonnegativity')) <= 1e-8,
              'Numerical same-QP primal/dual optimum certificate')
    z = np.linalg.solve(L.T, v) * scale
    alpha = z / d
    norm = math.sqrt(float(z @ R @ z))
    indices = np.r_[np.flatnonzero(active_lower), np.flatnonzero(active_upper)]
    sides = ['lower'] * int(active_lower.sum()) + ['upper'] * int(active_upper.sum())
    dual_rows = [dict(row_index=int(i), metric=problem['metric_order'][i], side=side,
                      normalized_multiplier=float(mult), raw_multiplier=float(scale * mult / rn[i]))
                 for i, side, mult in zip(indices, sides, mu)]
    independent = independent_review(get, z.tolist(), alpha.tolist(), dual_rows, scale, norm, budget, c.require)
    independent_binding = save('independent_native_parameter_review_v1.json', independent)
    solution = save('small_coordinate_minimum_displacement_solution_v1.json', dict(
        status='NUMERICALLY_CERTIFIED_FIXED28_CURRENT20_MINIMUM_DISPLACEMENT', problem_binding=plan['inputs']['problem']['binding'],
        current_anchor_hash=problem['current_anchor_hash'], metric_order=problem['metric_order'], basis_order=problem['basis_order'],
        unit_direction_coefficients=z.tolist(), raw_gradient_coefficients=alpha.tolist(), parameter_displacement_norm=norm,
        response_preconditioning_scale=scale, active_lower=[problem['metric_order'][i] for i in np.flatnonzero(active_lower)],
        active_upper=[problem['metric_order'][i] for i in np.flatnonzero(active_upper)], raw_dual_rows=dual_rows,
        normalized_certificate=cert, independent_review_binding=independent_binding,
        exact_local_rows_satisfied=independent['strict_all28_local_rows_satisfied'], same_active_face_equality_polish=True,
        additional_optimization_for_dual_or_polish=False, new_LP_solves=1, new_QP_solves=1,
        full_parameter_displacement_materialized=False, actual_parameter_point_evaluated=False,
        finite_quality_certified=False, training_authorized=False))
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row, budget)
    budget()
    binding = save('author_review_v1.json', dict(status='PASS_E373_ONE_CPU_FEASIBILITY_MINIMUM_AND_INDEPENDENT_NUMERICAL_CERTIFICATE',
        solution_binding=solution, independent_review_binding=independent_binding, LP=lp_info, LP_normalized_primal_violation=lp_violation,
        QP_success=bool(qp.success), QP_iterations=int(qp.nit), normalized_certificate=cert, parameter_displacement_norm=norm,
        strict_all28_local_rows_satisfied=independent['strict_all28_local_rows_satisfied'],
        positive_roundoff_rows=independent['rows_with_positive_roundoff_residual'],
        new_LP_solves=1, new_QP_solves=1, new_parameter_vectors_constructed=0, new_full_parameter_files=0,
        new_GPU_calls=0, new_model_calls=0, new_parameter_points=0, new_parameter_VJPs=0, new_updates=0,
        all173_caps_42_intervals_1440_floors_upper_retained=True, unmeasured_passing_actual_guards=145,
        CPU_seconds=time.monotonic() - began, CPU_peak_RSS_bytes=peak, no_full_map_reread=True,
        current_actual_quality_passed=147, current_actual_quality_total=173, quality='LOCAL_REGRESSION_STOP',
        finite_quality_certified=False, paper_files_edited=False, training_authorized=False))
    print(json.dumps(dict(status='PASS_E373_WORKER', binding=binding, norm=norm, CPU_seconds=time.monotonic() - began)), flush=True)


def run():
    c.framework_free()
    plan = load('CPU_plan_v1.json')
    c.require(not (OUT / 'run_consumed_v1.json').exists(), 'Single accepted CPU assessment; no retry')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()):
        c.verify(row)
    nonce = uuid.uuid4().hex
    save('run_consumed_v1.json', dict(nonce=nonce, parent_pid=os.getpid(), direct_human_reply='好按方案进行',
        problem_binding=plan['inputs']['problem']['binding'], scope=plan['authorization']['scope'], automatic_retries=0))
    unused, jobs, closer, support = c.helpers()
    job, proc, cleanup, construction = None, None, None, None
    errors = []
    began = time.monotonic()
    def budget():
        c.require(time.monotonic() - began < 110 and not (OUT / 'STOP.json').exists(), 'Independent parent110sec/STOP')
        if job is not None:
            members = job.members()
            c.require(len(members) <= 1 and sum(x['rss_bytes'] for x in members.values()) <= 1 << 30, 'Owned CPU worker count/RSS')
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as exc:
            construction = exc
            raise
        with (OUT / 'stdout.txt').open('xb') as out, (OUT / 'stderr.txt').open('xb') as err:
            proc = subprocess.Popen([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT / SOURCE), '--worker'], cwd=ROOT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='', E373_NONCE=nonce), stdout=out, stderr=err, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                time.sleep(.05)
        c.require(proc.returncode == 0, 'Owned CPU assessment completed; see preserved stderr on failure')
    except BaseException as exc:
        errors.append(dict(type=type(exc).__name__, message=str(exc)))
    finally:
        if construction is not None:
            try:
                job = jobs.recover_failed_job(construction)
            except BaseException as exc:
                errors.append(dict(type=type(exc).__name__, message=str(exc)))
        if job is not None:
            cleanup = support.cleanup_original(proc, job, closer.close_original_popen_handle,
                lambda stage, exc: errors.append(dict(stage=stage, type=type(exc).__name__, message=str(exc))))
        if cleanup is None or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:
            errors.append(dict(type='CleanupIncomplete', message='Original owned Job and CPU handle must be empty/closed'))
    binding = save('actual_outcome_v1.json', dict(status='PASS_E373_OWNED_CPU_ASSESSMENT_AND_CLEANUP' if not errors else 'E373_CPU_STOP_NO_RETRY',
        errors=errors, owned_cleanup=cleanup, returncode=proc.returncode if proc else None, parent_seconds=time.monotonic() - began,
        original_CPU_resources_closed=bool(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed']),
        automatic_retries=0, new_GPU_calls=0, new_parameter_points=0, new_updates=0, training_authorized=False))
    print(json.dumps(dict(status='PASS_E373_PARENT' if not errors else 'STOP_E373_PARENT', binding=binding, errors=errors)), flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['--prepare']:
        prepare()
    elif sys.argv[1:] == ['--run']:
        sys.exit(run())
    elif sys.argv[1:] == ['--worker']:
        worker()
