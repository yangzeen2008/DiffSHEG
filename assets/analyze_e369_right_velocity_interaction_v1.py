# -*- coding: utf-8 -*-
"""CPU-only velocity interactions from accepted complete parameter-map products."""
from pathlib import Path
import decimal
import itertools
import json
import math
import os
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/analyze_e369_right_velocity_interaction_v1.py'
NS = 'logs/e369_right_velocity_interaction_20261018'
OUT = ROOT / NS
PRE = 'logs/e368_right_velocity_preparation_20261018/'
VELOCITY = ['component_mse/gesture_velocity/' + part + '/right_fingers' for part in ('seam', 'interior', 'full')]


def read(path):
    return json.loads((ROOT / path).read_bytes())


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    c.require(len(raw) < 2 << 20, 'Small metadata only')
    with (OUT / name).open('xb') as stream:
        stream.write(raw)
    return c.snapshot(NS + '/' + name)['binding']


def main():
    c.framework_free()
    began = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np

    def check(ok, message):
        c.require(time.monotonic() - began < 30, 'CPU small-matrix budget:30 seconds')
        c.require(ok, message)

    check(not OUT.exists(), 'Unique CPU analysis')
    OUT.mkdir()
    req_path = PRE + 'next_CPU_right_velocity_interaction_requirements_v1.json'
    req = read(req_path)
    execution = read(PRE + 'execution_result_20261018_v1.json')
    post = read(PRE + 'execution_result_post_delivery_checks_v1.json')
    protocol = read(PRE + 'protocol_v1.json')
    materials = {row['role']: row['binding'] for row in protocol['materials']}
    roles = ('existing_current17', 'current_coverage', 'quality_requirements', 'protection_strategy', 'protection_real_replay', 'support_plan')
    amp_path = 'logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json'
    paths = [req_path, PRE + 'execution_result_20261018_v1.json', PRE + 'execution_result_post_delivery_checks_v1.json',
             PRE + 'protocol_v1.json', req['parameter_information_manifest_binding']['path'], req['CPU_review_binding']['path'],
             amp_path] + [materials[role]['path'] for role in roles]
    check(all(c.plain(ROOT / path).st_size < 4 << 20 for path in paths), 'Small inputs only; no full maps')
    snapshots = [c.snapshot(path) for path in paths]
    for binding in [req['parameter_information_manifest_binding'], req['CPU_review_binding']] + [materials[r] for r in roles]:
        check(c.snapshot(binding['path'])['binding'] == binding, 'Accepted exact small-input binding')
    check(c.snapshot(req_path)['binding'] == execution['next_CPU_requirements_binding'], 'Accepted CPU scope')
    for row in protocol['protected']:
        c.verify(row)
    m = read(req['parameter_information_manifest_binding']['path'])
    author = read(req['CPU_review_binding']['path'])
    check(execution['status'] == 'PASS_E368_TWO_REAL_RIGHT_VELOCITY_VJPS_AND_FULL_CPU_REVIEW'
          and execution['original_resources_closed'] and post['actual_case_passed']
          and author['all67_full_input_SHAs_verified'], 'Real acquisition and full CPU/resource acceptance')
    check(m['current_gradient_anchor_hash'] == req['current_anchor_hash'] == protocol['temporary_anchor_hash']
          and m['fixed_reference_anchor_hash'] != req['current_anchor_hash'] and m['old48_not_relinearized_or_relabelled'],
          'E346 current anchor distinct from old48')
    metrics = m['current27_metrics']
    H = np.array(m['current19_Gram'])
    W = np.array(m['recovery27_from_current19'])
    J = W @ H @ W.T
    check(H.shape == (19, 19) and W.shape == (27, 19) and len(set(metrics)) == 27
          and np.isfinite(H).all() and np.allclose(H, H.T, rtol=1e-12, atol=1e-10)
          and np.array_equal(W[:19], np.eye(19))
          and np.allclose(J, m['recovered27_Gram'], rtol=1e-12, atol=1e-8), '19 direct rows, eight analytic recoveries')
    prior = read(materials['existing_current17']['path'])
    check(np.allclose(H[:17, :17], prior['current17_Gram'], rtol=1e-12, atol=1e-8)
          and m['current19_maps'][:17] == prior['current17_maps'] and metrics[:17] == prior['current24_metrics'][:17]
          and metrics[19:26] == prior['current24_metrics'][17:24]
          and np.array_equal(W[19:26, :17], prior['recovery24_from_current17'][17:24])
          and np.all(W[19:26, 17:] == 0) and [metrics[i] for i in (17, 18, 26)] == VELOCITY
          and np.array_equal(W[26], [0.] * 17 + [3/59, 56/59]), 'Preserved17 maps/seven identities; exact new velocity support')
    previous = read(materials['current_coverage']['path'])
    rows = {r['metric']: r for r in previous['rows']}
    caps = {r['metric']: r['required_maximum'] for r in read(materials['quality_requirements']['path'])['requirements']}
    support = read(materials['support_plan']['path'])
    amp = read(amp_path)
    check(len(rows) == 173 and set(rows) == set(caps)
          and all(r['original_cap'] == caps[k] and r['current_passed'] == (r['current_value'] <= caps[k])
                  and r['mandatory_actual_acceptance'] for k, r in rows.items())
          and sum(r['current_passed'] for r in rows.values()) == 147, 'All173 original cap predicates unchanged')
    check(amp['metric'] == metrics[0] and amp['actual_amplitude'] > amp['target_amplitude'] and amp['actual_amplitude'] > 0
          and math.isclose(amp['actual_energy'], amp['actual_amplitude'] ** 2, abs_tol=1e-15)
          and amp['actual_native_error'] == rows[metrics[0]]['current_value'], 'Right amplitude local native chain rule')
    factors = np.ones(27)
    factors[0] = 1 / (2 * amp['actual_amplitude'])
    native = J * np.outer(factors, factors)
    norm = np.sqrt(native.diagonal())
    cap = np.array([caps[k] for k in metrics])
    cos = native / np.outer(norm, norm)
    check(np.all(norm > 0) and np.all(cap > 0) and np.isfinite(cos).all()
          and np.max(np.abs(cos)) < 1 + 1e-12, 'Finite native norms and cosines')
    pairs = []
    for i, j in itertools.combinations(range(27), 2):
        value = float(cos[i, j])
        pairs.append(dict(first=metrics[i], second=metrics[j], cosine=value,
                          angle_degrees=math.degrees(math.acos(max(-1., min(1., value)))),
                          first_order_sign='aligned' if value > 0 else 'opposing' if value < 0 else 'orthogonal',
                          second_metric_slope_along_negative_unit_first_gradient=float(-native[j, i] / norm[i]),
                          first_metric_slope_along_negative_unit_second_gradient=float(-native[i, j] / norm[j]), finite_step_guarantee=False))
    velocity_ids = [17, 18, 26]
    focus = [dict(velocity_metric=metrics[i], other_metric=metrics[j], cosine=float(cos[i, j]),
                  other_native_slope_along_negative_unit_velocity_gradient=float(-native[j, i] / norm[i]),
                  velocity_native_slope_along_negative_unit_other_gradient=float(-native[i, j] / norm[j]),
                  other_cap_relative_slope_along_negative_unit_velocity_gradient=float(-native[j, i] / norm[i] / cap[j]),
                  other_current_passed=rows[metrics[j]]['current_passed'], finite_step_guarantee=False)
             for i in velocity_ids for j in range(27) if j not in velocity_ids]
    scaling = [dict(metric=k, current_native_value=rows[k]['current_value'], original_native_cap=float(cap[i]),
                    cap_relative_excess=float((rows[k]['current_value'] - cap[i]) / cap[i]),
                    raw_scalar_gradient_norm=float(math.sqrt(J[i, i])), native_gradient_norm=float(norm[i]),
                    cap_relative_gradient_norm=float(norm[i] / cap[i]),
                    source='energy VJP with local native chain rule' if i == 0 else 'direct native MSE VJP' if i < 19 else 'analytic full-support recovery')
               for i, k in enumerate(metrics)]
    passing = [k for k in metrics if rows[k]['current_passed']]
    check(set(passing) == {'component_mse/face_reconstruction/seam/mouth_jaw', VELOCITY[0]}, 'Both measured passing guards explicitly protected')
    guard_relations = [dict(passing_metric=k, current_native_value=rows[k]['current_value'], original_native_cap=caps[k],
                            native_cap_margin=caps[k] - rows[k]['current_value'],
                            descent_metric=other, cosine=float(cos[metrics.index(k), j]),
                            passing_native_slope_along_negative_unit_descent_gradient=float(-native[metrics.index(k), j] / norm[j]),
                            finite_step_guarantee=False)
                       for k in passing for j, other in enumerate(metrics) if other != k]
    support_cosines = dict(seam_interior=float(cos[17, 18]), full_seam=float(cos[26, 17]), full_interior=float(cos[26, 18]))
    interaction = save('right_velocity_native_interaction_v1.json', dict(
        status='PASS_MEASURED_RIGHT_VELOCITY_NATIVE_INTERACTION', metric_order=metrics, raw_scalar_Gram=J.tolist(),
        native_metric_Gram=native.tolist(), native_cap_relative_Gram=(native / np.outer(cap, cap)).tolist(),
        unit_gradient_cosines=cos.tolist(), all351_pairs=pairs, right_velocity_against_other24=focus,
        passing_guard_relations=guard_relations, right_velocity_support_cosines=support_cosines, all27_native_scaling=scaling,
        most_negative_measured_pair=min(pairs, key=lambda r: r['cosine']), amplitude_energy_to_native_error_factor=float(factors[0]),
        scope='Local infinitesimal relations at fixed E346 in the recorded Euclidean parameter metric. No finite-step guarantee, '
              'left-amplitude derivative, optimizer weights, common descent/correction vector, solve, new point, parameter FD or finite-response bound.'))
    expressions = {r['metric']: r for r in support['recovery_expressions']}
    support_checks = []
    for i in range(19, 27):
        expression = expressions[metrics[i]]
        expected = np.zeros(19)
        for term in expression['terms']:
            expected[metrics.index(term['metric'])] = term['weight']
        error = abs(sum(t['weight'] * rows[t['metric']]['current_value'] for t in expression['terms']) - rows[metrics[i]]['current_value'])
        check(np.array_equal(W[i], expected) and error <= 1e-8 + 1e-12 * abs(rows[metrics[i]]['current_value'])
              and expression['full_original_quality_cap_retained'], 'Each original full-support scalar/gradient identity and cap')
        support_checks.append(dict(metric=metrics[i], terms=expression['terms'], scalar_identity_abs_error=error, not_a_direct_VJP=True))
    support_binding = save('eight_supports_and_velocity_scope_v1.json', dict(
        status='PASS_EIGHT_ORIGINAL_SUPPORT_IDENTITIES', checks=support_checks, new_support_recoveries_this_CPU_analysis=0,
        left_finger_amplitude_derivative_available=False, passing_velocity_seam_retained=True,
        all173_caps_42_intervals_1440_floors_and_upper_mandatory=True,
        lower_motion_derivative_does_not_certify_motion_quality_or_amplitude=True))
    covered = set(metrics)
    failed = {k for k, r in rows.items() if not r['current_passed']}
    updated = []
    for prior_row in previous['rows']:
        row = dict(prior_row)
        row['parameter_gradient_at_E346_available'] = row['metric'] in covered
        row['parameter_derivative_evidence'] = ('current direct VJP, native local chain rule for energy' if row['metric'] in metrics[:19]
                                              else 'current analytic full-support recovery' if row['metric'] in metrics[19:] else 'not acquired at E346')
        row['mandatory_actual_acceptance'] = True
        updated.append(row)
    remaining = [r for r in support['requests'] if r['metric'] not in metrics[:19]]
    missing_failed = sorted(failed - covered)
    check(len(covered & failed) == 25 and len(covered - failed) == 2 and len(remaining) == 1
          and missing_failed == [remaining[0]['metric']] == ['component_mse/gesture_jerk/interior/all'],
          'One failed and145 passing derivative gaps remain')
    conditional = covered | {remaining[0]['metric']}
    extra_recoveries = {r['metric'] for r in support['recovery_expressions'] if all(t['metric'] in conditional for t in r['terms'])} - conditional
    check(len(conditional) == 28 and not extra_recoveries and failed <= conditional, 'Only one prepared request remains; no additional recovery')
    priority = dict(kind='gesture_jerk', group='all', direct_metrics=missing_failed, additional_failed=1,
                    additional_metric_derivatives=missing_failed,
                    max_cap_relative_excess=(rows[missing_failed[0]]['current_value'] - caps[missing_failed[0]]) / caps[missing_failed[0]],
                    not_a_proven_minimum_VJP_count=True)
    coverage = save('current173_coverage_and_remaining1_v1.json', dict(
        status='TWENTY_SEVEN_CURRENT_DERIVATIVES_146_ORIGINAL_GUARDS_UNMEASURED', rows=updated,
        current_anchor_hash=req['current_anchor_hash'], actual_direct_covectors=19, actual_analytic_support_recoveries=8,
        actual_metric_derivative_coverage=27, current_failed_with_derivatives=25, current_passing_with_derivatives=2,
        unmeasured_failed=1, unmeasured_passing=145, missing_failed_metrics=missing_failed,
        remaining_prepared_direct_scalar_requests=remaining, remaining_prepared_direct_scalar_count=1,
        additional_support_recoveries_if_remaining_acquired=[], conditional_all_current_failures_covered=True,
        conditional_total_derivative_coverage=28, conditional_unmeasured_passing=145, remaining_family_priority=[priority],
        all_original173_native_caps_42_intervals_1440_floors_and_upper_mandatory=True,
        unmeasured_metrics_still_use_full_actual_output_acceptance=True, no_pre_execution_no_regression_or_finite_step_guarantee=True,
        new_GPU_authorized=False, new_parameter_VJP_authorized=False, new_correction_solve_authorized=False,
        new_parameter_point_authorized=False, training_authorized=False))
    decimal.getcontext().prec = 60
    D = decimal.Decimal
    hd = [[D(str(v)) for v in row] for row in m['current19_Gram']]
    wd = [[D(str(v)) for v in row] for row in m['recovery27_from_current19']]
    jd = [[sum((wd[i][a] * hd[a][b] * wd[j][b] for a in range(19) for b in range(19)), D(0)) for j in range(27)] for i in range(27)]
    fd = [D(1)] * 27
    fd[0] = D(1) / (2 * D(str(amp['actual_amplitude'])))
    nd = [[jd[i][j] * fd[i] * fd[j] for j in range(27)] for i in range(27)]
    dn = [nd[i][i].sqrt() for i in range(27)]
    angle_errors, slope_errors, scale_errors = [], [], []

    def compare(exact, observed, errors):
        exact = float(exact)
        check(math.isclose(exact, observed, rel_tol=1e-12, abs_tol=1e-11), 'Independent Decimal60 native quantity')
        errors.append(dict(abs_error=abs(exact - observed), relative_error=abs(exact - observed) / max(abs(exact), abs(observed), 1e-300)))

    for pair in pairs:
        i, j = metrics.index(pair['first']), metrics.index(pair['second'])
        angle_errors.append(abs(float(nd[i][j] / (dn[i] * dn[j])) - pair['cosine']))
        compare(-nd[j][i] / dn[i], pair['second_metric_slope_along_negative_unit_first_gradient'], slope_errors)
        compare(-nd[i][j] / dn[j], pair['first_metric_slope_along_negative_unit_second_gradient'], slope_errors)
    for i, k in enumerate(metrics):
        compare(dn[i] / D(str(caps[k])), scaling[i]['cap_relative_gradient_norm'], scale_errors)
    for relation in focus:
        i, j = metrics.index(relation['velocity_metric']), metrics.index(relation['other_metric'])
        check(math.isclose(relation['cosine'], float(nd[i][j] / (dn[i] * dn[j])), rel_tol=1e-12, abs_tol=1e-13)
              and math.isclose(relation['other_native_slope_along_negative_unit_velocity_gradient'], float(-nd[j][i] / dn[i]), rel_tol=1e-12, abs_tol=1e-11), 'Every published focus relation independently checked')
    for relation in guard_relations:
        i, j = metrics.index(relation['passing_metric']), metrics.index(relation['descent_metric'])
        check(math.isclose(relation['passing_native_slope_along_negative_unit_descent_gradient'], float(-nd[i][j] / dn[j]), rel_tol=1e-12, abs_tol=1e-11), 'Every published passing-guard slope independently checked')
    check(max(angle_errors) < 1e-13 and len(pairs) == 351 and len(slope_errors) == 702
          and len(focus) == 72 and len(guard_relations) == 52, '351 angles/702 slopes/27 scales and72focus/52guard relations checked')
    review = save('CPU_independent_review_v1.json', dict(
        status='PASS_E369_DECIMAL351_ANGLES_702_NATIVE_SLOPES_27_CAP_SCALES', precision=60,
        actual_pair_angle_count=351, pair_cosine_max_abs_difference=max(angle_errors), native_directional_slope_count=702,
        native_slope_max_abs_difference=max(r['abs_error'] for r in slope_errors),
        native_slope_max_relative_difference=max(r['relative_error'] for r in slope_errors), cap_relative_gradient_norm_count=27,
        cap_relative_norm_max_abs_difference=max(r['abs_error'] for r in scale_errors),
        cap_relative_norm_max_relative_difference=max(r['relative_error'] for r in scale_errors),
        native_value_absolute_tolerance=1e-11, native_value_relative_tolerance=1e-12,
        all173_original_cap_predicates_checked=True, eight_support_identities_checked=True,
        focus_relation_count=72, passing_guard_relation_count=52, new_parameter_finite_difference_evidence=False,
        no_full_map_reread=True, new_GPU_calls=0, new_model_calls=0, new_updates=0))
    for row in snapshots + protocol['protected']:
        c.verify(row)
    check('torch' not in sys.modules and not any(x in sys.modules for x in ('models', 'trainers', 'datasets')), 'No model/framework import')
    next_ = save('next_CPU_preparation_requirements_v1.json', dict(
        status='CPU_EXECUTOR_PREPARATION_ONLY_LAST_PREPARED_FAILED_DERIVATIVE', current_anchor_hash=req['current_anchor_hash'],
        descriptive_priority=priority, selection_basis='Only remaining request in the fixed original support plan; no global minimality proof.',
        current_actual_derivative_coverage=27,
        next_scope='CPU-only preparation of all-body interior jerk scalar/output-normal checks, one acquisition executor, full-map review dimensions and bounded shared stop budget. No GPU execution, new VJP, correction vector/solve, new point, update or training.',
        new_GPU_authorized=False, new_parameter_VJP_authorized=False, new_parameter_point_authorized=False,
        new_correction_solve_authorized=False, automatic_later_batches=False, training_authorized=False))
    summary = dict(
        status='PASS_E369_CPU_RIGHT_VELOCITY_NATIVE_INTERACTION_ANALYSIS', source_binding=c.snapshot(SOURCE)['binding'],
        input_snapshots=snapshots, interaction_binding=interaction, support_review_binding=support_binding,
        coverage_binding=coverage, independent_CPU_review_binding=review, next_CPU_preparation_requirements_binding=next_,
        CPU_seconds=time.monotonic() - began, current_anchor_hash=req['current_anchor_hash'], right_velocity_support_cosines=support_cosines,
        focus_relation_count=len(focus), focus_opposing_count=sum(r['cosine'] < 0 for r in focus),
        measured_passing_guard_count=2, passing_guard_relation_count=52,
        passing_guard_opposing_count=sum(r['cosine'] < 0 for r in guard_relations),
        most_negative_measured_pair=min(pairs, key=lambda r: r['cosine']), actual_metric_derivative_coverage=27,
        unmeasured_failed_derivatives=1, unmeasured_passed_derivatives=145, remaining_prepared_scalar_count=1,
        additional_analytic_recoveries_if_remaining_acquired=0, next_descriptive_family=priority,
        current_actual_quality_passed=147, current_actual_quality_total=173, quality='LOCAL_REGRESSION_STOP',
        new_GPU_calls=0, new_network_calls=0, new_parameter_VJPs=0, new_parameter_vectors_constructed=0,
        new_parameter_points=0, new_correction_solves=0, new_updates=0, no_full_map_reread=True,
        no_optimizer_weights_selected=True, no_finite_response_bound_created=True, training_authorized=False, paper_files_edited=False)
    binding = save('execution_summary_20261018_v1.json', summary)
    print(json.dumps(dict(status=summary['status'], binding=binding, CPU_seconds=summary['CPU_seconds'],
                          support_cosines=support_cosines, focus_opposing_count=summary['focus_opposing_count'],
                          passing_guard_opposing_count=summary['passing_guard_opposing_count'], next_descriptive_family=priority)), flush=True)


if __name__ == '__main__':
    main()
