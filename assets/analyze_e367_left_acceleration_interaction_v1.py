# -*- coding: utf-8 -*-
"""Analyze accepted E346 left-acceleration geometry using small CPU metadata."""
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

SOURCE = 'assets/analyze_e367_left_acceleration_interaction_v1.py'
NS = 'logs/e367_left_acceleration_interaction_20261018'
OUT = ROOT / NS
PRE = 'logs/e366_left_acceleration_preparation_20261018/'
LEFT = 'component_mse/gesture_acceleration/interior/left_fingers'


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
        c.require(time.monotonic() - began < 30, 'CPU small-matrix budget: 30 seconds')
        c.require(ok, message)

    check(not OUT.exists(), 'Unique CPU analysis')
    OUT.mkdir()
    req_path = PRE + 'next_CPU_left_acceleration_interaction_requirements_v1.json'
    req = read(req_path)
    execution = read(PRE + 'execution_result_20261018_v1.json')
    post = read(PRE + 'execution_result_post_delivery_checks_v1.json')
    protocol = read(PRE + 'protocol_v1.json')
    materials = {row['role']: row['binding'] for row in protocol['materials']}
    roles = ('existing_current16', 'current_coverage', 'quality_requirements',
             'protection_strategy', 'protection_real_replay', 'support_plan')
    amp_path = 'logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json'
    paths = [req_path, PRE + 'execution_result_20261018_v1.json',
             PRE + 'execution_result_post_delivery_checks_v1.json', PRE + 'protocol_v1.json',
             req['parameter_information_manifest_binding']['path'], req['CPU_review_binding']['path'],
             amp_path] + [materials[role]['path'] for role in roles]
    check(all(c.plain(ROOT / path).st_size < 4 << 20 for path in paths), 'Small inputs only; no full maps')
    snapshots = [c.snapshot(path) for path in paths]
    for binding in [req['parameter_information_manifest_binding'], req['CPU_review_binding']] + [materials[r] for r in roles]:
        check(c.snapshot(binding['path'])['binding'] == binding, 'Accepted exact small-input binding')
    check(c.snapshot(req_path)['binding'] == execution['next_CPU_requirements_binding'], 'Accepted next CPU scope')
    for row in protocol['protected']:
        c.verify(row)
    m = read(req['parameter_information_manifest_binding']['path'])
    author = read(req['CPU_review_binding']['path'])
    check(execution['status'] == 'PASS_E366_ONE_REAL_LEFT_ACCELERATION_VJP_AND_FULL_CPU_REVIEW'
          and execution['original_resources_closed'] and post['actual_case_passed']
          and author['all65_full_input_SHAs_verified'], 'Real acquisition and original resource closure accepted')
    check(m['current_gradient_anchor_hash'] == req['current_anchor_hash'] == protocol['temporary_anchor_hash']
          and m['fixed_reference_anchor_hash'] != req['current_anchor_hash']
          and m['old48_not_relinearized_or_relabelled'], 'Current E346 anchor distinct from old48')
    metrics = m['current24_metrics']
    H = np.array(m['current17_Gram'])
    W = np.array(m['recovery24_from_current17'])
    J = W @ H @ W.T
    check(H.shape == (17, 17) and W.shape == (24, 17) and len(set(metrics)) == 24
          and np.isfinite(H).all() and np.allclose(H, H.T, rtol=1e-12, atol=1e-10)
          and np.array_equal(W[:17], np.eye(17)), '17 direct rows, seven analytic recoveries')
    check(np.allclose(J, m['recovered24_Gram'], rtol=1e-12, atol=1e-8), 'Reproduce full-support geometry')
    prior = read(materials['existing_current16']['path'])
    check(np.allclose(H[:16, :16], prior['current16_Gram'], rtol=1e-12, atol=1e-8)
          and m['current17_maps'][:16] == prior['current16_maps']
          and metrics[:16] == prior['current23_metrics'][:16]
          and metrics[17:] == prior['current23_metrics'][16:]
          and np.array_equal(W[17:, :16], prior['recovery23_from_current16'][16:])
          and np.all(W[17:, 16] == 0) and metrics[16] == LEFT,
          'Only one direct acceleration row added; previous geometry and all seven identities preserved')

    previous = read(materials['current_coverage']['path'])
    rows = {r['metric']: r for r in previous['rows']}
    caps = {r['metric']: r['required_maximum'] for r in read(materials['quality_requirements']['path'])['requirements']}
    support = read(materials['support_plan']['path'])
    amp = read(amp_path)
    check(len(rows) == 173 and set(rows) == set(caps)
          and all(r['original_cap'] == caps[k] and r['current_passed'] == (r['current_value'] <= caps[k])
                  and r['mandatory_actual_acceptance'] for k, r in rows.items())
          and sum(r['current_passed'] for r in rows.values()) == 147, 'All173 exact quality predicates retained')
    check(amp['metric'] == metrics[0] and amp['actual_amplitude'] > amp['target_amplitude']
          and amp['actual_amplitude'] > 0 and math.isclose(amp['actual_energy'], amp['actual_amplitude'] ** 2, abs_tol=1e-15)
          and amp['actual_native_error'] == rows[metrics[0]]['current_value'], 'Correct RIGHT amplitude native chain-rule branch')
    factors = np.ones(24)
    factors[0] = 1 / (2 * amp['actual_amplitude'])
    native = J * np.outer(factors, factors)
    norm = np.sqrt(native.diagonal())
    cap = np.array([caps[k] for k in metrics])
    cos = native / np.outer(norm, norm)
    check(np.all(norm > 0) and np.all(cap > 0) and np.isfinite(cos).all()
          and np.max(np.abs(cos)) < 1 + 1e-12, 'Finite native norms and cosines')
    pairs = []
    for i, j in itertools.combinations(range(24), 2):
        value = float(cos[i, j])
        pairs.append(dict(first=metrics[i], second=metrics[j], cosine=value,
                          angle_degrees=math.degrees(math.acos(max(-1., min(1., value)))),
                          first_order_sign='aligned' if value > 0 else 'opposing' if value < 0 else 'orthogonal',
                          second_metric_slope_along_negative_unit_first_gradient=float(-native[j, i] / norm[i]),
                          first_metric_slope_along_negative_unit_second_gradient=float(-native[i, j] / norm[j]),
                          finite_step_guarantee=False))
    index = 16
    focus = [dict(left_acceleration_metric=LEFT, other_metric=k, cosine=float(cos[index, j]),
                  other_native_slope_along_negative_unit_left_acceleration_gradient=float(-native[j, index] / norm[index]),
                  left_acceleration_native_slope_along_negative_unit_other_gradient=float(-native[index, j] / norm[j]),
                  other_cap_relative_slope_along_negative_unit_left_acceleration_gradient=float(-native[j, index] / norm[index] / cap[j]),
                  other_current_passed=rows[k]['current_passed'], finite_step_guarantee=False)
             for j, k in enumerate(metrics) if j != index]
    scaling = [dict(metric=k, current_native_value=rows[k]['current_value'], original_native_cap=float(cap[i]),
                    cap_relative_excess=float((rows[k]['current_value'] - cap[i]) / cap[i]),
                    raw_scalar_gradient_norm=float(math.sqrt(J[i, i])), native_gradient_norm=float(norm[i]),
                    cap_relative_gradient_norm=float(norm[i] / cap[i]),
                    source='energy VJP with local native chain rule' if i == 0 else 'direct native MSE VJP' if i < 17 else 'analytic full-support recovery')
               for i, k in enumerate(metrics)]
    interaction = save('left_acceleration_native_interaction_v1.json', dict(
        status='PASS_MEASURED_LEFT_ACCELERATION_NATIVE_INTERACTION', metric_order=metrics,
        raw_scalar_Gram=J.tolist(), native_metric_Gram=native.tolist(),
        native_cap_relative_Gram=(native / np.outer(cap, cap)).tolist(), unit_gradient_cosines=cos.tolist(),
        all276_pairs=pairs, left_acceleration_against_other23=focus, all24_native_scaling=scaling,
        most_negative_measured_pair=min(pairs, key=lambda r: r['cosine']),
        amplitude_energy_to_native_error_factor=float(factors[0]),
        scope='Local infinitesimal relations at fixed E346 in the recorded Euclidean parameter metric. '
              'No finite-step guarantee, left-amplitude derivative, optimizer weights, common descent or correction vector, '
              'solve, new point, parameter FD or finite-response bound.'))

    expressions = {r['metric']: r for r in support['recovery_expressions']}
    support_checks = []
    for i in range(17, 24):
        expression = expressions[metrics[i]]
        expected = np.zeros(17)
        for term in expression['terms']:
            expected[metrics.index(term['metric'])] = term['weight']
        error = abs(sum(t['weight'] * rows[t['metric']]['current_value'] for t in expression['terms']) - rows[metrics[i]]['current_value'])
        check(np.array_equal(W[i], expected) and W[i, index] == 0
              and error <= 1e-8 + 1e-12 * abs(rows[metrics[i]]['current_value'])
              and expression['full_original_quality_cap_retained'], 'Original support identity, no new acceleration coefficient')
        support_checks.append(dict(metric=metrics[i], terms=expression['terms'], scalar_identity_abs_error=error,
                                   left_acceleration_coefficient=0., not_a_direct_VJP=True))
    support_binding = save('seven_supports_and_left_acceleration_scope_v1.json', dict(
        status='PASS_SEVEN_EXISTING_SUPPORT_IDENTITIES_NO_NEW_RECOVERY', checks=support_checks,
        new_support_recoveries=0, left_finger_amplitude_derivative_available=False,
        all173_caps_42_intervals_1440_floors_and_upper_mandatory=True,
        lower_acceleration_or_jerk_does_not_certify_motion_quality_or_amplitude=True))
    covered = set(metrics)
    updated = []
    for prior_row in previous['rows']:
        row = dict(prior_row)
        row['parameter_gradient_at_E346_available'] = row['metric'] in covered
        row['parameter_derivative_evidence'] = ('current direct VJP, native local chain rule for energy' if row['metric'] in metrics[:17]
                                              else 'current analytic full-support recovery' if row['metric'] in metrics[17:] else 'not acquired at E346')
        row['mandatory_actual_acceptance'] = True
        updated.append(row)
    remaining = [r for r in support['requests'] if r['metric'] not in metrics[:17]]
    failed = {k for k, r in rows.items() if not r['current_passed']}
    missing_failed = sorted(failed - covered)
    check(len(remaining) == 3 and len(covered & failed) == 23 and len(covered - failed) == 1
          and set(missing_failed) == {'component_mse/gesture_jerk/interior/all',
                                     'component_mse/gesture_velocity/interior/right_fingers',
                                     'component_mse/gesture_velocity/full/right_fingers'}, 'Three explicit failed and146 passing derivative gaps')

    def closure(keys):
        found = set(keys)
        while True:
            fresh = {r['metric'] for r in support['recovery_expressions']
                     if all(t['metric'] in found for t in r['terms'])} - found
            if not fresh:
                return found
            found |= fresh

    complete = closure(covered | {r['metric'] for r in remaining})
    recoveries = complete - covered - {r['metric'] for r in remaining}
    check(len(complete) == 28 and recoveries == {'component_mse/gesture_velocity/full/right_fingers'}
          and failed <= complete, 'Three prospective requests plus one recovery remain conditional')
    families = {}
    for r in remaining:
        _, kind, _, group = r['metric'].split('/')
        families.setdefault((kind, group), []).append(r['metric'])
    ranking = []
    for (kind, group), direct in families.items():
        new = closure(covered | set(direct)) - covered
        ranking.append(dict(kind=kind, group=group, direct_metrics=direct,
                            additional_failed=sum(k in failed for k in new), additional_metric_derivatives=sorted(new),
                            max_cap_relative_excess=max((rows[k]['current_value'] - caps[k]) / caps[k] for k in new),
                            not_a_proven_minimum_VJP_count=True))
    ranking.sort(key=lambda r: (-r['max_cap_relative_excess'], r['kind'], r['group']))
    coverage = save('current173_coverage_and_remaining3_v1.json', dict(
        status='TWENTY_FOUR_CURRENT_DERIVATIVES_149_ORIGINAL_GUARDS_UNMEASURED', rows=updated,
        current_anchor_hash=req['current_anchor_hash'], actual_direct_covectors=17,
        actual_analytic_support_recoveries=7, actual_metric_derivative_coverage=24,
        current_failed_with_derivatives=23, current_passing_with_derivatives=1,
        unmeasured_failed=3, unmeasured_passing=146, missing_failed_metrics=missing_failed,
        remaining_prepared_direct_scalar_requests=remaining, remaining_prepared_direct_scalar_count=3,
        additional_support_recoveries_if_all3_acquired=sorted(recoveries), conditional_all_current_failures_covered=True,
        conditional_total_derivative_coverage=28, conditional_unmeasured_passing=145, remaining_family_priority=ranking,
        all_original173_native_caps_42_intervals_1440_floors_and_upper_mandatory=True,
        unmeasured_metrics_still_use_full_actual_output_acceptance=True, no_pre_execution_no_regression_or_finite_step_guarantee=True,
        new_GPU_authorized=False, new_parameter_VJP_authorized=False, new_correction_solve_authorized=False,
        new_parameter_point_authorized=False, training_authorized=False))

    decimal.getcontext().prec = 60
    D = decimal.Decimal
    hd = [[D(str(v)) for v in row] for row in m['current17_Gram']]
    wd = [[D(str(v)) for v in row] for row in m['recovery24_from_current17']]
    jd = [[sum((wd[i][a] * hd[a][b] * wd[j][b] for a in range(17) for b in range(17)), D(0))
           for j in range(24)] for i in range(24)]
    fd = [D(1)] * 24
    fd[0] = D(1) / (2 * D(str(amp['actual_amplitude'])))
    nd = [[jd[i][j] * fd[i] * fd[j] for j in range(24)] for i in range(24)]
    dn = [nd[i][i].sqrt() for i in range(24)]
    angle_errors, slope_errors, scale_errors = [], [], []

    def compare(exact, observed, errors):
        exact = float(exact)
        check(math.isclose(exact, observed, rel_tol=1e-12, abs_tol=1e-11), 'Independent Decimal60 native quantity')
        errors.append(dict(abs_error=abs(exact - observed),
                           relative_error=abs(exact - observed) / max(abs(exact), abs(observed), 1e-300)))

    for pair in pairs:
        i, j = metrics.index(pair['first']), metrics.index(pair['second'])
        angle_errors.append(abs(float(nd[i][j] / (dn[i] * dn[j])) - pair['cosine']))
        compare(-nd[j][i] / dn[i], pair['second_metric_slope_along_negative_unit_first_gradient'], slope_errors)
        compare(-nd[i][j] / dn[j], pair['first_metric_slope_along_negative_unit_second_gradient'], slope_errors)
    for i, k in enumerate(metrics):
        compare(dn[i] / D(str(caps[k])), scaling[i]['cap_relative_gradient_norm'], scale_errors)
    check(max(angle_errors) < 1e-13 and len(pairs) == 276 and len(slope_errors) == 552,
          '276 pair cosines,552 native slopes and24 scales independently reconstructed')
    review = save('CPU_independent_review_v1.json', dict(
        status='PASS_E367_DECIMAL276_ANGLES_552_NATIVE_SLOPES_24_CAP_SCALES', precision=60,
        actual_pair_angle_count=276, pair_cosine_max_abs_difference=max(angle_errors),
        native_directional_slope_count=552, native_slope_max_abs_difference=max(r['abs_error'] for r in slope_errors),
        native_slope_max_relative_difference=max(r['relative_error'] for r in slope_errors),
        cap_relative_gradient_norm_count=24, cap_relative_norm_max_abs_difference=max(r['abs_error'] for r in scale_errors),
        cap_relative_norm_max_relative_difference=max(r['relative_error'] for r in scale_errors),
        native_value_absolute_tolerance=1e-11, native_value_relative_tolerance=1e-12,
        all173_original_cap_predicates_checked=True, seven_support_identities_checked=True,
        new_parameter_finite_difference_evidence=False, no_full_map_reread=True,
        new_GPU_calls=0, new_model_calls=0, new_updates=0))
    for row in snapshots + protocol['protected']:
        c.verify(row)
    check('torch' not in sys.modules and not any(x in sys.modules for x in ('models', 'trainers', 'datasets')),
          'No model/framework import')
    next_ = save('next_CPU_preparation_requirements_v1.json', dict(
        status='CPU_EXECUTOR_PREPARATION_ONLY_NEXT_UNMEASURED_FAMILY', current_anchor_hash=req['current_anchor_hash'],
        descriptive_priority=ranking[0], selection_basis='Largest original-cap relative excess among remaining prepared families; not optimal acquisition or optimizer weights.',
        current_actual_derivative_coverage=24,
        next_scope='CPU-only preparation of the named family scalar and output-normal checks, acquisition executor, full-map review dimensions and prospective bounded shared stop budget. No GPU execution, new VJP, correction solve/vector, new point, update or training during preparation.',
        new_GPU_authorized=False, new_parameter_VJP_authorized=False, new_parameter_point_authorized=False,
        new_correction_solve_authorized=False, automatic_later_batches=False, training_authorized=False))
    summary = dict(
        status='PASS_E367_CPU_LEFT_ACCELERATION_NATIVE_INTERACTION_ANALYSIS', source_binding=c.snapshot(SOURCE)['binding'],
        input_snapshots=snapshots, interaction_binding=interaction, support_review_binding=support_binding,
        coverage_binding=coverage, independent_CPU_review_binding=review, next_CPU_preparation_requirements_binding=next_,
        CPU_seconds=time.monotonic() - began, current_anchor_hash=req['current_anchor_hash'],
        focus_relation_count=len(focus), focus_opposing_count=sum(r['cosine'] < 0 for r in focus),
        most_negative_measured_pair=min(pairs, key=lambda r: r['cosine']), actual_metric_derivative_coverage=24,
        unmeasured_failed_derivatives=3, unmeasured_passed_derivatives=146, remaining_prepared_scalar_count=3,
        additional_analytic_recoveries_if_all3_acquired=1, next_descriptive_family=ranking[0],
        current_actual_quality_passed=147, current_actual_quality_total=173, quality='LOCAL_REGRESSION_STOP',
        new_GPU_calls=0, new_network_calls=0, new_parameter_VJPs=0, new_parameter_vectors_constructed=0,
        new_parameter_points=0, new_correction_solves=0, new_updates=0, no_full_map_reread=True,
        no_optimizer_weights_selected=True, no_finite_response_bound_created=True, training_authorized=False,
        paper_files_edited=False)
    binding = save('execution_summary_20261018_v1.json', summary)
    print(json.dumps(dict(status=summary['status'], binding=binding, CPU_seconds=summary['CPU_seconds'],
                          focus=focus, next_descriptive_family=ranking[0])), flush=True)


if __name__ == '__main__':
    main()
