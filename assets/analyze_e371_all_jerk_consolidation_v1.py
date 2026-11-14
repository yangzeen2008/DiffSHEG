# -*- coding: utf-8 -*-
"""Consolidate current failure derivatives and mandatory finite acceptance guards."""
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

SOURCE = 'assets/analyze_e371_all_jerk_consolidation_v1.py'
NS = 'logs/e371_all_jerk_consolidation_20261018'
OUT = ROOT / NS
PRE = 'logs/e370_all_jerk_preparation_20261018/'
JERK = 'component_mse/gesture_jerk/interior/all'
PASSING = {'component_mse/face_reconstruction/seam/mouth_jaw', 'component_mse/gesture_velocity/seam/right_fingers'}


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

    check(not OUT.exists(), 'Unique CPU consolidation')
    OUT.mkdir()
    req_path = PRE + 'next_CPU_all_jerk_interaction_requirements_v1.json'
    req = read(req_path)
    execution = read(PRE + 'execution_result_20261018_v1.json')
    post = read(PRE + 'execution_result_post_delivery_checks_v1.json')
    protocol = read(PRE + 'protocol_v1.json')
    materials = {r['role']: r['binding'] for r in protocol['materials']}
    roles = ('existing_current19', 'current_coverage', 'quality_requirements', 'support_plan',
             'protection_strategy', 'protection_real_replay', 'guard_coverage', 'full_floors', 'native_intervals')
    amp_path = 'logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json'
    paths = [req_path, PRE + 'execution_result_20261018_v1.json', PRE + 'execution_result_post_delivery_checks_v1.json',
             PRE + 'protocol_v1.json', req['parameter_information_manifest_binding']['path'], req['CPU_review_binding']['path'],
             amp_path] + [materials[r]['path'] for r in roles]
    check(all(c.plain(ROOT / path).st_size < 4 << 20 for path in paths), 'Small metadata inputs only; no full maps')
    snapshots = [c.snapshot(path) for path in paths]
    for binding in [req['parameter_information_manifest_binding'], req['CPU_review_binding']] + [materials[r] for r in roles]:
        check(c.snapshot(binding['path'])['binding'] == binding, 'Exact accepted input binding')
    check(c.snapshot(req_path)['binding'] == execution['next_CPU_requirements_binding'], 'Accepted CPU scope')
    for row in protocol['protected']:
        c.verify(row)
    m = read(req['parameter_information_manifest_binding']['path'])
    author = read(req['CPU_review_binding']['path'])
    check(execution['status'] == 'PASS_E370_ONE_REAL_ALL_JERK_VJP_AND_FULL_CPU_REVIEW'
          and execution['original_resources_closed'] and post['actual_case_passed']
          and author['all68_full_input_SHAs_verified'], 'Real acquisition, original resource closure and full CPU acceptance')
    check(m['current_gradient_anchor_hash'] == req['current_anchor_hash'] == protocol['temporary_anchor_hash']
          and m['fixed_reference_anchor_hash'] != req['current_anchor_hash'] and m['old48_not_relinearized_or_relabelled'],
          'E346 anchor distinct from the old48 reference directions')
    metrics = m['current28_metrics']
    H, W = np.array(m['current20_Gram']), np.array(m['recovery28_from_current20'])
    J = W @ H @ W.T
    check(H.shape == (20, 20) and W.shape == (28, 20) and len(set(metrics)) == 28
          and np.isfinite(H).all() and np.allclose(H, H.T, rtol=1e-12, atol=1e-10)
          and np.array_equal(W[:20], np.eye(20)) and np.allclose(J, m['recovered28_Gram'], rtol=1e-12, atol=1e-8),
          '20 direct covectors and eight analytic recoveries')
    prior = read(materials['existing_current19']['path'])
    check(np.allclose(H[:19, :19], prior['current19_Gram'], rtol=1e-12, atol=1e-8)
          and m['current20_maps'][:19] == prior['current19_maps'] and metrics[:19] == prior['current27_metrics'][:19]
          and metrics[20:] == prior['current27_metrics'][19:] and metrics[19] == JERK
          and np.array_equal(W[20:, :19], prior['recovery27_from_current19'][19:]) and np.all(W[20:, 19] == 0),
          'Only all-body jerk added; all19 previous maps and eight support rows preserved')
    previous = read(materials['current_coverage']['path'])
    rows = {r['metric']: r for r in previous['rows']}
    caps = {r['metric']: r['required_maximum'] for r in read(materials['quality_requirements']['path'])['requirements']}
    support = read(materials['support_plan']['path'])
    amp = read(amp_path)
    check(len(rows) == 173 and set(rows) == set(caps)
          and all(r['original_cap'] == caps[k] and r['current_passed'] == (r['current_value'] <= caps[k])
                  and r['mandatory_actual_acceptance'] for k, r in rows.items())
          and sum(r['current_passed'] for r in rows.values()) == 147, 'All173 exact original native cap predicates retained')
    check(amp['metric'] == metrics[0] and amp['actual_amplitude'] > amp['target_amplitude'] and amp['actual_amplitude'] > 0
          and math.isclose(amp['actual_energy'], amp['actual_amplitude'] ** 2, abs_tol=1e-15)
          and amp['actual_native_error'] == rows[metrics[0]]['current_value'], 'Correct RIGHT amplitude local native chain rule')
    factors = np.ones(28)
    factors[0] = 1 / (2 * amp['actual_amplitude'])
    native = J * np.outer(factors, factors)
    norm = np.sqrt(native.diagonal())
    cap = np.array([caps[k] for k in metrics])
    cos = native / np.outer(norm, norm)
    check(np.all(norm > 0) and np.all(cap > 0) and np.isfinite(cos).all() and np.max(np.abs(cos)) < 1 + 1e-12,
          'Finite native norms and cosines')
    pairs = []
    for i, j in itertools.combinations(range(28), 2):
        value = float(cos[i, j])
        pairs.append(dict(first=metrics[i], second=metrics[j], cosine=value,
                          angle_degrees=math.degrees(math.acos(max(-1., min(1., value)))),
                          first_order_sign='aligned' if value > 0 else 'opposing' if value < 0 else 'orthogonal',
                          second_metric_slope_along_negative_unit_first_gradient=float(-native[j, i] / norm[i]),
                          first_metric_slope_along_negative_unit_second_gradient=float(-native[i, j] / norm[j]), finite_step_guarantee=False))
    focus = [dict(all_jerk_metric=JERK, other_metric=k, cosine=float(cos[19, j]),
                  other_native_slope_along_negative_unit_all_jerk_gradient=float(-native[j, 19] / norm[19]),
                  all_jerk_native_slope_along_negative_unit_other_gradient=float(-native[19, j] / norm[j]),
                  other_cap_relative_slope_along_negative_unit_all_jerk_gradient=float(-native[j, 19] / norm[19] / cap[j]),
                  other_current_passed=rows[k]['current_passed'], finite_step_guarantee=False)
             for j, k in enumerate(metrics) if j != 19]
    scaling = [dict(metric=k, current_native_value=rows[k]['current_value'], original_native_cap=float(cap[i]),
                    cap_relative_excess=float((rows[k]['current_value'] - cap[i]) / cap[i]),
                    raw_scalar_gradient_norm=float(math.sqrt(J[i, i])), native_gradient_norm=float(norm[i]),
                    cap_relative_gradient_norm=float(norm[i] / cap[i]),
                    source='energy VJP converted by local native chain rule' if i == 0 else 'direct native MSE VJP' if i < 20 else 'analytic full-support recovery')
               for i, k in enumerate(metrics)]
    covered = set(metrics)
    failed = {k for k, r in rows.items() if not r['current_passed']}
    check(len(failed) == 26 and failed <= covered and covered - failed == PASSING, 'All26 failures and exactly two passing guards have derivatives')
    guards = [dict(passing_metric=k, descent_metric=other, cosine=float(cos[metrics.index(k), j]),
                   native_cap_margin=caps[k] - rows[k]['current_value'],
                   passing_native_slope_along_negative_unit_descent_gradient=float(-native[metrics.index(k), j] / norm[j]),
                   finite_step_guarantee=False)
              for k in sorted(PASSING) for j, other in enumerate(metrics) if other != k]
    failed_pairs = [r for r in pairs if r['first'] in failed and r['second'] in failed]
    interaction = save('all_jerk_and_failure_native_interaction_v1.json', dict(
        status='PASS_MEASURED_ALL_JERK_AND_ALL26_FAILURE_INTERACTIONS', metric_order=metrics,
        raw_scalar_Gram=J.tolist(), native_metric_Gram=native.tolist(), native_cap_relative_Gram=(native / np.outer(cap, cap)).tolist(),
        unit_gradient_cosines=cos.tolist(), all378_pairs=pairs, all_jerk_against_other27=focus, all28_native_scaling=scaling,
        passing_guard_relations=guards, failed_pair_count=len(failed_pairs), failed_opposing_pair_count=sum(r['cosine'] < 0 for r in failed_pairs),
        most_negative_measured_pair=min(pairs, key=lambda r: r['cosine']), amplitude_energy_to_native_error_factor=float(factors[0]),
        scope='Only local infinitesimal relations at fixed E346 in the recorded Euclidean parameter metric. Opposing pairs do not prove infeasibility of a combined direction. '
              'No optimizer weights, common descent/correction vector, solve, new point, parameter FD, finite-step guarantee or finite-response bound. No left-amplitude derivative inferred.'))
    expressions = {r['metric']: r for r in support['recovery_expressions']}
    support_checks = []
    for i in range(20, 28):
        expression = expressions[metrics[i]]
        expected = np.zeros(20)
        for term in expression['terms']:
            expected[metrics.index(term['metric'])] = term['weight']
        error = abs(sum(t['weight'] * rows[t['metric']]['current_value'] for t in expression['terms']) - rows[metrics[i]]['current_value'])
        check(np.array_equal(W[i], expected) and W[i, 19] == 0
              and error <= 1e-8 + 1e-12 * abs(rows[metrics[i]]['current_value'])
              and expression['full_original_quality_cap_retained'], 'Eight original support expressions, zero added jerk coefficients')
        support_checks.append(dict(metric=metrics[i], terms=expression['terms'], scalar_identity_abs_error=error,
                                   new_all_jerk_coefficient=0., not_a_direct_VJP=True))
    support_binding = save('eight_preserved_supports_v1.json', dict(status='PASS_EIGHT_ORIGINAL_SUPPORT_IDENTITIES_NO_NEW_RECOVERY', checks=support_checks,
                           new_support_recoveries=0, left_finger_amplitude_derivative_available=False))
    remaining = [r for r in support['requests'] if r['metric'] not in metrics[:20]]
    unmeasured_passing = sorted({k for k, r in rows.items() if r['current_passed']} - covered)
    check(not remaining and len(unmeasured_passing) == 145 and not (failed - covered), 'Fixed acquisition plan complete;145 passing derivative gaps remain')
    updated = []
    for prior_row in previous['rows']:
        row = dict(prior_row)
        row['parameter_gradient_at_E346_available'] = row['metric'] in covered
        row['parameter_derivative_evidence'] = ('current direct VJP, native local chain rule for energy' if row['metric'] in metrics[:20]
                                              else 'current analytic full-support recovery' if row['metric'] in metrics[20:] else 'not acquired at E346')
        row['mandatory_actual_acceptance'] = True
        updated.append(row)
    coverage = save('current173_coverage_completed_failed_derivatives_v1.json', dict(
        status='ALL26_FAILED_DERIVATIVES_AVAILABLE_145_PASSING_DERIVATIVES_UNMEASURED', rows=updated,
        current_anchor_hash=req['current_anchor_hash'], actual_direct_covectors=20, actual_analytic_support_recoveries=8,
        actual_metric_derivative_coverage=28, current_failed_with_derivatives=26, current_passing_with_derivatives=2,
        unmeasured_failed=0, unmeasured_passing=145, missing_failed_metrics=[], unmeasured_passing_metrics=unmeasured_passing,
        remaining_prepared_direct_scalar_requests=[], remaining_prepared_direct_scalar_count=0,
        current_failed_metric_count=26, current_passed_metric_count=147, all173_quality_metrics_passed=False,
        all_original173_native_caps_42_intervals_1440_floors_and_upper_mandatory=True,
        unmeasured_metrics_still_use_full_actual_output_acceptance=True, no_finite_step_guarantee=True,
        automatic_all_passing_derivative_acquisition_required=False, new_GPU_authorized=False,
        new_parameter_VJP_authorized=False, new_correction_solve_authorized=False, new_parameter_point_authorized=False, training_authorized=False))

    strategy = read(materials['protection_strategy']['path'])
    replay = read(materials['protection_real_replay']['path'])
    floors = read(materials['full_floors']['path'])
    intervals = read(materials['native_intervals']['path'])
    guard_source = read(materials['guard_coverage']['path'])
    check(floors['total_lower_floor_obligations'] == len(floors['all_lower_floor_records']) == 1440
          and floors['existing_other_lower_floors_still_required'] and len(intervals['intervals']) == 42
          and guard_source['original_metric_count'] == 173 and guard_source['all1440_floors_and_existential_upper_remain_mandatory']
          and replay['status'] == 'PASS_THREE_REAL_OUTPUTS_REJECTED_BY_COMPLETE_UNCHANGED_GUARDS'
          and len(replay['cases']) == 3 and not any(r['decision']['full_local_gate_accepted'] for r in replay['cases'])
          and not replay['passed_real_full_gate_case_available'] and strategy['local_gate_pass_is_not_training_or_holdout_admission'],
          'Unchanged173/42/1440/upper obligations and existing real rejection evidence retained')
    failed_table = []
    for k in sorted(failed, key=lambda x: (-(rows[x]['current_value'] - caps[x]) / caps[x], x)):
        neighbors = [r for r in pairs if k in (r['first'], r['second']) and r['cosine'] < 0]
        failed_table.append(dict(metric=k, native_value=rows[k]['current_value'], native_cap=caps[k],
                                 cap_relative_excess=(rows[k]['current_value'] - caps[k]) / caps[k],
                                 derivative_source='direct covector with native energy chain rule where needed' if k in metrics[:20] else 'analytic full-support recovery',
                                 measured_opposing_neighbors=[r['second'] if r['first'] == k else r['first'] for r in neighbors]))
    protection = save('consolidated_failure_and_passing_protection_v1.json', dict(
        status='CPU_CONSOLIDATED_DERIVATIVES_COMPLETE_FOR_FAILURES_ACTUAL_GATES_STILL_MANDATORY',
        current_anchor_hash=req['current_anchor_hash'], failed_metrics=failed_table, measured_passing_metrics=sorted(PASSING),
        unmeasured_passing_metrics=unmeasured_passing, all147_currently_passing_metrics_remain_mandatory=True,
        scalar_metric_acceptance_count=173, native_activity_interval_acceptance_count=42, lower_floor_acceptance_count=1440,
        other_original_lower_floors_remain_mandatory=True, existential_upper_still_required=True,
        required_minimum_upper=floors['required_minimum_upper'], required_raw_floor=floors['required_raw_floor'],
        current_quality_passed=147, current_quality_total=173, current_quality_failed=26,
        gate_rule='Every actual candidate must satisfy all original173 strict dual-reference native caps,42 native activity conditions,1440 physical floors, other existing floors and the existential upper. Derivative coverage never waives a gate.',
        passing_rule='Check every currently passing metric at every actual point; record every numerical worsening even below a cap. Any new threshold failure prevents acceptance.',
        uncertainty_rule='Local derivative predictions and pair conflicts neither guarantee finite-step safety nor prove a combined direction infeasible. No finite response bound has been established.',
        missing_derivative_rule='145 passing metrics retain actual-output rejection. Do not acquire all their derivatives merely to enable rejection; new acquisition requires a specific justified scope.',
        prospective_one_point_rule=strategy['prospective_one_point_policy'], successful_full_gate_case_available=False,
        original_rejection_replay_binding=materials['protection_real_replay'], new_replay_executed=False,
        new_GPU_authorized=False, new_parameter_VJP_authorized=False, new_correction_solve_authorized=False,
        new_parameter_point_authorized=False, training_authorized=False))

    decimal.getcontext().prec = 60
    D = decimal.Decimal
    hd = [[D(str(v)) for v in row] for row in m['current20_Gram']]
    wd = [[D(str(v)) for v in row] for row in m['recovery28_from_current20']]
    jd = [[sum((wd[i][a] * hd[a][b] * wd[j][b] for a in range(20) for b in range(20)), D(0)) for j in range(28)] for i in range(28)]
    fd = [D(1)] * 28
    fd[0] = D(1) / (2 * D(str(amp['actual_amplitude'])))
    nd = [[jd[i][j] * fd[i] * fd[j] for j in range(28)] for i in range(28)]
    dn = [nd[i][i].sqrt() for i in range(28)]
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
    for r in focus:
        j = metrics.index(r['other_metric'])
        check(math.isclose(r['cosine'], float(nd[19][j] / (dn[19] * dn[j])), rel_tol=1e-12, abs_tol=1e-13)
              and math.isclose(r['other_native_slope_along_negative_unit_all_jerk_gradient'], float(-nd[j][19] / dn[19]), rel_tol=1e-12, abs_tol=1e-11), 'Every new jerk relation independently checked')
    for r in guards:
        i, j = metrics.index(r['passing_metric']), metrics.index(r['descent_metric'])
        check(math.isclose(r['passing_native_slope_along_negative_unit_descent_gradient'], float(-nd[i][j] / dn[j]), rel_tol=1e-12, abs_tol=1e-11), 'Every published passing-guard slope independently checked')
    check(max(angle_errors) < 1e-13 and len(pairs) == 378 and len(slope_errors) == 756
          and len(focus) == 27 and len(guards) == 54 and len(failed_pairs) == 325, 'Complete378-pair/756-slope/28-scale reconstruction')
    review = save('CPU_independent_review_v1.json', dict(
        status='PASS_E371_DECIMAL378_ANGLES_756_NATIVE_SLOPES_28_CAP_SCALES', precision=60, actual_pair_angle_count=378,
        pair_cosine_max_abs_difference=max(angle_errors), native_directional_slope_count=756,
        native_slope_max_abs_difference=max(r['abs_error'] for r in slope_errors), native_slope_max_relative_difference=max(r['relative_error'] for r in slope_errors),
        cap_relative_gradient_norm_count=28, cap_relative_norm_max_abs_difference=max(r['abs_error'] for r in scale_errors),
        cap_relative_norm_max_relative_difference=max(r['relative_error'] for r in scale_errors),
        native_value_absolute_tolerance=1e-11, native_value_relative_tolerance=1e-12,
        all173_original_cap_predicates_checked=True, eight_support_identities_checked=True,
        focus_relation_count=27, passing_guard_relation_count=54, failed_pair_count=325,
        no_full_map_reread=True, new_GPU_calls=0, new_model_calls=0, new_updates=0))
    for row in snapshots + protocol['protected']:
        c.verify(row)
    check('torch' not in sys.modules and not any(x in sys.modules for x in ('models', 'trainers', 'datasets')), 'No model/framework import')
    next_ = save('next_CPU_correction_contract_requirements_v1.json', dict(
        status='CPU_CORRECTION_PROPOSAL_CONTRACT_PREPARATION_ONLY_NO_SOLVE_OR_POINT', current_anchor_hash=req['current_anchor_hash'],
        parameter_information_manifest_binding=req['parameter_information_manifest_binding'], protection_binding=protection,
        current_actual_derivative_coverage=28, all26_failures_have_current_derivatives=True, unmeasured_passing_derivatives=145,
        next_scope='CPU-only prepare one concrete correction proposal contract: fix parameter coordinates, native chain rules/scales,26 failed targets, two measured passing guards, remaining actual-output guards, feasible/infeasible reporting, unique-vector provenance, bounded actual validation and stop rules. No optimizer weights selected, solve, combination/correction vector, full-map reread, GPU, new VJP, new point, update or training during contract preparation.',
        requires_automatic_all_passing_derivative_acquisition=False, new_GPU_authorized=False, new_parameter_VJP_authorized=False,
        new_correction_solve_authorized=False, new_parameter_point_authorized=False, automatic_later_batches=False, training_authorized=False))
    summary = dict(
        status='PASS_E371_CPU_ALL_JERK_AND_FAILED_DERIVATIVE_CONSOLIDATION', source_binding=c.snapshot(SOURCE)['binding'],
        input_snapshots=snapshots, interaction_binding=interaction, support_review_binding=support_binding, coverage_binding=coverage,
        protection_binding=protection, independent_CPU_review_binding=review, next_CPU_requirements_binding=next_,
        CPU_seconds=time.monotonic() - began, current_anchor_hash=req['current_anchor_hash'], focus_relation_count=len(focus),
        focus_opposing_count=sum(r['cosine'] < 0 for r in focus), passing_guard_relation_count=54,
        passing_guard_opposing_count=sum(r['cosine'] < 0 for r in guards), failed_pair_count=325,
        failed_opposing_pair_count=sum(r['cosine'] < 0 for r in failed_pairs), most_negative_measured_pair=min(pairs, key=lambda r: r['cosine']),
        actual_metric_derivative_coverage=28, current_failed_with_derivatives=26, current_passing_with_derivatives=2,
        unmeasured_failed_derivatives=0, unmeasured_passing_derivatives=145, remaining_prepared_scalar_count=0,
        current_actual_quality_passed=147, current_actual_quality_total=173, quality='LOCAL_REGRESSION_STOP',
        new_GPU_calls=0, new_network_calls=0, new_parameter_VJPs=0, new_parameter_vectors_constructed=0,
        new_parameter_points=0, new_correction_solves=0, new_updates=0, no_full_map_reread=True, no_optimizer_weights_selected=True,
        no_finite_response_bound_created=True, training_authorized=False, paper_files_edited=False)
    binding = save('execution_summary_20261018_v1.json', summary)
    print(json.dumps(dict(status=summary['status'], binding=binding, CPU_seconds=summary['CPU_seconds'],
                          focus=focus, failed_opposing_pair_count=summary['failed_opposing_pair_count'],
                          passing_guard_opposing_count=summary['passing_guard_opposing_count'])), flush=True)


if __name__ == '__main__':
    main()
