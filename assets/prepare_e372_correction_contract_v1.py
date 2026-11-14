# -*- coding: utf-8 -*-
"""Compile one native-constraint correction problem; never run a solver or model."""
from pathlib import Path
import ast
import decimal
import json
import math
import os
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/prepare_e372_correction_contract_v1.py'
NS = 'logs/e372_correction_contract_20261018'
OUT = ROOT / NS
PRE = 'logs/e371_all_jerk_consolidation_20261018/'
GPU = 'logs/e370_all_jerk_preparation_20261018/'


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
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np

    def check(ok, message):
        c.require(time.monotonic() - began < 30, 'CPU30sec contract preparation budget')
        c.require(ok, message)

    check(not OUT.exists(), 'Unique CPU contract, no correction solve')
    OUT.mkdir()
    request_path = PRE + 'next_CPU_correction_contract_requirements_v1.json'
    request, summary, delivered = read(request_path), read(PRE + 'execution_summary_20261018_v1.json'), read(PRE + 'post_delivery_checks_v1.json')
    protocol = read(GPU + 'protocol_v1.json')
    plan, gpu_post = read(GPU + 'CPU_review_plan_v1.json'), read(GPU + 'execution_result_post_delivery_checks_v1.json')
    materials = {r['role']: r['binding'] for r in protocol['materials']}
    manifest_path = request['parameter_information_manifest_binding']['path']
    m = read(manifest_path)
    coverage = read(summary['coverage_binding']['path'])
    protection = read(request['protection_binding']['path'])
    roles = ('quality_requirements', 'native_intervals', 'full_floors', 'checkpoint', 'anchor_delta', 'anchor_raw')
    small_roles = roles[:3]
    gate_sources = ['assets/fixed_point_gate_e342_v1.py', 'assets/signed_response_review_e346_v1.py',
                    'assets/experimental_rollout_pair_quality_v1.py', 'utils/rollout_objectives.py']
    amp_path = 'logs/e347_remaining26_attribution_20261018_r2/right_finger0_10_actual_band_crossing_v1.json'
    paths = [request_path, PRE + 'execution_summary_20261018_v1.json', PRE + 'post_delivery_checks_v1.json',
             summary['coverage_binding']['path'], request['protection_binding']['path'], summary['interaction_binding']['path'],
             summary['independent_CPU_review_binding']['path'], manifest_path, GPU + 'protocol_v1.json',
             GPU + 'CPU_review_plan_v1.json', GPU + 'execution_result_post_delivery_checks_v1.json', amp_path] + [materials[k]['path'] for k in small_roles] + gate_sources
    check(all(c.plain(ROOT / path).st_size < 4 << 20 for path in paths), 'Bound small inputs; no map read')
    snapshots = [c.snapshot(path) for path in paths]
    check(c.snapshot(request_path)['binding'] == summary['next_CPU_requirements_binding']
          and c.snapshot(manifest_path)['binding'] == request['parameter_information_manifest_binding']
          and c.snapshot(request['protection_binding']['path'])['binding'] == request['protection_binding']
          and delivered['status'] == 'PASS_E371_CPU_FAILURE_DERIVATIVE_CONSOLIDATION_DELIVERED'
          and gpu_post['actual_case_passed'] and request['new_correction_solve_authorized'] is False,
          'Delivered current inputs and CPU preparation-only scope')
    for binding in [summary[k] for k in ('coverage_binding', 'interaction_binding', 'independent_CPU_review_binding')] + [materials[k] for k in small_roles]:
        check(c.snapshot(binding['path'])['binding'] == binding, 'Exact accepted small input')
    for row in protocol['sources'] + protocol['protected']:
        c.verify(row)
    check(m['current_gradient_anchor_hash'] == request['current_anchor_hash'] == protocol['temporary_anchor_hash']
          and m['fixed_reference_anchor_hash'] != request['current_anchor_hash'] and m['old48_not_relinearized_or_relabelled'], 'Unchanged E346 anchor; old48 excluded from current gradients')
    layout = m['named_layout']
    offset = 0
    for row in layout:
        check(row['offset'] == offset and row['count'] == math.prod(row['shape']), 'Original contiguous named coordinate layout')
        offset += row['count']
    check(len(layout) == 552 and offset == 156042224 and len(m['current20_maps']) == 20, 'Complete552-tensor/156042224-coordinate parameter representation')
    identities = {r['binding']['path']: r for r in plan['existing_current19_files']}
    for r in gpu_post['new_map_metadata']:
        identities[r['binding']['path']] = dict(binding=r['binding'], identity=r['identity_observed_after_full_CPU_review'])
    map_inputs = []
    for row in m['current20_maps']:
        item = identities[row['binding']['path']]
        check(item['binding'] == row['binding'] and c.identity(c.plain(ROOT / row['binding']['path'])) == item['identity'], 'Previously fully reviewed current-map identity unchanged')
        map_inputs.append(item)
    check(len(map_inputs) == 20 and len({r['binding']['path'] for r in map_inputs}) == 20, 'Twenty unique current maps, no old48 proposal directions')
    H, W = np.array(m['current20_Gram']), np.array(m['recovery28_from_current20'])
    metrics = m['current28_metrics']
    d = np.sqrt(np.diag(H))
    R = H / np.outer(d, d)
    check(H.shape == (20, 20) and W.shape == (28, 20) and len(set(metrics)) == 28
          and np.array_equal(W[:20], np.eye(20)) and np.all(d > 0)
          and np.allclose(R, R.T, rtol=1e-12, atol=1e-14), 'Independent current unit-gradient coordinates')
    eig = np.linalg.eigvalsh((R + R.T) / 2)
    ranks = {str(t): int(np.count_nonzero(eig > t * eig[-1])) for t in (1e-8, 1e-10, 1e-12)}
    check(all(rank == 20 for rank in ranks.values()), 'Full numerical rank at three declared tolerances; unique norm minimizer if feasible')
    rows = {r['metric']: r for r in coverage['rows']}
    requirements = read(materials['quality_requirements']['path'])['requirements']
    caps = {r['metric']: r['required_maximum'] for r in requirements}
    check(len(rows) == len(caps) == 173 and set(rows) == set(caps)
          and all(r['scientific_tolerance'] == 0 and r['required_maximum'] == min(r['original_B1_value'], r['original_CFM_value']) for r in requirements)
          and all(r['original_cap'] == caps[k] and r['current_passed'] == (r['current_value'] <= caps[k]) and r['mandatory_actual_acceptance'] for k, r in rows.items()), 'Unchanged strict dual-reference native caps')
    failed = {k for k, r in rows.items() if not r['current_passed']}
    passing = set(metrics) - failed
    check(len(failed) == 26 and failed <= set(metrics) and passing == {'component_mse/face_reconstruction/seam/mouth_jaw', 'component_mse/gesture_velocity/seam/right_fingers'}
          and coverage['unmeasured_passing'] == 145 and coverage['remaining_prepared_direct_scalar_count'] == 0, '26 failed targets and two passing derivative guards')
    amp = read(amp_path)
    check(amp['metric'] == metrics[0] and amp['actual_amplitude'] > amp['target_amplitude'] > 0
          and amp['actual_native_error'] == rows[metrics[0]]['current_value'], 'Local native amplitude-error branch fixed')
    f = np.ones(28)
    f[0] = 1 / (2 * amp['actual_amplitude'])
    cap = np.array([caps[k] for k in metrics])
    value = np.array([rows[k]['current_value'] for k in metrics])
    # U_i = raw_gradient_i / ||raw_gradient_i||. Delta(theta) = U z.
    # A z is predicted change divided by the metric's own original cap.
    A = (f / cap)[:, None] * (W @ H) / d[None, :]
    lower = -value / cap
    upper = np.array([(caps[k] - rows[k]['current_value']) / caps[k] if k in failed else 0. for k in metrics])
    check(A.shape == (28, 20) and np.isfinite(A).all() and np.all(cap > 0)
          and np.all(lower <= upper) and sum(upper < 0) == 26 and sum(upper == 0) == 2, '28 fixed hard interval rows; no soft penalties or fitted margins')
    interaction = read(summary['interaction_binding']['path'])
    native_gram = (W @ H @ W.T) * np.outer(f, f)
    check(np.allclose(native_gram, interaction['native_metric_Gram'], rtol=1e-12, atol=1e-8), 'Native response mapping matches accepted interaction analysis')
    constraint_rows = [dict(index=i, metric=k, role='failed_target_to_original_cap' if k in failed else 'passing_derivative_no_worsening',
                            current_native_value=float(value[i]), original_native_cap=float(cap[i]), native_chain_factor=float(f[i]),
                            predicted_native_lower=0., predicted_native_upper=float(cap[i] if k in failed else value[i]),
                            lower_scaled_change=float(lower[i]), upper_scaled_change=float(upper[i]),
                            intrinsic_nonnegative_scalar_lower=True, actual_scientific_cap_unchanged=True)
                       for i, k in enumerate(metrics)]
    problem = save('fixed28_row_current20_problem_v1.json', dict(
        status='COMPILED_UNSOLVED_HARD_NATIVE28_CURRENT20_MINIMUM_DISPLACEMENT_PROBLEM', current_anchor_hash=request['current_anchor_hash'],
        parameter_information_manifest_binding=request['parameter_information_manifest_binding'], metric_order=metrics,
        basis_order=metrics[:20], basis_definition='U_i = raw_current_gradient_i / sqrt(H_ii); delta_theta = U z; z has20 real coordinates.',
        first_native_gradient_chain_factor=float(f[0]), basis_raw_norms=d.tolist(), unit_basis_parameter_Gram=R.tolist(),
        cap_relative_response_matrix=A.tolist(), lower_scaled_changes=lower.tolist(), upper_scaled_changes=upper.tolist(), rows=constraint_rows,
        objective='minimize (1/2) z.T R z, the Euclidean squared parameter displacement in the original named parameter coordinates.',
        hard_constraints='lower_scaled_changes <= A z <= upper_scaled_changes. Failed rows predict reaching original caps; two measured passing rows predict no worsening. All28 native scalars also predict nonnegative values.',
        scaling='Positive native-cap row scaling and positive gradient-norm column normalization preserve these hard inequalities; they are not learned loss weights.',
        nonlinear_scope='First-order model at E346 only; nonnegative scalar bounds are intrinsic. No safe radius, finite response bound, new quality result or combined-direction feasibility has been established.',
        old48_used_as_proposal_basis=False, old_signed_residual_model_or_empirical_bands_used=False,
        optimizer_loss_weights_selected=False, decision_vector=None, correction_vector_constructed=False, solver_executed=False))
    decimal.getcontext().prec = 60
    D = decimal.Decimal
    hd = [[D(str(v)) for v in row] for row in m['current20_Gram']]
    wd = [[D(str(v)) for v in row] for row in m['recovery28_from_current20']]
    dd = [hd[i][i].sqrt() for i in range(20)]
    fd = [D(1)] * 28
    fd[0] = D(1) / (2 * D(str(amp['actual_amplitude'])))
    errors = []

    def compare(exact, observed):
        exact = float(exact)
        check(math.isclose(exact, observed, rel_tol=1e-12, abs_tol=1e-11), 'Independent Decimal60 contract coefficient')
        errors.append(abs(exact - observed))

    for i, k in enumerate(metrics):
        cc, vv = D(str(caps[k])), D(str(rows[k]['current_value']))
        for j in range(20):
            compare(fd[i] / cc * sum((wd[i][a] * hd[a][j] for a in range(20)), D(0)) / dd[j], float(A[i, j]))
        compare(-vv / cc, float(lower[i]))
        compare((cc - vv) / cc if k in failed else D(0), float(upper[i]))
    for i in range(20):
        for j in range(20):
            compare(hd[i][j] / (dd[i] * dd[j]), float(R[i, j]))
    check(len(errors) == 1016, '560 response coefficients,56 bounds,400 metric entries independently reconstructed')
    review = save('CPU_independent_contract_review_v1.json', dict(
        status='PASS_E372_DECIMAL560_RESPONSES_56_BOUNDS_400_METRIC_ENTRIES', precision=60, response_coefficient_count=560,
        bound_count=56, parameter_metric_entry_count=400, max_absolute_difference=max(errors), relative_tolerance=1e-12,
        absolute_tolerance=1e-11, unit_basis_rank_sensitivity=ranks, normalized_parameter_metric_min_eigenvalue=float(eig[0]),
        normalized_parameter_metric_max_eigenvalue=float(eig[-1]), original_173_cap_predicates_checked=True,
        no_LP_or_QP_executed=True, no_selected_coefficients_or_parameter_vector=True, no_full_map_reread=True))
    intervals = read(materials['native_intervals']['path'])['intervals']
    canonical = []
    for region in sorted(intervals):
        group, span = region.split('/')
        kind = 'face_temporal_std_coefficients' if group in ('mouth_jaw', 'other_face') else 'gesture_pairwise_rms_radians'
        metric = 'amplitude_absolute_error/' + ('full' if span == '0:60' else 'block') + '/' + span + '/' + kind + '/' + group
        check(metric in caps, 'Exact42 canonical native amplitude predicates exist in original173 profile')
        canonical.append(dict(region=region, metric=metric, strict_dual_reference_cap=caps[metric], scientific_tolerance=0))
    check(len(canonical) == 42 and len({r['metric'] for r in canonical}) == 42, 'All42 strict canonical predicates')
    future = save('one_CPU_assessment_and_finite_validation_contract_v1.json', dict(
        status='FROZEN_ASSESSMENT_SPECIFICATION_NOT_EXECUTED', problem_binding=problem, independent_compilation_review_binding=review,
        CPU_assessment_scope='One bounded small-matrix feasibility assessment, then at most one minimum-displacement QP for this exact fixed problem if feasible. No model, full maps, parameter vector export or actual point.',
        maximum_feasibility_LP_solves=1, maximum_minimum_norm_QP_solves=1, CPU_worker_seconds=90, parent_total_seconds=110,
        CPU_RSS_bytes=1073741824, metadata_output_bytes=16777216, automatic_retries=0, automatic_sweeps=False,
        feasible_report='Independently recompute raw/native predictions, all56 signed bound residuals,20-coordinate norm, rank and primal/dual KKT residuals. Report all positive violations. A local certificate is never an actual-quality pass.',
        infeasible_report='Declare certified infeasibility only with a verified Farkas witness for this exact fixed linear problem; numerical failure or timeout is UNKNOWN_STOP. Even a valid certificate concerns only this local20-dimensional span and constraints.',
        numerical_tolerances=dict(coefficient_relative=1e-12, coefficient_absolute=1e-11, KKT_residual=1e-8,
                                  actual_scientific_gate=0, note='Numerical tolerances do not relax original actual scientific thresholds. Positive linear residuals must not be described as exact feasibility.'),
        future_materialization='Only after a separately accepted concrete coefficient result: exact20 map bindings/full hashes, source/checkpoint/E346 displacement identities,552 named tensors and156042224 coordinates; theta_candidate=theta_E346+U z. Record Float64 accumulation and actual model-dtype rounding/hash. One immutable vector and one candidate identity; no refit, line search, second candidate or checkpoint promotion.',
        parameter_map_bindings_and_identities=map_inputs, named_layout=layout,
        anchor_materials={k: materials[k] for k in ('checkpoint', 'anchor_delta', 'anchor_raw')},
        actual_acceptance=dict(all173_strict_native_caps_mandatory=True, current147_passing_metrics_all_checked=True,
            canonical42_native_predicates=canonical, rounded_energy_intervals_never_replace_direct_native_error=True,
            original1440_floors_and_other_existing_floors_mandatory=True, original_existential_upper_mandatory=True,
            no_finite_step_safety_guarantee=True, every_numeric_worsening_recorded_even_below_cap=True,
            new_failure_or_missing_nonfinite_inconsistent_evidence_is_STOP=True, successful_full_gate_case_available=False,
            independence_confirmation_required_before_local_admission=True, no_training_or_holdout_admission=True),
        actual_resource_budget='Not authorized or startable here. Before any actual point, freeze its own measured bounded GPU+CPU+cleanup protocol and original-handle/Job closure checks; do not reuse a consumed acquisition authorization.',
        original_gate_source_bindings=[c.snapshot(path)['binding'] for path in gate_sources],
        all145_unmeasured_passing_metrics=protection['unmeasured_passing_metrics'],
        automatic_all_passing_derivative_acquisition_required=False, new_CPU_solve_authorized=False,
        new_GPU_authorized=False, new_parameter_point_authorized=False, training_authorized=False))
    for row in snapshots + protocol['protected']:
        c.verify(row)
    for row in map_inputs:
        check(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'], 'All20 map identities unchanged after compilation')
    tree = ast.parse((ROOT / SOURCE).read_bytes())
    banned = {'minimize', 'linprog', 'milp', 'least_squares', 'backward', 'step'}
    check(not any(isinstance(n, ast.Call) and (getattr(n.func, 'attr', None) in banned or getattr(n.func, 'id', None) in banned) for n in ast.walk(tree)), 'No optimization or parameter-update call in compiler')
    check('torch' not in sys.modules and 'scipy.optimize' not in sys.modules and not any(x in sys.modules for x in ('models', 'trainers', 'datasets')), 'No model or solver import')
    next_ = save('next_one_CPU_assessment_requirements_v1.json', dict(
        status='ONE_CPU_FEASIBILITY_AND_MINIMUM_DISPLACEMENT_ASSESSMENT_NEXT_NOT_EXECUTED', problem_binding=problem,
        assessment_contract_binding=future, current_anchor_hash=request['current_anchor_hash'], maximum_feasibility_LP_solves=1,
        maximum_minimum_norm_QP_solves=1, CPU_seconds=90, parent_total_seconds=110,
        scope='One CPU assessment of the frozen28-row/20-coordinate problem and independent certificate; output only small coefficients/predictions. No full-map read, full parameter vector, actual model point, GPU, new VJP, update or training. No automatic retries or alternate problems.',
        new_CPU_solve_authorized=False, new_GPU_authorized=False, new_parameter_point_authorized=False, training_authorized=False))
    report = dict(status='PASS_E372_CPU_FIXED_CORRECTION_CONTRACT_PREPARED_NO_SOLVE', source_binding=c.snapshot(SOURCE)['binding'],
        input_snapshots=snapshots, problem_binding=problem, independent_review_binding=review, assessment_and_actual_contract_binding=future,
        next_CPU_requirements_binding=next_, parameter_dimension=20, hard_metric_rows=28, hard_finite_bound_sides=56,
        failed_targets=26, measured_passing_no_worsening_rows=2, unmeasured_passing_actual_guards=145,
        original173_predicates_retained=True, canonical42_predicates_retained=True, all1440_floors_and_existential_upper_retained=True,
        current_anchor_hash=request['current_anchor_hash'], parameter_coordinates=156042224, named_tensors=552,
        parameter_map_identity_checks=20, unit_basis_rank_sensitivity=ranks, CPU_seconds=time.monotonic() - began,
        new_LP_solves=0, new_QP_solves=0, new_parameter_vectors_constructed=0, new_full_parameter_files=0,
        new_GPU_calls=0, new_model_calls=0, new_parameter_points=0, new_parameter_VJPs=0, new_updates=0,
        no_full_map_reread=True, no_optimizer_loss_weights_selected=True, no_fitted_margin_or_finite_response_bound=True,
        current_quality_passed=147, current_quality_total=173, quality='LOCAL_REGRESSION_STOP', paper_files_edited=False,
        training_authorized=False, feasibility_status='NOT_ASSESSED', finite_quality_certified=False)
    binding = save('execution_summary_20261018_v1.json', report)
    print(json.dumps(dict(status=report['status'], binding=binding, CPU_seconds=report['CPU_seconds'], rank=ranks)), flush=True)


if __name__ == '__main__':
    main()
