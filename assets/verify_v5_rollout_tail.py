"""Model-free E158 per-case and cross-batch eight-case diagnostic verification.

No model is imported. Parameter-gradient vectors and worker state payloads were
not saved; their reported summaries and hashes are checked, never called replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import verify_v5_rollout_fullcase as bridge
from assets import verify_v5_rollout_stage0_results as physical

COMPONENTS, GRADIENTS = physical.COMPONENTS, physical.GRADIENTS
read, sha, require = bridge.read, bridge.sha, bridge.require
safe_file, exact, finite = bridge.safe_file, bridge.exact, bridge.finite
array_value_hash, load_array = bridge.array_value_hash, bridge.load_array
CASE_PASS = 'PASS_COMPLETE_TAIL_CASE_DIAGNOSTICS_ONLY'
FINAL_PASS = 'PASS_CROSS_BATCH_EIGHT_CASE_DIAGNOSTICS_ONLY'
STOPS = ('stopped.json', 'watchdog_stop.json', 'outer_watchdog_stop.json', 'stop.json', 'worker_error.json')
LIMITATIONS = [
    'Raw parameter gradients were not saved; ten-component norms and 45 pair relations are summary consistency evidence only.',
    'Model, complete Adam, execution-state hashes and absent parameter gradients are worker observations, not independent replay of saved state payloads.',
    'Coverage is eight distinct predeclared cases across E154, the E157 replay bridge, and E158; it is not one uninterrupted eight-case execution.',
    'The archived E154 self-history case is retained only for the E157 summary bridge, and is not counted as a ninth case.',
    'Two clips, two speakers and two seeds with overlapping frames are not independent statistical samples.',
    'These are diagnostics only: no quality threshold, lambda selection, optimizer update, default promotion or training admission is made.',
    'Hashes bind archived bytes to receipts, not malicious replacement of a complete archive.',
]


def counts(mode):
    require(mode in ('cold_start', 'self_history'), 'Unknown case mode')
    cold = mode == 'cold_start'
    return {'total': 8600 if cold else 9000,
            'checkpoint_model_forward_calls_total': 7800 if cold else 8000,
            'checkpoint_forward_network_calls': 800 if cold else 1000}


def stage_calls(mode):
    forward = counts(mode)['checkpoint_forward_network_calls']
    prefix = [0, 0, 0, 0, forward, 2 * forward, 2 * forward, 2 * forward, 2 * forward + 600]
    end = 2 * forward + 600
    evaluator = prefix + [end + 800 * (i + 1) for i in range(8)] + [end + 6400] * 3
    return (0, 0, 0, 0, *evaluator, end + 6400)


def read_journal(path, protocol_sha256, expected_head, case):
    require(bridge.digest(expected_head), 'Invalid completion journal head')
    keys = {'schema_version', 'protocol_sha256', 'seq', 'case_id', 'stage', 'elapsed_seconds',
            'field_calls', 'details', 'previous_record_sha256', 'record_sha256'}
    records, head, elapsed, calls = [], '0' * 64, 0., 0
    with Path(path).open(encoding='utf-8', newline='') as stream:
        for line in stream:
            require(line.endswith('\n'), 'Truncated phase journal line')
            row = json.loads(line, object_pairs_hook=bridge.unique_pairs,
                             parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            require(isinstance(row, dict) and set(row) == keys and physical.finite_tree(row), 'Journal structure or numeric domain')
            require(type(row['schema_version']) is int and row['schema_version'] == 1, 'Journal schema')
            require(row['protocol_sha256'] == protocol_sha256 and row['case_id'] == case['case_id'], 'Journal identity')
            require(type(row['seq']) is int and row['seq'] == len(records) + 1, 'Journal sequence')
            require(isinstance(row['details'], dict), 'Journal details')
            require(finite(row['elapsed_seconds']) and elapsed <= row['elapsed_seconds'] <= 1800, 'Journal elapsed')
            require(type(row['field_calls']) is int and calls <= row['field_calls'] <= counts(case['mode'])['total'], 'Journal calls')
            require(row['previous_record_sha256'] == head, 'Journal chain')
            computed = hashlib.sha256(bridge.canonical({k: v for k, v in row.items() if k != 'record_sha256'}).encode('ascii')).hexdigest()
            require(row['record_sha256'] == computed, 'Journal record digest')
            records.append(row)
            head, elapsed, calls = computed, row['elapsed_seconds'], row['field_calls']
    require(head == expected_head, 'Journal sealed head')
    require(tuple(row['stage'] for row in records) == bridge.STAGES, 'Journal exact 25 phase order')
    require(tuple(row['field_calls'] for row in records) == stage_calls(case['mode']), 'Journal exact field-call decomposition')
    return records


def independent_metrics(generated, target, entry, target_history, bank, mode, root=ROOT):
    if mode == 'self_history':
        return bridge.independent_metrics(generated, target, entry, target_history, bank, root)
    gesture_groups, face_groups = physical.groups(root)
    components, omitted = physical.independent_metrics(generated, target, bank, mode, gesture_groups, face_groups)
    auxiliary, auxiliary_omitted = physical.independent_auxiliary_metrics(generated, target, bank, mode, gesture_groups, face_groups)
    require(not omitted and not auxiliary_omitted, 'Cold metrics unexpectedly omitted')
    return {'component_mse': components, **auxiliary}


def check_structure(actual, expected, audit, label):
    """Reject omitted/extra metric regions and groups before numeric comparisons."""
    if isinstance(expected, dict):
        if audit.check(isinstance(actual, dict) and set(actual) == set(expected), label + '/keys'):
            for key, value in expected.items():
                check_structure(actual[key], value, audit, label + '/' + key)
    elif isinstance(expected, list):
        if audit.check(isinstance(actual, list) and len(actual) == len(expected), label + '/length'):
            for index, value in enumerate(expected):
                check_structure(actual[index], value, audit, label + '/' + str(index))
    elif expected is None:
        audit.check(actual is None, label + '/null')
    else:
        audit.check(finite(actual), label + '/finite_numeric')


def verify_science(report, case, audit):
    mode, cold = case['mode'], case['mode'] == 'cold_start'
    require(physical.finite_tree(report), 'Nonfinite case report')
    physical.verify_gradients(report, audit, 'gradient_consistency')
    for name, component in report['gradients']['components'].items():
        for module, group in component['groups'].items():
            audit.check(all(type(group[key]) is int for key in ('connected_tensors', 'nonzero_tensors', 'parameter_tensors')),
                        'typed_gradient_connectivity/' + name + '/' + module)
            audit.check((group['l2'] == 0) == (group['nonzero_tensors'] == 0), 'zero_gradient_semantics/' + name + '/' + module)
    parity = report['parity_max_abs_by_window']
    audit.check(len(parity) == 4 and all(finite(v) and 0 <= v <= 1e-5 for v in parity), 'paired_RK4_parity')
    ownership = report['local_gradient_ownership']
    require(len(ownership) == 4, 'Ownership coverage mismatch')
    for index, row in enumerate(ownership):
        expected_l1 = 5760. if cold and index == 0 else 1920.
        expected = {'local_gradient_l1': expected_l1, 'lookahead_output_gradient_max': 0.,
                    'piece_route_gradient_l1': [expected_l1 if j == index else 0. for j in range(4)],
                    'commit_slice': [0, 30] if cold and index == 0 else [20, 30], 'extra_field_calls': 0}
        audit.check(exact(row, expected), 'local_ownership/exact_piece_route/' + str(index))
    history = report['later_to_earlier_history_gradient_l1']
    audit.check(len(history) == 3 and all(finite(v) and v > 0 for v in history), 'three_connected_history_probes')
    count = counts(mode)
    audit.check(exact(report['sampler_counts'], {'model_forward_calls_total': count['checkpoint_model_forward_calls_total'],
        'forward_network_calls': count['checkpoint_forward_network_calls'], 'rk4_steps_per_window': 50,
        'nfe_per_complete_window': 200, 'gradient_windows': 4, 'warmup_windows': int(not cold)}), 'sampler_call_accounting')
    definition = {'unit_kind': mode, 'dt_seconds': 1 / 15, 'history_frames': 0 if cold else 20,
        'committed_frames': 60 if cold else 40, 'seams_in_committed': [30, 40, 50] if cold else [0, 10, 20, 30],
        'amplitude_block_frames': 10, 'angular_convention': 'preceding_body_log_then_untransported_component_differences',
        'gesture_reduction': 'mean_squared_vector_norm', 'face_reduction': 'coefficient_mse', 'quality_thresholds': None}
    audit.check(exact(report['objective_definition'], definition), 'objective_definition_exact')
    audit.check(set(report['supports']) == set(COMPONENTS), 'eight_objective_supports')
    for index, name in enumerate(COMPONENTS):
        expected = {region: {'count': len(ends), 'committed_endpoints': ends}
                    for region, ends in physical.support(mode, index % 4).items()}
        audit.check(exact(report['supports'][name], expected), 'support/' + name)
        loss = report['metrics']['component_mse'][name]['full']['all' if index < 4 else 'face']
        audit.check(math.isclose(report['gradients']['components'][name]['loss'], loss, rel_tol=1e-12), 'loss_metric_consistency/' + name)
    for name, key in (('cfm_main', 'loss_model_pred'), ('original_total', 'final_loss')):
        audit.check(report['gradients']['components'][name]['loss'] == report['cfm_loss_log'][key], 'cfm_loss_consistency/' + name)
    if 'window_seeds' in report:
        audit.check(exact(report['window_seeds'], [case['seed'] + i for i in case['warmup_window_indices'] + case['window_indices']]), 'window_seeds')


def verify_timing(report, result, audit):
    timing = report['timing_seconds']
    audit.check(set(timing) == {'cfm_forward_and_two_gradients', 'ordinary_rollout', 'checkpointed_rollout_forward',
        'gradient_probes_and_components', 'component_gradients', 'ownership', 'history_probe', 'pairwise_report', 'whole_case'}, 'case_timing_fields')
    audit.check(all(finite(value) and 0 <= value <= result['worker_elapsed_seconds'] for key, value in timing.items() if key != 'component_gradients')
        and set(timing['component_gradients']) == set(COMPONENTS)
        and all(finite(value) and 0 <= value <= timing['gradient_probes_and_components'] for value in timing['component_gradients'].values()), 'case_timing_domains')
    audit.check(sum(timing['component_gradients'].values()) + timing['ownership'] + timing['history_probe']
                <= timing['gradient_probes_and_components'] + 1e-5, 'backward_time_decomposition')
    wrapper = result['timing_seconds']
    audit.check(set(wrapper) == {'evaluator_verified', 'evaluator_diagnostics', 'state_verification_and_wrapper_overhead',
        'save_and_bind_artifacts', 'worker_validation_imports_loading'}
        and all(finite(value) and 0 <= value <= result['worker_elapsed_seconds'] for value in wrapper.values())
        and wrapper['evaluator_diagnostics'] == timing['whole_case'], 'wrapper_timing_fields_and_domains')
    audit.check(math.isclose(wrapper['evaluator_verified'], wrapper['evaluator_diagnostics'] + wrapper['state_verification_and_wrapper_overhead'], rel_tol=1e-12, abs_tol=1e-9)
        and wrapper['evaluator_verified'] + wrapper['save_and_bind_artifacts'] + wrapper['worker_validation_imports_loading'] <= result['worker_elapsed_seconds'] + 1e-5, 'worker_time_decomposition')


def _review_case_validated(protocol, protocol_path, case_directory, inputs_path, case_index, root=ROOT):
    """Parent API after prior full validation; returns a fail-closed JSON receipt."""
    audit = bridge.Audit()
    output, protocol_path = Path(case_directory).resolve(), Path(protocol_path)
    digest = sha(protocol_path)
    review = {'schema_version': 1, 'status': 'FAIL_NOT_VERIFIED', 'protocol_sha256': digest,
        'case_index': case_index, 'optimizer_updates': 0, 'training_authorized': False,
        'quality_admission': 'NOT_EVALUATED', 'limitations': list(LIMITATIONS)}
    try:
        require(type(case_index) is int and 0 <= case_index < 5, 'Case index must be 0..4')
        case = protocol['cases'][case_index]
        key, mode = case['case_id'], case['mode']
        cold, count = mode == 'cold_start', counts(mode)
        review['case_id'] = key
        for name in STOPS:
            audit.check(not list(output.rglob(name)), 'no_stop_receipt/' + name)
        result_path, parent_path = output / 'result.json', output / 'parent_receipt.json'
        result, parent = read(result_path), read(parent_path)
        require(physical.finite_tree(result) and physical.finite_tree(parent), 'Nonfinite completion receipt')
        audit.check(result['status'] == 'TAIL_CASE_COMPLETE_REQUIRES_REVIEW', 'worker_complete_status')
        audit.check(parent['status'] == 'WORKER_COMPLETED_REQUIRES_REVIEW' and type(parent['child_exit_code']) is int and parent['child_exit_code'] == 0, 'parent_normal_worker_exit')
        audit.check(parent['result_sha256'] == sha(result_path), 'parent_seals_result')
        audit.check(result['protocol_sha256'] == parent['protocol_sha256'] == digest and exact(result['case'], case), 'completion_identity')
        audit.check(type(parent['case_index']) is int and parent['case_index'] == case_index, 'parent_case_index')
        for label, value in (('worker', result), ('parent', parent)):
            audit.check(type(value['optimizer_updates']) is int and value['optimizer_updates'] == 0 and value['training_authorized'] is False, label + '/zero_updates_no_training')
        audit.check(result['quality_admission'] == 'NOT_EVALUATED' and result['state_unchanged'] is True, 'worker_state_and_scope')
        audit.check(type(result['stage0_cases_completed']) is int and result['stage0_cases_completed'] == 1
            and type(result['distinct_coverage_additions']) is int and result['distinct_coverage_additions'] == 1
            and result['full_eight_case_run_completed'] is False and type(parent['stage0_cases_completed']) is int
            and parent['stage0_cases_completed'] == 1, 'one_new_case_coverage')
        audit.check(result['expected_adam_step'] == 1510 and result['adam_parameter_count'] == 552 and result['epoch'] == 10, 'complete_E9_Adam_and_epoch')
        budget = protocol['budget']
        audit.check(parent['deadline_seconds'] == budget['case_wall_time_seconds'] == 1800, 'fixed_case_deadline')
        for source, field, cap in ((parent, 'elapsed_parent_seconds', 1800), (parent, 'aggregate_parent_elapsed_seconds', 7200),
            (result, 'worker_elapsed_seconds', 1800), (result, 'elapsed_since_case_start_seconds', 1800),
            (result, 'elapsed_since_parent_start_seconds', 7200),
            (result, 'peak_host_rss_bytes_process', budget['host_rss_bytes']), (result, 'peak_cuda_allocated_bytes_process', budget['cuda_allocated_bytes'])):
            audit.check(finite(source[field]) and 0 < source[field] <= cap, 'resource/' + field)
        audit.check(result['worker_elapsed_seconds'] <= result['elapsed_since_case_start_seconds'] <= parent['elapsed_parent_seconds']
            <= parent['aggregate_parent_elapsed_seconds'] and result['elapsed_since_case_start_seconds'] <= result['elapsed_since_parent_start_seconds']
            <= parent['aggregate_parent_elapsed_seconds'], 'elapsed_time_nesting')
        audit.check(finite(result['peak_cuda_reserved_bytes_process']) and result['peak_cuda_reserved_bytes_process'] >= result['peak_cuda_allocated_bytes_process'], 'cuda_reserved_peak')
        audit.check(exact(result['counts'], count), 'complete_field_calls')
        audit.check(type(result['cfm_forward_calls_outside_guard']) is int and result['cfm_forward_calls_outside_guard'] == 1
            and type(result['cfm_parameter_vjps_outside_guard']) is int and result['cfm_parameter_vjps_outside_guard'] == 2, 'outside_guard_cfm_counts')
        binding = result['report']
        audit.check(binding['path'] == key + '.json', 'report_filename')
        report_path = safe_file(output, binding['path'])
        audit.check(sha(report_path) == binding['sha256'], 'saved_report_identity')
        report = read(report_path)
        audit.check(exact(report['case'], case) and report['protocol_sha256'] == digest, 'case_report_identity')
        audit.check(report['state_unchanged'] is True and type(report['optimizer_updates']) is int and report['optimizer_updates'] == 0
            and report['training_authorized'] is False and report['saved_entry_history'] is (not cold)
            and report['full_eight_case_run_completed'] is False and report['quality_admission'] == 'NOT_EVALUATED', 'case_report_scope')
        states = report['state_identities']
        audit.check(set(states) == {'model', 'adam', 'execution'} and all(bridge.digest(value) for value in states.values())
            and report['execution_state_sha256'] == states['execution'], 'state_identity_presence')
        audit.check(result['state_identities'] == states and result['array_value_sha256'] == report['array_value_sha256']
            and result['saved_entry_history'] is (not cold), 'worker_case_bindings')
        verify_science(report, case, audit)
        artifacts = report['artifacts_sha256']
        expected = {key + '.npy'} | ({key + '.history.npy'} if not cold else set())
        audit.check(set(artifacts) == expected and result['artifacts_sha256'] == artifacts, 'complete_array_bindings')
        audit.check({str(path.relative_to(output)).replace('\\', '/') for path in output.rglob('*.npy')} == expected, 'no_extra_arrays')
        for relative, identity in artifacts.items():
            audit.check(bridge.digest(identity) and sha(safe_file(output, relative)) == identity, 'array_file_identity/' + relative)
        generated = load_array(safe_file(output, key + '.npy'), (1, 60 if cold else 40, 192))
        entry = None if cold else load_array(safe_file(output, key + '.history.npy'), (1, 20, 192))
        hashes = {'committed': array_value_hash(generated),
                  'entry_history': hashlib.sha256(repr(('NoneType', None)).encode()).hexdigest() if cold else array_value_hash(entry)}
        audit.check(report['array_value_sha256'] == hashes, 'array_value_identity')
        with np.load(inputs_path, allow_pickle=False) as source:
            bank = {name: source[name] for name in source.files}
        start, stop = case['score_relative_frames']
        target = bank['gt_normalized'][case['source_index'], start:stop][None]
        target_history = None if cold else bank['gt_normalized'][case['source_index'], 10:30][None]
        metrics = independent_metrics(generated, target, entry, target_history, bank, mode, Path(root))
        check_structure(report['metrics'], metrics, audit, 'physical_metric_structure')
        bridge.compare_physical(report['metrics'], metrics, audit)
        audit.check(type(report['gradients']['cpu_storage_bytes']) is int and 0 < report['gradients']['cpu_storage_bytes'] <= budget['cpu_gradient_storage_bytes']
            and result['cpu_gradient_storage_bytes'] == report['gradients']['cpu_storage_bytes'], 'cpu_gradient_storage_cap')
        journal_path = output / 'phase_journal.jsonl'
        audit.check(sha(journal_path) == result['phase_journal_sha256'], 'journal_file_identity')
        audit.check(parent['phase_journal_head_sha256'] == result['phase_journal_head_sha256'], 'parent_seals_journal_head')
        journal = read_journal(journal_path, digest, result['phase_journal_head_sha256'], case)
        by_stage = {row['stage']: row for row in journal}
        state_row = by_stage['state_verified']
        audit.check(report['phase_journal_head_sha256'] == state_row['record_sha256'] and state_row['details']['state_identities'] == states
            and state_row['details']['array_value_sha256'] == hashes, 'state_verified_seals_values')
        audit.check(by_stage['ownership_finished']['details']['additional_field_calls'] == 0, 'ownership_no_recompute')
        audit.check(by_stage['pairwise_finished']['details']['pair_count'] == 45, 'pairwise_journal_45_pairs')
        audit.check(journal[-1]['details']['artifacts_sha256'] == artifacts and journal[-1]['details']['report'] == binding, 'artifacts_saved_seal')
        verify_timing(report, result, audit)
        audit.observations.update(independently_recomputed_metrics=metrics, independently_recomputed_component_regions=24,
            gradient_components_checked=10, gradient_pairs_checked=45, journal_phases_checked=len(journal), field_calls=count,
            cfm_forward_calls_outside_guard=1, timing_seconds=report['timing_seconds'],
            worker_elapsed_seconds=result['worker_elapsed_seconds'], parent_elapsed_seconds=parent['elapsed_parent_seconds'],
            report_sha256=sha(report_path), actual_entry_history_used=not cold)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, EOFError) as exc:
        audit.check(False, 'malformed_missing_or_unverifiable_artifact', type(exc).__name__ + ': ' + str(exc))
    review.update(status=CASE_PASS if not audit.failures else 'FAIL_NOT_VERIFIED', checks_performed=audit.checked,
        failures=audit.failures, independent_numeric_comparisons=audit.numeric, observations=audit.observations,
        tolerance={'domain': 'RMS', 'rtol': physical.RMS_RTOL, 'atol_rule': '2e-6 * 15**derivative_order', 'mse_transform': 'sqrt', 'same_frame_arrays': 'bitwise'})
    return review


def review_case(protocol_path, case_directory, case_index, *, root=ROOT):
    from assets.prepare_v5_rollout_tail import validate_protocol
    protocol, _, inputs = validate_protocol(Path(protocol_path), root=Path(root))
    return _review_case_validated(protocol, protocol_path, case_directory, inputs, case_index, root)


def same_seed_checks(cases, outputs, entries, audit):
    result = []
    for source in (0, 1):
        for seed in (144123, 244123):
            selected = {case['mode']: case for case in cases if case['source_index'] == source and case['seed'] == seed}
            require(set(selected) == {'cold_start', 'self_history'}, 'Missing paired physical-frame condition')
            cold, continuation = selected['cold_start']['case_id'], selected['self_history']['case_id']
            a, b = outputs[cold][:, 30:60], outputs[continuation][:, :30]
            entry, expected_entry = entries[continuation], outputs[cold][:, 10:30]
            committed_match, entry_match = a.tobytes() == b.tobytes(), entry.tobytes() == expected_entry.tobytes()
            audit.check(committed_match, cold + '/same_physical_commits_bitwise')
            audit.check(entry_match, continuation + '/same_seed_actual_entry_bitwise')
            result.append({'clip_id': selected['cold_start']['clip_id'], 'seed': seed, 'cold_case': cold, 'self_case': continuation,
                'cold_committed_slice': [30, 60], 'self_committed_slice': [0, 30], 'entry_cold_slice': [10, 30],
                'committed_bitwise_equal': committed_match, 'entry_bitwise_equal': entry_match,
                'max_abs_committed_difference': float(np.abs(a - b).max()), 'max_abs_entry_difference': float(np.abs(entry - expected_entry).max())})
    return result


def gradient_summary(case, report, origin):
    """Retain every case/module/component/pair, including negative, zero and None."""
    gradients = report['gradients']
    scales = {}
    for module in ('all', *physical.MODULES):
        norms = {name: value['l2'] if module == 'all' else value['groups'][module]['l2'] for name, value in gradients['components'].items()}
        scales[module] = {name: {'l2': norm,
            'to_cfm_main_norm_ratio': None if norms['cfm_main'] == 0 else norm / norms['cfm_main'],
            'to_original_total_norm_ratio': None if norms['original_total'] == 0 else norm / norms['original_total']}
            for name, norm in norms.items()}
    relations = []
    signs = {module: {name: 0 for name in ('positive', 'negative', 'zero', 'None')} for module in ('all', *physical.MODULES)}
    for pair in gradients['pairwise']:
        row = {'left': pair['left'], 'right': pair['right'], 'groups': {}}
        for module, values in pair['groups'].items():
            cosine = values['cosine']
            sign = 'None' if cosine is None else ('positive' if cosine > 0 else ('negative' if cosine < 0 else 'zero'))
            signs[module][sign] += 1
            row['groups'][module] = {**values, 'cosine_sign': sign}
        relations.append(row)
    return {'case_id': case['case_id'], 'clip_id': case['clip_id'], 'speaker_id': case['speaker_id'], 'seed': case['seed'],
        'mode': case['mode'], 'origin': origin, 'components': gradients['components'], 'norm_scales': scales,
        'all_45_relations': relations, 'pair_sign_counts_by_module': signs, 'parameter_gradient_vectors_saved': False}


def verify_saved_review(saved, rerun, audit, label):
    """Bind the remote PASS receipt; local physical math uses the frozen tolerance.

    SciPy/BLAS implementations need not produce bitwise-identical float64 audit
    payloads across operating systems. Both computations must independently pass.
    """
    audit.check(set(saved) == set(rerun), label + '/schema')
    for key in ('schema_version', 'status', 'protocol_sha256', 'case_index', 'case_id', 'optimizer_updates',
                'training_authorized', 'quality_admission', 'limitations', 'checks_performed', 'failures', 'tolerance'):
        audit.check(exact(saved[key], rerun[key]), label + '/' + key)
    audit.check(saved['status'] == CASE_PASS and saved['failures'] == [], label + '/clean_PASS')
    actual, expected = saved['independent_numeric_comparisons'], rerun['independent_numeric_comparisons']
    audit.check(len(actual) == len(expected) and [row['check'] for row in actual] == [row['check'] for row in expected]
        and all(row['matches'] is True for row in actual), label + '/all_independent_comparisons_passed')
    audit.check(set(saved['observations']) == set(rerun['observations']) and physical.finite_tree(saved), label + '/complete_finite_observations')


def _review_validated(protocol, old, protocol_path, run_directory, inputs_path, root=ROOT):
    from assets.prepare_v5_rollout_tail import ORIGINAL_ARCHIVE, BRIDGE_ARCHIVE
    audit = bridge.Audit()
    root, output, protocol_path = Path(root), Path(run_directory).resolve(), Path(protocol_path)
    digest = sha(protocol_path)
    response = {'schema_version': 1, 'status': 'FAIL_NOT_VERIFIED', 'protocol_sha256': digest,
        'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED', 'limitations': list(LIMITATIONS),
        'distinct_case_count': 0, 'new_distinct_cases': 0, 'single_uninterrupted_eight_case_execution': False}
    try:
        for name in STOPS:
            audit.check(not list(output.rglob(name)), 'no_stop_anywhere/' + name)
        audit.check(exact(protocol['cases'], old['cases'][3:]) and len(protocol['cases']) == 5, 'predeclared_remaining_five_cases')
        for relative, identity in protocol['prior_artifacts'].items():
            audit.check(sha(safe_file(root, relative)) == identity, 'prebound_prior_artifact/' + relative)
        result_path, parent_path = output / 'result.json', output / 'parent_receipt.json'
        result, parent = read(result_path), read(parent_path)
        require(physical.finite_tree(result) and physical.finite_tree(parent), 'Nonfinite aggregate receipt')
        audit.check(result['status'] == 'TAIL_FIVE_CASES_COMPLETE_REQUIRES_REVIEW' and parent['status'] == 'TAIL_PARENT_COMPLETED_REQUIRES_REVIEW', 'aggregate_complete_status')
        audit.check(result['protocol_sha256'] == parent['protocol_sha256'] == digest and parent['result_sha256'] == sha(result_path), 'aggregate_parent_identity')
        audit.check(parent['deadline_seconds'] == protocol['budget']['wall_time_seconds'] == 7200
            and finite(parent['elapsed_parent_seconds']) and 0 < parent['elapsed_parent_seconds'] <= 7200
            and finite(result['elapsed_parent_seconds']) and 0 < result['elapsed_parent_seconds'] <= parent['elapsed_parent_seconds'], 'aggregate_7200_second_deadline')
        for label, receipt in (('result', result), ('parent', parent)):
            audit.check(type(receipt['optimizer_updates']) is int and receipt['optimizer_updates'] == 0 and receipt['training_authorized'] is False
                and type(receipt['stage0_cases_completed']) is int and receipt['stage0_cases_completed'] == 5, 'aggregate_scope/' + label)
        audit.check(parent['child_processes_started'] == 5 and type(parent['child_processes_started']) is int, 'exactly_five_children_no_retry')
        audit.check(result['state_unchanged'] is True and result['distinct_coverage_additions'] == 5 and result['full_tail_run_completed'] is True
            and result['full_eight_case_run_completed'] is False and result['quality_admission'] == 'NOT_EVALUATED', 'aggregate_diagnostics_scope')
        expected_ids = [case['case_id'] for case in protocol['cases']]
        audit.check(exact(result['completed_case_ids'], expected_ids), 'aggregate_case_order')
        audit.check(exact(result['counts'], {'total': 44200, 'per_case': [9000, 8600, 9000, 8600, 9000],
            'cfm_forward_calls_outside_guard': 5, 'cfm_parameter_vjps_outside_guard': 10}), 'aggregate_44200_plus_5_CFM')
        require(len(result['cases']) == 5, 'Aggregate five case bindings required')
        with np.load(inputs_path, allow_pickle=False) as archive:
            bank = {name: archive[name] for name in archive.files}
        gg, fg = physical.groups(root)
        reports, outputs, entries, origins, case_reviews = {}, {}, {}, {}, []
        previous_elapsed = 0.
        expected_arrays = set()
        for index, (case, binding) in enumerate(zip(protocol['cases'], result['cases'])):
            directory = 'cases/' + str(index + 1).zfill(2)
            audit.check(binding['case_index'] == index and binding['case_id'] == case['case_id'] and binding['directory'] == directory, 'aggregate_case_binding/' + str(index))
            case_dir = safe_file(output, directory)
            rerun = _review_case_validated(protocol, protocol_path, case_dir, inputs_path, index, root)
            audit.check(rerun['status'] == CASE_PASS, 'independent_tail_case_review/' + str(index), rerun['failures'])
            case_reviews.append(rerun)
            for name, relative in (('result', directory + '/result.json'), ('parent_receipt', directory + '/parent_receipt.json'),
                ('case_review', directory + '/case_review.json'), ('phase_journal', directory + '/phase_journal.jsonl'), ('report', directory + '/' + case['case_id'] + '.json')):
                audit.check(binding[name]['path'] == relative and binding[name]['sha256'] == sha(safe_file(output, relative)), 'aggregate_file_binding/' + str(index) + '/' + name)
            saved_review = read(case_dir / 'case_review.json')
            verify_saved_review(saved_review, rerun, audit, 'saved_case_review_receipt/' + str(index))
            case_result, case_parent = read(case_dir / 'result.json'), read(case_dir / 'parent_receipt.json')
            now = case_parent['aggregate_parent_elapsed_seconds']
            case_inclusive, aggregate_inclusive = binding['case_elapsed_including_review_seconds'], binding['aggregate_elapsed_after_review_seconds']
            audit.check(finite(case_inclusive) and case_parent['elapsed_parent_seconds'] <= case_inclusive <= 1800
                and finite(aggregate_inclusive) and now <= aggregate_inclusive <= result['elapsed_parent_seconds']
                and aggregate_inclusive <= 7200, 'case_review_inclusive_deadline/' + str(index))
            audit.check(now >= previous_elapsed + case_parent['elapsed_parent_seconds'] - 1e-5
                and aggregate_inclusive >= previous_elapsed + case_inclusive - 1e-5, 'sequential_case_elapsed/' + str(index))
            previous_elapsed = aggregate_inclusive
            bound_arrays = {directory + '/' + path: value for path, value in case_result['artifacts_sha256'].items()}
            audit.check(binding['artifacts_sha256'] == bound_arrays and binding['field_calls'] == counts(case['mode'])['total'], 'aggregate_array_and_call_binding/' + str(index))
            expected_arrays.update(bound_arrays)
            key = case['case_id']
            reports[key] = read(case_dir / (key + '.json'))
            outputs[key] = load_array(case_dir / (key + '.npy'), (1, 60 if case['mode'] == 'cold_start' else 40, 192))
            if case['mode'] == 'self_history':
                entries[key] = load_array(case_dir / (key + '.history.npy'), (1, 20, 192))
            origins[key] = 'E158_remaining_five'
        audit.check({path.relative_to(output).as_posix() for path in output.rglob('*.npy')} == expected_arrays, 'aggregate_no_extra_outputs')
        for index in (0, 2):
            case = old['cases'][index]
            key, path = case['case_id'], root / ORIGINAL_ARCHIVE / 'run' / (case['case_id'] + '.json')
            report, generated = read(path), load_array(path.with_suffix('.npy'), (1, 60, 192))
            physical.verify_case(case, report, generated, bank, old, audit, gg, fg)
            reports[key], outputs[key], origins[key] = report, generated, 'E154_original_cold'
        bridge_path = safe_file(root, protocol['bridge_protocol']['path'])
        bp = read(bridge_path)
        bridge_review = bridge._review_validated(bp, bridge_path, root / BRIDGE_ARCHIVE / 'run',
            inputs_path, safe_file(bridge_path.parent, bp['reference']['array_path']), root=root)
        audit.check(bridge_review['status'] == 'PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY', 'E157_complete_independent_summary_bridge', bridge_review['failures'])
        key = old['cases'][1]['case_id']
        path = root / BRIDGE_ARCHIVE / 'run' / (key + '.json')
        reports[key], outputs[key] = read(path), load_array(path.with_suffix('.npy'), (1, 40, 192))
        entries[key], origins[key] = load_array(path.with_suffix('.history.npy'), (1, 20, 192)), 'E157_replay_replaces_original_self_for_joint_review'
        audit.check(set(outputs) == {case['case_id'] for case in old['cases']} and len(outputs) == 8, 'eight_distinct_predeclared_cases')
        overlap = same_seed_checks(old['cases'], outputs, entries, audit)
        pairs = []
        for source in (0, 1):
            for mode in ('cold_start', 'self_history'):
                cases = sorted((case for case in old['cases'] if case['source_index'] == source and case['mode'] == mode), key=lambda case: case['seed'])
                require(len(cases) == 2 and cases[0]['score_relative_frames'] == cases[1]['score_relative_frames'], 'Cross-seed same-frame support mismatch')
                distances = physical.paired_distances(outputs[cases[0]['case_id']], outputs[cases[1]['case_id']], bank, gg, fg)
                pairs.append({'clip_id': cases[0]['clip_id'], 'mode': mode, 'seeds': [case['seed'] for case in cases],
                    'case_ids': [case['case_id'] for case in cases], 'score_relative_frames': cases[0]['score_relative_frames'],
                    'physical_frame15_start': old['sources'][source]['source_start_frame15'] + cases[0]['score_relative_frames'][0],
                    'distances': distances, 'quality_thresholds': None})
        summaries = [gradient_summary(case, reports[case['case_id']], origins[case['case_id']]) for case in old['cases']]
        response.update(distinct_case_count=len(outputs), new_distinct_cases=5, case_reviews=case_reviews,
            bridge_review=bridge_review, same_seed_physical_frame_checks=overlap, cross_seed_same_mode_distances=pairs,
            gradients_by_clip_seed_mode=summaries, physical_metrics_by_clip_seed_mode=[{'case': case, 'origin': origins[case['case_id']],
                'metrics': reports[case['case_id']]['metrics']} for case in old['cases']],
            field_calls_tail=44200, cfm_forward_calls_tail=5, case_ids=[case['case_id'] for case in old['cases']])
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, EOFError) as exc:
        audit.check(False, 'malformed_missing_or_unverifiable_aggregate', type(exc).__name__ + ': ' + str(exc))
    response.update(status=FINAL_PASS if not audit.failures else 'FAIL_NOT_VERIFIED', checks_performed=audit.checked,
        failures=audit.failures, independent_numeric_comparisons=audit.numeric,
        tolerance={'domain': 'RMS', 'rtol': physical.RMS_RTOL, 'atol_rule': '2e-6 * 15**derivative_order', 'same_frame_arrays': 'bitwise'})
    return response


def review(protocol_path, run_directory, *, root=ROOT):
    from assets.prepare_v5_rollout_tail import validate_protocol
    protocol, old, inputs = validate_protocol(Path(protocol_path), root=Path(root))
    return _review_validated(protocol, old, protocol_path, run_directory, inputs, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--case-index', type=int)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = review(args.protocol, args.run_dir, root=args.root) if args.case_index is None else review_case(args.protocol, args.run_dir, args.case_index, root=args.root)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        result = {'status': 'FAIL_NOT_VERIFIED', 'reason': str(exc), 'training_authorized': False, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED'}
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'checks_performed': result.get('checks_performed', 0),
        'failures': len(result.get('failures', [])), 'out': str(args.out.resolve()), 'training_authorized': False}))
    return 0 if result['status'] in (CASE_PASS, FINAL_PASS) else 1


if __name__ == '__main__':
    raise SystemExit(main())
