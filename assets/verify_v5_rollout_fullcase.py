"""Model-free E157 full single-case replay review; never imports torch.

The archived E154 report has gradient summaries, not raw parameter vectors.
This review verifies summary equivalence and independently recomputes all
physical metrics using the newly saved actual generated entry history.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import verify_v5_rollout_stage0_results as physical_review

CASE_ID = '2_scott_0_26_26/144123/self_history'
COMPONENTS = physical_review.COMPONENTS
GRADIENTS = physical_review.GRADIENTS
SCIENCE_RTOL, SCIENCE_ATOL = 1e-6, 1e-8
EVALUATOR_STAGES = ('case_started', 'gradient.cfm_main', 'gradient.original_total',
    'cfm_finished', 'ordinary_finished', 'checkpoint_forward_finished',
    'objectives_finished', 'ownership_finished', 'history_probe_finished',
    *('gradient.' + name for name in COMPONENTS), 'pairwise_finished',
    'diagnostics_finished', 'state_verified')
EVALUATOR_CALLS = (0, 0, 0, 0, 1000, 2000, 2000, 2000, 2600,
                   3400, 4200, 5000, 5800, 6600, 7400, 8200, 9000,
                   9000, 9000, 9000)
STAGES = ('worker_started', 'validated', 'runtime_ready', 'state_loaded', *EVALUATOR_STAGES, 'artifacts_saved')
STAGE_CALLS = (0, 0, 0, 0, *EVALUATOR_CALLS, 9000)
LIMITATIONS = [
    'E154 saved gradient summaries, not raw parameter gradient vectors; this is not a proof of raw GPU parameter-gradient identity.',
    'Model, Adam, execution-state hashes and absent .grad are worker observations, not independently saved/replayed state payloads.',
    'Replaying one previously completed case adds zero distinct cases; real stage-0 coverage remains 3/8.',
    'This is engineering equivalence and cost evidence only; model quality and training admission are not evaluated.',
    'Artifact and journal hashes detect changes relative to receipts, not malicious replacement of an entire archive.',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + value)))


def sha(path):
    return physical_review.sha(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def safe_file(directory, relative):
    require(isinstance(relative, str) and bool(relative), 'Missing relative artifact path')
    value = PurePosixPath(relative)
    require(not value.is_absolute() and '..' not in value.parts and '\\' not in relative
            and ':' not in relative and value.as_posix() == relative, 'Unsafe artifact path')
    base = Path(directory).resolve()
    path = (base / relative).resolve()
    require(base in path.parents, 'Artifact escapes archive directory')
    return path


def array_value_hash(array):
    value = hashlib.sha256()
    value.update(str((str(array.dtype), array.shape)).encode())
    value.update(array.tobytes())
    return value.hexdigest()


def load_array(path, shape):
    value = np.load(path, allow_pickle=False)
    require(isinstance(value, np.ndarray) and value.shape == shape and value.dtype == np.float32
            and bool(np.isfinite(value).all()), 'Invalid finite float32 array: ' + str(path))
    return value


def exact(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(exact(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(exact(a, b) for a, b in zip(actual, expected))
    return actual == expected


class Audit(physical_review.Audit):
    def __init__(self):
        super().__init__()
        self.science_numeric = []
        self.observations = {}

    def tree(self, actual, expected, label):
        """Exact keys/types/nulls, fixed numeric tolerance; no fill or truncation."""
        if isinstance(expected, dict):
            if not self.check(isinstance(actual, dict) and set(actual) == set(expected), label + '/keys'):
                return
            for key, value in expected.items():
                self.tree(actual[key], value, label + '/' + key)
        elif isinstance(expected, list):
            if not self.check(isinstance(actual, list) and len(actual) == len(expected), label + '/length'):
                return
            for index, value in enumerate(expected):
                self.tree(actual[index], value, label + '/' + str(index))
        elif type(expected) is float:
            if label.endswith('/sample_span_seconds'):
                self.check(exact(actual, expected), label)
                return
            ok = finite(actual) and finite(expected)
            limit = SCIENCE_ATOL + SCIENCE_RTOL * abs(expected) if ok else None
            passed = ok and (actual == 0 if expected == 0 else abs(actual - expected) <= limit)
            self.check(passed, label, {'actual': actual, 'reference': expected, 'allowed': limit})
            self.science_numeric.append({'check': label, 'actual': actual, 'reference': expected,
                                         'allowed': limit, 'matches': passed})
        else:
            self.check(type(actual) is type(expected) and actual == expected, label)


def independent_metrics(prediction, target, entry_history, target_history, bank, root=ROOT):
    """Recompute every full/seam/interior region with actual 20-frame history."""
    gesture_groups, face_groups = physical_review.groups(root)
    full_prediction = np.concatenate((entry_history, prediction), axis=1)
    full_target = np.concatenate((target_history, target), axis=1)
    errors = physical_review.squared_errors(full_prediction, full_target, bank)
    metrics = {'component_mse': {}}
    for index, name in enumerate(COMPONENTS):
        order = index % 4
        groups = gesture_groups if index < 4 else face_groups
        regions = metrics['component_mse'][name] = {}
        for region, endpoints in physical_review.support('self_history', order).items():
            selected = errors[name][20 + np.asarray(endpoints, dtype=int) - order]
            regions[region] = {key: float(selected[:, ids].mean()) if endpoints else None
                               for key, ids in groups.items()}
    auxiliary, _ = physical_review.independent_auxiliary_metrics(
        prediction, target, bank, 'self_history', gesture_groups, face_groups,
        target_history=target_history)
    metrics.update(auxiliary)
    # The old reviewer omitted generated entry adjacency; restore it from the
    # actual saved warmup, never from GT or another prediction branch.
    rotation, _ = physical_review.physical(np.concatenate((entry_history[:, -1:], prediction), axis=1), bank)
    angles = np.linalg.norm(physical_review.log_vectors(np.swapaxes(rotation[:-1], -1, -2) @ rotation[1:]), axis=-1)
    metrics['max_adjacent_angle_radians']['prediction'] = {
        region: {group: float(angles[np.asarray(endpoints, dtype=int)][:, ids].max())
                 for group, ids in gesture_groups.items()}
        for region, endpoints in physical_review.support('self_history', 1).items()}
    return metrics


def compare_physical(actual, expected, audit):
    audit.check(set(actual) == set(expected), 'independent_metrics/families')
    for index, name in enumerate(COMPONENTS):
        for region, groups in expected['component_mse'][name].items():
            given = actual['component_mse'][name][region]
            audit.check(set(given) == set(groups), 'independent_metrics/' + name + '/' + region + '/groups')
            for group, value in groups.items():
                audit.compare(given[group], value, 'independent_metrics/' + name + '/' + region + '/' + group,
                              order=index % 4, squared=True)
    physical_review.compare_auxiliary_metrics(actual, expected, audit, 'independent_metrics')


def read_journal(path, protocol_sha256, expected_head):
    require(digest(expected_head), 'Invalid completion journal head')
    keys = {'schema_version', 'protocol_sha256', 'seq', 'case_id', 'stage', 'elapsed_seconds',
            'field_calls', 'details', 'previous_record_sha256', 'record_sha256'}
    records, head, elapsed, calls = [], '0' * 64, 0., 0
    with Path(path).open(encoding='utf-8', newline='') as stream:
        for line in stream:
            require(line.endswith('\n'), 'Truncated phase journal line')
            row = json.loads(line, object_pairs_hook=unique_pairs,
                             parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            require(isinstance(row, dict) and set(row) == keys, 'Journal structure mismatch')
            require(type(row['schema_version']) is int and row['schema_version'] == 1, 'Journal schema mismatch')
            require(row['protocol_sha256'] == protocol_sha256 and row['case_id'] == CASE_ID, 'Journal identity mismatch')
            require(type(row['seq']) is int and row['seq'] == len(records) + 1, 'Journal sequence mismatch')
            require(isinstance(row['details'], dict) and physical_review.finite_tree(row), 'Journal details/nonfinite mismatch')
            require(finite(row['elapsed_seconds']) and elapsed <= row['elapsed_seconds'] <= 1800, 'Journal elapsed invalid')
            require(type(row['field_calls']) is int and calls <= row['field_calls'] <= 9000, 'Journal calls invalid')
            require(row['previous_record_sha256'] == head, 'Journal chain mismatch')
            value = {key: item for key, item in row.items() if key != 'record_sha256'}
            computed = hashlib.sha256(canonical(value).encode('ascii')).hexdigest()
            require(row['record_sha256'] == computed, 'Journal record digest mismatch')
            records.append(row)
            head, elapsed, calls = computed, row['elapsed_seconds'], row['field_calls']
    require(head == expected_head, 'Journal sealed head mismatch')
    require(tuple(row['stage'] for row in records) == STAGES, 'Complete journal phase order/coverage mismatch')
    require(tuple(row['field_calls'] for row in records) == STAGE_CALLS, 'Complete journal field-call decomposition mismatch')
    evaluated = [row for row in records if row['stage'] in EVALUATOR_STAGES]
    require(tuple(row['stage'] for row in evaluated) == EVALUATOR_STAGES, 'Evaluator twenty-stage order/coverage mismatch')
    require(tuple(row['field_calls'] for row in evaluated) == EVALUATOR_CALLS, 'Evaluator field-call decomposition mismatch')
    require(records[-1]['stage'] == 'artifacts_saved' and records[-1]['field_calls'] == 9000,
            'Missing final artifacts_saved journal seal')
    return records


def verify_science(report, reference, audit):
    require(physical_review.finite_tree(report), 'Nonfinite case report')
    for key in ('case', 'parity_max_abs_by_window', 'later_to_earlier_history_gradient_l1',
                'cfm_loss_log', 'gradients', 'supports', 'metrics'):
        audit.tree(report[key], reference[key], 'archived_science/' + key)
    audit.check(exact(report['objective_definition'], reference['objective_definition']), 'archived_science/objective_definition/exact_metadata')
    physical_review.verify_gradients(report, audit, 'gradient_consistency')
    for name, values in report['gradients']['components'].items():
        for module, group in values['groups'].items():
            audit.check(all(type(group[key]) is int for key in ('connected_tensors', 'nonzero_tensors', 'parameter_tensors')),
                        'typed_gradient_connectivity/' + name + '/' + module)
    ownership = report['local_gradient_ownership']
    require(len(ownership) == 4, 'Ownership coverage mismatch')
    for index, row in enumerate(ownership):
        audit.tree({key: row[key] for key in reference['local_gradient_ownership'][index]},
                   reference['local_gradient_ownership'][index], 'local_ownership/' + str(index))
        audit.check(set(row) == {'local_gradient_l1', 'lookahead_output_gradient_max', 'piece_route_gradient_l1', 'commit_slice', 'extra_field_calls'}
                    and exact(row.get('piece_route_gradient_l1'), [1920. if j == index else 0. for j in range(4)])
                    and exact(row.get('commit_slice'), [20, 30]) and type(row.get('extra_field_calls')) is int
                    and row['extra_field_calls'] == 0, 'local_ownership/exact_piece_route/' + str(index))
    audit.check(exact(report['sampler_counts'], {'model_forward_calls_total': 8000, 'forward_network_calls': 1000,
                'rk4_steps_per_window': 50, 'nfe_per_complete_window': 200, 'gradient_windows': 4, 'warmup_windows': 1}),
                'sampler_call_accounting')
    for index, name in enumerate(COMPONENTS):
        expected = {region: {'count': len(ends), 'committed_endpoints': ends}
                    for region, ends in physical_review.support('self_history', index % 4).items()}
        audit.check(report['supports'][name] == expected, 'support/' + name)
        loss = report['metrics']['component_mse'][name]['full']['all' if index < 4 else 'face']
        audit.check(math.isclose(report['gradients']['components'][name]['loss'], loss, rel_tol=1e-12),
                    'loss_metric_consistency/' + name)
    for name, key in (('cfm_main', 'loss_model_pred'), ('original_total', 'final_loss')):
        audit.check(report['gradients']['components'][name]['loss'] == report['cfm_loss_log'][key], 'cfm_loss_consistency/' + name)


def _review_validated(protocol, protocol_path, run_directory, inputs_path, reference_path, *, root=ROOT):
    audit = Audit()
    protocol_path, output = Path(protocol_path), Path(run_directory).resolve()
    protocol_sha256 = sha(protocol_path)
    review_result = {'schema_version': 1, 'status': 'FAIL_NOT_VERIFIED', 'protocol_sha256': protocol_sha256,
                    'case_id': CASE_ID, 'distinct_stage0_cases_added': 0,
                    'real_stage0_coverage': {'completed': 3, 'required': 8},
                    'full_eight_case_run_completed': False, 'optimizer_updates': 0,
                    'training_authorized': False, 'quality_admission': 'NOT_EVALUATED', 'limitations': list(LIMITATIONS)}
    try:
        for filename in ('stopped.json', 'watchdog_stop.json', 'stop.json', 'worker_error.json'):
            audit.check(not (output / filename).exists(), 'no_stop_receipt/' + filename)
        result_path, parent_path = output / 'result.json', output / 'parent_receipt.json'
        result, parent = read(result_path), read(parent_path)
        require(physical_review.finite_tree(result) and physical_review.finite_tree(parent), 'Nonfinite completion receipt')
        audit.check(result['status'] == 'FULL_CASE_COMPLETE_REQUIRES_REVIEW', 'worker_complete_status')
        audit.check(parent['status'] == 'WORKER_COMPLETED_REQUIRES_REVIEW' and type(parent['child_exit_code']) is int
                    and parent['child_exit_code'] == 0, 'parent_normal_worker_exit')
        audit.check(parent['result_sha256'] == sha(result_path), 'parent_seals_result')
        audit.check(result['protocol_sha256'] == parent['protocol_sha256'] == protocol_sha256, 'completion_protocol_identity')
        audit.check(result['case'] == protocol['case'] and result['case']['case_id'] == CASE_ID, 'completion_unique_case')
        for label, value in (('worker', result), ('parent', parent)):
            audit.check(type(value['optimizer_updates']) is int and value['optimizer_updates'] == 0
                        and value['training_authorized'] is False, label + '/zero_updates_no_training')
        audit.check(result['quality_admission'] == 'NOT_EVALUATED' and result['state_unchanged'] is True, 'worker_state_and_quality_scope')
        audit.check(type(result['stage0_cases_completed']) is int and result['stage0_cases_completed'] == 1
                    and type(result['distinct_coverage_additions']) is int and result['distinct_coverage_additions'] == 0
                    and result['full_eight_case_run_completed'] is False and parent['stage0_cases_completed'] == 1,
                    'single_replay_adds_no_distinct_coverage')
        audit.check(result['expected_adam_step'] == 1510 and result['adam_parameter_count'] == 552
                    and result['epoch'] == 10, 'complete_E9_Adam_and_evaluation_epoch')
        budget = protocol['budget']
        audit.check(parent['deadline_seconds'] == budget['wall_time_seconds'] == 1800, 'fixed_parent_deadline')
        for source, field, cap in ((parent, 'elapsed_parent_seconds', 1800),
                (result, 'worker_elapsed_seconds', 1800), (result, 'elapsed_since_parent_start_seconds', 1800),
                (result, 'peak_host_rss_bytes_process', budget['host_rss_bytes']),
                (result, 'peak_cuda_allocated_bytes_process', budget['cuda_allocated_bytes'])):
            audit.check(finite(source[field]) and 0 < source[field] <= cap, 'resource/' + field)
        audit.check(result['worker_elapsed_seconds'] <= result['elapsed_since_parent_start_seconds'] <= parent['elapsed_parent_seconds'],
                    'elapsed_time_nesting')
        audit.check(finite(result['peak_cuda_reserved_bytes_process'])
                    and result['peak_cuda_reserved_bytes_process'] >= result['peak_cuda_allocated_bytes_process'], 'cuda_reserved_peak_consistency')
        audit.check(type(result['counts']['total']) is int and result['counts']['total'] == 9000
                    and result['counts']['checkpoint_model_forward_calls_total'] == 8000
                    and result['counts']['checkpoint_forward_network_calls'] == 1000, 'complete_field_calls')
        report_binding = result['report']
        audit.check(report_binding['path'] == CASE_ID + '.json', 'report_filename')
        report_path = safe_file(output, report_binding['path'])
        audit.check(sha(report_path) == report_binding['sha256'], 'saved_report_identity')
        report = read(report_path)
        audit.check(report['case'] == protocol['case'] and report['protocol_sha256'] == protocol_sha256, 'case_report_identity')
        audit.check(report['state_unchanged'] is True and report['optimizer_updates'] == 0
                    and report['training_authorized'] is False and report['saved_entry_history'] is True
                    and report['full_eight_case_run_completed'] is False
                    and report['quality_admission'] == 'NOT_EVALUATED', 'case_report_completion_and_scope')
        states = report['state_identities']
        audit.check(set(states) == {'model', 'adam', 'execution'} and all(digest(value) for value in states.values())
                    and report['execution_state_sha256'] == states['execution'], 'model_adam_execution_identity_presence')
        audit.check(result['state_identities'] == states and result['array_value_sha256'] == report['array_value_sha256']
                    and result['saved_entry_history'] is True, 'worker_case_state_and_array_bindings')
        reference_binding = protocol['reference']
        reference_report_path = safe_file(protocol_path.parent, reference_binding['report_path'])
        cold_path = safe_file(protocol_path.parent, reference_binding['cold_array_path'])
        audit.check(sha(reference_report_path) == reference_binding['report_sha256']
                    and sha(reference_path) == reference_binding['array_sha256']
                    and sha(cold_path) == reference_binding['cold_array_sha256'], 'frozen_reference_files')
        reference = read(reference_report_path)
        verify_science(report, reference, audit)
        artifacts = report['artifacts_sha256']
        expected_paths = {CASE_ID + '.npy', CASE_ID + '.history.npy'}
        audit.check(set(artifacts) == expected_paths and result['artifacts_sha256'] == artifacts, 'complete_array_artifact_bindings')
        for relative, identity in artifacts.items():
            audit.check(digest(identity) and sha(safe_file(output, relative)) == identity, 'array_file_identity/' + relative)
        generated = load_array(safe_file(output, CASE_ID + '.npy'), (1, 40, 192))
        entry = load_array(safe_file(output, CASE_ID + '.history.npy'), (1, 20, 192))
        original = load_array(reference_path, (1, 40, 192))
        cold = load_array(cold_path, (1, 60, 192))
        audit.check(generated.tobytes() == original.tobytes(), 'committed_bitwise_archived_self')
        audit.check(entry.tobytes() == cold[:, 10:30].tobytes(), 'entry_history_bitwise_archived_cold_10_30')
        array_hashes = {'committed': array_value_hash(generated), 'entry_history': array_value_hash(entry)}
        audit.check(report['array_value_sha256'] == array_hashes, 'array_value_identity')
        with np.load(inputs_path, allow_pickle=False) as source:
            bank = {key: source[key] for key in source.files}
        case = protocol['case']
        start, stop = case['score_relative_frames']
        target = bank['gt_normalized'][case['source_index'], start:stop][None]
        target_history = bank['gt_normalized'][case['source_index'], 10:30][None]
        metrics = independent_metrics(generated, target, entry, target_history, bank, root)
        compare_physical(report['metrics'], metrics, audit)
        audit.check(type(report['gradients']['cpu_storage_bytes']) is int
                    and 0 < report['gradients']['cpu_storage_bytes'] <= budget['cpu_gradient_storage_bytes']
                    and result['cpu_gradient_storage_bytes'] == report['gradients']['cpu_storage_bytes'], 'cpu_gradient_storage_cap')
        journal_path = output / 'phase_journal.jsonl'
        audit.check(sha(journal_path) == result['phase_journal_sha256'], 'journal_file_identity')
        audit.check(parent['phase_journal_head_sha256'] == result['phase_journal_head_sha256'], 'parent_seals_journal_head')
        journal = read_journal(journal_path, protocol_sha256, result['phase_journal_head_sha256'])
        by_stage = {row['stage']: row for row in journal}
        state_row = by_stage['state_verified']
        audit.check(report['phase_journal_head_sha256'] == state_row['record_sha256']
                    and state_row['details']['state_identities'] == states
                    and state_row['details']['array_value_sha256'] == array_hashes, 'state_verified_seals_report_and_values')
        audit.check(by_stage['ownership_finished']['details']['additional_field_calls'] == 0, 'ownership_no_recompute')
        audit.check(by_stage['pairwise_finished']['details']['pair_count'] == 45, 'pairwise_journal_45_pairs')
        audit.check(journal[-1]['details']['artifacts_sha256'] == artifacts
                    and journal[-1]['details']['report'] == report_binding, 'artifacts_saved_seals_artifacts')
        timing = report['timing_seconds']
        audit.check(set(timing) == {'cfm_forward_and_two_gradients', 'ordinary_rollout', 'checkpointed_rollout_forward',
                    'gradient_probes_and_components', 'component_gradients', 'ownership', 'history_probe',
                    'pairwise_report', 'whole_case'}, 'complete_case_timing_fields')
        scalar_timing = {key: value for key, value in timing.items() if key != 'component_gradients'}
        audit.check(all(finite(value) and 0 <= value <= result['worker_elapsed_seconds'] for value in scalar_timing.values())
                    and set(timing['component_gradients']) == set(COMPONENTS)
                    and all(finite(value) and 0 <= value <= timing['gradient_probes_and_components']
                            for value in timing['component_gradients'].values()), 'complete_case_timing_domains')
        audit.check(sum(timing['component_gradients'].values()) + timing['ownership'] + timing['history_probe']
                    <= timing['gradient_probes_and_components'] + 1e-5, 'backward_time_decomposition')
        wrapper = result['timing_seconds']
        audit.check(set(wrapper) == {'evaluator_verified', 'evaluator_diagnostics', 'state_verification_and_wrapper_overhead',
                    'save_and_bind_artifacts', 'worker_validation_imports_loading'}
                    and all(finite(value) and 0 <= value <= result['worker_elapsed_seconds'] for value in wrapper.values())
                    and wrapper['evaluator_diagnostics'] == timing['whole_case'], 'wrapper_timing_fields_and_domains')
        audit.check(math.isclose(wrapper['evaluator_verified'], wrapper['evaluator_diagnostics']
                    + wrapper['state_verification_and_wrapper_overhead'], rel_tol=1e-12, abs_tol=1e-9)
                    and wrapper['evaluator_verified'] + wrapper['save_and_bind_artifacts']
                    + wrapper['worker_validation_imports_loading'] <= result['worker_elapsed_seconds'] + 1e-5,
                    'worker_time_decomposition')
        audit.observations.update(independent_component_regions=24, independent_entry_regions_restored=14,
            independently_recomputed_metrics=metrics, committed_reference_max_abs=float(np.abs(generated - original).max()),
            entry_history_reference_max_abs=float(np.abs(entry - cold[:, 10:30]).max()),
            gradient_components_compared=10, gradient_pairs_compared=45, evaluator_phases_checked=20,
            total_journal_phases=len(journal), timing_seconds=timing,
            worker_elapsed_seconds=result['worker_elapsed_seconds'], parent_elapsed_seconds=parent['elapsed_parent_seconds'],
            archived_reference_whole_case_seconds=reference['timing_seconds']['whole_case'])
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, EOFError) as exc:
        audit.check(False, 'malformed_missing_or_unverifiable_artifact', type(exc).__name__ + ': ' + str(exc))
    review_result.update(status='PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY' if not audit.failures else 'FAIL_NOT_VERIFIED',
        checks_performed=audit.checked, failures=audit.failures, science_numeric_comparisons=audit.science_numeric,
        independent_numeric_comparisons=audit.numeric, observations=audit.observations,
        tolerance={'science': {'rtol': SCIENCE_RTOL, 'atol': SCIENCE_ATOL},
                   'independent_physical': {'domain': 'RMS', 'rtol': physical_review.RMS_RTOL,
                    'atol_rule': '2e-6 * 15**derivative_order', 'mse_transform': 'sqrt'}, 'arrays': 'bitwise'})
    return review_result


def review(protocol_path, run_directory, *, root=ROOT):
    from assets.prepare_v5_rollout_fullcase import validate_protocol
    protocol, _, inputs_path, reference_path = validate_protocol(Path(protocol_path), root=Path(root))
    return _review_validated(protocol, Path(protocol_path), run_directory, inputs_path, reference_path, root=Path(root))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = review(args.protocol, args.run_dir, root=args.root)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        result = {'status': 'FAIL_NOT_VERIFIED', 'reason': str(exc), 'training_authorized': False,
                  'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED'}
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'checks_performed': result.get('checks_performed', 0),
                      'failures': len(result.get('failures', [])), 'out': str(args.out.resolve()),
                      'training_authorized': False}))
    return 0 if result['status'] == 'PASS_COMPLETE_SINGLE_CASE_REPLAY_ONLY' else 1


if __name__ == '__main__':
    raise SystemExit(main())
