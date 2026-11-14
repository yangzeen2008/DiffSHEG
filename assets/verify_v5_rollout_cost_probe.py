"""Independent, model-free review of the bounded E156 ownership-cost probe.

Hashes bind the archived observations; they are not authenticated signatures.
State hashes and runtime autograd assertions cannot establish raw parameter
gradient equivalence. This probe never adds a completed stage-0 case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE_ID = '2_scott_0_26_26/144123/self_history'
STAGES = ('worker_started', 'validated', 'runtime_ready', 'state_loaded',
          'state_before_verified', 'checkpoint_forward', 'optimized_before',
          'legacy_chunk_0', 'legacy_chunk_1', 'legacy_chunk_2', 'legacy_chunk_3',
          'legacy_finished', 'optimized_after', 'raw_local_jacobian_capture', 'reference_verified',
          'state_verified', 'arrays_saved')
STAGE_CALLS = (0, 0, 0, 0, 0, 1000, 1000, 1600, 2000, 2200, 2200, 2200,
               2200, 2200, 2200, 2200, 2200)
COUNTS = {'checkpoint_forward': 1000, 'optimized_before': 0,
          'legacy_by_chunk': [600, 400, 200, 0], 'legacy_total': 1200,
          'optimized_after': 0, 'raw_local_jacobian_capture': 0, 'total': 2200}
LIMITATIONS = [
    'State identity hashes are worker observations; weights, Adam, RNG and raw parameter gradients are not independently replayed.',
    'This local ownership-cost probe does not measure the ten parameter VJPs, cached pairwise-report speed or full CUDA gradient equivalence.',
    'This probe adds zero completed stage-0 cases; real coverage remains 3/8 and training is not admitted.',
    'File and journal hashes detect alteration relative to saved receipts, not malicious replacement of the entire archive.',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    def reject(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'),
                      object_pairs_hook=unique_pairs, parse_constant=reject)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False)


def safe_file(directory, relative):
    require(isinstance(relative, str) and relative, 'Missing relative artifact path')
    value = PurePosixPath(relative)
    require(not value.is_absolute() and '..' not in value.parts and '\\' not in relative
            and ':' not in relative and value.as_posix() == relative,
            'Unsafe or noncanonical artifact path')
    base = Path(directory).resolve()
    path = (base / relative).resolve()
    require(path != base and base in path.parents, 'Artifact escapes its archive directory')
    return path


def array_value_hash(array):
    value = hashlib.sha256()
    value.update(str((str(array.dtype), array.shape)).encode())
    value.update(array.tobytes())
    return value.hexdigest()


def load_array(path, shape):
    array = np.load(path, allow_pickle=False)
    require(isinstance(array, np.ndarray) and array.dtype == np.dtype('float32')
            and array.shape == shape, 'Unexpected float32 array shape: ' + str(path))
    require(bool(np.isfinite(array).all()), 'Nonfinite array: ' + str(path))
    return array


def read_journal(path, protocol_sha256, expected_head):
    """Recompute the hash chain without importing the torch runtime helper."""
    require(digest(expected_head), 'Invalid completion journal head')
    fields = {'schema_version', 'protocol_sha256', 'seq', 'case_id', 'stage',
              'elapsed_seconds', 'field_calls', 'details', 'previous_record_sha256',
              'record_sha256'}
    records, head, elapsed, calls = [], '0' * 64, 0., 0
    with Path(path).open(encoding='utf-8', newline='') as stream:
        for line in stream:
            require(line.endswith('\n'), 'Truncated phase journal record')
            entry = json.loads(line, object_pairs_hook=unique_pairs,
                               parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            require(isinstance(entry, dict) and set(entry) == fields, 'Journal field mismatch')
            require(type(entry['schema_version']) is int and entry['schema_version'] == 1,
                    'Journal schema mismatch')
            require(entry['protocol_sha256'] == protocol_sha256, 'Journal protocol mismatch')
            require(type(entry['seq']) is int and entry['seq'] == len(records) + 1,
                    'Journal sequence mismatch')
            require(entry['case_id'] == CASE_ID and isinstance(entry['details'], dict),
                    'Journal case/details mismatch')
            require(finite(entry['elapsed_seconds']) and elapsed <= entry['elapsed_seconds'] <= 600,
                    'Journal elapsed time invalid')
            require(type(entry['field_calls']) is int and calls <= entry['field_calls'] <= 2200,
                    'Journal field-call count invalid')
            require(entry['previous_record_sha256'] == head, 'Journal chain mismatch')
            payload = {key: value for key, value in entry.items() if key != 'record_sha256'}
            actual = hashlib.sha256(canonical(payload).encode('ascii')).hexdigest()
            require(entry['record_sha256'] == actual, 'Journal record digest mismatch')
            records.append(entry)
            head, elapsed, calls = actual, entry['elapsed_seconds'], entry['field_calls']
    require(head == expected_head, 'Journal receipt head mismatch or trailing records removed')
    require(tuple(row['stage'] for row in records) == STAGES, 'Journal stage coverage/order mismatch')
    require(tuple(row['field_calls'] for row in records) == STAGE_CALLS,
            'Journal phase field-call decomposition mismatch')
    return records


class Audit:
    def __init__(self):
        self.checked, self.failures, self.observations = 0, [], {}

    def check(self, condition, label):
        self.checked += 1
        if not condition:
            self.failures.append(label)
        return bool(condition)


def verify_probes(probes, audit):
    require(isinstance(probes, dict) and set(probes) == {'optimized_before', 'legacy', 'optimized_after'},
            'Probe branch coverage mismatch')
    expected_mask = np.zeros((1, 34, 192), np.float32)
    expected_mask[:, 20:30] = 1
    mask_l1 = float(np.abs(expected_mask).sum())
    for kind, rows in probes.items():
        require(isinstance(rows, list) and len(rows) == 4, 'Probe chunk coverage mismatch')
        for index, row in enumerate(rows):
            prefix = kind + '/' + str(index)
            audit.check(type(row['local_gradient_l1']) in (int, float)
                        and row['local_gradient_l1'] == mask_l1, prefix + ': local mask L1')
            audit.check(type(row['lookahead_output_gradient_max']) in (int, float)
                        and row['lookahead_output_gradient_max'] == 0, prefix + ': no lookahead gradient')
            extra = [600, 400, 200, 0][index] if kind == 'legacy' else 0
            audit.check(type(row['extra_field_calls']) is int and row['extra_field_calls'] == extra,
                        prefix + ': added field calls')
            if kind != 'legacy':
                route = [mask_l1 if j == index else 0. for j in range(4)]
                audit.check(row['piece_route_gradient_l1'] == route, prefix + ': one-to-one piece route')
                audit.check(row['commit_slice'] == [20, 30], prefix + ': frozen commit slice')
    audit.check(probes['optimized_before'] == probes['optimized_after'],
                'Repeated optimized observations remain identical after legacy replay')


def verify_raw_jacobians(output, result, audit):
    metadata = result['raw_jacobians']
    require(metadata['path'] == 'raw_jacobians.npz', 'Unexpected raw Jacobian archive filename')
    path = safe_file(output, metadata['path'])
    audit.check(digest(metadata['sha256']) and sha(path) == metadata['sha256'],
                'Saved raw local Jacobian archive identity')
    shape = (4, 1, 34, 192)
    local = np.zeros(shape, np.float32)
    local[:, :, 20:30] = 1
    routes = np.zeros((4, 4, 1, 10, 192), np.float32)
    for index in range(4):
        routes[index, index] = 1
    with np.load(path, allow_pickle=False) as archive:
        require(len(archive.files) == 3
                and set(archive.files) == {'legacy_local', 'optimized_local', 'optimized_routes'},
                'Raw local Jacobian archive coverage mismatch')
        for key, expected in [('legacy_local', local), ('optimized_local', local),
                              ('optimized_routes', routes)]:
            value = archive[key]
            require(value.dtype == np.dtype('float32') and value.shape == expected.shape
                    and bool(np.isfinite(value).all()), 'Invalid raw local Jacobian: ' + key)
            audit.check(bool(np.array_equal(value, expected)),
                        key + ': exact independent NumPy slice/route mask')
            audit.check(digest(metadata['value_sha256'][key])
                        and array_value_hash(value) == metadata['value_sha256'][key],
                        key + ': independent raw value identity')
    audit.check(set(metadata['value_sha256']) == {'legacy_local', 'optimized_local', 'optimized_routes'}
                and metadata['value_sha256'] == result['raw_jacobians_value_sha256'],
                'All raw Jacobian value identities bound to report')
    audit.observations['raw_local_jacobian_values_checked'] = int(local.size * 2 + routes.size)


def _review_validated(protocol, protocol_path, run_directory, reference_path, *,
                      parent_receipt_path=None, cold_reference_path=None):
    """Review an already validated frozen packet; the public entry validates it."""
    audit = Audit()
    protocol_sha256 = sha(protocol_path)
    output = Path(run_directory).resolve()
    report = {'schema_version': 1, 'status': 'FAIL_NOT_VERIFIED',
              'protocol_sha256': protocol_sha256, 'case_id': CASE_ID,
              'stage0_cases_completed': 0, 'real_stage0_coverage': {'completed': 3, 'required': 8},
              'full_eight_case_run_completed': False, 'optimizer_updates': 0,
              'training_authorized': False, 'quality_admission': 'NOT_EVALUATED',
              'limitations': list(LIMITATIONS)}
    try:
        for name in ('watchdog_stop.json', 'stopped.json', 'stop.json', 'worker_error.json'):
            audit.check(not (output / name).exists(), 'No incomplete/stop receipt: ' + name)
        result_path = safe_file(output, 'result.json')
        result = read(result_path)
        parent_path = (Path(parent_receipt_path).resolve() if parent_receipt_path is not None
                       else safe_file(output, 'parent_receipt.json'))
        parent = read(parent_path)
        audit.check(result['status'] == 'LOCAL_OWNERSHIP_PROBE_COMPLETE_REQUIRES_REVIEW',
                    'Worker success status')
        audit.check(result['protocol_sha256'] == protocol_sha256, 'Worker protocol identity')
        audit.check(result['case'] == protocol['case'] and result['case']['case_id'] == CASE_ID,
                    'Unique frozen Scott/144123/self-history case')
        for key, value in [('stage0_cases_completed', 0), ('optimizer_updates', 0),
                           ('full_eight_case_run_completed', False), ('training_authorized', False),
                           ('quality_admission', 'NOT_EVALUATED')]:
            audit.check(type(result[key]) is type(value) and result[key] == value,
                        'Worker scope: ' + key)
        audit.check(canonical(result['counts']) == canonical(COUNTS),
                    'Exact 1000 + 0 + 1200 + 0 field-call decomposition')
        audit.check(result['expected_adam_step'] == 1510 and type(result['expected_adam_step']) is int,
                    'Frozen Adam step 1510')
        audit.check(result['adam_parameter_count'] == 552 and type(result['adam_parameter_count']) is int,
                    'Complete 552-parameter Adam declaration')
        states = result['state_before'], result['state_after']
        for index, state in enumerate(states):
            audit.check(isinstance(state, dict) and set(state) == {'model', 'adam', 'execution', 'grad'}
                        and all(digest(value) for value in state.values()),
                        'Complete state identity declaration ' + str(index))
        audit.check(states[0] == states[1], 'Model/Adam/execution/grad identities unchanged')
        audit.check(result['state_unchanged'] is True, 'Verified state unchanged declaration')
        verify_probes(result['probes'], audit)
        verify_raw_jacobians(output, result, audit)

        arrays = result['arrays']
        require(isinstance(arrays, dict) and set(arrays) == {'committed', 'entry_history'},
                'Saved array coverage mismatch')
        values = {}
        for name, shape in [('committed', (1, 40, 192)), ('entry_history', (1, 20, 192))]:
            metadata = arrays[name]
            require(metadata['path'] == name + '.npy', 'Unexpected saved array filename')
            path = safe_file(output, metadata['path'])
            audit.check(digest(metadata['sha256']) and sha(path) == metadata['sha256'],
                        name + ': exact file identity')
            array = values[name] = load_array(path, shape)
            audit.check(digest(metadata['value_sha256'])
                        and array_value_hash(array) == metadata['value_sha256'],
                        name + ': independently recomputed dtype/shape/value identity')
        value_hashes = {name: array_value_hash(value) for name, value in values.items()}
        audit.check(result['array_value_sha256'] == value_hashes,
                    'All generated array value identities bound to report')
        audit.check(sha(reference_path) == protocol['reference']['array_sha256']
                    == result['reference_array_sha256'], 'Archived v1 self-history reference identity')
        reference = load_array(reference_path, (1, 40, 192))
        difference = float(np.abs(values['committed'].astype(np.float64) - reference).max())
        audit.check(difference <= 1e-5, 'Committed output matches archived v1 at absolute 1e-5')
        worker_difference = float(np.abs(values['committed'] - reference).max())
        audit.check(finite(result['reference_max_abs']) and result['reference_max_abs'] == worker_difference,
                    'Reference difference independently recomputed')
        audit.observations['committed_reference_max_abs'] = difference
        audit.observations['committed_reference_bitwise_equal'] = bool(np.array_equal(values['committed'], reference))
        if cold_reference_path is not None:
            audit.check(sha(cold_reference_path) == protocol['reference']['cold_array_sha256'],
                        'Archived same-seed cold warmup reference identity')
            cold = load_array(cold_reference_path, (1, 60, 192))
            history_difference = float(np.abs(values['entry_history'].astype(np.float64)
                                             - cold[:, 10:30]).max())
            audit.check(history_difference <= 1e-5,
                        'Actual entry history matches archived same-seed cold warmup frames 10:30')
            audit.observations['entry_history_reference_max_abs'] = history_difference
        else:
            report['limitations'].append('No independently bound cold warmup reference was supplied; entry history is checked only for shape, finiteness and hash identity.')

        journal_path = safe_file(output, 'phase_journal.jsonl')
        audit.check(digest(result['phase_journal_sha256'])
                    and sha(journal_path) == result['phase_journal_sha256'], 'Journal file identity')
        records = read_journal(journal_path, protocol_sha256, result['phase_journal_head_sha256'])
        audit.check(True, 'Strict journal schema/hash chain/head/phase order and call counts')
        phases = {record['stage']: record for record in records}
        audit.check(phases['state_before_verified']['details']['state_identities'] == states[0]
                    and phases['state_verified']['details']['state_identities'] == states[1],
                    'Journal state observations agree with report')
        for name in ('optimized_before', 'optimized_after'):
            audit.check(phases[name]['details']['checks'] == result['probes'][name],
                        'Journal probe observations agree: ' + name)
        for index in range(4):
            audit.check(phases['legacy_chunk_' + str(index)]['details']['check']
                        == result['probes']['legacy'][index], 'Journal legacy observation ' + str(index))
        audit.check(phases['arrays_saved']['details']['arrays'] == result['arrays'],
                    'Journal array identity observations agree')
        audit.check(phases['arrays_saved']['details']['raw_jacobians'] == result['raw_jacobians'],
                    'Journal raw Jacobian archive identity agrees')
        audit.check(phases['state_verified']['details']['array_value_sha256'] == value_hashes
                    and phases['state_verified']['details']['raw_jacobians_value_sha256']
                    == result['raw_jacobians_value_sha256'],
                    'State verification journal binds generated and raw Jacobian values')
        audit.check(parent['status'] == 'WORKER_COMPLETED_REQUIRES_REVIEW', 'Parent completion status')
        audit.check(type(parent['child_exit_code']) is int and parent['child_exit_code'] == 0,
                    'Parent observed successful child exit')
        audit.check(parent['protocol_sha256'] == protocol_sha256, 'Parent protocol identity')
        audit.check(parent['result_sha256'] == sha(result_path), 'Parent bound worker result identity')
        audit.check(parent['phase_journal_head_sha256'] == result['phase_journal_head_sha256'],
                    'Parent bound final journal head')
        audit.check(type(parent['optimizer_updates']) is int and parent['optimizer_updates'] == 0
                    and parent['training_authorized'] is False, 'Parent zero-update scope')
        audit.check(type(parent['deadline_seconds']) is int and parent['deadline_seconds'] == 600,
                    'Parent frozen 600-second deadline')
        elapsed = parent['elapsed_parent_seconds']
        audit.check(finite(elapsed) and 0 <= elapsed <= 600, 'Whole parent lifecycle within 600 seconds')
        audit.check(records[-1]['elapsed_seconds'] <= elapsed,
                    'Journal observation fits within parent lifecycle')
        times = result['timing_seconds']
        timing_keys = {'checkpoint_forward', 'optimized_before', 'legacy_total', 'legacy_by_chunk',
                       'optimized_after', 'final_state_hash', 'evaluate_probe', 'raw_local_jacobian_capture'}
        require(isinstance(times, dict) and set(times) == timing_keys,
                'Phase timing coverage mismatch')
        require(isinstance(times['legacy_by_chunk'], list) and len(times['legacy_by_chunk']) == 4,
                'Legacy chunk timing coverage mismatch')
        durations = [value for key, value in times.items() if key != 'legacy_by_chunk']
        durations.extend(times['legacy_by_chunk'])
        audit.check(all(finite(value) and 0 <= value <= elapsed for value in durations),
                    'All phase durations finite and within parent lifecycle')
        audit.check(sum(times['legacy_by_chunk']) <= times['legacy_total'],
                    'Legacy chunk timing fits enclosing phase')
        phases_total = sum(times[key] for key in ('checkpoint_forward', 'optimized_before', 'legacy_total',
                           'optimized_after', 'final_state_hash', 'raw_local_jacobian_capture'))
        audit.check(phases_total <= times['evaluate_probe'], 'Non-overlapping phases fit evaluator timing')
        worker_elapsed = result['worker_elapsed_seconds']
        since_parent = result['elapsed_since_parent_start_seconds']
        audit.check(finite(worker_elapsed) and finite(since_parent)
                    and times['evaluate_probe'] <= worker_elapsed <= since_parent <= elapsed,
                    'Evaluator/worker/parent elapsed chronology')
        for key in ('peak_host_rss_bytes_process', 'peak_cuda_allocated_bytes_process',
                    'peak_cuda_reserved_bytes_process'):
            audit.check(type(result[key]) is int and result[key] >= 0, 'Resource observation type: ' + key)
        audit.check(result['peak_host_rss_bytes_process'] <= 32 * 2**30, 'Observed host RSS within cap')
        audit.check(result['peak_cuda_allocated_bytes_process'] <= 32 * 2**30, 'Observed CUDA allocation within cap')
        audit.check(result['peak_cuda_allocated_bytes_process'] <= result['peak_cuda_reserved_bytes_process'],
                    'Observed CUDA allocation does not exceed reserved peak')
        audit.observations.update({'elapsed_parent_seconds': elapsed, 'field_calls': COUNTS,
                                   'timing_seconds': times,
                                   'phase_journal_head_sha256': result['phase_journal_head_sha256']})
    except (ValueError, TypeError, KeyError, OSError, AttributeError, EOFError, BadZipFile) as error:
        audit.check(False, 'Incomplete, malformed or unsafe evidence: ' + str(error))
    report.update({'checked_assertions': audit.checked, 'failures': audit.failures,
                   'observations': audit.observations})
    if not audit.failures:
        report['status'] = 'PASS_LOCAL_OWNERSHIP_COST_PROBE_ONLY'
    return report


def review(protocol_path, run_directory, *, root=ROOT, parent_receipt_path=None):
    # Importing preparation hashes files but never deserializes a checkpoint.
    from assets.prepare_v5_rollout_cost_probe import validate_protocol
    protocol, _old, _inputs, reference = validate_protocol(protocol_path, root=Path(root))
    cold = safe_file(Path(protocol_path).resolve().parent, protocol['reference']['cold_array_path'])
    return _review_validated(protocol, protocol_path, run_directory, reference,
                             parent_receipt_path=parent_receipt_path, cold_reference_path=cold)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--run-directory', required=True, type=Path)
    parser.add_argument('--parent-receipt', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    report = review(args.protocol, args.run_directory, parent_receipt_path=args.parent_receipt)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(encoded)
    print(encoded, end='')
    return 0 if not report['failures'] else 2


if __name__ == '__main__':
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
