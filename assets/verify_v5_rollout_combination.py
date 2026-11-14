"""Model-free E161 review of saved float32 gradients; imports neither torch nor a model."""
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
from assets import prepare_v5_rollout_combination as prep

PATHS = ('combined', 'reference')
STAGES = ('original_total', 'rollout_weighted', 'total')
RAW_SCHEMA = 'rollout_combination_raw_gradients_v1'
INDEX_SCHEMA = 'rollout_combination_raw_index_v1'
PARAMETER_COUNT = 552
LIMITATIONS = [
    'This is zero-update engineering equivalence and cost review, not quality or training admission.',
    'Complete model/Adam/execution states and post-original buffers remain worker hash observations, not independently replayed payloads.',
    'Artifact digests detect modifications relative to receipts, not malicious replacement of an entire archive.',
    'Two overlapping cases on one open training clip are not independent generalization samples.',
]


def read_json(path):
    path = Path(path)
    prep.require(path.stat().st_size <= 16 * 2**20, 'Oversized JSON evidence')
    value = prep.read(path)
    def finite_tree(item):
        if isinstance(item, dict):
            return all(finite_tree(child) for child in item.values())
        if isinstance(item, list):
            return all(finite_tree(child) for child in item)
        return not isinstance(item, float) or math.isfinite(item)
    prep.require(finite_tree(value), 'Nonfinite JSON evidence')
    return value


def array_value_sha256(array):
    if array is None:
        return hashlib.sha256(repr(('NoneType', None)).encode()).hexdigest()
    value = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(str((str(value.dtype), value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _array(value):
    # Duck typing supports detached CPU torch tensors without importing torch.
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _file_entry(base, path):
    return {'path': Path(path).relative_to(base).as_posix(), 'sha256': prep.sha(path),
            'bytes': Path(path).stat().st_size}


def _descriptor(descriptor):
    prep.require(isinstance(descriptor, dict) and set(descriptor) == {'name', 'shape', 'dtype', 'numel'},
                 'Raw parameter descriptor fields differ')
    prep.require(isinstance(descriptor['name'], str) and bool(descriptor['name'])
                 and isinstance(descriptor['shape'], list)
                 and all(type(v) is int and v > 0 for v in descriptor['shape'])
                 and descriptor['dtype'] == 'float32' and type(descriptor['numel']) is int
                 and descriptor['numel'] == math.prod(descriptor['shape']), 'Invalid float32 parameter descriptor')


def save_case(output, case, report, generated, entry, raw, *, protocol_sha256):
    """Exclusive split NPY files; no pickle, silent overwrite, or concatenated banks."""
    base = Path(output).resolve()
    prep.require(case in prep.selected_cases() and prep.valid_digest(protocol_sha256), 'Unknown case/protocol')
    mode = case['mode']
    directory = prep.confined(base, 'cases/' + mode)
    prep.require(not directory.exists(), 'Preserve previously saved case')
    prep.require(raw.get('schema') == RAW_SCHEMA and set(raw) == {'schema', 'parameters', 'gradients'}, 'Raw schema differs')
    descriptors = raw['parameters']
    prep.require(isinstance(descriptors, list) and len(descriptors) == PARAMETER_COUNT, 'Incomplete parameter coverage')
    for item in descriptors:
        _descriptor(item)
    names = [item['name'] for item in descriptors]
    prep.require(len(set(names)) == len(names) and set(raw['gradients']) == set(PATHS), 'Duplicate parameter/path')
    expected_bytes = 0
    for path in PATHS:
        prep.require(set(raw['gradients'][path]) == set(STAGES), 'Raw stages differ')
        for stage in STAGES:
            values = raw['gradients'][path][stage]
            prep.require(set(values) == set(names), 'Raw parameter names differ')
            for descriptor in descriptors:
                value = values[descriptor['name']]
                if value is not None:
                    array = _array(value)
                    prep.require(array.dtype == np.float32 and list(array.shape) == descriptor['shape']
                                 and bool(np.isfinite(array).all()), 'Invalid raw gradient value')
                    expected_bytes += array.nbytes
    prep.require(expected_bytes <= prep.BUDGET['cpu_gradient_storage_bytes'], 'Raw CPU gradient budget exceeded')
    directory.mkdir(parents=True, exist_ok=False)
    files, gradients = [], {}
    for path in PATHS:
        gradients[path] = {}
        for stage in STAGES:
            gradients[path][stage] = []
            for index, descriptor in enumerate(descriptors):
                value = raw['gradients'][path][stage][descriptor['name']]
                if value is None:
                    gradients[path][stage].append(None)
                    continue
                target = directory / 'raw' / path / stage / ('p%04d.npy' % index)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    np.save(stream, _array(value), allow_pickle=False)
                item = _file_entry(directory, target)
                gradients[path][stage].append(item)
                files.append(target)
    index = {'schema': INDEX_SCHEMA, 'protocol_sha256': protocol_sha256, 'case_id': case['case_id'],
             'parameters': descriptors, 'gradients': gradients, 'array_bytes': expected_bytes}
    _write_json(directory / 'raw_index.json', index)
    if entry is None:
        prep.require(case['mode'] == 'cold_start', 'Self history entry is missing')
        entry = np.empty((1, 0, 192), dtype=np.float32)
    for name, value in [('generated.npy', generated), ('entry_history.npy', entry)]:
        with (directory / name).open('xb') as stream:
            np.save(stream, _array(value), allow_pickle=False)
    _write_json(directory / 'report.json', report)
    return {'case_id': case['case_id'], 'report': _file_entry(base, directory / 'report.json'),
            'generated': _file_entry(base, directory / 'generated.npy'),
            'entry_history': _file_entry(base, directory / 'entry_history.npy'),
            'raw_index': _file_entry(base, directory / 'raw_index.json')}


def _bound_file(base, item):
    prep.require(isinstance(item, dict) and set(item) == {'path', 'sha256', 'bytes'}
                 and prep.valid_digest(item['sha256']) and type(item['bytes']) is int and item['bytes'] > 0,
                 'Artifact descriptor invalid')
    path = prep.confined(base, item['path'])
    prep.require(path.is_file() and path.stat().st_size == item['bytes'] and prep.sha(path) == item['sha256'],
                 'Artifact digest/size differs: ' + item['path'])
    return path


def _load_npy(path, descriptor=None):
    # mmap bounds live memory; NPY header or payload truncation must fail closed.
    array = np.load(path, allow_pickle=False, mmap_mode='r')
    prep.require(isinstance(array, np.ndarray) and array.dtype == np.float32, 'Expected float32 NPY')
    if descriptor is not None:
        prep.require(list(array.shape) == descriptor['shape'], 'Raw gradient shape differs')
    prep.require(array.offset + array.nbytes == Path(path).stat().st_size, 'NPY payload size/trailing bytes differ')
    prep.require(bool(np.isfinite(array).all()), 'Nonfinite array')
    return array


def verify_raw(index_path, *, case_id, protocol_sha256):
    """Read six vectors a parameter at a time; independently reconstruct totals."""
    path = Path(index_path)
    index = read_json(path)
    prep.require(set(index) == {'schema', 'protocol_sha256', 'case_id', 'parameters', 'gradients', 'array_bytes'}
                 and index['schema'] == INDEX_SCHEMA and index['case_id'] == case_id
                 and index['protocol_sha256'] == protocol_sha256, 'Raw index identity/schema differs')
    descriptors = index['parameters']
    prep.require(isinstance(descriptors, list) and len(descriptors) == PARAMETER_COUNT, 'Incomplete raw parameters')
    for descriptor in descriptors:
        _descriptor(descriptor)
    prep.require(len({d['name'] for d in descriptors}) == len(descriptors), 'Duplicate raw parameter names')
    gradients = index['gradients']
    prep.require(set(gradients) == set(PATHS), 'Raw path coverage differs')
    files = set()
    for branch in PATHS:
        prep.require(set(gradients[branch]) == set(STAGES), 'Raw stage coverage differs')
        for stage in STAGES:
            prep.require(isinstance(gradients[branch][stage], list)
                         and len(gradients[branch][stage]) == len(descriptors), 'Raw vector truncated')
    estimated = sum(d['numel'] * 4 for i, d in enumerate(descriptors)
                    for branch in PATHS for stage in STAGES if gradients[branch][stage][i] is not None)
    prep.require(estimated <= prep.BUDGET['cpu_gradient_storage_bytes'], 'Declared raw storage budget exceeded')
    coordinate_count, total_bytes, none_count, zero_count = 0, 0, 0, 0
    maxima = {stage: 0.0 for stage in STAGES}
    stage_summary = {stage: {'connected_tensors': 0, 'none_tensors': 0, 'zero_tensors': 0,
                             'coordinate_count': 0, 'parameters': []} for stage in STAGES}
    for i, descriptor in enumerate(descriptors):
        values = {}
        for branch in PATHS:
            values[branch] = {}
            for stage in STAGES:
                item = gradients[branch][stage][i]
                if item is None:
                    value = None
                    none_count += 1
                else:
                    file_path = _bound_file(path.parent, item)
                    prep.require(file_path not in files, 'Duplicate raw gradient file alias')
                    files.add(file_path)
                    value = _load_npy(file_path, descriptor)
                    total_bytes += value.nbytes
                    if not bool(np.any(value)):
                        zero_count += 1
                values[branch][stage] = value
            original, rollout, total = (values[branch][stage] for stage in STAGES)
            if original is None and rollout is None:
                prep.require(total is None, 'None total replaced by connected zero')
            else:
                prep.require(total is not None, 'Connected total replaced by None')
                expected = (np.zeros(descriptor['shape'], dtype=np.float32) if original is None else original.copy())
                if rollout is not None:
                    expected += rollout
                prep.require(bool(np.any(total)) == bool(np.any(expected)),
                             'Composed total zero/nonzero classification differs')
                prep.require(bool(np.allclose(total, expected, rtol=prep.COMPARISON['rtol'], atol=prep.COMPARISON['atol'])),
                             'Saved total is not original+rollout at coordinates')
        for stage in STAGES:
            actual, reference = values['combined'][stage], values['reference'][stage]
            prep.require((actual is None) == (reference is None), 'None/connected topology differs')
            summary = stage_summary[stage]
            row = {'parameter': descriptor['name'], 'elements': descriptor['numel'],
                   'reference_connected': reference is not None, 'actual_connected': actual is not None,
                   'matches': True}
            if actual is None:
                summary['none_tensors'] += 1
                summary['parameters'].append(row)
                continue
            prep.require(bool(np.any(actual)) == bool(np.any(reference)), 'Connected zero/nonzero classification differs')
            prep.require(bool(np.allclose(actual, reference, rtol=prep.COMPARISON['rtol'], atol=prep.COMPARISON['atol'])),
                         'Raw parameter coordinates differ beyond frozen tolerance')
            difference = float(np.abs(actual - reference).max(initial=0))
            maxima[stage] = max(maxima[stage], difference)
            row.update(max_abs_difference=difference, reference_connected_zero=not bool(np.any(reference)),
                       actual_connected_zero=not bool(np.any(actual)))
            summary['parameters'].append(row)
            summary['connected_tensors'] += 1
            summary['zero_tensors'] += int(not bool(np.any(actual)))
            summary['coordinate_count'] += actual.size
            coordinate_count += actual.size
        prep.require(total_bytes <= prep.BUDGET['cpu_gradient_storage_bytes'], 'Raw storage budget exceeded')
    prep.require(type(index['array_bytes']) is int and index['array_bytes'] == total_bytes,
                 'Raw gradient byte accounting differs')
    # No unindexed raw files may silently survive truncation/retargeting.
    prep.require(set((path.parent / 'raw').rglob('*.npy')) == files, 'Raw file inventory differs')
    return {'status': 'PASS_RAW_COORDINATES_ONLY', 'parameters': len(descriptors),
            'coordinates': coordinate_count, 'array_bytes': total_bytes,
            'none_entries': none_count, 'zero_entries': zero_count,
            'max_abs_by_stage': maxima, 'stages': stage_summary}


def verify_case(output, item, case, *, protocol_sha256):
    base = Path(output)
    prep.require(set(item) == {'case_id', 'report', 'generated', 'entry_history', 'raw_index',
                              'elapsed_case_seconds_including_saving'}
                 and item['case_id'] == case['case_id'], 'Case artifact identity differs')
    elapsed_case = item['elapsed_case_seconds_including_saving']
    prep.require(type(elapsed_case) in (int, float) and math.isfinite(elapsed_case)
                 and 0 <= elapsed_case <= prep.BUDGET['case_wall_time_seconds'], 'Saved case elapsed budget exceeded')
    paths = {name: _bound_file(base, item[name]) for name in ('report', 'generated', 'entry_history', 'raw_index')}
    report = read_json(paths['report'])
    prep.require(report.get('schema') == 'rollout_combination_gpu_case_v1'
                 and report.get('case') == case and report.get('protocol_sha256') == protocol_sha256
                 and report.get('device') == 'cuda' and report.get('dtype') == 'float32', 'Actual CUDA case identity missing')
    prep.require(type(report.get('optimizer_updates')) is int and report['optimizer_updates'] == 0
                 and report.get('training_authorized') is False and report.get('quality_admission') == 'NOT_EVALUATED',
                 'Forbidden training or quality promotion')
    prep.require(report.get('recipe_id') == prep.RUNTIME['recipe']
                 and prep.exact_json(report.get('coefficients'), prep.RUNTIME['endpoint_coefficients'])
                 and prep.exact_json(report.get('tolerances'), prep.COMPARISON['parameter_gradients'])
                 and report.get('one_shared_backward') is False
                 and report.get('parameter_grad_assignment') is False and report.get('clip_applied') is False
                 and type(report.get('original_parameter_vjps_per_path')) is int
                 and report['original_parameter_vjps_per_path'] == 1, 'Engineering recipe/VJP semantics differ')
    state = report['state_observations']
    prep.require(set(state['before']) == set(state['after']) == {'model', 'adam', 'execution'}
                 and state['before'] == state['after']
                 and all(prep.valid_digest(value) for value in state['before'].values())
                 and state['unchanged'] is True and report.get('state_unchanged') is True, 'Worker state hash differs')
    b1 = report['b1_sha256']
    prep.require(set(b1) == set(PATHS) and prep.valid_digest(report['b0_sha256'])
                 and prep.valid_digest(b1['combined']) and b1['combined'] == b1['reference'], 'Post-original B1 differs')
    parity = report['parity']
    prep.require(parity['normal_checkpoint_atol'] == prep.COMPARISON['ordinary_checkpoint_output_atol']
                 and len(parity['normal_checkpoint_max_abs_by_window']) == 4
                 and all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1e-5
                         for value in parity['normal_checkpoint_max_abs_by_window'])
                 and all(parity[key] is True for key in ('combined_reference_generated_bitwise',
                       'combined_reference_entry_bitwise', 'combined_reference_b1_bitwise')), 'Output/B1 parity differs')
    generated, entry = _load_npy(paths['generated']), _load_npy(paths['entry_history'])
    cold = case['mode'] == 'cold_start'
    prep.require(generated.shape == (1, 60 if cold else 40, 192)
                 and entry.shape == (1, 0 if cold else 20, 192), 'Generated/entry coverage differs')
    hashes = report['array_value_sha256']
    prep.require(hashes['committed'] == array_value_sha256(generated)
                 and hashes['entry_history'] == array_value_sha256(None if cold else entry), 'Output value hash differs')
    expected = prep.COUNTS[case['mode']]
    counts = {'normal': expected['ordinary'], 'combined': expected['combination'],
              'reference': expected['fresh_reference'], 'total': expected['total_field_calls'],
              'cfm_forward_calls_outside_guard': 2, 'cfm_parameter_vjps_outside_guard': 2,
              'combined_rollout_parameter_vjps': 1, 'reference_rollout_parameter_vjps': 8}
    prep.require(prep.exact_json(report['counts'], counts), 'Fresh-reference call accounting differs')
    expected_phases = {'normal': expected['ordinary'], 'original_combined': 0, 'original_reference': 0,
                       'combined.forward': expected['ordinary'], 'combined.vjp': 800,
                       'reference.forward': expected['ordinary'],
                       **{'reference.vjp.' + component: 800 for component in prep.COMPONENTS}}
    prep.require(prep.exact_json(report.get('field_call_phases'), expected_phases), 'Detailed fresh-reference phases differ')
    cost = {'elapsed_seconds': report['elapsed_case_seconds_including_loading'],
            'host_rss_peak_bytes': report['peak_host_rss_bytes'],
            'cuda_allocated_peak_bytes': report['peak_cuda_allocated_bytes'],
            'cpu_gradient_storage_peak_bytes': report['peak_cpu_gradient_storage_bytes']}
    if 'cost' in report:
        runtime_cost = report['cost']
        for key in cost:
            prep.require(type(runtime_cost.get(key)) in (int, float) and math.isfinite(runtime_cost[key])
                         and 0 <= runtime_cost[key] <= cost[key], 'Runtime cost exceeds outer accounting: ' + key)
    for key, bound in [('elapsed_seconds', prep.BUDGET['case_wall_time_seconds']),
                       ('host_rss_peak_bytes', prep.BUDGET['host_rss_bytes']),
                       ('cuda_allocated_peak_bytes', prep.BUDGET['cuda_allocated_bytes']),
                       ('cpu_gradient_storage_peak_bytes', prep.BUDGET['cpu_gradient_storage_bytes'])]:
        value = cost[key]
        prep.require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= bound, 'Case budget exceeded: ' + key)
    raw = verify_raw(paths['raw_index'], case_id=case['case_id'], protocol_sha256=protocol_sha256)
    prep.require(cost['cpu_gradient_storage_peak_bytes'] >= raw['array_bytes'], 'Reported raw storage peak undercounts saved arrays')
    for stage in STAGES:
        summary = report['gradient_comparison'][stage]
        derived = raw['stages'][stage]
        expected_summary = {'matches': True, 'parameter_tensors': raw['parameters'],
                            'compared_gradient_elements': derived['coordinate_count'],
                            'rtol': prep.COMPARISON['rtol'], 'atol': prep.COMPARISON['atol'],
                            'disconnected_tensors': derived['none_tensors'],
                            'connected_zero_tensors': derived['zero_tensors'],
                            'parameters': derived['parameters']}
        prep.require(prep.exact_json(summary, expected_summary), 'Worker raw-gradient summary differs from coordinates')
        del derived['parameters']
    return {'case_id': case['case_id'], 'raw_review': raw, 'cost': cost, 'field_calls': counts['total']}


def verify_parent_receipt(output, protocol):
    """Bind completed process ownership, both case deadlines and telemetry seal."""
    base = Path(output)
    receipt = read_json(prep.confined(base, 'parent_receipt.json'))
    source_receipt = read_json(prep.confined(base, 'supervisor_receipt.json'))
    prep.require(prep.exact_json(receipt, source_receipt), 'Copied parent/supervisor receipt differs')
    prep.require(type(receipt.get('schema_version')) is int and receipt['schema_version'] == 1
                 and receipt.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW'
                 and receipt.get('completed') is True and type(receipt.get('exit_code')) is int
                 and receipt['exit_code'] == 0 and receipt.get('cleanup_verified') is True
                 and receipt.get('stop_reason') is None
                 and receipt.get('optimizer_updates') == 0 and type(receipt['optimizer_updates']) is int
                 and receipt.get('training_authorized') is False and receipt.get('automatic_retries') == 0
                 and type(receipt['automatic_retries']) is int and receipt.get('budget_extension') is False,
                 'Parent completion/cleanup/zero-update contract missing')
    budget = receipt['budget']
    for key in ('wall_time_seconds', 'case_wall_time_seconds', 'host_rss_bytes',
                'cuda_allocated_bytes', 'cpu_gradient_storage_bytes', 'case_ids',
                'startup_grace_seconds', 'heartbeat_timeout_seconds', 'poll_seconds',
                'terminate_grace_seconds', 'kill_wait_seconds'):
        prep.require(budget.get(key) == protocol['budget'][key]
                     and not isinstance(budget[key], bool), 'Supervisor frozen budget differs: ' + key)
    def number(value):
        return type(value) in (int, float) and math.isfinite(value)
    prep.require(number(receipt.get('elapsed_seconds')) and 0 < receipt['elapsed_seconds'] <= prep.BUDGET['wall_time_seconds'],
                 'Parent wall budget exceeded')
    prep.require(number(receipt.get('started_monotonic')) and number(receipt.get('supervisor_entered_monotonic'))
                 and receipt['started_monotonic'] <= receipt['supervisor_entered_monotonic'], 'Parent time origin invalid')
    for key, cap in [('process_tree_peak_rss_bytes', prep.BUDGET['host_rss_bytes']),
                     ('peak_reported_cuda_allocated_bytes', prep.BUDGET['cuda_allocated_bytes']),
                     ('peak_reported_cpu_gradient_storage_bytes', prep.BUDGET['cpu_gradient_storage_bytes'])]:
        prep.require(type(receipt.get(key)) is int and 0 <= receipt[key] <= cap, 'Parent resource cap exceeded: ' + key)
    timings = receipt['case_timings']
    prep.require(isinstance(timings, list) and len(timings) == 2
                 and [row.get('case_id') for row in timings] == protocol['budget']['case_ids'], 'Parent case coverage differs')
    last_end = receipt['started_monotonic']
    for row in timings:
        prep.require(set(row) == {'case_id', 'started_monotonic', 'ended_monotonic', 'elapsed_seconds'}
                     and all(number(row[k]) for k in ('started_monotonic', 'ended_monotonic', 'elapsed_seconds'))
                     and last_end <= row['started_monotonic'] <= row['ended_monotonic']
                     and 0 <= row['elapsed_seconds'] <= prep.BUDGET['case_wall_time_seconds']
                     and abs(row['ended_monotonic'] - row['started_monotonic'] - row['elapsed_seconds']) <= 1e-6,
                     'Parent case timing invalid')
        last_end = row['ended_monotonic']
    prep.require(last_end - receipt['started_monotonic'] <= prep.BUDGET['wall_time_seconds'], 'Aggregate case timing exceeded')
    finish_path = prep.confined(base, 'worker_finish.json')
    prep.require(prep.sha(finish_path) == receipt['finish_sha256'], 'Worker finish digest differs')
    finish = read_json(finish_path)
    heartbeat = read_json(prep.confined(base, 'heartbeat.json'))
    from utils.rollout_process_supervisor import FINISH_KEYS, HEARTBEAT_KEYS
    prep.require(set(finish) == set(FINISH_KEYS) and set(heartbeat) == set(HEARTBEAT_KEYS), 'Finish/heartbeat schema differs')
    prep.require(finish['schema_version'] == heartbeat['schema_version'] == 1
                 and type(finish['schema_version']) is type(heartbeat['schema_version']) is int
                 and isinstance(receipt['nonce'], str) and len(receipt['nonce']) == 32
                 and finish['nonce'] == heartbeat['nonce'] == receipt['nonce']
                 and type(receipt['pid']) is int and receipt['pid'] > 0
                 and type(receipt.get('telemetry_pid')) is int and receipt['telemetry_pid'] > 0
                 and finish['pid'] == heartbeat['pid'] == receipt['telemetry_pid']
                 and type(finish['pid']) is type(heartbeat['pid']) is int
                 and type(finish['heartbeat_seq']) is type(heartbeat['seq']) is int
                 and finish['heartbeat_seq'] == heartbeat['seq'] == receipt['heartbeat_seq']
                 and finish['status'] == 'WORKER_COMPLETE_REQUIRES_REVIEW'
                 and finish['case_ids'] == protocol['budget']['case_ids']
                 and finish['optimizer_updates'] == heartbeat['optimizer_updates'] == 0
                 and type(finish['optimizer_updates']) is type(heartbeat['optimizer_updates']) is int
                 and finish['training_authorized'] is False
                 and heartbeat['case_id'] == protocol['budget']['case_ids'][-1]
                 and heartbeat['stage'] == 'worker_complete', 'Worker nonce/pid/completion binding differs')
    for key, cap in [('cuda_allocated_bytes', prep.BUDGET['cuda_allocated_bytes']),
                     ('cpu_gradient_storage_bytes', prep.BUDGET['cpu_gradient_storage_bytes'])]:
        prep.require(type(heartbeat[key]) is int and 0 <= heartbeat[key] <= cap, 'Final heartbeat resource invalid')
    prep.require(number(heartbeat['monotonic_seconds'])
                 and timings[-1]['started_monotonic'] <= heartbeat['monotonic_seconds'] <= timings[-1]['ended_monotonic'],
                 'Final heartbeat time invalid')
    return receipt


def verify_run(protocol_path, output, *, root=ROOT):
    protocol, _, _, _ = prep.validate_protocol(protocol_path, root=root)
    digest = prep.sha(protocol_path)
    base = Path(output).resolve()
    result = read_json(prep.confined(base, 'result.json'))
    prep.require(type(result.get('schema_version')) is int and result['schema_version'] == 1
                 and result.get('status') == 'COMPLETE_REQUIRES_INDEPENDENT_REVIEW'
                 and result.get('protocol_sha256') == digest and result.get('optimizer_updates') == 0
                 and type(result.get('optimizer_updates')) is int and result.get('training_authorized') is False
                 and result.get('quality_admission') == 'NOT_EVALUATED', 'Run identity/training status differs')
    items = result['cases']
    prep.require(isinstance(items, list) and len(items) == 2
                 and [item['case_id'] for item in items] == protocol['budget']['case_ids'], 'Full two-case coverage missing')
    prep.require(isinstance(result.get('runtime_environment'), dict)
                 and bool(result['runtime_environment'].get('cuda')), 'Executed CUDA runtime evidence missing')
    receipt = verify_parent_receipt(base, protocol)
    elapsed = result['worker_elapsed_seconds']
    prep.require(type(elapsed) in (int, float) and math.isfinite(elapsed)
                 and 0 <= elapsed <= prep.BUDGET['wall_time_seconds'], 'Aggregate worker budget exceeded')
    parent_elapsed = result['parent_elapsed_seconds']
    prep.require(type(parent_elapsed) in (int, float) and math.isfinite(parent_elapsed)
                 and elapsed <= parent_elapsed <= prep.BUDGET['wall_time_seconds'], 'Parent-inclusive worker budget exceeded')
    cases = [verify_case(base, item, case, protocol_sha256=digest) for item, case in zip(items, protocol['cases'])]
    prep.require(sum(c['field_calls'] for c in cases) == prep.BUDGET['max_field_calls'], 'Aggregate calls differ')
    return {'status': 'PASS_GPU_ZERO_UPDATE_COMBINATION_ENGINEERING_ONLY', 'passed': True, 'protocol_sha256': digest,
            'cases': cases, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
            'training_authorized': False, 'limitations': LIMITATIONS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args(argv)
    result = verify_run(args.protocol, args.output, root=args.root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
