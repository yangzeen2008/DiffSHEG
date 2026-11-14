"""E162 model-free failure snapshots and complete, non-short-circuit inspection.

No torch/model import, GPU execution, checkpoint deserialization or training is
performed here. A verified diagnostic failure is never a scientific acceptance.
The original E161 writer/verifier and its 86 frozen sources remain unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat

import numpy as np

SCHEMA = 'rollout_combination_failure_evidence_v1'
BRANCHES = ('combined', 'reference')
STAGES = ('original_total', 'rollout_weighted', 'total')
COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
              'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')
GATE_NAMES = tuple('gradient.' + stage for stage in STAGES) + (
    'normal_checkpoint_parity', 'generated_bitwise', 'entry_bitwise', 'b1_bitwise',
    'original_loss_exact', 'endpoint_losses_exact', 'field_counts_exact', 'state_unchanged')
RTOL, ATOL, NORMAL_ATOL = 1e-4, 1e-6, 1e-5
CHUNK_BYTES = 1 << 20
CHUNK_ELEMENTS = CHUNK_BYTES // 4
MAX_RAW_BYTES = 8 * 2**30
COUNTS = {
    'cold_start': {'normal': 800, 'forward': 800, 'combined': 1600, 'reference': 7200, 'total': 9600},
    'self_history': {'normal': 1000, 'forward': 1000, 'combined': 1800, 'reference': 7400, 'total': 10200},
}
LIMITATIONS = [
    'Only model-free diagnostic artifact inspection; accepted and scientific_passed are always false.',
    'B1/model/Adam/execution hash equality and field-call counters are worker observations, not independent model replay.',
    'Unavailable cells are not disconnected gradients; partial snapshots do not prove full equivalence or complete call coverage.',
    'No scientific weight, quality improvement, training admission or GPU retry follows from this inspection.',
]


def _require(condition, message):
    if condition is not True:
        raise ValueError(message)


class EvidenceBudgetStop(RuntimeError):
    """Callback/resource stop, never converted to an inspection result."""


def _check(callback):
    if callback is not None:
        try:
            callback()
        except Exception as exc:
            raise EvidenceBudgetStop('Evidence budget callback stopped: ' + str(exc)) from exc


def _digest_string(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


def _unique(pairs):
    value = {}
    for key, child in pairs:
        _require(key not in value, 'Duplicate JSON key: ' + key)
        value[key] = child
    return value


def _json_safe(value):
    if isinstance(value, dict):
        _require(all(isinstance(key, str) for key in value), 'Non-string JSON key')
        return {key: _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) is float and not math.isfinite(value):
        return {'nonfinite': 'nan' if math.isnan(value) else '+inf' if value > 0 else '-inf'}
    _require(value is None or type(value) in (str, int, float, bool), 'Non-JSON diagnostic metadata')
    return value


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False, separators=(',', ':')) == \
        json.dumps(right, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _regular(path):
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
             'Expected plain regular file: ' + str(path))
    return info


def _relative(base, name):
    _require(isinstance(name, str) and bool(name), 'Missing evidence path')
    relative = PurePosixPath(name)
    _require(not relative.is_absolute() and relative.as_posix() == name and '..' not in relative.parts
             and '\\' not in name and ':' not in name, 'Unsafe/noncanonical evidence path')
    devices = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}
    _require(all(part.rstrip(' .') == part and part.split('.')[0].upper() not in devices for part in relative.parts),
             'Reserved evidence path')
    path = base.joinpath(*relative.parts)
    _require(base.resolve() in path.resolve().parents, 'Evidence path escapes root')
    return path


def _plain_parents(base, path):
    for parent in (base, *path.parents):
        if parent != base and base not in parent.parents:
            continue
        info = parent.lstat()
        _require(stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                 'Linked/reparse evidence parent')


def _sha(path, callback=None):
    _regular(path)
    value = hashlib.sha256()
    with path.open('rb') as stream:
        while True:
            _check(callback)
            block = stream.read(CHUNK_BYTES)
            if not block:
                break
            value.update(block)
    return value.hexdigest()


def _read(path, callback=None):
    _check(callback)
    _require(_regular(path).st_size <= 16 << 20, 'Oversized diagnostic JSON')
    with path.open('r', encoding='utf-8') as stream:
        value = json.load(stream, object_pairs_hook=_unique,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON token')))
    def finite(child):
        if isinstance(child, dict):
            return all(finite(item) for item in child.values())
        if isinstance(child, list):
            return all(finite(item) for item in child)
        return not isinstance(child, float) or math.isfinite(child)
    _require(finite(value) and isinstance(value, dict), 'Nonfinite/invalid diagnostic JSON')
    return value


def _descriptor(value):
    _require(isinstance(value, dict) and set(value) == {'name', 'shape', 'dtype', 'numel'}, 'Parameter descriptor schema differs')
    _require(isinstance(value['name'], str) and bool(value['name']) and isinstance(value['shape'], list)
             and all(type(item) is int and item > 0 for item in value['shape'])
             and value['dtype'] == 'float32' and type(value['numel']) is int
             and value['numel'] == math.prod(value['shape']), 'Invalid parameter descriptor')


def _array(value):
    # CPU runtime tensors are already detached. Never transfer a GPU tensor here.
    if hasattr(value, 'device'):
        _require(str(value.device) == 'cpu', 'Failure exporter accepts CPU tensors only')
        value = value.detach().numpy()
    array = np.asarray(value)
    _require(array.dtype.kind in 'biuf' and not array.dtype.hasobject and array.dtype.fields is None,
             'Unsafe/non-numeric NPY dtype')
    return array


class _ExportBudget:
    def __init__(self, callback, max_bytes, chunk_bytes):
        self.callback, self.max_bytes, self.chunk_bytes = callback, max_bytes, chunk_bytes
        self.bytes = 0

    def consume(self, length):
        _check(self.callback)
        if self.bytes + length > self.max_bytes:
            raise EvidenceBudgetStop('Failure export exceeds actual-file-byte cap')
        self.bytes += length


class _BudgetWriter:
    def __init__(self, stream, budget):
        self.stream, self.budget = stream, budget
        self.hash = hashlib.sha256()
        self.bytes = 0

    def write(self, data):
        view = memoryview(data)
        length = len(view)
        for begin in range(0, length, self.budget.chunk_bytes):
            block = view[begin:begin + self.budget.chunk_bytes]
            self.budget.consume(len(block))
            written = self.stream.write(block)
            _require(written == len(block), 'Short evidence write')
            self.hash.update(block)
            self.bytes += written
        return length


def _write_json(path, value, budget):
    callback = budget.callback
    _check(callback)
    payload = json.dumps(_json_safe(value), indent=2, allow_nan=False).encode('utf-8') + b'\n'
    _check(callback)
    partial = path.with_name(path.name + '.partial')
    with partial.open('xb') as stream:
        writer = _BudgetWriter(stream, budget)
        writer.write(payload)
        _check(callback)
        stream.flush()
        os.fsync(stream.fileno())
        _check(callback)
    _require(not path.exists(), 'Evidence destination already exists')
    partial.rename(path)
    try:
        _check(callback)
    except EvidenceBudgetStop:
        path.rename(partial)
        raise
    return {'path': path.name, 'sha256': writer.hash.hexdigest(), 'bytes': writer.bytes}


def _write_array(base, name, value, budget):
    callback = budget.callback
    _check(callback)
    array = _array(value)
    path = _relative(base, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    _plain_parents(base, path)
    partial = path.with_name(path.name + '.partial')
    with partial.open('xb') as stream:
        writer = _BudgetWriter(stream, budget)
        np.lib.format.write_array_header_2_0(writer, {
            'descr': np.lib.format.dtype_to_descr(array.dtype), 'fortran_order': False, 'shape': array.shape})
        if array.nbytes:
            if array.flags.c_contiguous:
                writer.write(memoryview(array).cast('B'))
            else:
                # Bounded buffering also handles noncontiguous CPU views without
                # cloning a full parameter, map or six-vector bank.
                iterator = np.nditer(array, flags=['external_loop', 'buffered', 'zerosize_ok'],
                                     op_flags=['readonly'], order='C',
                                     buffersize=max(1, budget.chunk_bytes // array.dtype.itemsize))
                for block in iterator:
                    _check(callback)
                    if not block.flags.c_contiguous:
                        block = np.ascontiguousarray(block)
                    writer.write(memoryview(block).cast('B'))
        _check(callback)
        stream.flush()
        os.fsync(stream.fileno())
        _check(callback)
    _require(not path.exists(), 'Evidence destination already exists')
    partial.rename(path)
    _check(callback)
    binding = {'path': name, 'sha256': writer.hash.hexdigest(), 'bytes': writer.bytes}
    return {'kind': 'array', 'file': binding, 'shape': list(array.shape), 'dtype': str(array.dtype)}


def write_failure_evidence(output, payload, *, protocol_sha256, check, expected_parameters=552,
                           max_bytes=MAX_RAW_BYTES, chunk_bytes=CHUNK_BYTES,
                           primary_error=None, secondary_errors=None):
    """Exclusive bounded exporter. Missing keys are unavailable; actual None is disconnected.

    A callback interruption leaves partial files and no sealed manifest. No
    compute, transfer from GPU, retry, overwrite or replacement gradient occurs.
    """
    _require(callable(check), 'A deadline/resource check callback is required')
    _require(type(max_bytes) is int and 0 < max_bytes <= MAX_RAW_BYTES, 'Invalid export byte cap')
    _require(type(chunk_bytes) is int and 0 < chunk_bytes <= CHUNK_BYTES, 'Invalid export chunk bound')
    budget = _ExportBudget(check, max_bytes, chunk_bytes)
    _check(check)
    _require(_digest_string(protocol_sha256), 'Invalid protocol SHA')
    _require(type(expected_parameters) is int and expected_parameters > 0, 'Invalid expected parameter count')
    _require(isinstance(payload, dict) and set(payload) == {
        'diagnostic_report', 'raw_gradient_payload', 'outputs_by_path'}, 'Failure payload schema differs')
    report = payload['diagnostic_report']
    raw = payload['raw_gradient_payload']
    _require(isinstance(report, dict) and isinstance(report.get('case'), dict), 'Diagnostic case identity missing')
    stopped = report.get('resource_stopped', False)
    _require(type(stopped) is bool and stopped is False, 'Export after an observed resource stop is forbidden')
    observed_errors = [report.get('primary_error'), primary_error]
    for errors in (report.get('secondary_errors', []), secondary_errors if secondary_errors is not None else []):
        _require(isinstance(errors, list), 'Secondary error observations must be a list')
        observed_errors.extend(errors)
    for error in observed_errors:
        _require(error is None or isinstance(error, dict), 'Invalid primary/secondary error observation')
        _require(error is None or error.get('type') != 'ResourceStop',
                 'Export after an observed ResourceStop is forbidden')
    _require(isinstance(raw, dict), 'Raw gradient payload missing')
    descriptors = raw.get('parameters')
    _require(isinstance(descriptors, list) and len(descriptors) == expected_parameters, 'Parameter layout incomplete')
    for descriptor in descriptors:
        _descriptor(descriptor)
    names = [item['name'] for item in descriptors]
    _require(len(names) == len(set(names)), 'Duplicate parameter name')
    gradients = raw.get('gradients', {})
    _require(isinstance(gradients, dict) and set(gradients).issubset(BRANCHES), 'Unknown gradient branch')
    partial_gradients = raw.get('partial_gradients', {})
    _require(isinstance(partial_gradients, dict) and set(partial_gradients).issubset(BRANCHES),
             'Unknown partial gradient branch')
    endpoint_observations = raw.get('endpoint_observations', {})
    _require(isinstance(endpoint_observations, dict) and set(endpoint_observations).issubset(COMPONENTS),
             'Unknown endpoint observation component')
    outputs = payload['outputs_by_path']
    _require(isinstance(outputs, dict) and set(outputs).issubset(BRANCHES), 'Unknown output branch')
    base = Path(output).resolve()
    _require(not base.exists(), 'Preserve prior failure evidence')
    base.mkdir(parents=True, exist_ok=False)
    # Zero-byte incomplete marker survives even a stop between sealed data
    # files. It is removed only after the final manifest passes the callback.
    incomplete = base / 'export.partial'
    with incomplete.open('xb'):
        pass
    entries, raw_index, output_index, raw_bytes = {}, {}, {}, 0
    partial_sources, partial_index, stage_coverage, endpoint_index = {}, {}, {}, {}
    for branch in BRANCHES:
        paths = gradients.get(branch, {})
        _require(isinstance(paths, dict) and set(paths).issubset(STAGES), 'Unknown gradient stage')
        partial_paths = partial_gradients.get(branch, {})
        _require(isinstance(partial_paths, dict) and set(partial_paths).issubset(STAGES), 'Unknown partial gradient stage')
        raw_index[branch], partial_sources[branch], stage_coverage[branch] = {}, {}, {}
        for stage in STAGES:
            values = paths.get(stage, {})
            _require(isinstance(values, dict) and set(values).issubset(names), 'Unknown raw parameter')
            partial_values = partial_paths.get(stage, {})
            _require(isinstance(partial_values, dict) and set(partial_values).issubset(names), 'Unknown partial parameter')
            declared = report.get('raw_availability', {}).get(branch, {}).get(stage, {}).get('status')
            complete = len(values) == expected_parameters and declared not in ('partial', 'unavailable')
            _require(not complete or not partial_values, 'Complete and partial vector conflict')
            _require(complete or not (values and partial_values), 'Two partial vector sources conflict')
            partial_sources[branch][stage] = {} if complete else partial_values or values
            stage_coverage[branch][stage] = 'available' if complete else 'partial' \
                if values or partial_values or declared == 'partial' else 'unavailable'
            if not complete:
                values = {}
            cells = []
            for index, descriptor in enumerate(descriptors):
                _check(check)
                name = descriptor['name']
                if name not in values:
                    cell = {'kind': 'unavailable'}
                elif values[name] is None:
                    cell = {'kind': 'disconnected'}
                else:
                    array = _array(values[name])
                    raw_bytes += array.nbytes
                    _require(raw_bytes <= MAX_RAW_BYTES, 'Raw payload exceeds 8 GiB storage contract')
                    cell = _write_array(base, f'raw/{branch}/{stage}/p{index:04d}.npy', array, budget)
                    entries[cell['file']['path']] = cell['file']
                cells.append(cell)
            raw_index[branch][stage] = cells
        observation = outputs.get(branch, {})
        _require(isinstance(observation, dict), 'Output observation invalid')
        completed = observation.get('completed', False)
        entry_none = observation.get('entry_is_none', False)
        _require(type(completed) is type(entry_none) is bool, 'Output completion flags must be bool')
        output_index[branch] = {'completed': completed, 'entry_is_none': entry_none}
        for key in ('generated', 'entry'):
            _check(check)
            if key not in observation:
                cell = {'kind': 'unavailable'}
            elif observation[key] is None:
                _require(key == 'entry' and entry_none is True, 'None output is not an observed empty entry')
                cell = {'kind': 'none'}
            else:
                cell = _write_array(base, f'outputs/{branch}/{key}.npy', observation[key], budget)
                entries[cell['file']['path']] = cell['file']
            output_index[branch][key] = cell
    # Incomplete VJPs/weighted accumulators are separate observations. None in
    # this bank is an uncomputed placeholder, never a disconnected gradient.
    for branch in BRANCHES:
        partial_index[branch] = {}
        for stage in STAGES:
            cells, values = [], partial_sources[branch][stage]
            for index, descriptor in enumerate(descriptors):
                _check(check)
                value = values.get(descriptor['name'])
                if value is None:
                    cell = {'kind': 'unavailable'}
                else:
                    array = _array(value)
                    raw_bytes += array.nbytes
                    _require(raw_bytes <= MAX_RAW_BYTES, 'Raw payload exceeds 8 GiB storage contract')
                    cell = _write_array(base, f'partial_raw/{branch}/{stage}/p{index:04d}.npy', array, budget)
                    entries[cell['file']['path']] = cell['file']
                cells.append(cell)
            partial_index[branch][stage] = cells
    # An endpoint VJP already copied to CPU before it failed is still evidence.
    # It has not necessarily been merged into the weighted accumulator.
    for component in COMPONENTS:
        values = endpoint_observations.get(component, {})
        _require(isinstance(values, dict) and set(values).issubset(names), 'Unknown endpoint observation parameter')
        cells = []
        for index, descriptor in enumerate(descriptors):
            _check(check)
            value = values.get(descriptor['name'])
            if value is None:
                cell = {'kind': 'unavailable'}
            else:
                array = _array(value)
                raw_bytes += array.nbytes
                _require(raw_bytes <= MAX_RAW_BYTES, 'Raw payload exceeds 8 GiB storage contract')
                cell = _write_array(base, f'endpoint_raw/{component}/p{index:04d}.npy', array, budget)
                entries[cell['file']['path']] = cell['file']
            cells.append(cell)
        endpoint_index[component] = cells
    saved_report = dict(report)
    if primary_error is not None:
        saved_report['primary_error'] = primary_error
    if secondary_errors is not None:
        saved_report['secondary_errors'] = secondary_errors
    metadata = _write_json(base / 'diagnostic_report.json', saved_report, budget)
    entries[metadata['path']] = metadata
    manifest = {'schema': SCHEMA, 'protocol_sha256': protocol_sha256, 'case': report['case'],
                'expected_parameter_tensors': expected_parameters, 'parameters': descriptors,
                'raw': raw_index, 'partial_raw': partial_index, 'raw_stage_coverage': stage_coverage,
                'endpoint_raw': endpoint_index,
                'outputs': output_index, 'raw_array_bytes': raw_bytes,
                'metadata': metadata, 'files': entries,
                'export_limits': {'max_bytes': max_bytes, 'chunk_bytes': chunk_bytes},
                'artifact_bytes_before_manifest': budget.bytes, 'optimizer_updates': 0,
                'accepted': False, 'scientific_passed': False, 'quality_admission': 'NOT_EVALUATED',
                'training_authorized': False}
    _check(check)
    _write_json(base / 'failure_manifest.json', manifest, budget)
    incomplete.unlink()
    try:
        _check(check)
    except EvidenceBudgetStop:
        (base / 'failure_manifest.json').rename(base / 'failure_manifest.json.partial')
        raise
    return base / 'failure_manifest.json'


def _bound(base, binding, callback):
    _require(isinstance(binding, dict) and set(binding) == {'path', 'sha256', 'bytes'}
             and _digest_string(binding['sha256']) and type(binding['bytes']) is int and binding['bytes'] > 0,
             'Invalid evidence binding')
    path = _relative(base, binding['path'])
    _plain_parents(base, path)
    _require(_regular(path).st_size == binding['bytes'] and _sha(path, callback) == binding['sha256'],
             'Evidence hash/size differs: ' + binding['path'])
    return path


def _load_array(base, cell, callback):
    _require(set(cell) == {'kind', 'file', 'shape', 'dtype'}, 'Array cell schema differs')
    path = _bound(base, cell['file'], callback)
    _check(callback)
    array = np.load(path, allow_pickle=False, mmap_mode='r')
    _require(isinstance(array, np.ndarray) and array.dtype.kind in 'biuf'
             and not array.dtype.hasobject and array.dtype.fields is None and array.flags.c_contiguous,
             'Unsafe/non-numeric/noncontiguous NPY')
    _require(array.offset + array.nbytes == path.stat().st_size, 'NPY truncated or has trailing bytes')
    _require(list(array.shape) == cell['shape'] and str(array.dtype) == cell['dtype'], 'NPY cell metadata differs')
    return array


def _chunks(array):
    flat = array.reshape(-1)
    elements = max(1, CHUNK_BYTES // array.dtype.itemsize)
    for begin in range(0, flat.size, elements):
        yield begin, flat[begin:begin + elements]


def _numeric_info(array, callback):
    nonfinite = {'nan': 0, '+inf': 0, '-inf': 0}
    nonzero = 0
    for _, block in _chunks(array):
        _check(callback)
        if array.dtype.kind == 'f':
            nonfinite['nan'] += int(np.isnan(block).sum())
            nonfinite['+inf'] += int(np.isposinf(block).sum())
            nonfinite['-inf'] += int(np.isneginf(block).sum())
        nonzero += int(np.count_nonzero(block))
    finite = not any(nonfinite.values())
    return {'finite': finite, 'connected_zero': finite and nonzero == 0,
            'nonfinite': nonfinite, 'elements': int(array.size)}


def _gate(evaluated, matches, **details):
    return {'evaluated': bool(evaluated), 'matches': bool(evaluated and matches), **details}


def _scalar(value):
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return True, True, value
        except OverflowError:
            return True, False, 'integer_outside_float_range'
    if isinstance(value, str) and value in ('nan', '+inf', '-inf'):
        return True, False, value
    if isinstance(value, dict) and set(value) == {'nonfinite'} and value['nonfinite'] in ('nan', '+inf', '-inf'):
        return True, False, value['nonfinite']
    return False, False, None


def _scalar_pair(values):
    if not isinstance(values, dict) or set(values) != set(BRANCHES):
        return _gate(False, False)
    left, right = (_scalar(values[path]) for path in BRANCHES)
    return _gate(left[0] and right[0], left[1] and right[1] and left[2] == right[2],
                 finite=left[1] and right[1], combined=_json_safe(left[2]), reference=_json_safe(right[2]))


def _compare_arrays(left, right, callback, *, bitwise=False):
    evaluated = left is not None and right is not None
    if not evaluated:
        return _gate(False, False)
    same_layout = left.dtype == right.dtype and left.shape == right.shape
    if not same_layout:
        return _gate(True, False, same_shape_dtype=False)
    mismatch, maxima, examples = 0, 0.0, []
    finite = True
    with np.errstate(invalid='ignore', over='ignore'):
        for begin, a in _chunks(left):
            _check(callback)
            b = right.reshape(-1)[begin:begin + a.size]
            finite &= bool(np.isfinite(a).all() and np.isfinite(b).all())
            if bitwise:
                rows = a.view(np.uint8).reshape(a.size, a.dtype.itemsize) != b.view(np.uint8).reshape(b.size, b.dtype.itemsize)
                bad = rows.any(axis=1)
            else:
                difference = np.abs(a - b)
                allowed = ATOL + RTOL * np.abs(b)
                bad = ~(np.isfinite(a) & np.isfinite(b) & (difference <= allowed))
                local = float(difference.max(initial=0))
                if math.isfinite(local):
                    maxima = max(maxima, local)
            mismatch += int(np.count_nonzero(bad))
            if len(examples) < 8:
                examples.extend(int(begin + value) for value in np.flatnonzero(bad)[:8 - len(examples)])
    return _gate(True, finite and mismatch == 0, same_shape_dtype=True, finite=finite,
                 mismatch_coordinates=mismatch, max_abs_difference=maxima,
                 mismatch_flat_indices=examples, comparison='bitwise' if bitwise else 'frozen_coordinate_tolerance')


def _closure(cells, descriptor, callback):
    if any(cell['kind'] in ('unavailable', 'invalid') for cell in cells):
        return _gate(False, False)
    old, auxiliary, total = cells
    connected = old['kind'] == 'array' or auxiliary['kind'] == 'array'
    if not connected:
        return _gate(True, total['kind'] == 'disconnected', topology_matches=total['kind'] == 'disconnected')
    if total['kind'] != 'array':
        return _gate(True, False, topology_matches=False)
    arrays = [cell.get('array') for cell in cells]
    if any(array is not None and (array.dtype != np.float32 or list(array.shape) != descriptor['shape']) for array in arrays):
        return _gate(True, False, shape_dtype_matches=False)
    mismatch, finite, expected_nonzero, actual_nonzero = 0, True, False, False
    with np.errstate(invalid='ignore', over='ignore'):
        for begin, got in _chunks(arrays[2]):
            _check(callback)
            left = arrays[0].reshape(-1)[begin:begin + got.size] if arrays[0] is not None else np.zeros(got.size, np.float32)
            right = arrays[1].reshape(-1)[begin:begin + got.size] if arrays[1] is not None else None
            expected = left.copy()
            if right is not None:
                expected += right
            finite &= bool(np.isfinite(got).all() and np.isfinite(expected).all())
            expected_nonzero |= bool(np.any(expected))
            actual_nonzero |= bool(np.any(got))
            mismatch += int(np.count_nonzero(~(np.isfinite(got) & np.isfinite(expected) &
                                              (np.abs(got - expected) <= ATOL + RTOL * np.abs(expected)))))
    return _gate(True, finite and mismatch == 0 and expected_nonzero == actual_nonzero,
                 finite=finite, mismatch_coordinates=mismatch, zero_classification_matches=expected_nonzero == actual_nonzero)


def verify_failure_evidence(manifest_path, *, protocol_sha256, expected_case=None,
                            expected_parameters=552, check=None, max_bytes=MAX_RAW_BYTES):
    """Inspect every available cell. Mathematical FAIL does not abort the matrix.

    Unsafe container/layout errors produce invalid evidence, not replacement
    values. Callback errors are propagated so resource stops cannot become PASS.
    ``passed`` describes diagnostic inspection only; acceptance is always false.
    """
    path = Path(manifest_path).resolve()
    base = path.parent
    _check(check)
    result = {'schema': 'rollout_combination_failure_review_v1', 'passed': False,
              'passed_scope': 'MODEL_FREE_DIAGNOSTIC_ARTIFACTS_ONLY', 'accepted': False,
              'scientific_passed': False, 'optimizer_updates': 0, 'quality_admission': 'NOT_EVALUATED',
              'training_authorized': False, 'artifact_integrity_valid': False, 'worker_report_consistent': False,
              'complete_raw_maps': False, 'complete_paired_outputs': False, 'observed_equivalence': 'UNAVAILABLE',
              'gates': {}, 'map_cells': {}, 'parameter_comparisons': {}, 'closure': {},
              'errors': [], 'limitations': LIMITATIONS, 'protocol_sha256': protocol_sha256}
    try:
        manifest = _read(path, check)
        _require(set(manifest) == {'schema', 'protocol_sha256', 'case', 'expected_parameter_tensors',
                  'parameters', 'raw', 'partial_raw', 'raw_stage_coverage', 'endpoint_raw',
                  'outputs', 'raw_array_bytes', 'metadata', 'files',
                  'export_limits', 'artifact_bytes_before_manifest',
                  'optimizer_updates', 'accepted', 'scientific_passed', 'quality_admission', 'training_authorized'},
                 'Failure manifest schema differs')
        _require(manifest['schema'] == SCHEMA and manifest['protocol_sha256'] == protocol_sha256
                 and _digest_string(protocol_sha256), 'Failure protocol/schema differs')
        _require(type(expected_parameters) is int and expected_parameters > 0
                 and type(manifest['expected_parameter_tensors']) is int
                 and manifest['expected_parameter_tensors'] == expected_parameters, 'Parameter-count contract differs')
        _require(type(manifest['optimizer_updates']) is int and manifest['optimizer_updates'] == 0
                 and manifest['accepted'] is False and manifest['scientific_passed'] is False
                 and manifest['quality_admission'] == 'NOT_EVALUATED' and manifest['training_authorized'] is False,
                 'Forbidden diagnostic acceptance/training promotion')
        case = manifest['case']
        _require(isinstance(case, dict) and case.get('mode') in COUNTS and isinstance(case.get('case_id'), str), 'Case identity invalid')
        if expected_case is not None:
            _require(_same(case, expected_case), 'Expected case differs')
        descriptors = manifest['parameters']
        _require(isinstance(descriptors, list) and len(descriptors) == expected_parameters, 'Parameter coverage differs')
        for descriptor in descriptors:
            _descriptor(descriptor)
        _require(len(set(item['name'] for item in descriptors)) == expected_parameters, 'Duplicate parameter descriptor')
        _require(all(isinstance(manifest[key], dict) and set(manifest[key]) == set(BRANCHES)
                     for key in ('raw', 'partial_raw', 'raw_stage_coverage', 'outputs')), 'Branch coverage differs')
        entries = manifest['files']
        _require(isinstance(entries, dict) and bool(entries), 'Evidence file inventory missing')
        limits = manifest['export_limits']
        _require(isinstance(limits, dict) and set(limits) == {'max_bytes', 'chunk_bytes'}
                 and type(max_bytes) is int and 0 < max_bytes <= MAX_RAW_BYTES
                 and type(limits['max_bytes']) is int and 0 < limits['max_bytes'] <= max_bytes
                 and type(limits['chunk_bytes']) is int and 0 < limits['chunk_bytes'] <= CHUNK_BYTES,
                 'Export storage/chunk budget differs')
        prior_bytes = sum(binding.get('bytes', 0) for binding in entries.values() if isinstance(binding, dict))
        _require(type(manifest['artifact_bytes_before_manifest']) is int
                 and manifest['artifact_bytes_before_manifest'] == prior_bytes,
                 'Actual-file byte accounting differs')
        result['artifact_file_bytes'] = prior_bytes + _regular(path).st_size
        _require(result['artifact_file_bytes'] <= limits['max_bytes'], 'Actual evidence files exceed storage cap')
        used = []
        for name, binding in entries.items():
            _require(isinstance(binding, dict) and name == binding.get('path'), 'File inventory path differs')
            _bound(base, binding, check)
        actual = set()
        for folder, directories, files in os.walk(base, followlinks=False):
            for directory in directories:
                node = Path(folder) / directory
                info = node.lstat()
                _require(stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                         'Linked/reparse artifact directory')
            for filename in files:
                actual.add((Path(folder) / filename).relative_to(base).as_posix())
        _require(actual == set(entries) | {path.name}, 'Unindexed/missing evidence file')
        metadata_binding = manifest['metadata']
        _require(_same(entries.get(metadata_binding['path']), metadata_binding), 'Metadata inventory differs')
        used.append(metadata_binding['path'])
        report = _read(_bound(base, metadata_binding, check), check)
        _require(_same(report.get('case'), case), 'Diagnostic report case differs')
        for flag in ('accepted', 'scientific_passed', 'training_authorized', 'passed'):
            _require(flag not in report or report[flag] is False, 'Worker report claims forbidden ' + flag)
        _require('optimizer_updates' not in report or type(report['optimizer_updates']) is int and report['optimizer_updates'] == 0,
                 'Worker reports an update')
        if 'quality_admission' in report:
            _require(report['quality_admission'] == 'NOT_EVALUATED', 'Worker claims quality admission')
        internal, byte_count, invalid_cell = {}, 0, False
        for branch in BRANCHES:
            _require(set(manifest['raw'][branch]) == set(STAGES), 'Stage coverage differs')
            internal[branch], result['map_cells'][branch] = {}, {}
            for stage in STAGES:
                cells = manifest['raw'][branch][stage]
                _require(isinstance(cells, list) and len(cells) == expected_parameters, 'Raw cell coverage differs')
                internal[branch][stage], visible = [], []
                for descriptor, cell in zip(descriptors, cells):
                    _check(check)
                    row = {'parameter': descriptor['name']}
                    try:
                        _require(isinstance(cell, dict), 'Invalid raw cell')
                        kind = cell.get('kind')
                        _require(kind in ('array', 'disconnected', 'unavailable'), 'Unknown raw cell kind')
                        if kind == 'array':
                            binding = cell['file']
                            _require(_same(entries.get(binding['path']), binding), 'Raw file inventory differs')
                            used.append(binding['path'])
                            array = _load_array(base, cell, check)
                            byte_count += array.nbytes
                            info = _numeric_info(array, check)
                            layout = array.dtype == np.float32 and list(array.shape) == descriptor['shape']
                            internal[branch][stage].append({'kind': kind, 'array': array, **info, 'layout_matches': layout})
                            row.update(kind=kind, shape_dtype_matches=layout, **info)
                        else:
                            _require(set(cell) == {'kind'}, 'Nonarray cell schema differs')
                            internal[branch][stage].append({'kind': kind})
                            row.update(kind=kind)
                    except (ValueError, OSError, KeyError, TypeError) as exc:
                        invalid_cell = True
                        internal[branch][stage].append({'kind': 'invalid'})
                        row.update(kind='invalid', reason=str(exc))
                        result['errors'].append({'scope': f'{branch}.{stage}.{descriptor["name"]}', 'reason': str(exc)})
                    visible.append(row)
                result['map_cells'][branch][stage] = visible
        result['partial_map_cells'], result['raw_stage_coverage'] = {}, manifest['raw_stage_coverage']
        for branch in BRANCHES:
            _require(isinstance(manifest['partial_raw'][branch], dict) and set(manifest['partial_raw'][branch]) == set(STAGES)
                     and isinstance(manifest['raw_stage_coverage'][branch], dict)
                     and set(manifest['raw_stage_coverage'][branch]) == set(STAGES), 'Partial stage coverage differs')
            result['partial_map_cells'][branch] = {}
            for stage in STAGES:
                coverage = manifest['raw_stage_coverage'][branch][stage]
                _require(coverage in ('available', 'partial', 'unavailable'), 'Invalid vector coverage')
                full = internal[branch][stage]
                _require(coverage != 'available' or all(cell['kind'] in ('array', 'disconnected') for cell in full),
                         'Incomplete vector is labelled available')
                _require(coverage == 'available' or all(cell['kind'] == 'unavailable' for cell in full),
                         'Partial accumulator leaked into complete gradient bank')
                cells = manifest['partial_raw'][branch][stage]
                _require(isinstance(cells, list) and len(cells) == expected_parameters, 'Partial cell coverage differs')
                rows = []
                for descriptor, cell in zip(descriptors, cells):
                    _check(check)
                    _require(isinstance(cell, dict) and cell.get('kind') in ('array', 'unavailable'), 'Invalid partial cell')
                    row = {'parameter': descriptor['name'], 'kind': cell['kind'], 'semantics': 'PARTIAL_OBSERVATION_ONLY'}
                    if cell['kind'] == 'array':
                        _require(coverage == 'partial', 'Partial observation outside partial vector')
                        binding = cell['file']
                        _require(_same(entries.get(binding['path']), binding), 'Partial file inventory differs')
                        used.append(binding['path'])
                        array = _load_array(base, cell, check)
                        byte_count += array.nbytes
                        row.update(shape_dtype_matches=array.dtype == np.float32 and list(array.shape) == descriptor['shape'],
                                   **_numeric_info(array, check))
                    else:
                        _require(set(cell) == {'kind'}, 'Partial unavailable cell schema differs')
                    rows.append(row)
                result['partial_map_cells'][branch][stage] = rows
        endpoint_index = manifest['endpoint_raw']
        _require(isinstance(endpoint_index, dict) and set(endpoint_index) == set(COMPONENTS),
                 'Endpoint observation component coverage differs')
        result['endpoint_map_cells'], endpoint_count, endpoint_finite = {}, 0, True
        for component in COMPONENTS:
            cells = endpoint_index[component]
            _require(isinstance(cells, list) and len(cells) == expected_parameters,
                     'Endpoint observation parameter coverage differs')
            rows = []
            for descriptor, cell in zip(descriptors, cells):
                _check(check)
                _require(isinstance(cell, dict) and cell.get('kind') in ('array', 'unavailable'),
                         'Invalid endpoint observation cell')
                row = {'parameter': descriptor['name'], 'kind': cell['kind'],
                       'semantics': 'UNMERGED_ENDPOINT_VJP_OBSERVATION_ONLY', 'branch': 'reference'}
                if cell['kind'] == 'array':
                    binding = cell['file']
                    _require(_same(entries.get(binding['path']), binding), 'Endpoint file inventory differs')
                    used.append(binding['path'])
                    array = _load_array(base, cell, check)
                    byte_count += array.nbytes
                    info = _numeric_info(array, check)
                    endpoint_count += 1
                    endpoint_finite &= info['finite']
                    row.update(shape_dtype_matches=array.dtype == np.float32 and list(array.shape) == descriptor['shape'], **info)
                else:
                    _require(set(cell) == {'kind'}, 'Endpoint unavailable cell schema differs')
                rows.append(row)
            result['endpoint_map_cells'][component] = rows
        result['available_endpoint_observation_tensors'] = endpoint_count
        result['endpoint_observation_status'] = 'UNAVAILABLE' if endpoint_count == 0 else \
            'FINITE_PARTIAL_OBSERVATIONS_ONLY' if endpoint_finite else 'NONFINITE_PARTIAL_OBSERVATIONS_ONLY'
        _require(type(manifest['raw_array_bytes']) is int and 0 <= manifest['raw_array_bytes'] <= MAX_RAW_BYTES,
                 'Declared raw byte budget invalid')
        _require(invalid_cell or manifest['raw_array_bytes'] == byte_count, 'Raw byte accounting differs')
        _require(byte_count <= MAX_RAW_BYTES, 'Raw evidence exceeds storage cap')
        result['raw_array_bytes'] = byte_count
        result['complete_raw_maps'] = all(manifest['raw_stage_coverage'][branch][stage] == 'available'
            for branch in BRANCHES for stage in STAGES)
        availability = report.get('raw_availability')
        if availability is not None:
            _require(isinstance(availability, dict) and set(availability) == set(BRANCHES),
                     'Worker availability branch coverage differs')
            for branch in BRANCHES:
                _require(isinstance(availability[branch], dict) and set(availability[branch]) == set(STAGES),
                         'Worker availability stage coverage differs')
                for stage in STAGES:
                    observation = availability[branch][stage]
                    _require(isinstance(observation, dict) and set(observation) in (
                             {'status', 'parameters_captured'}, {'status', 'parameters_captured', 'semantics'})
                             and observation['status'] in ('available', 'partial', 'unavailable')
                             and type(observation['parameters_captured']) is int,
                             'Worker availability observation invalid')
                    captured = sum(cell['kind'] in ('array', 'disconnected') for cell in internal[branch][stage]) \
                        + sum(cell['kind'] == 'array' for cell in result['partial_map_cells'][branch][stage])
                    _require(observation['parameters_captured'] == captured,
                             'Worker captured-parameter count differs')
                    _require(observation['status'] != 'available' or captured == expected_parameters,
                             'Worker claims unavailable vector is complete')
                    _require(observation['status'] != 'unavailable' or captured == 0,
                             'Worker claims captured vector is unavailable')
                    _require(observation['status'] == manifest['raw_stage_coverage'][branch][stage],
                             'Worker vector availability differs')
                    if 'semantics' in observation:
                        allowed = {'available': ('complete_vector',), 'partial': ('partial_accumulator', 'partial_vjp'),
                                   'unavailable': ('unavailable',)}[observation['status']]
                        _require(observation['semantics'] in allowed, 'Worker vector semantics differs')
        for stage in STAGES:
            rows = []
            for index, descriptor in enumerate(descriptors):
                left, right = (internal[branch][stage][index] for branch in BRANCHES)
                evaluated = left['kind'] not in ('unavailable', 'invalid') and right['kind'] not in ('unavailable', 'invalid')
                if not evaluated:
                    comparison = _gate(False, False)
                elif left['kind'] != right['kind']:
                    comparison = _gate(True, False, topology_matches=False)
                elif left['kind'] == 'disconnected':
                    comparison = _gate(True, True, topology_matches=True)
                elif not left['layout_matches'] or not right['layout_matches']:
                    comparison = _gate(True, False, shape_dtype_matches=False)
                else:
                    # combined is actual; reference supplies the relative scale.
                    comparison = _compare_arrays(left['array'], right['array'], check)
                    comparison['zero_classification_matches'] = left['connected_zero'] == right['connected_zero']
                    comparison['matches'] &= comparison['zero_classification_matches']
                rows.append({'parameter': descriptor['name'], **comparison})
            result['parameter_comparisons'][stage] = rows
            result['gates']['gradient.' + stage] = _gate(all(row['evaluated'] for row in rows),
                all(row['matches'] for row in rows), failed_parameters=[row['parameter'] for row in rows if row['evaluated'] and not row['matches']])
        for branch in BRANCHES:
            rows = [{'parameter': descriptor['name'], **_closure([internal[branch][stage][index] for stage in STAGES], descriptor, check)}
                    for index, descriptor in enumerate(descriptors)]
            result['closure'][branch] = rows
        paired, complete_outputs = {}, True
        for branch in BRANCHES:
            observation = manifest['outputs'][branch]
            _require(set(observation) == {'completed', 'entry_is_none', 'generated', 'entry'}
                     and type(observation['completed']) is type(observation['entry_is_none']) is bool, 'Paired output schema differs')
            paired[branch] = {}
            for key in ('generated', 'entry'):
                cell = observation[key]
                _require(isinstance(cell, dict), 'Paired output cell must be an object')
                kind = cell.get('kind')
                if kind == 'array':
                    binding = cell['file']
                    _require(_same(entries.get(binding['path']), binding), 'Output inventory differs')
                    used.append(binding['path'])
                    array = _load_array(base, cell, check)
                    shape = (1, 60 if case['mode'] == 'cold_start' else 40, 192) if key == 'generated' else (1, 20, 192)
                    paired[branch][key] = {'kind': kind, 'array': array,
                        'layout_matches': array.dtype == np.float32 and array.shape == shape}
                elif kind == 'none':
                    _require(key == 'entry' and case['mode'] == 'cold_start' and observation['entry_is_none'] is True
                             and set(cell) == {'kind'}, 'Unexpected None entry')
                    paired[branch][key] = {'kind': kind}
                else:
                    _require(kind == 'unavailable' and set(cell) == {'kind'}, 'Invalid paired output kind')
                    paired[branch][key] = {'kind': kind}
                complete_outputs &= kind in ('array', 'none') and observation['completed']
        result['complete_paired_outputs'] = bool(complete_outputs)
        for key, gate_name in [('generated', 'generated_bitwise'), ('entry', 'entry_bitwise')]:
            left, right = (paired[branch][key] for branch in BRANCHES)
            if left['kind'] == right['kind'] == 'none':
                value = _gate(True, True)
            elif 'unavailable' in (left['kind'], right['kind']):
                value = _gate(False, False)
            elif left['kind'] != right['kind']:
                value = _gate(True, False)
            elif not left.get('layout_matches', False) or not right.get('layout_matches', False):
                value = _gate(True, False, shape_dtype_matches=False)
            else:
                value = _compare_arrays(left['array'], right['array'], check, bitwise=True)
            result['gates'][gate_name] = value
        b1 = report.get('b1_sha256', {})
        b1_available = isinstance(b1, dict) and set(b1) == set(BRANCHES) and all(_digest_string(value) for value in b1.values())
        result['gates']['b1_bitwise'] = _gate(b1_available, b1_available and b1['combined'] == b1['reference'], evidence='WORKER_HASH_OBSERVATION')
        result['gates']['original_loss_exact'] = _scalar_pair(report.get('original_loss'))
        endpoint = report.get('endpoint_losses_by_path', {})
        endpoints, endpoint_complete = {}, isinstance(endpoint, dict) and set(endpoint) == set(BRANCHES) \
            and all(isinstance(endpoint[branch], dict) for branch in BRANCHES)
        for component in COMPONENTS:
            values = {branch: endpoint.get(branch, {}).get(component) for branch in BRANCHES} if endpoint_complete else {}
            endpoints[component] = _scalar_pair(values)
        result['gates']['endpoint_losses_exact'] = _gate(all(value['evaluated'] for value in endpoints.values()),
            all(value['matches'] for value in endpoints.values()), components=endpoints)
        if endpoint_complete:
            extra = any(set(endpoint[branch]) - set(COMPONENTS) for branch in BRANCHES)
            if extra:
                result['gates']['endpoint_losses_exact']['matches'] = False
        parity = report.get('normal_checkpoint_max_abs_by_path', {})
        if not parity and isinstance(report.get('parity'), dict):
            parity = report['parity'].get('normal_checkpoint_max_abs_by_path', {})
        parity_available = isinstance(parity, dict) and set(parity) == set(BRANCHES) \
            and all(isinstance(parity[branch], list) for branch in BRANCHES)
        parity_values = [value for branch in BRANCHES for value in parity.get(branch, [])] if parity_available else []
        parity_available = parity_available and bool(parity_values) and all(len(parity[branch]) == 4 for branch in BRANCHES)
        parity_ok = parity_available and all(_scalar(value)[1] and type(value) in (int, float)
                                             and 0 <= value <= NORMAL_ATOL for value in parity_values)
        result['gates']['normal_checkpoint_parity'] = _gate(parity_available, parity_ok, evidence='WORKER_MAX_ERROR_OBSERVATION')
        state = report.get('state_observations', {})
        state_available = isinstance(state, dict) and isinstance(state.get('before'), dict) and isinstance(state.get('after'), dict)
        state_available &= state_available and set(state['before']) == set(state['after']) == {'model', 'adam', 'execution'}
        state_available &= state_available and all(_digest_string(value) for point in ('before', 'after') for value in state[point].values())
        result['gates']['state_unchanged'] = _gate(state_available, state_available and state['before'] == state['after'], evidence='WORKER_STATE_HASH_OBSERVATION')
        phases, counts = report.get('field_call_phases', {}), report.get('counts_actual', {})
        wanted = COUNTS[case['mode']]
        expected_phases = {'normal': wanted['normal'], 'original_combined': 0, 'original_reference': 0,
            'combined.forward': wanted['forward'], 'combined.vjp': 800, 'reference.forward': wanted['forward'],
            **{'reference.vjp.' + name: 800 for name in COMPONENTS}}
        phases_valid = isinstance(phases, dict) and all(isinstance(key, str) and type(value) is int and value >= 0 for key, value in phases.items())
        actual_total = sum(phases.values()) if phases_valid else None
        complete_counts = phases_valid and set(phases) == set(expected_phases)
        expected_counts = {'total_field_calls': wanted['total'], 'cfm_forward_calls_outside_guard': 2,
                           'cfm_parameter_vjps_outside_guard': 2, 'combined_rollout_parameter_vjps': 1,
                           'reference_rollout_parameter_vjps': 8}
        count_match = complete_counts and _same(phases, expected_phases) and _same(counts, expected_counts) and actual_total == wanted['total']
        counters_available = isinstance(counts, dict) and set(counts) == set(expected_counts) \
            and all(type(value) is int and value >= 0 for value in counts.values())
        result['complete_field_call_coverage'] = bool(complete_counts)
        result['gates']['field_counts_exact'] = _gate(phases_valid and counters_available, count_match, actual_field_calls=actual_total,
                                                     expected_field_calls=wanted['total'], evidence='WORKER_ACTUAL_COUNTER_OBSERVATION')
        _require(len(used) == len(set(used)) and set(used) == set(entries), 'Duplicate/unreferenced bound evidence file')
        result['artifact_integrity_valid'] = not invalid_cell
        claimed = report.get('gates')
        _require(isinstance(claimed, dict) and set(claimed) == set(GATE_NAMES), 'Claimed diagnostic gate coverage differs')
        disagreements, additionally_evaluated = [], []
        for name in GATE_NAMES:
            value = claimed[name]
            _require(isinstance(value, dict) and type(value.get('evaluated')) is type(value.get('matches')) is bool,
                     'Diagnostic gate flags must be bool: ' + name)
            derived = result['gates'][name]
            if not value['evaluated'] and not value['matches']:
                if derived['evaluated']:
                    additionally_evaluated.append(name)
            elif not value['evaluated'] or not derived['evaluated'] or value['matches'] != derived['matches']:
                disagreements.append(name)
        result['worker_report_consistent'] = not disagreements
        result['claim_disagreements'] = disagreements
        result['additionally_evaluated_gates'] = additionally_evaluated
        closure_complete = all(row['evaluated'] for branch in BRANCHES for row in result['closure'][branch])
        all_evaluated = all(value['evaluated'] for value in result['gates'].values()) and closure_complete \
            and result['complete_raw_maps'] and result['complete_paired_outputs'] and result['complete_field_call_coverage']
        any_failure = any(value['evaluated'] and not value['matches'] for value in result['gates'].values()) or \
            any(row['evaluated'] and not row['matches'] for branch in BRANCHES for row in result['closure'][branch]) or \
            any(row['evaluated'] and not row['matches'] for stage in STAGES for row in result['parameter_comparisons'][stage])
        result['observed_equivalence'] = 'FAILED' if any_failure else 'ALL_RECONSTRUCTED_GATES_MATCH' if all_evaluated else 'UNAVAILABLE'
        result['passed'] = result['artifact_integrity_valid'] and result['worker_report_consistent']
        result['status'] = 'DIAGNOSTIC_EVIDENCE_VALID' if result['passed'] else 'REJECT_DIAGNOSTIC_EVIDENCE'
    except (ValueError, OSError, KeyError, TypeError) as exc:
        result['errors'].append({'scope': 'artifact', 'reason': str(exc)})
        result['artifact_integrity_valid'] = False
        result['passed'] = False
        result['status'] = 'REJECT_DIAGNOSTIC_EVIDENCE'
    return result
