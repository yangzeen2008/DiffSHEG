"""Stream twelve physical gradient maps under one unchanged export budget.

Endpoint maps are already consumed VJPs. Two total maps are reconstructed on
CPU and checked against worker byte digests; they are never called saved raw.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time

import numpy as np


COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
              'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')
BRANCHES = ('combined', 'reference')
STAGES = ('original_total', 'rollout_weighted')
MAX_BYTES = 8 << 30
CHUNK_BYTES = 1 << 20
SCHEMA = 'rollout_component_evidence_v1'


class EvidenceBudgetStop(RuntimeError):
    """CPU-only default; a supervised GPU worker supplies ResourceStop instead."""


def require(value, message):
    if not value:
        raise ValueError(message)


def digest_ok(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def safe(value):
    if isinstance(value, dict):
        return {key: safe(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(child) for child in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return 'nan' if np.isnan(value) else ('+inf' if value > 0 else '-inf')
    return value


def array_view(value):
    if hasattr(value, 'detach'):
        require(str(value.device) == 'cpu', 'Only existing CPU gradients may be exported')
        value = value.detach().numpy()
    require(isinstance(value, np.ndarray) and value.dtype == np.dtype('float32')
            and value.flags.c_contiguous, 'Expected contiguous float32 gradient')
    return value


def raw_sha(value, check):
    data = memoryview(value).cast('B')
    digest = hashlib.sha256()
    for start in range(0, len(data), CHUNK_BYTES):
        check()
        digest.update(data[start:start + CHUNK_BYTES])
        check()
    return digest.hexdigest()


class ComponentEvidenceWriter:
    def __init__(self, directory, *, protocol_sha256, parameters, check,
                 max_bytes=MAX_BYTES, chunk_bytes=CHUNK_BYTES, stop_exception=EvidenceBudgetStop):
        require(callable(check) and digest_ok(protocol_sha256), 'Invalid identity/check callback')
        require(type(max_bytes) is int and 0 < max_bytes <= MAX_BYTES, 'Export cap cannot increase')
        require(type(chunk_bytes) is int and 0 < chunk_bytes <= CHUNK_BYTES, 'Chunk cap cannot increase')
        require(isinstance(stop_exception, type) and issubclass(stop_exception, Exception), 'Invalid stop class')
        self.directory = Path(directory).resolve()
        require(not self.directory.exists(), 'Evidence output must be fresh')
        from assets.rollout_component_evidence_contract import validate_parameter_layout
        import copy
        require(type(parameters) in (list, tuple), 'Ordered parameter descriptors required')
        validate_parameter_layout(list(parameters), production=False)
        self.parameters = tuple(copy.deepcopy(p) for p in parameters)
        names = [p['name'] for p in self.parameters]
        require(names and len(set(names)) == len(names), 'Parameter names must be unique')
        for p in self.parameters:
            require(p['dtype'] == 'float32' and np.prod(p['shape'], dtype=np.int64) == p['numel'], 'Invalid layout')
        self._callback, self.max_bytes, self.chunk_bytes = check, max_bytes, chunk_bytes
        self.check = self._checked
        self.protocol_sha256, self.bytes = protocol_sha256, 0
        self.stop_exception, self.stopped = stop_exception, False
        self.files, self.endpoints, self.aggregates, self.totals = {}, {}, {}, {}
        self.complete = False
        self.check()
        self.directory.mkdir(parents=True, exist_ok=False)
        self._json('export.partial', {'status': 'INCOMPLETE_COMPONENT_OBSERVATIONS', 'scientific_passed': False})

    def _checked(self):
        if self.stopped:
            raise self.stop_exception('Component export stop remains sticky')
        try:
            self._callback()
        except Exception:
            self.stopped = True
            raise

    def _consume(self, amount):
        if self.stopped:
            raise self.stop_exception('Component export stop remains sticky')
        self.check()
        if self.bytes + amount > self.max_bytes:
            self.stopped = True
            raise self.stop_exception('Shared component evidence file-byte cap reached')
        self.bytes += amount

    def _write(self, stream, data, digest):
        for begin in range(0, len(data), self.chunk_bytes):
            block = data[begin:begin + self.chunk_bytes]
            self._consume(len(block))
            require(stream.write(block) == len(block), 'Short evidence write')
            digest.update(block)
            self.check()

    def _json(self, name, value):
        data = json.dumps(safe(value), indent=2, allow_nan=False).encode('utf-8')
        require(len(data) <= 16 << 20, 'Metadata too large')
        path = self.directory / name
        temporary = path.with_name(path.name + '.partial')
        digest = hashlib.sha256()
        with temporary.open('xb') as stream:
            self._write(stream, data, digest)
        self.check()
        os.link(temporary, path)
        try:
            self.check()
        except Exception:
            # The incomplete temporary still exists. Retract only our fresh link.
            path.unlink()
            raise
        temporary.unlink()
        identity = {'path': name, 'sha256': digest.hexdigest(), 'bytes': len(data)}
        self.files[name] = identity
        return identity

    def _array(self, name, value):
        path = self.directory / name
        temporary = path.with_name(path.name + '.partial')
        self.check()
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        # The header is small; gradient bytes are zero-copy 1 MiB views.
        import io
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, {'descr': '<f4', 'fortran_order': False, 'shape': value.shape})
        require(value.dtype.byteorder in ('=', '<') and np.little_endian, 'Little-endian float32 required')
        body = memoryview(value).cast('B')
        with temporary.open('xb') as stream:
            self._write(stream, header.getvalue(), digest)
            self._write(stream, body, digest)
        self.check()
        os.link(temporary, path)
        try:
            self.check()
        except Exception:
            path.unlink()
            raise
        temporary.unlink()
        identity = {'path': name, 'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}
        self.files[name] = identity
        return identity

    def _map(self, name, values):
        require(set(values) == {p['name'] for p in self.parameters}, 'Missing gradient differs from disconnected')
        cells = []
        for index, descriptor in enumerate(self.parameters):
            self.check()
            value = values[descriptor['name']]
            if value is None:
                cells.append({'kind': 'disconnected'})
                continue
            value = array_view(value)
            require(list(value.shape) == descriptor['shape'], 'Observed gradient shape mismatch')
            identity = self._array(f'{name}/p{index:04d}.npy', value)
            cells.append({'kind': 'array', 'shape': descriptor['shape'], 'dtype': 'float32',
                          'raw_value_sha256': raw_sha(value, self.check), 'file': identity})
        return cells

    def observe(self, component, values, *, parameters, check):
        self.check()
        try:
            check()
        except Exception:
            self.stopped = True
            raise
        require(not self.complete and component == COMPONENTS[len(self.endpoints)], 'Endpoint order/count differs')
        require(tuple(parameters) == self.parameters, 'Endpoint layout differs')
        cells = self._map('endpoints/' + component, values)
        self.endpoints[component] = cells
        return {'component': component, 'physical_cells': len(cells), 'shared_export_bytes': self.bytes,
                'complete_existing_vjp_observation': True}

    def finish(self, payload):
        self.check()
        require(not self.complete and tuple(self.endpoints) == COMPONENTS, 'All eight endpoint observations required')
        report, raw = payload['diagnostic_report'], payload['raw_gradient_payload']
        errors = [report.get('primary_error'), *report.get('secondary_errors', [])]
        if report.get('resource_stopped') or any(e and e.get('type') == 'ResourceStop' for e in errors):
            self.stopped = True
            raise self.stop_exception('ResourceStop is sticky: no further export')
        require(tuple(raw['parameters']) == self.parameters, 'Aggregate parameter layout differs')
        require(type(report['optimizer_updates']) is int and report['optimizer_updates'] == 0
                and report['training_authorized'] is False, 'Only zero-update evidence')
        for branch in BRANCHES:
            self.aggregates[branch], self.totals[branch] = {}, []
            for stage in STAGES:
                self.aggregates[branch][stage] = self._map(f'aggregates/{branch}/{stage}', raw['gradients'][branch][stage])
            values = raw['gradients'][branch]['total']
            require(set(values) == {p['name'] for p in self.parameters}, 'Complete total observations required')
            for p in self.parameters:
                self.check()
                value = values[p['name']]
                if value is not None:
                    value = array_view(value)
                    require(list(value.shape) == p['shape'], 'Total observation shape mismatch')
                self.totals[branch].append({'kind': 'disconnected'} if value is None else
                    {'kind': 'derived_worker_observation', 'raw_value_sha256': raw_sha(array_view(value), self.check),
                     'shape': p['shape'], 'dtype': 'float32'})
        paired_index = {}
        for branch in BRANCHES:
            paired_index[branch] = {}
            observations = payload['outputs_by_path'][branch]
            for key in ('generated', 'entry'):
                value = observations.get(key)
                if value is None:
                    require(key == 'entry' and observations.get('entry_is_none'), 'Missing output is not None')
                    paired_index[branch][key] = {'kind': 'none'}
                else:
                    view = array_view(value)
                    paired_index[branch][key] = {'kind': 'array', 'shape': list(view.shape), 'dtype': 'float32',
                                                'file': self._array(f'paired/{branch}_{key}.npy', view)}
        report_identity = self._json('diagnostic_report.json', report)
        manifest = {'schema': SCHEMA, 'protocol_sha256': self.protocol_sha256, 'case': report['case'],
                    'parameters': list(self.parameters), 'components': list(COMPONENTS),
                    'coefficient': 0.125, 'endpoints': self.endpoints, 'aggregates': self.aggregates,
                    'total_derivation': 'float32(original_total + rollout_weighted)',
                    'worker_total_observations': self.totals, 'paired': paired_index,
                    'diagnostic_report': report_identity, 'files': dict(self.files),
                    'export_limits': {'max_bytes': self.max_bytes, 'chunk_bytes': self.chunk_bytes},
                    'artifact_bytes_before_manifest': self.bytes, 'endpoint_count': 8,
                    'physical_gradient_maps': 12, 'total_is_saved_raw': False,
                    'scientific_passed': False, 'training_authorized': False, 'optimizer_updates': 0}
        self._json('component_manifest.json', manifest)
        self.check()
        # The completion marker is a separate exclusive receipt, not an unlink of history.
        completion = self._json('export_complete.json', {'status': 'COMPLETE_OBSERVATIONS_SCIENTIFIC_RESULT_UNCHANGED',
                                   'manifest_sha256': self.files['component_manifest.json']['sha256'],
                                   'scientific_passed': False, 'optimizer_updates': 0})
        self.complete = True
        return completion


def checked_file(directory, identity, check):
    name = identity['path']
    require(type(name) is str and '\\' not in name and ':' not in name, 'Unsafe artifact path')
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and all(x not in ('', '.', '..') for x in name.split('/')), 'Unsafe path components')
    path = directory.joinpath(*relative.parts)
    require(not path.is_symlink() and path.is_file() and directory in path.resolve().parents, 'Nonregular/escaped file')
    for parent in path.parents:
        if parent == directory:
            break
        require(not parent.is_symlink(), 'Symlink ancestor')
    require(path.stat().st_size == identity['bytes'], 'Artifact size mismatch')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(CHUNK_BYTES):
            check()
            digest.update(block)
    require(digest.hexdigest() == identity['sha256'], 'Artifact SHA mismatch')
    return path


def read_json(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 << 20, 'Invalid JSON file')
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'Duplicate JSON field')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Nonfinite JSON literal forbidden: ' + value)
    value = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique, parse_constant=invalid)
    def finite(child):
        if type(child) is float:
            require(np.isfinite(child), 'Nonfinite JSON value forbidden')
        elif isinstance(child, dict):
            for member in child.values():
                finite(member)
        elif isinstance(child, list):
            for member in child:
                finite(member)
    finite(value)
    return value


def verify_component_evidence(manifest_path, *, protocol_sha256, check, expected_case=None,
                              production_layout=False):
    """CPU-only streamed verification; no checkpoint/model access or new VJPs."""
    path = Path(manifest_path).resolve()
    directory = path.parent
    require(path.is_file() and path.stat().st_size <= 16 << 20, 'Missing/oversized manifest')
    manifest = read_json(path)
    completion = read_json(directory / 'export_complete.json')
    require(completion['status'] == 'COMPLETE_OBSERVATIONS_SCIENTIFIC_RESULT_UNCHANGED'
            and completion['scientific_passed'] is False and type(completion['optimizer_updates']) is int
            and completion['optimizer_updates'] == 0, 'Invalid completion scope')
    require(completion['manifest_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest(), 'Unsealed manifest')
    require(manifest['schema'] == SCHEMA and manifest['protocol_sha256'] == protocol_sha256, 'Wrong manifest binding')
    require(manifest['components'] == list(COMPONENTS) and manifest['coefficient'] == 0.125, 'Component recipe differs')
    require(type(manifest['physical_gradient_maps']) is int and manifest['physical_gradient_maps'] == 12
            and manifest['total_is_saved_raw'] is False, 'Physical map contract differs')
    require(type(manifest['optimizer_updates']) is int and manifest['optimizer_updates'] == 0
            and manifest['training_authorized'] is False and manifest['scientific_passed'] is False, 'Scientific scope differs')
    if expected_case is not None:
        require(manifest['case'] == expected_case, 'Case differs')
    limits = manifest['export_limits']
    require(type(limits['max_bytes']) is int and type(limits['chunk_bytes']) is int
            and 0 < limits['max_bytes'] <= MAX_BYTES and 0 < limits['chunk_bytes'] <= CHUNK_BYTES, 'Export limits differ')
    files = manifest['files']
    require(len(files) < 10000 and len({name.casefold() for name in files}) == len(files), 'File inventory collision')
    require(sum(i['bytes'] for i in files.values()) == manifest['artifact_bytes_before_manifest'], 'Byte count differs')
    require(sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()) <= limits['max_bytes'], 'Actual bytes exceed cap')
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    require(actual == set(files) | {'component_manifest.json', 'export_complete.json'}, 'Unexpected/missing physical file')
    used = set()
    report_path = checked_file(directory, manifest['diagnostic_report'], check)
    used.add(manifest['diagnostic_report']['path'])
    report = read_json(report_path)
    require(report['case'] == manifest['case'] and report['resource_stopped'] is False
            and type(report['optimizer_updates']) is int and report['optimizer_updates'] == 0
            and report['training_authorized'] is False, 'Stopped/updated/wrong case cannot be complete')
    counts = {'total_field_calls': 9600, 'cfm_forward_calls_outside_guard': 2,
              'cfm_parameter_vjps_outside_guard': 2, 'combined_rollout_parameter_vjps': 1,
              'reference_rollout_parameter_vjps': 8}
    require(report['counts_actual'] == counts and all(type(v) is int for v in report['counts_actual'].values()),
            'Incomplete cold field/VJP counts')
    phases = {'normal': 800, 'original_combined': 0, 'original_reference': 0,
              'combined.forward': 800, 'combined.vjp': 800, 'reference.forward': 800,
              **{'reference.vjp.' + c: 800 for c in COMPONENTS}}
    require(report['field_call_phases'] == phases and all(type(v) is int for v in report['field_call_phases'].values()),
            'Incomplete cold phase counts')
    require(report['tolerances']['rtol'] == 1e-4 and report['tolerances']['atol'] == 1e-6, 'Changed gradient tolerance')
    comparisons = {stage: {'coordinates': 0, 'over_tolerance': 0, 'failed_parameters': 0,
                           'topology_mismatch_parameters': 0} for stage in ('original_total', 'rollout_weighted', 'total')}
    totals_match = {branch: True for branch in BRANCHES}
    analyses = []
    from assets.rollout_component_accumulation import analyze_components
    parameters = manifest['parameters']
    require(len({p['name'] for p in parameters}) == len(parameters), 'Parameter collision')
    from assets.rollout_component_evidence_contract import validate_parameter_layout
    validate_parameter_layout(parameters, production=production_layout)
    require(set(manifest['endpoints']) == set(COMPONENTS) and all(len(cells) == len(parameters) for cells in manifest['endpoints'].values()), 'Endpoint layout incomplete')
    require(set(manifest['aggregates']) == set(BRANCHES) and set(manifest['worker_total_observations']) == set(BRANCHES), 'Branch inventory differs')
    for branch in BRANCHES:
        require(set(manifest['aggregates'][branch]) == set(STAGES) and all(len(cells) == len(parameters) for cells in manifest['aggregates'][branch].values()), 'Aggregate layout differs')
        require(len(manifest['worker_total_observations'][branch]) == len(parameters), 'Total layout incomplete')

    def opened(cell, descriptor, active):
        if cell['kind'] == 'disconnected':
            return None
        require(cell['kind'] == 'array' and cell['shape'] == descriptor['shape'] and cell['dtype'] == 'float32', 'Invalid raw cell')
        identity = cell['file']
        require(files.get(identity['path']) == identity and identity['path'] not in used, 'Unbound/duplicate raw')
        array_path = checked_file(directory, identity, check)
        array = np.load(array_path, allow_pickle=False, mmap_mode='r', max_header_size=10000)
        active.append(array)
        require(array.dtype == np.dtype('float32') and list(array.shape) == descriptor['shape'] and array.flags.c_contiguous, 'Raw layout differs')
        require(raw_sha(array, check) == cell['raw_value_sha256'], 'Raw value SHA differs')
        used.add(identity['path'])
        return array

    def compare(name, left, right, summary):
        check()
        if (left is None) != (right is None):
            summary['topology_mismatch_parameters'] += 1
            summary['failed_parameters'] += 1
            return
        if left is None:
            return
        bad, zero_left, zero_right = 0, True, True
        for begin in range(0, left.size, CHUNK_BYTES // 4):
            check()
            reference, actual = left.reshape(-1)[begin:begin + CHUNK_BYTES // 4], right.reshape(-1)[begin:begin + CHUNK_BYTES // 4]
            finite = np.isfinite(reference) & np.isfinite(actual)
            count = int(np.count_nonzero(~(finite & (np.abs(actual - reference) <= np.float32(1e-6) + np.float32(1e-4) * np.abs(reference)))))
            bad += count
            summary['coordinates'] += reference.size
            zero_left &= not bool(np.count_nonzero(reference))
            zero_right &= not bool(np.count_nonzero(actual))
        summary['over_tolerance'] += bad
        summary['failed_parameters'] += int(bool(bad) or zero_left != zero_right)

    for index, descriptor in enumerate(parameters):
        check()
        active = []
        try:
            banks = {branch: {stage: opened(manifest['aggregates'][branch][stage][index], descriptor, active)
                              for stage in STAGES} for branch in BRANCHES}
            endpoints = {component: opened(manifest['endpoints'][component][index], descriptor, active) for component in COMPONENTS}
            name = descriptor['name']
            # Analyzer performs its own content validation and preserves reference orientation.
            identities = {}
            for label, value in [('endpoint.' + c, endpoints[c]) for c in COMPONENTS] + [
                    ('combined_weighted', banks['combined']['rollout_weighted']), ('fresh_weighted', banks['reference']['rollout_weighted'])]:
                identities[label] = {name: {'state': 'disconnected'} if value is None else
                    {'state': 'connected', 'shape': descriptor['shape'], 'dtype': 'float32', 'sha256': raw_sha(value, check)}}
            analysis = analyze_components({c: {name: value} for c, value in endpoints.items()},
                {name: banks['combined']['rollout_weighted']}, {name: banks['reference']['rollout_weighted']},
                identity_validated_inputs={'validated': True, 'protocol_sha256': protocol_sha256,
                    'manifest_sha256': completion['manifest_sha256'], 'component_order': list(COMPONENTS),
                    'parameter_order': [name], 'arrays': identities}, selected_parameters=(name,),
                wall_seconds=300, rss_limit_bytes=8 << 30, exact_oracle_limit_coordinates=0,
                resource_check_callback=check)
            analyses.append({'parameter': name, 'analysis': analysis})
            totals = {}
            for branch in BRANCHES:
                old, weighted = banks[branch]['original_total'], banks[branch]['rollout_weighted']
                if old is None and weighted is None:
                    total = None
                else:
                    total = (old if old is not None else weighted).copy()
                    if old is not None and weighted is not None:
                        np.add(total, weighted, out=total)
                totals[branch] = total
                observation = manifest['worker_total_observations'][branch][index]
                matches = observation['kind'] == 'disconnected' if total is None else (
                    observation['kind'] == 'derived_worker_observation' and observation['shape'] == descriptor['shape']
                    and observation['dtype'] == 'float32' and raw_sha(total, check) == observation['raw_value_sha256'])
                totals_match[branch] &= matches
            for stage in STAGES:
                compare(name, banks['reference'][stage], banks['combined'][stage], comparisons[stage])
            compare(name, totals['reference'], totals['combined'], comparisons['total'])
        finally:
            for array in active:
                array._mmap.close()
    paired_arrays = {branch: {} for branch in BRANCHES}
    paired_opened = []
    for branch in BRANCHES:
        for key, cell in manifest['paired'][branch].items():
            if cell['kind'] == 'none':
                require(key == 'entry' and manifest['case']['mode'] == 'cold_start', 'Unexpected absent paired array')
                paired_arrays[branch][key] = None
                continue
            require(cell['kind'] == 'array' and files.get(cell['file']['path']) == cell['file'], 'Unbound paired array')
            array = np.load(checked_file(directory, cell['file'], check), allow_pickle=False, mmap_mode='r')
            paired_opened.append(array)
            require(array.dtype == np.dtype('float32') and list(array.shape) == cell['shape'], 'Paired shape/dtype differs')
            paired_arrays[branch][key] = array
            used.add(cell['file']['path'])
    paired_matches = {}
    try:
        require(all(set(paired_arrays[b]) == {'generated', 'entry'} for b in BRANCHES), 'Paired inventory differs')
        for key in ('generated', 'entry'):
            left, right = paired_arrays['combined'][key], paired_arrays['reference'][key]
            paired_matches[key] = (left is None and right is None) if left is None or right is None else (
                left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all()
                and raw_sha(left, check) == raw_sha(right, check))
    finally:
        for array in paired_opened:
            array._mmap.close()
    used.add('export.partial')
    checked_file(directory, files['export.partial'], check)
    require(used == set(files), 'Unreferenced/missing manifest member')
    require(all(totals_match.values()), 'Derived total differs from worker hash observation')
    claim_disagreements = []
    for stage in comparisons:
        observed = comparisons[stage]['failed_parameters'] == 0
        gate = report.get('gates', {}).get('gradient.' + stage, {})
        summary = report.get('gradient_comparison', {}).get(stage, {})
        if (gate.get('evaluated') is not True or gate.get('matches') is not observed
                or summary.get('evaluated') is not True or summary.get('matches') is not observed):
            claim_disagreements.append('gradient.' + stage)
    for key in ('generated', 'entry'):
        gate = report.get('gates', {}).get(key + '_bitwise', {})
        if gate.get('evaluated') is not True or gate.get('matches') is not bool(paired_matches[key]):
            claim_disagreements.append(key + '_bitwise')
    originals, losses, hashes = report['original_loss'], report['endpoint_losses_by_path'], report['b1_sha256']
    require(set(originals) == set(BRANCHES) and all(type(v) in (int, float) for v in originals.values()), 'Original loss inventory')
    require(set(losses) == set(BRANCHES) and all(set(v) == set(COMPONENTS) and all(type(s) in (int, float) for s in v.values())
            for v in losses.values()), 'Endpoint scalar inventory')
    require(set(hashes) == set(BRANCHES) and all(digest_ok(v) for v in hashes.values()), 'B1 worker hash inventory')
    state = report['state_observations']
    require(state['evaluated'] is True and type(state['unchanged']) is bool
            and set(state['before']) == set(state['after']) and state['before']
            and all(digest_ok(v) for v in [*state['before'].values(), *state['after'].values()]), 'State worker hash inventory')
    require(state['unchanged'] is (state['before'] == state['after']), 'State worker metadata contradicts itself')
    parity = report['normal_checkpoint_max_abs_by_path']
    require(set(parity) in (set(BRANCHES), {'combined'}) and all(len(v) == 4
            and all(type(s) in (int, float) and s >= 0 for s in v) for v in parity.values()), 'Parity observations incomplete')
    if set(parity) == {'combined'}:
        require(bool(report.get('normal_checkpoint_reference_array_scope')) and bool(report.get('worker_observation_scope')),
                'Missing reference parity observation scope')
    metadata_observations = {'original_loss_exact': originals['combined'] == originals['reference'],
        'endpoint_losses_exact': losses['combined'] == losses['reference'], 'b1_bitwise': hashes['combined'] == hashes['reference'],
        'state_unchanged': state['unchanged'], 'normal_checkpoint_parity': all(s <= 1e-5 for v in parity.values() for s in v),
        'field_counts_exact': True}
    expected_gates = {'gradient.' + s for s in comparisons} | {'generated_bitwise', 'entry_bitwise'} | set(metadata_observations)
    require(set(report['gates']) == expected_gates, 'Joint gate inventory differs')
    for name, observed in metadata_observations.items():
        gate = report['gates'][name]
        if gate.get('evaluated') is not True or gate.get('matches') is not observed:
            claim_disagreements.append(name)
    require(not claim_disagreements, 'Worker gate observation disagrees with saved values: ' + repr(claim_disagreements))
    equivalence = (all(not s['failed_parameters'] for s in comparisons.values()) and all(paired_matches.values())
                   and all(metadata_observations.values()))
    return {'schema': 'rollout_component_review_v1', 'artifact_integrity_valid': True,
            'passed_scope': 'COMPONENT_ARTIFACT_AND_CPU_ANALYSIS_ONLY', 'passed': True,
            'observed_equivalence': 'PASSED' if equivalence else 'FAILED',
            'scientific_passed': False, 'accepted': False, 'optimizer_updates': 0,
            'training_authorized': False, 'quality_admission': 'NOT_EVALUATED',
            'protocol_sha256': protocol_sha256, 'manifest_sha256': completion['manifest_sha256'],
            'physical_gradient_maps': 12, 'derived_total_worker_hashes_match': totals_match,
            'gradient_comparisons': comparisons, 'component_analyses': analyses,
            'paired_bitwise_matches': paired_matches, 'claim_disagreements': claim_disagreements,
            'worker_metadata_gate_observations': metadata_observations,
            'limitations': ['Endpoint VJPs remain numerical observations; the residual cannot identify a unique GPU operator.',
                            'Total byte hashes are worker observations checked by CPU reconstruction; total is not saved raw.',
                            'Scalar, state, B1, field counts and checkpoint parity are checked worker metadata, not independently rerun computations.']}
