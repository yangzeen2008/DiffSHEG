"""Versioned endpoint observations around the exact frozen E162 computation.

The privately compiled source is byte bound and unchanged. Only its private
``_vjp_cpu`` name is delegated through an observer; torch/autograd and shared
module globals are never replaced. The observer consumes an already copied
CPU endpoint map before the existing online weighted accumulation. It receives
read-only NumPy views, must not add parameter VJPs/field calls, and must stream
the values without retaining full maps. Totals remain computed and compared by
E162; the new artifact writer may represent their storage as derived values.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from assets.rollout_combination_diagnostic_runtime import CombinationDiagnosticFailure
from utils.rollout_stage0_runtime import ResourceStop


RUNTIME_SOURCE_SHA256 = '6a17e9a414a0e89506972881fb52dad117df91bdc72d1ea79771b7f648751282'
OBSERVATION_SCHEMA = 'rollout_component_cpu_endpoint_observations_v1'
CHUNK_BYTES = 1 << 20
MAX_METADATA_BYTES = 256 << 10
MAX_PAIRED_OBSERVATION_BYTES = 1 << 20
_SOURCE = Path(__file__).with_name('rollout_combination_diagnostic_runtime.py')


class ComponentDiagnosticFailure(CombinationDiagnosticFailure):
    """The original rejected computation with separate endpoint observations."""


def _load_private_runtime():
    """Compile the exact verified bytes, without source/AST transformations."""
    if _SOURCE.is_symlink() or not _SOURCE.is_file():
        raise ValueError('Frozen runtime must be a regular source file')
    with _SOURCE.open('rb') as handle:
        source = handle.read((1 << 20) + 1)
    if len(source) > 1 << 20 or hashlib.sha256(source).hexdigest() != RUNTIME_SOURCE_SHA256:
        raise ValueError('Frozen E162 runtime SHA differs')
    spec = importlib.util.spec_from_file_location('_diffsheg_component_private_runtime', _SOURCE)
    module = importlib.util.module_from_spec(spec)
    # Executing the hashed bytes avoids a second loader read and its race.
    # No sys.modules registration or shared module mutation is performed.
    exec(compile(source, str(_SOURCE), 'exec'), module.__dict__)
    return module


def _parameters(named):
    return tuple({'name': name, 'shape': list(parameter.shape),
                  'dtype': str(parameter.dtype).removeprefix('torch.'),
                  'numel': parameter.numel()} for name, parameter in named)


def _readonly_map(destination, named):
    names = tuple(name for name, _ in named)
    if set(destination) != set(names):
        raise ValueError('Completed endpoint map has missing/unknown parameter cells')
    borrowed = {}
    for name, parameter in named:
        value = destination[name]
        if value is None:
            borrowed[name] = None  # An observed disconnected VJP, never missing.
            continue
        if (value.device.type != 'cpu' or value.requires_grad or value.shape != parameter.shape
                or value.dtype != parameter.dtype):
            raise ValueError('Observer requires the existing detached CPU endpoint map: ' + name)
        array = value.detach().numpy().view()
        array.flags.writeable = False
        borrowed[name] = array
    return MappingProxyType(borrowed)


def _map_digest(values, parameters, check):
    """Hash borrowed CPU storage with at most one 1 MiB iteration buffer."""
    digest = hashlib.sha256()
    for descriptor in parameters:
        check()
        name, value = descriptor['name'], values[descriptor['name']]
        digest.update(json.dumps(descriptor, sort_keys=True, separators=(',', ':')).encode('utf-8'))
        if value is None:
            digest.update(b'\x00disconnected')
            continue
        digest.update(b'\x01array')
        iterator = np.nditer(value, flags=['external_loop', 'buffered', 'zerosize_ok'],
                             op_flags=[['readonly', 'contig']], order='C',
                             buffersize=max(1, CHUNK_BYTES // value.dtype.itemsize))
        for block in iterator:
            check()
            digest.update(memoryview(block).cast('B'))
    check()
    return digest.hexdigest()


def _metadata(value):
    if not isinstance(value, dict):
        raise ValueError('Endpoint observer must return a small JSON metadata dict')
    encoded = json.dumps(value, allow_nan=False, separators=(',', ':'), ensure_ascii=True).encode('utf-8')
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError('Endpoint observer metadata exceeds 256 KiB')
    return json.loads(encoded)


def _success_diagnostic(report, paired, private):
    """Map published successful E162 worker observations, without reexecution."""
    gradients = report['gradient_comparison']
    gates = {'gradient.' + stage: {'evaluated': True, 'matches': bool(gradients[stage]['matches'])}
             for stage in private.STAGES}
    gates.update({name: {'evaluated': True, 'matches': True} for name in private.GATE_NAMES
                  if name not in gates})
    counts = report['counts']
    return {
        'schema': private.DIAGNOSTIC_SCHEMA, 'case': dict(report['case']),
        'status': 'SUCCESS_COMPUTATION_WORKER_OBSERVATIONS', 'passed': True,
        'gates': gates, 'original_loss': dict(report['original_loss']),
        'endpoint_losses_by_path': {branch: dict(value['endpoint_losses']) for branch, value in paired.items()},
        'b0_sha256': report['b0_sha256'], 'b1_sha256': dict(report['b1_sha256']),
        'counts_actual': {
            'total_field_calls': counts['total'],
            **{key: counts[key] for key in ('cfm_forward_calls_outside_guard', 'cfm_parameter_vjps_outside_guard',
                                           'combined_rollout_parameter_vjps', 'reference_rollout_parameter_vjps')}},
        'field_call_phases': dict(report['field_call_phases']),
        'timing_seconds': dict(report['timing_seconds']), 'cost': dict(report['cost']),
        'gradient_comparison': {stage: dict(value, evaluated=True) for stage, value in gradients.items()},
        'state_observations': dict(report['state_observations'], evaluated=True),
        'normal_checkpoint_max_abs_by_path': {
            'combined': list(report['parity']['normal_checkpoint_max_abs_by_window'])},
        'normal_checkpoint_reference_array_scope': 'Not published by the original success tuple; E162 success gate observed both paths',
        'worker_observation_scope': 'Gates, state hashes, counts and parity are published successful E162 worker observations',
        'primary_error': None, 'secondary_errors': [], 'resource_stopped': False,
        'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED',
        'scientific_passed': False, 'accepted': False,
        'tolerances': dict(report['tolerances']), 'recipe_id': report['recipe_id'],
        'coefficients': dict(report['coefficients']),
    }


def evaluate_combination_case(model, optimizer, sampler, opt, bank, case, budget, guard, *,
                              epoch, expected_adam_step, tolerances, endpoint_observer):
    """Keep the E162 tuple/math and separately observe each completed endpoint.

    ``endpoint_observer(component, map, parameters=..., check=...)`` is called
    exactly once for each completed reference VJP. ``map`` is a mapping proxy
    of read-only NumPy views or observed None cells; missing cells reject the
    observation. The writer must be a model-free streaming consumer. Observer
    time/hash reads remain inside the original resource guard and field/VJP
    budgets. No callback is made for incomplete, nonfinite or stopped VJPs.
    """
    if not callable(endpoint_observer):
        raise TypeError('A model-free endpoint observer is required before execution')
    private = _load_private_runtime()
    original_vjp = private._vjp_cpu
    original_objectives = private.compute_rollout_objectives
    expected = [('original_combined', 'cfm_parameter_vjps_outside_guard'),
                ('combined.vjp', 'combined_rollout_parameter_vjps'),
                ('original_reference', 'cfm_parameter_vjps_outside_guard')]
    expected.extend(('reference.vjp.' + name, 'reference_rollout_parameter_vjps')
                    for name in private.COMPONENTS)
    attempts, observations = [], []
    paired_observations = {}
    paired_bytes = 0
    stopped = False

    def delegated_objectives(prediction, target, **kwargs):
        nonlocal stopped, paired_bytes
        stage = getattr(guard, 'stage', None)
        branch = 'combined' if not paired_observations else 'reference'
        if stage != branch + '.objectives' or branch in paired_observations:
            raise ValueError('Unplanned rollout objective observation stage/order: ' + str(stage))
        try:
            result = original_objectives(prediction, target, **kwargs)
            guard.check()
            history = kwargs.get('prediction_history')
            amount = prediction.numel() * prediction.element_size()
            if history is not None:
                amount += history.numel() * history.element_size()
            if paired_bytes + amount > MAX_PAIRED_OBSERVATION_BYTES:
                raise ValueError('Paired output observations exceed the fixed 1 MiB tiny-array bound')
            generated = prediction.detach().cpu().numpy().copy()
            entry = None if history is None else history.detach().cpu().numpy().copy()
            paired_observations[branch] = {
                'completed': True, 'generated': generated, 'entry': entry,
                'entry_is_none': history is None,
                'endpoint_losses': {name: float(value.detach()) for name, value in result['losses'].items()},
                'observation_source': 'ACTUAL_' + branch.upper() + '_OBJECTIVE_INPUT',
            }
            paired_bytes += amount
            guard.check()
            return result
        except ResourceStop:
            stopped = True
            raise

    def delegated_vjp(loss, named, check_guard, storage, destination, diagnostic, counter_key):
        nonlocal stopped
        if stopped:
            raise ResourceStop('Endpoint observer resource stop remains sticky')
        identity = (check_guard.stage, counter_key)
        if len(attempts) >= len(expected) or identity != expected[len(attempts)]:
            raise ValueError('Unplanned parameter VJP stage/order: ' + str(identity))
        attempts.append(identity)
        try:
            result = original_vjp(loss, named, check_guard, storage, destination, diagnostic, counter_key)
            if counter_key != 'reference_rollout_parameter_vjps':
                return result
            check_guard.check()
            component = private.COMPONENTS[len(observations)]
            if check_guard.stage != 'reference.vjp.' + component:
                raise ValueError('Endpoint component order differs')
            descriptors = _parameters(named)
            values = _readonly_map(destination, named)
            before_hash = _map_digest(values, descriptors, check_guard.check)
            calls_before = check_guard.calls
            counters_before = dict(diagnostic['counts_actual'])
            metadata = _metadata(endpoint_observer(component, values, parameters=descriptors,
                                                   check=check_guard.check))
            check_guard.check()
            if check_guard.calls != calls_before or diagnostic['counts_actual'] != counters_before:
                raise ValueError('Endpoint observer changed field calls or VJP counters')
            if check_guard.stage != identity[0]:
                raise ValueError('Endpoint observer changed the computational stage')
            if _map_digest(values, descriptors, check_guard.check) != before_hash:
                raise ValueError('Endpoint observer mutated the already obtained CPU gradient')
            observations.append({'component': component, 'complete': True,
                                 'parameter_tensors': len(descriptors),
                                 'disconnected_tensors': sum(value is None for value in values.values()),
                                 'raw_bytes': sum(value.nbytes for value in values.values() if value is not None),
                                 'value_sha256': before_hash, 'observer_metadata': metadata})
            return result
        except ResourceStop:
            stopped = True
            raise

    def attach(container):
        container['endpoint_observation_metadata'] = {
            'schema': OBSERVATION_SCHEMA, 'runtime_source_sha256': RUNTIME_SOURCE_SHA256,
            'expected_components': list(private.COMPONENTS), 'completed_components': observations,
            'parameter_vjp_invocations': len(attempts), 'parameter_vjp_stages': [stage for stage, _ in attempts],
            'resource_stopped': bool(stopped), 'additional_parameter_vjps': 0,
            'additional_field_calls': 0, 'endpoint_arrays_retained_by_runtime': False,
            'endpoint_semantics': 'UNMERGED_INDEPENDENT_REFERENCE_VJP',
            'artifact_total_representation': 'DERIVED_FROM_ORIGINAL_PLUS_WEIGHTED',
            'total_math_and_comparison': 'UNCHANGED_FROZEN_E162',
            'additional_paired_output_bytes': paired_bytes,
            'paired_output_storage_accounting': 'Tiny CPU arrays included in process RSS; no full gradient-vector retention',
        }

    private._vjp_cpu = delegated_vjp
    private.compute_rollout_objectives = delegated_objectives
    try:
        try:
            result = private.evaluate_combination_case(model, optimizer, sampler, opt, bank, case, budget, guard,
                epoch=epoch, expected_adam_step=expected_adam_step, tolerances=tolerances)
        except private.CombinationDiagnosticFailure as failure:
            stopped = stopped or failure.resource_stopped
            attach(failure.payload)
            # The shared public exception keeps the original error/gates/raw.
            raise ComponentDiagnosticFailure(failure.payload) from None
        if len(attempts) != 11 or len(observations) != 8 or set(paired_observations) != {'combined', 'reference'}:
            raise RuntimeError('Completed case lacks exactly the frozen 11 parameter VJPs/8 observations')
        report, generated, entry, raw = result
        attach(raw)
        # Take the shallow snapshot before adding the containing payload, so
        # success does not create a self cycle or synthesize reference output.
        success_raw = dict(raw)
        raw['component_success_payload'] = {
            'diagnostic_report': _success_diagnostic(report, paired_observations, private),
            'raw_gradient_payload': success_raw, 'outputs_by_path': paired_observations,
        }
        return report, generated, entry, raw
    finally:
        private._vjp_cpu = original_vjp
        private.compute_rollout_objectives = original_objectives
