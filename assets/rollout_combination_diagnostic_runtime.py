"""E162 observation layer for the frozen E161 mathematical recipe.

No checkpoint loading, artifact writing, model update, extra VJP or forward is
introduced here. Successful calls keep the E161 report/raw schemas. Failed
calls expose only CPU data already obtained, and still raise fail closed.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from utils import rollout_combination_gpu_runtime as base
from utils.rollout_stage0_runtime import isolated_model_state, json_scalars, nested_tensor_hash


COMPONENTS = base.COMPONENTS
STAGES = base.STAGES
COEFFICIENTS = base.COEFFICIENTS
FIELD_COUNTS = base.FIELD_COUNTS
RAW_SCHEMA = base.RAW_SCHEMA
REPORT_SCHEMA = base.REPORT_SCHEMA
RECIPE_ID = base.RECIPE_ID
DIAGNOSTIC_SCHEMA = 'rollout_combination_diagnostic_case_v1'
GATE_NAMES = (
    'gradient.original_total', 'gradient.rollout_weighted', 'gradient.total',
    'normal_checkpoint_parity', 'generated_bitwise', 'entry_bitwise', 'b1_bitwise',
    'original_loss_exact', 'endpoint_losses_exact', 'field_counts_exact', 'state_unchanged',
)

# Public aliases are patchable by CPU synthetic checks, without changing any
# globals in the frozen module or importing a writer/launcher.
cfm_diagnostic_losses = base.cfm_diagnostic_losses
run_stage0_rollout_optimized = base.run_stage0_rollout_optimized
compute_rollout_objectives = base.compute_rollout_objectives
verify_direct_commit_ownership = base.verify_direct_commit_ownership
_state_hashes = base._state_hashes


def safe_metadata(value):
    """JSON-safe nonfinite observations are labels, never repaired values."""
    if isinstance(value, dict):
        return {key: safe_metadata(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_metadata(child) for child in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return 'nan' if math.isnan(float(value)) else '+inf' if value > 0 else '-inf'
    return value


def _error(exc, stage):
    return {'type': type(exc).__name__, 'message': str(exc), 'stage': stage}


class CombinationDiagnosticFailure(RuntimeError):
    """A rejected case with CPU-only, incomplete-or-complete observations."""
    def __init__(self, payload):
        self.payload = payload
        report = payload['diagnostic_report']
        self.primary_error = report['primary_error']
        self.secondary_errors = report['secondary_errors']
        if type(report['resource_stopped']) is not bool:
            raise TypeError('resource_stopped must be a sticky boolean')
        self.resource_stopped = report['resource_stopped']
        self.snapshot = {'report': report, 'raw': payload['raw_gradient_payload'],
                         'paired': payload['outputs_by_path']}
        primary = self.primary_error
        super().__init__(primary['type'] + ': ' + primary['message'])


def _gradient_info(value, *, samples=8):
    if value is None:
        return {'classification': 'disconnected', 'finite': True}
    result = {'shape': list(value.shape), 'dtype': str(value.dtype).removeprefix('torch.'),
              'device': value.device.type, 'elements': value.numel()}
    if value.device.type != 'cpu':
        result.update(classification='unavailable', finite=False, reason='not_cpu')
        return result
    finite = torch.isfinite(value)
    result['finite'] = bool(finite.all())
    if result['finite']:
        result['classification'] = 'connected_zero' if not bool(torch.count_nonzero(value)) else 'finite_nonzero'
        return result
    result.update(classification='nonfinite', nan_elements=int(torch.isnan(value).sum()),
                  positive_inf_elements=int(torch.isposinf(value).sum()),
                  negative_inf_elements=int(torch.isneginf(value).sum()))
    # A bounded list of scalar observations avoids an unbounded nonzero-index
    # allocation and never modifies the observed gradient.
    invalid = (~finite).reshape(-1).numpy()
    observed = []
    for _ in range(min(samples, int(invalid.sum()))):
        index = int(np.argmax(invalid))
        observed.append({'flat_index': index, 'value': safe_metadata(float(value.reshape(-1)[index]))})
        invalid[index] = False
    result['nonfinite_coordinates'] = observed
    return result


def _compare_diagnostic(named, expected, actual, tolerances, guard, storage):
    """Preserve the frozen comparator and add bounded CPU failure coordinates."""
    baseline = storage.current
    transient = 5 * max(p.numel() * p.element_size() for _, p in named)
    storage.set(baseline + transient)
    try:
        summary = base._compare(named, expected, actual, tolerances, guard)
        for row, (name, _) in zip(summary['parameters'], named):
            guard.check()
            left, right = expected[name], actual[name]
            row['reference_observation'] = _gradient_info(left)
            row['actual_observation'] = _gradient_info(right)
            if left is None or right is None:
                continue
            difference = (left - right).abs()
            allowed = tolerances['atol'] + tolerances['rtol'] * left.abs()
            failed = (difference > allowed).reshape(-1).numpy()
            count = int(failed.sum())
            row['coordinates_over_tolerance'] = count
            row['first_failing_coordinates'] = []
            for _ in range(min(8, count)):
                index = int(np.argmax(failed))
                row['first_failing_coordinates'].append({
                    'flat_index': index, 'reference': float(left.reshape(-1)[index]),
                    'actual': float(right.reshape(-1)[index]),
                    'absolute_difference': float(difference.reshape(-1)[index]),
                    'allowed_difference': float(allowed.reshape(-1)[index]),
                })
                failed[index] = False
        return summary
    finally:
        # Do not let a failed resource check here hide the primary comparison.
        storage.current = baseline
        guard.gradient_bytes = baseline


def _vjp_cpu(loss, named, guard, storage, destination, diagnostic, counter_key):
    """Same planned VJP; capture copied values before rejecting nonfinite data."""
    dtype, device = named[0][1].dtype, named[0][1].device
    if (not torch.is_tensor(loss) or loss.numel() != 1 or loss.dtype != dtype
            or loss.device != device or not loss.requires_grad or not torch.isfinite(loss).all()):
        raise ValueError('Every consumed objective must be a finite live scalar of the parameter dtype/device')
    guard.check()
    diagnostic['counts_actual'][counter_key] += 1
    gradients = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True,
                                    retain_graph=diagnostic.pop('_retain_graph', False), create_graph=False)
    baseline = storage.current
    native = sum(g.numel() * g.element_size() for g in gradients if g is not None and g.device.type == 'cpu')
    storage.set(baseline + native)
    copied = 0
    try:
        for (name, parameter), value in zip(named, gradients):
            guard.check()
            if value is None:
                destination[name] = None
                continue
            if value.shape != parameter.shape or value.dtype != dtype or value.device != device:
                diagnostic['anomalies'].append({'stage': guard.stage, 'parameter': name,
                    'classification': 'invalid_metadata', 'shape': list(value.shape),
                    'dtype': str(value.dtype).removeprefix('torch.'), 'device': value.device.type})
                raise ValueError('Parameter gradient shape/dtype/device mismatch: ' + name)
            amount = value.numel() * value.element_size()
            storage.set(baseline + native + copied + amount)
            destination[name] = value.detach().to(device='cpu', copy=True)
            copied += amount
            if not torch.isfinite(value).all():
                diagnostic['anomalies'].append(dict(_gradient_info(destination[name]),
                                                  stage=guard.stage, parameter=name))
                raise FloatingPointError('Nonfinite parameter gradient: ' + name)
        if not any(value is not None for value in destination.values()):
            raise ValueError('Objective has no model-parameter connection')
    finally:
        del gradients
        storage.current = baseline + copied
        guard.gradient_bytes = storage.current
    storage.set(baseline + copied)
    return destination


def _sum_gradients(first, second, guard, storage, destination, diagnostic):
    baseline, added = storage.current, 0
    for name in first:
        guard.check()
        left, right = first[name], second[name]
        if left is None and right is None:
            destination[name] = None
            continue
        value = left if left is not None else right
        amount = value.numel() * value.element_size()
        storage.set(baseline + added + amount)
        destination[name] = value.clone()
        if left is not None and right is not None:
            destination[name].add_(right)
        if not torch.isfinite(destination[name]).all():
            diagnostic['anomalies'].append(dict(_gradient_info(destination[name]),
                                              stage=guard.stage, parameter=name))
            raise FloatingPointError('Nonfinite composed gradient: ' + name)
        added += amount
    storage.set(baseline + added)
    return destination


def _legacy_comparison(summary):
    row_keys = {'parameter', 'elements', 'reference_connected', 'actual_connected', 'matches',
                'max_abs_difference', 'reference_connected_zero', 'actual_connected_zero'}
    return dict(summary, parameters=[{key: value for key, value in row.items() if key in row_keys}
                                     for row in summary['parameters']])


def _compare_stages(named, paths, tolerances, guard, storage, diagnostic):
    comparisons = {}
    for stage in STAGES:
        try:
            summary = _compare_diagnostic(named, paths['reference'][stage], paths['combined'][stage],
                                          tolerances, guard, storage)
        except base.ResourceStop:
            raise  # Never recover further comparisons after a resource stop.
        except Exception as exc:
            observation = _error(exc, getattr(guard, 'stage', 'compare'))
            if diagnostic['primary_error'] is None:
                diagnostic['primary_error'] = observation
            else:
                diagnostic['secondary_errors'].append(observation)
            diagnostic['gradient_comparison'][stage] = {'evaluated': False, 'matches': False,
                                                         'error': observation}
            continue
        comparisons[stage] = summary
        diagnostic['gradient_comparison'][stage] = dict(summary, evaluated=True)
        diagnostic['gates']['gradient.' + stage] = {'evaluated': True, 'matches': bool(summary['matches'])}
    return comparisons


def evaluate_combination_case(model, optimizer, sampler, opt, bank, case, budget, guard, *,
                              epoch, expected_adam_step, tolerances):
    """Return the E161 success tuple, or raise with CPU failure observations."""
    started = time.monotonic()
    named = tuple(model.named_parameters())
    paths, completed, paired = {}, {}, {'combined': {'completed': False, 'entry_is_none': False},
                                      'reference': {'completed': False, 'entry_is_none': False}}
    raw = {'schema': RAW_SCHEMA, 'parameters': [
        {'name': name, 'shape': list(p.shape), 'dtype': str(p.dtype).removeprefix('torch.'), 'numel': p.numel()}
        for name, p in named], 'gradients': paths}
    diagnostic = {'schema': DIAGNOSTIC_SCHEMA, 'case': dict(case), 'status': 'FAILED_DIAGNOSTIC',
        'passed': False, 'gates': {name: {'evaluated': False, 'matches': False} for name in GATE_NAMES},
        'original_loss': {}, 'endpoint_losses_by_path': {}, 'b1_sha256': {},
        'normal_checkpoint_max_abs_by_path': {},
        'state_observations': {'before': {}, 'after': {}, 'evaluated': False, 'unchanged': False},
        'counts_actual': {'total_field_calls': guard.calls, 'cfm_forward_calls_outside_guard': 0,
                         'cfm_parameter_vjps_outside_guard': 0, 'combined_rollout_parameter_vjps': 0,
                         'reference_rollout_parameter_vjps': 0},
        'field_call_phases': {}, 'timing_seconds': {}, 'raw_availability': {},
        'gradient_comparison': {stage: {'evaluated': False, 'matches': False, 'reason': 'not_reached'} for stage in STAGES},
        'anomalies': [], 'primary_error': None, 'secondary_errors': [], 'resource_stopped': False,
        'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED',
        'tolerances': dict(tolerances), 'recipe_id': RECIPE_ID, 'coefficients': dict(COEFFICIENTS)}
    before = None
    device = None
    storage = None
    report = None
    open_phases = {}
    resource_stopped = False
    endpoint_observations = {}

    def gate(name, matches):
        diagnostic['gates'][name] = {'evaluated': True, 'matches': bool(matches)}

    def phase_start(name):
        base._stage(guard, name)
        base._synchronize(device)
        began = time.monotonic(), guard.calls
        open_phases[name] = began
        return began

    def phase_end(name, began):
        base._synchronize(device)
        diagnostic['timing_seconds'][name] = time.monotonic() - began[0]
        diagnostic['field_call_phases'][name] = guard.calls - began[1]
        open_phases.pop(name, None)
        guard.check()

    def new_vector(method, stage):
        paths.setdefault(method, {})[stage] = {}
        completed[(method, stage)] = False
        return paths[method][stage]

    def original(method):
        nonlocal resource_stopped
        began = phase_start('original_' + method)
        losses = None
        with isolated_model_state(model, seed=case['seed'] + 1000000, training=True, device=device):
            def check_original_forward(*_):
                guard.check()
                diagnostic['counts_actual']['cfm_forward_calls_outside_guard'] += 1
            hook = model.register_forward_pre_hook(check_original_forward)
            try:
                losses, log = cfm_diagnostic_losses(model, sampler, opt, bank, case, epoch=epoch, device=device)
                value = float(losses['original_total'].detach())
                diagnostic['original_loss'][method] = safe_metadata(value)
                old = new_vector(method, 'original_total')
                _vjp_cpu(losses['original_total'], named, guard, storage, old, diagnostic,
                         'cfm_parameter_vjps_outside_guard')
                completed[(method, 'original_total')] = True
                b1 = base._buffer_hash(model)
                diagnostic['b1_sha256'][method] = b1
                paired[method].update(original_loss=safe_metadata(value), b1_sha256=b1)
                log = json_scalars(log)
            except Exception as exc:
                resource_stopped = resource_stopped or isinstance(exc, base.ResourceStop)
                diagnostic['primary_error'] = _error(exc, getattr(guard, 'stage', 'unknown'))
                exc.__traceback__ = None
                raise
            finally:
                losses = None  # Discard every train graph reference before B0 restore, including failure.
                hook.remove()
        if base._buffer_hash(model) != b0:
            raise RuntimeError('Original branch failed to restore B0 before rollout')
        phase_end('original_' + method, began)
        return old, value, log, b1

    def auxiliary(method, normal_outputs):
        nonlocal resource_stopped
        began = phase_start(method + '.forward')
        result = objectives = losses = extra = loss = endpoint = endpoint_component = None
        with isolated_model_state(model, seed=case['seed'], training=False, device=device):
            try:
                result = run_stage0_rollout_optimized(sampler, model, features, mode='checkpoint', **kwargs)
                phase_end(method + '.forward', began)
                errors = [float((value.detach().cpu() - reference).abs().max())
                          for value, reference in zip(result['outputs'], normal_outputs)]
                paired[method]['parity_max_abs_by_window'] = errors
                diagnostic['normal_checkpoint_max_abs_by_path'][method] = errors
                if len(diagnostic['normal_checkpoint_max_abs_by_path']) == 2:
                    all_errors = [v for values in diagnostic['normal_checkpoint_max_abs_by_path'].values() for v in values]
                    gate('normal_checkpoint_parity', len(all_errors) == 8
                         and all(math.isfinite(v) and 0 <= v <= 1e-5 for v in all_errors))
                paired[method]['generated'] = result['committed'].detach().cpu().numpy().copy()
                if max(errors) > 1e-5:
                    raise RuntimeError('Normal/checkpointed complete RK4/50 output parity failed')
                base._stage(guard, method + '.objectives')
                start, end = case['score_relative_frames']
                target = torch.as_tensor(bank['gt_normalized'][case['source_index'], start:end], device=device).unsqueeze(0)
                extra = {}
                if case['mode'] == 'self_history':
                    extra = {'prediction_history': result['prefix_history'][0]['gt'][:, :20].detach(),
                             'target_history': torch.as_tensor(bank['gt_normalized'][case['source_index'], 10:30], device=device).unsqueeze(0)}
                entry = extra.get('prediction_history')
                paired[method]['entry'] = None if entry is None else entry.cpu().numpy().copy()
                paired[method]['entry_is_none'] = entry is None
                objectives = compute_rollout_objectives(result['committed'], target, unit_kind=case['mode'], dt=1/15,
                    mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'], face_mean=bank['face_mean'],
                    face_std=bank['face_std'], amplitude_block_frames=10, **extra)
                if tuple(objectives['losses']) != COMPONENTS:
                    raise ValueError('All eight frozen endpoint components in order are required')
                losses = objectives['losses']
                values = {name: float(value.detach()) for name, value in losses.items()}
                diagnostic['endpoint_losses_by_path'][method] = safe_metadata(values)
                paired[method]['endpoint_losses'] = safe_metadata(values)
                base._stage(guard, method + '.ownership')
                calls = guard.calls
                ownership = verify_direct_commit_ownership(result)
                if guard.calls != calls:
                    raise RuntimeError('Direct ownership must not add field calls')
                aux = new_vector(method, 'rollout_weighted')
                if method == 'combined':
                    loss = sum(losses[name] * COEFFICIENTS[name] for name in COMPONENTS)
                    began = phase_start('combined.vjp')
                    _vjp_cpu(loss, named, guard, storage, aux, diagnostic, 'combined_rollout_parameter_vjps')
                    completed[(method, 'rollout_weighted')] = True
                    phase_end('combined.vjp', began)
                    loss = None
                else:
                    for index, component in enumerate(COMPONENTS):
                        began = phase_start('reference.vjp.' + component)
                        endpoint_component = component
                        endpoint = {}
                        diagnostic['_retain_graph'] = index < 7
                        _vjp_cpu(losses[component], named, guard, storage, endpoint, diagnostic,
                                 'reference_rollout_parameter_vjps')
                        endpoint_bytes = base._bytes(endpoint)
                        for name, value in endpoint.items():
                            guard.check()
                            if value is None:
                                aux.setdefault(name, None)
                                continue
                            if aux.get(name) is None:
                                storage.set(storage.current + value.numel() * value.element_size())
                                aux[name] = value.clone().mul_(.125)
                            else:
                                aux[name].add_(value, alpha=.125)
                            if not torch.isfinite(aux[name]).all():
                                diagnostic['anomalies'].append(dict(_gradient_info(aux[name]),
                                                                  stage=guard.stage, parameter=name))
                                raise FloatingPointError('Nonfinite online endpoint accumulation: ' + name)
                        del value
                        endpoint = None
                        storage.set(storage.current - endpoint_bytes)
                        phase_end('reference.vjp.' + component, began)
                    completed[(method, 'rollout_weighted')] = True
                details = {'objective_definition': objectives['definition'], 'supports': objectives['support'],
                           'metrics': json_scalars(objectives['metrics']), 'local_gradient_ownership': ownership,
                           'endpoint_losses': values, 'parity_max_abs_by_window': errors}
                paired[method]['completed'] = True
                return_values = (aux, paired[method]['generated'], paired[method]['entry'], details)
            except Exception as exc:
                resource_stopped = resource_stopped or isinstance(exc, base.ResourceStop)
                diagnostic['primary_error'] = _error(exc, getattr(guard, 'stage', 'unknown'))
                if method == 'reference' and endpoint is not None and endpoint_component is not None:
                    # Keep the already obtained CPU map; it is an unmerged
                    # endpoint observation, never a complete weighted vector.
                    endpoint_observations[endpoint_component] = endpoint
                exc.__traceback__ = None
                raise
            finally:
                # Original/checkpoint graphs are never retained in exception payloads.
                result = objectives = losses = extra = loss = endpoint = None
        if base._buffer_hash(model) != b0:
            raise RuntimeError('Rollout branch changed B0')
        return return_values

    try:
        base._stage(guard, 'preflight')
        named, device, frozen, plan = base._validate(model, optimizer, opt, case, budget, guard,
                                                    expected_adam_step, tolerances)
        storage = base._Storage(guard, plan['cap_bytes'])
        before = _state_hashes(model, optimizer, device, guard)
        diagnostic['state_observations']['before'] = before
        b0 = base._buffer_hash(model)
        diagnostic['b0_sha256'] = b0
        features = base.case_features(bank, case, opt, device)

        def field_before():
            if guard.calls >= budget['max_field_calls']:
                raise base.ResourceStop('Field-call cap reached before the next forward/recompute')
            guard.before_forward()
        kwargs = dict(shape=(1, 34, 192), branch=case['mode'], seed=case['seed'],
                      device=device, before_forward=field_before)
        began = phase_start('normal')
        with isolated_model_state(model, seed=case['seed'], training=False, device=device):
            normal = run_stage0_rollout_optimized(sampler, model, features, mode='normal', **kwargs)
            normal_outputs = [value.detach().cpu().clone() for value in normal['outputs']]
            del normal
        phase_end('normal', began)
        original_values, original_logs, b1s, observations = {}, {}, {}, {}
        for method in ('combined', 'reference'):
            base._synchronize(device); path_started = time.monotonic()
            old, original_values[method], original_logs[method], b1s[method] = original(method)
            aux, generated, entry, details = auxiliary(method, normal_outputs)
            base._stage(guard, method + '.merge')
            total = _sum_gradients(old, aux, guard, storage, new_vector(method, 'total'), diagnostic)
            completed[(method, 'total')] = True
            observations[method] = (generated, entry, details)
            base._synchronize(device)
            diagnostic['timing_seconds'][method + '.two_branch'] = time.monotonic() - path_started
        base._stage(guard, 'compare')
        comparisons = _compare_stages(named, paths, frozen, guard, storage, diagnostic)
        generated, entry, details = observations['combined']
        ref_generated, ref_entry, ref_details = observations['reference']
        same_generated = (generated.dtype == ref_generated.dtype and generated.shape == ref_generated.shape
                          and bool(np.isfinite(generated).all()) and bool(np.isfinite(ref_generated).all())
                          and generated.tobytes() == ref_generated.tobytes())
        same_entry = ((entry is None and ref_entry is None) or
                      (entry is not None and ref_entry is not None and entry.dtype == ref_entry.dtype
                       and entry.shape == ref_entry.shape and bool(np.isfinite(entry).all())
                       and bool(np.isfinite(ref_entry).all()) and entry.tobytes() == ref_entry.tobytes()))
        gate('generated_bitwise', same_generated)
        gate('entry_bitwise', same_entry)
        gate('b1_bitwise', b1s['combined'] == b1s['reference'])
        gate('original_loss_exact', original_values['combined'] == original_values['reference'])
        gate('endpoint_losses_exact', details['endpoint_losses'] == ref_details['endpoint_losses'])
        counts = dict(FIELD_COUNTS[case['mode']])
        phases = diagnostic['field_call_phases']
        count_matches = (all(sum(value for key, value in phases.items() if key.startswith(method + '.'))
                             == counts[method] for method in ('combined', 'reference'))
                         and phases['normal'] == counts['normal'] and guard.calls == counts['total'])
        gate('field_counts_exact', count_matches)
        if not all(diagnostic['gates'][name]['matches'] for name in GATE_NAMES
                   if name not in ('state_unchanged', 'field_counts_exact')):
            raise RuntimeError('Fresh parameter-coordinate/None/output/B1 equivalence failed; tolerances are unchanged')
        for method in ('combined', 'reference'):
            if sum(value for key, value in phases.items() if key.startswith(method + '.')) != counts[method]:
                raise RuntimeError('Complete field-call count mismatch: ' + method)
        if phases['normal'] != counts['normal'] or guard.calls != counts['total']:
            raise RuntimeError('Complete normal/combined/reference field-call total mismatch')
        counts.update(cfm_forward_calls_outside_guard=2, cfm_parameter_vjps_outside_guard=2,
                      combined_rollout_parameter_vjps=1, reference_rollout_parameter_vjps=8)
        report = {'schema': REPORT_SCHEMA, 'case': dict(case), 'device': device.type,
            'dtype': str(named[0][1].dtype).removeprefix('torch.'), 'recipe_id': RECIPE_ID,
            'coefficients': dict(COEFFICIENTS), 'tolerances': dict(frozen), 'counts': counts,
            'field_call_phases': phases, 'timing_seconds': diagnostic['timing_seconds'],
            'gradient_comparison': {stage: _legacy_comparison(value) for stage, value in comparisons.items()},
            'raw_gradient_storage': plan,
            'raw_gradient_storage_bytes': sum(base._bytes(v) for path in paths.values() for v in path.values()),
            'raw_gradient_storage_peak_bytes': guard.peak_gradient_bytes,
            'b0_sha256': b0, 'b1_sha256': b1s, 'original_loss': original_values, 'cfm_loss_log': original_logs,
            'parity': {'normal_checkpoint_max_abs_by_window': details['parity_max_abs_by_window'],
                       'normal_checkpoint_atol': 1e-5, 'combined_reference_generated_bitwise': same_generated,
                       'combined_reference_entry_bitwise': same_entry, 'combined_reference_b1_bitwise': True},
            'array_value_sha256': {'committed': nested_tensor_hash(generated), 'entry_history': nested_tensor_hash(entry)},
            'objective_definition': details['objective_definition'], 'supports': details['supports'],
            'metrics': details['metrics'], 'endpoint_losses': details['endpoint_losses'],
            'local_gradient_ownership': details['local_gradient_ownership'], 'original_parameter_vjps_per_path': 1,
            'one_shared_backward': False, 'parameter_grad_assignment': False, 'clip_applied': False,
            'optimizer_updates': 0, 'training_authorized': False, 'quality_admission': 'NOT_EVALUATED'}
    except Exception as exc:
        resource_stopped = resource_stopped or isinstance(exc, base.ResourceStop)
        observation = _error(exc, getattr(guard, 'stage', 'unknown'))
        if diagnostic['primary_error'] is None:
            diagnostic['primary_error'] = observation
        elif observation != diagnostic['primary_error']:
            diagnostic['secondary_errors'].append(observation)
    finally:
        for name, began in open_phases.items():
            diagnostic['field_call_phases'][name] = guard.calls - began[1]
            diagnostic['timing_seconds'][name] = time.monotonic() - began[0]
        if before is not None and not resource_stopped:
            try:
                base._stage(guard, 'state_after')
                after = _state_hashes(model, optimizer, device, guard)
                unchanged = after == before and all(p.grad is None for _, p in named)
                diagnostic['state_observations'].update(after=after, evaluated=True, unchanged=unchanged)
                gate('state_unchanged', unchanged)
                if not unchanged:
                    raise RuntimeError('Zero-update model/Adam/execution mutation; fail closed without full parameter/Adam restore')
            except Exception as exc:
                resource_stopped = resource_stopped or isinstance(exc, base.ResourceStop)
                observation = _error(exc, 'state_after')
                if diagnostic['primary_error'] is None:
                    diagnostic['primary_error'] = observation
                else:
                    diagnostic['secondary_errors'].append(observation)
        if resource_stopped:
            diagnostic['state_observations']['not_evaluated_reason'] = 'resource_stop_no_recovery_hash'

    diagnostic.pop('_retain_graph', None)
    diagnostic['counts_actual']['total_field_calls'] = guard.calls
    # These observations use only already captured metadata/CPU arrays. Missing
    # comparisons stay unevaluated; no VJP/forward or expired-budget recovery is
    # performed to complete a failed case.
    for name, values in (('original_loss_exact', diagnostic['original_loss']),
                         ('b1_bitwise', diagnostic['b1_sha256']),
                         ('endpoint_losses_exact', diagnostic['endpoint_losses_by_path'])):
        if not diagnostic['gates'][name]['evaluated'] and set(values) == {'combined', 'reference'}:
            finite = True
            if name == 'original_loss_exact':
                finite = all(type(v) in (float, int) and math.isfinite(v) for v in values.values())
            elif name == 'endpoint_losses_exact':
                finite = all(set(v) == set(COMPONENTS)
                             and all(type(s) in (float, int) and math.isfinite(s) for s in v.values())
                             for v in values.values())
            gate(name, finite and values['combined'] == values['reference'])
    if (not resource_stopped and all('generated' in path for path in paired.values())
            and not diagnostic['gates']['generated_bitwise']['evaluated']):
        left, right = paired['combined']['generated'], paired['reference']['generated']
        gate('generated_bitwise', left.dtype == right.dtype and left.shape == right.shape
             and bool(np.isfinite(left).all()) and bool(np.isfinite(right).all())
             and left.tobytes() == right.tobytes())
    if (not resource_stopped and all('entry' in path for path in paired.values())
            and not diagnostic['gates']['entry_bitwise']['evaluated']):
        left, right = paired['combined']['entry'], paired['reference']['entry']
        gate('entry_bitwise', (left is None and right is None) or
             (left is not None and right is not None and left.dtype == right.dtype
              and left.shape == right.shape and bool(np.isfinite(left).all())
              and bool(np.isfinite(right).all()) and left.tobytes() == right.tobytes()))
    actual = diagnostic['counts_actual']
    expected = FIELD_COUNTS.get(case.get('mode'))
    phases = diagnostic['field_call_phases']
    if expected is not None:
        expected_phases = {'normal': expected['normal'], 'original_combined': 0, 'original_reference': 0,
                           'combined.forward': expected['combined'] - 800, 'combined.vjp': 800,
                           'reference.forward': expected['reference'] - 8 * 800,
                           **{'reference.vjp.' + name: 800 for name in COMPONENTS}}
        gate('field_counts_exact', phases == expected_phases and actual == {
            'total_field_calls': expected['total'], 'cfm_forward_calls_outside_guard': 2,
            'cfm_parameter_vjps_outside_guard': 2, 'combined_rollout_parameter_vjps': 1,
            'reference_rollout_parameter_vjps': 8})
    if diagnostic['primary_error'] is None and not all(
            value['evaluated'] and value['matches'] for value in diagnostic['gates'].values()):
        diagnostic['primary_error'] = {'type': 'RuntimeError',
            'message': 'Fresh parameter-coordinate/None/output/B1 equivalence failed; tolerances are unchanged',
            'stage': getattr(guard, 'stage', 'unknown')}
    diagnostic['elapsed_case_seconds'] = time.monotonic() - started
    diagnostic['raw_availability'] = {method: {stage: {
        'status': 'available' if completed.get((method, stage)) else 'partial' if stage in paths.get(method, {}) else 'unavailable',
        'parameters_captured': (len(paths.get(method, {}).get(stage, {})) if completed.get((method, stage))
                                else sum(value is not None for value in paths.get(method, {}).get(stage, {}).values())),
        'semantics': ('complete_vector' if completed.get((method, stage)) else
                      'unavailable' if stage not in paths.get(method, {}) else
                      'partial_accumulator' if stage == 'total' or method == 'reference' and stage == 'rollout_weighted'
                      else 'partial_vjp'),
    } for stage in STAGES} for method in ('combined', 'reference')}
    diagnostic['state_observations'].update(full_parameter_adam_snapshot_saved=False,
        mutation_recovery='buffers/modes/RNG isolated; parameter/Adam mutation fails closed without full restore')
    diagnostic['cost'] = {'elapsed_seconds': diagnostic['elapsed_case_seconds'],
        'host_rss_peak_bytes': guard.peak_rss, 'cpu_gradient_storage_peak_bytes': getattr(guard, 'peak_gradient_bytes', 0),
        'cuda_allocated_peak_bytes': 0, 'cuda_reserved_peak_bytes': 0}
    try:
        if device is not None and device.type == 'cuda':
            diagnostic['cost'].update(cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(device),
                                      cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(device))
    except Exception as exc:
        resource_stopped = resource_stopped or isinstance(exc, base.ResourceStop)
        observation = _error(exc, 'allocator_observation')
        if diagnostic['primary_error'] is None:
            diagnostic['primary_error'] = observation
        else:
            diagnostic['secondary_errors'].append(observation)

    def failure_payload():
        # guard.check may later pass after a field cap or a secondary stop.
        # Once observed, the stop remains visible to every export boundary.
        diagnostic['resource_stopped'] = bool(resource_stopped or any(
            error is not None and error.get('type') == 'ResourceStop'
            for error in [diagnostic['primary_error'], *diagnostic['secondary_errors']]))
        # A partial accumulator is not a final weighted vector. Missing/None
        # cells there are unavailable, never proof of model disconnection.
        finished, partial = {}, {}
        for method, vectors in paths.items():
            for stage, vector in vectors.items():
                if completed.get((method, stage)):
                    finished.setdefault(method, {})[stage] = vector
                else:
                    partial.setdefault(method, {})[stage] = {name: value for name, value in vector.items() if value is not None}
        failure_raw = dict(raw, gradients=finished, partial_gradients=partial)
        if endpoint_observations:
            failure_raw['endpoint_observations'] = endpoint_observations
        return {'diagnostic_report': safe_metadata(diagnostic), 'raw_gradient_payload': failure_raw,
                'outputs_by_path': safe_metadata(paired)}

    if diagnostic['primary_error'] is not None:
        raise CombinationDiagnosticFailure(failure_payload()) from None
    report.update(state_unchanged=True, state_observations={
        key: value for key, value in diagnostic['state_observations'].items() if key != 'evaluated'})
    report['timing_seconds']['whole_case'] = diagnostic['elapsed_case_seconds']
    report['cost'] = diagnostic['cost']
    try:
        guard.check()
    except Exception as exc:
        resource_stopped = resource_stopped or isinstance(exc, base.ResourceStop)
        diagnostic['primary_error'] = _error(exc, getattr(guard, 'stage', 'unknown'))
        raise CombinationDiagnosticFailure(failure_payload()) from None
    return report, generated, entry, raw
