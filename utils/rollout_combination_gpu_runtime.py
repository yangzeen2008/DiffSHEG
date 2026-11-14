"""Fresh two-branch, zero-update rollout combination and coordinate reference.

This module has no checkpoint loader, optimizer step, launcher or artifact writer.
The original train graph is consumed before restoring B0. The rollout graph uses
eval mode at B0. A fresh reference repeats both branches and accumulates eight
independent endpoint VJPs on CPU, rather than reusing historical summaries.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from assets.run_v5_rollout_stage0 import case_features, cfm_diagnostic_losses
from utils.rollout_objectives import COMPONENTS, compute_rollout_objectives
from utils.rollout_stage0_optimized import (
    run_stage0_rollout_optimized, verify_direct_commit_ownership,
)
from utils.rollout_stage0_runtime import (
    ResourceStop, execution_state_hash, isolated_model_state, json_scalars,
    nested_tensor_hash,
)


REPORT_SCHEMA = 'rollout_combination_gpu_case_v1'
RAW_SCHEMA = 'rollout_combination_raw_gradients_v1'
RECIPE_ID = 'engineering_uniform_eighth_v1'
COEFFICIENTS = {name: .125 for name in COMPONENTS}
STAGES = ('original_total', 'rollout_weighted', 'total')
FIELD_COUNTS = {
    'cold_start': {'normal': 800, 'combined': 1600, 'reference': 7200, 'total': 9600},
    'self_history': {'normal': 1000, 'combined': 1800, 'reference': 7400, 'total': 10200},
}
MAX_CPU_GRADIENT_BYTES = 8 * 2**30


def _synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _stage(guard, name):
    guard.stage = name
    guard.check()


def _buffer_hash(model):
    return nested_tensor_hash(dict(model.named_buffers()))


def _state_hashes(model, optimizer, device, guard):
    result = {}
    for name, value in (('model', model.state_dict()), ('adam', optimizer.state_dict())):
        guard.check()
        result[name] = nested_tensor_hash(value)
    guard.check()
    result['execution'] = execution_state_hash(model, device)
    return result


def _validate(model, optimizer, opt, case, budget, guard, expected_step, tolerances):
    device = torch.device(opt.device)
    named = tuple(model.named_parameters())
    if not named or len({id(p) for _, p in named}) != len(named):
        raise ValueError('A nonempty model with unique named parameters is required')
    dtype = named[0][1].dtype
    if device.type not in ('cpu', 'cuda') or dtype not in (torch.float32, torch.float64):
        raise ValueError('Only CPU float32/float64 or CUDA float32 is supported')
    if device.type == 'cuda' and dtype != torch.float32:
        raise ValueError('CUDA execution requires float32 parameters')
    frozen = {'rtol': 1e-4, 'atol': 1e-6} if dtype == torch.float32 else {'rtol': 1e-9, 'atol': 1e-8}
    if not isinstance(tolerances, dict) or tolerances != frozen:
        raise ValueError('Coordinate-equivalence tolerances differ from the frozen dtype contract')
    if torch.is_autocast_enabled() or (hasattr(torch, 'is_autocast_cpu_enabled') and torch.is_autocast_cpu_enabled()):
        raise ValueError('AMP/autocast is forbidden')
    if device.type == 'cuda' and (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        raise ValueError('TF32 must be disabled before CUDA execution')
    if type(expected_step) is not int or expected_step < 0:
        raise ValueError('Expected Adam step must be a nonnegative integer')
    grouped = [p for group in optimizer.param_groups for p in group['params']]
    parameters = [p for _, p in named]
    if (not isinstance(optimizer, torch.optim.Adam) or len(grouped) != len(parameters)
            or {id(p) for p in grouped} != {id(p) for p in parameters}
            or set(optimizer.state) != set(parameters)):
        raise ValueError('Complete Adam must cover every model parameter exactly once')
    for name, parameter in named:
        guard.check()
        if (not parameter.requires_grad or parameter.device != device or parameter.dtype != dtype
                or parameter.numel() == 0 or not torch.isfinite(parameter).all()):
            raise ValueError('Invalid fully trainable parameter: ' + name)
        if parameter.grad is not None:
            raise ValueError('Existing .grad is forbidden: ' + name)
        state = optimizer.state[parameter]
        step = state.get('step')
        if (not torch.is_tensor(step) or step.numel() != 1 or not torch.isfinite(step).all()
                or float(step) != expected_step):
            raise ValueError('Adam step mismatch: ' + name)
        for key in ('exp_avg', 'exp_avg_sq'):
            value = state.get(key)
            if (not torch.is_tensor(value) or value.shape != parameter.shape or value.dtype != dtype
                    or value.device != device or not torch.isfinite(value).all()):
                raise ValueError('Invalid Adam moment: ' + name + '/' + key)
        if (state['exp_avg_sq'] < 0).any():
            raise ValueError('Negative Adam second moment: ' + name)
        if 'max_exp_avg_sq' in state:
            value = state['max_exp_avg_sq']
            if (value.shape != parameter.shape or value.dtype != dtype or value.device != device
                    or not torch.isfinite(value).all() or (value < 0).any()):
                raise ValueError('Invalid AMSGrad maximum: ' + name)
    if any(buffer.device != device or not torch.isfinite(buffer).all() for buffer in model.buffers()):
        raise ValueError('Model buffers must be finite and reside on the execution device')
    mode = case.get('mode')
    expected_windows = [0, 1, 2, 3] if mode == 'cold_start' else [1, 2, 3, 4]
    if (mode not in FIELD_COUNTS or case.get('window_indices') != expected_windows
            or case.get('warmup_window_indices') != ([] if mode == 'cold_start' else [0])
            or case.get('score_relative_frames') != ([0, 60] if mode == 'cold_start' else [30, 70])
            or type(case.get('seed')) is not int or not 0 <= case['seed'] < 2**63 - 1000005
            or type(case.get('source_index')) is not int or case['source_index'] < 0):
        raise ValueError('Exactly the frozen four active windows and detached warmup are required')
    if guard.calls != 0 or torch.device(guard.device) != device:
        raise ValueError('A fresh resource guard on the execution device is required')
    vector_bytes = sum(p.numel() * p.element_size() for p in parameters)
    largest = max(p.numel() * p.element_size() for p in parameters)
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    # Six persisted vectors; reference transfer can temporarily hold seven.
    # Coordinate comparison uses at most five parameter-sized temporaries.
    upper = max(7 * vector_bytes, 6 * vector_bytes + 5 * largest) + 2 * buffer_bytes
    cap = budget.get('cpu_gradient_storage_bytes')
    if type(cap) is not int or not 0 < cap <= MAX_CPU_GRADIENT_BYTES:
        raise ValueError('CPU raw-gradient storage must have an explicit cap of at most 8 GiB')
    if upper > cap:
        raise ResourceStop('Raw-gradient and transient storage preflight exceeds the CPU cap')
    if type(budget.get('max_field_calls')) is not int or budget['max_field_calls'] < FIELD_COUNTS[mode]['total']:
        raise ResourceStop('Field-call budget cannot cover normal, combined and all eight fresh reference VJPs')
    return named, device, frozen, {'vector_bytes': vector_bytes, 'persisted_upper_bytes': 6 * vector_bytes,
                                  'estimated_peak_bytes': upper, 'cap_bytes': cap}


def _bytes(gradient_map):
    return sum(value.numel() * value.element_size() for value in gradient_map.values() if value is not None)


class _Storage:
    def __init__(self, guard, cap):
        self.guard, self.cap, self.current = guard, cap, 0
        self.set(0)

    def set(self, value):
        self.current = value
        self.guard.gradient_bytes = value
        self.guard.peak_gradient_bytes = max(getattr(self.guard, 'peak_gradient_bytes', 0), value)
        if value > self.cap:
            raise ResourceStop('CPU raw-gradient storage cap reached before further allocation')
        self.guard.check()


def _vjp_cpu(loss, named, guard, storage, *, retain_graph=False):
    dtype, device = named[0][1].dtype, named[0][1].device
    if (not torch.is_tensor(loss) or loss.numel() != 1 or loss.dtype != dtype
            or loss.device != device or not loss.requires_grad or not torch.isfinite(loss).all()):
        raise ValueError('Every consumed objective must be a finite live scalar of the parameter dtype/device')
    guard.check()
    gradients = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True,
                                    retain_graph=retain_graph, create_graph=False)
    base = storage.current
    native_bytes = sum(g.numel() * g.element_size() for g in gradients if g is not None and g.device.type == 'cpu')
    storage.set(base + native_bytes)
    result, copied = {}, 0
    for (name, parameter), value in zip(named, gradients):
        guard.check()
        if value is None:
            result[name] = None
            continue
        if value.shape != parameter.shape or value.dtype != dtype or value.device != device:
            raise ValueError('Parameter gradient shape/dtype/device mismatch: ' + name)
        if not torch.isfinite(value).all():
            raise FloatingPointError('Nonfinite parameter gradient: ' + name)
        amount = value.numel() * value.element_size()
        storage.set(base + native_bytes + copied + amount)
        result[name] = value.detach().to(device='cpu', copy=True)
        copied += amount
    if not any(value is not None for value in result.values()):
        raise ValueError('Objective has no model-parameter connection')
    del value, gradients
    storage.set(base + copied)
    return result


def _sum_gradients(first, second, guard, storage):
    result, base, added = {}, storage.current, 0
    for name in first:
        guard.check()
        left, right = first[name], second[name]
        if left is None and right is None:
            result[name] = None
            continue
        value = left if left is not None else right
        amount = value.numel() * value.element_size()
        storage.set(base + added + amount)
        result[name] = value.clone()
        if left is not None and right is not None:
            result[name].add_(right)
        if not torch.isfinite(result[name]).all():
            raise FloatingPointError('Nonfinite composed gradient: ' + name)
        added += amount
    storage.set(base + added)
    return result


def _compare(named, expected, actual, tolerances, guard):
    rows, compared = [], 0
    for name, parameter in named:
        guard.check()
        left, right = expected[name], actual[name]
        row = {'parameter': name, 'elements': parameter.numel(),
               'reference_connected': left is not None, 'actual_connected': right is not None,
               'matches': (left is None) == (right is None)}
        for value in (left, right):
            if value is not None and (value.device.type != 'cpu' or value.shape != parameter.shape
                    or value.dtype != parameter.dtype or not torch.isfinite(value).all()):
                raise ValueError('Raw comparison gradient identity mismatch: ' + name)
        if left is not None and right is not None:
            difference = (left - right).abs()
            allowed = tolerances['atol'] + tolerances['rtol'] * left.abs()
            reference_zero = bool(torch.count_nonzero(left) == 0)
            actual_zero = bool(torch.count_nonzero(right) == 0)
            row.update(max_abs_difference=float(difference.max()),
                       reference_connected_zero=reference_zero,
                       actual_connected_zero=actual_zero,
                       matches=bool((difference <= allowed).all()) and reference_zero == actual_zero)
            compared += parameter.numel()
        rows.append(row)
    return {'matches': all(row['matches'] for row in rows), 'parameter_tensors': len(rows),
            'compared_gradient_elements': compared, 'rtol': tolerances['rtol'], 'atol': tolerances['atol'],
            'disconnected_tensors': sum(not row['reference_connected'] for row in rows),
            'connected_zero_tensors': sum(row.get('reference_connected_zero', False) for row in rows),
            'parameters': rows}


def evaluate_combination_case(model, optimizer, sampler, opt, bank, case, budget, guard, *,
                              epoch, expected_adam_step, tolerances):
    """Return report, commits, actual entry and six named CPU raw-gradient maps.

    Combined timing excludes normal parity and fresh-reference work. Whole-case
    resources include both. Parameter or Adam mutation fails closed; no full
    model/Adam deepcopy is taken and no restoration of those values is claimed.
    """
    started = time.monotonic()
    _stage(guard, 'preflight')
    named, device, frozen, plan = _validate(model, optimizer, opt, case, budget, guard,
                                           expected_adam_step, tolerances)
    storage = _Storage(guard, plan['cap_bytes'])
    before = _state_hashes(model, optimizer, device, guard)
    b0 = _buffer_hash(model)
    features = case_features(bank, case, opt, device)
    field_phases, timings = {}, {}

    def field_before():
        if guard.calls >= budget['max_field_calls']:
            raise ResourceStop('Field-call cap reached before the next forward/recompute')
        guard.before_forward()

    kwargs = dict(shape=(1, 34, 192), branch=case['mode'], seed=case['seed'],
                  device=device, before_forward=field_before)

    def phase_start(name):
        _stage(guard, name)
        _synchronize(device)
        return time.monotonic(), guard.calls

    def phase_end(name, began):
        _synchronize(device)
        timings[name] = time.monotonic() - began[0]
        field_phases[name] = guard.calls - began[1]
        guard.check()

    def original(method):
        began = phase_start('original_' + method)
        with isolated_model_state(model, seed=case['seed'] + 1000000, training=True, device=device):
            # The original four-window CFM forward is outside the RK4 counter.
            def check_original_forward(*_):
                guard.check()
                # Forward pre-hooks must return None to keep the original inputs.
            hook = model.register_forward_pre_hook(check_original_forward)
            try:
                losses, log = cfm_diagnostic_losses(model, sampler, opt, bank, case, epoch=epoch, device=device)
                value = float(losses['original_total'].detach())
                raw = _vjp_cpu(losses['original_total'], named, guard, storage)
                b1 = _buffer_hash(model)
                del losses  # Consume/discard all train graph references before B0 restore.
            finally:
                hook.remove()
        if _buffer_hash(model) != b0:
            raise RuntimeError('Original branch failed to restore B0 before rollout')
        phase_end('original_' + method, began)
        return raw, value, json_scalars(log), b1

    def auxiliary(method, normal_outputs):
        began = phase_start(method + '.forward')
        with isolated_model_state(model, seed=case['seed'], training=False, device=device):
            result = run_stage0_rollout_optimized(sampler, model, features, mode='checkpoint', **kwargs)
            phase_end(method + '.forward', began)
            errors = [float((value.detach().cpu() - reference).abs().max())
                      for value, reference in zip(result['outputs'], normal_outputs)]
            if max(errors) > 1e-5:
                raise RuntimeError('Normal/checkpointed complete RK4/50 output parity failed')
            _stage(guard, method + '.objectives')
            start, end = case['score_relative_frames']
            target = torch.as_tensor(bank['gt_normalized'][case['source_index'], start:end], device=device).unsqueeze(0)
            extra = {}
            if case['mode'] == 'self_history':
                extra = {'prediction_history': result['prefix_history'][0]['gt'][:, :20].detach(),
                         'target_history': torch.as_tensor(bank['gt_normalized'][case['source_index'], 10:30], device=device).unsqueeze(0)}
            objectives = compute_rollout_objectives(result['committed'], target, unit_kind=case['mode'], dt=1/15,
                mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'], face_mean=bank['face_mean'],
                face_std=bank['face_std'], amplitude_block_frames=10, **extra)
            if tuple(objectives['losses']) != COMPONENTS:
                raise ValueError('All eight frozen endpoint components in order are required')
            losses = objectives['losses']
            values = {name: float(loss.detach()) for name, loss in losses.items()}
            _stage(guard, method + '.ownership')
            calls = guard.calls
            ownership = verify_direct_commit_ownership(result)
            if guard.calls != calls:
                raise RuntimeError('Direct ownership must not add field calls')
            if method == 'combined':
                loss = sum(losses[name] * COEFFICIENTS[name] for name in COMPONENTS)
                began = phase_start('combined.vjp')
                raw = _vjp_cpu(loss, named, guard, storage)
                phase_end('combined.vjp', began)
                del loss
            else:
                raw = {name: None for name, _ in named}
                for index, component in enumerate(COMPONENTS):
                    began = phase_start('reference.vjp.' + component)
                    endpoint = _vjp_cpu(losses[component], named, guard, storage, retain_graph=index < 7)
                    endpoint_bytes = _bytes(endpoint)
                    for name, value in endpoint.items():
                        guard.check()
                        if value is None:
                            continue
                        if raw[name] is None:
                            amount = value.numel() * value.element_size()
                            storage.set(storage.current + amount)
                            raw[name] = value.clone().mul_(.125)
                        else:
                            raw[name].add_(value, alpha=.125)
                        if not torch.isfinite(raw[name]).all():
                            raise FloatingPointError('Nonfinite online endpoint accumulation: ' + name)
                    del value, endpoint
                    storage.set(storage.current - endpoint_bytes)
                    phase_end('reference.vjp.' + component, began)
            generated = result['committed'].detach().cpu().numpy().copy()
            entry = extra.get('prediction_history')
            entry = None if entry is None else entry.cpu().numpy().copy()
            details = {'objective_definition': objectives['definition'], 'supports': objectives['support'],
                       'metrics': json_scalars(objectives['metrics']), 'local_gradient_ownership': ownership,
                       'endpoint_losses': values, 'parity_max_abs_by_window': errors}
            del losses, objectives, result, extra
        if _buffer_hash(model) != b0:
            raise RuntimeError('Rollout branch changed B0')
        return raw, generated, entry, details

    try:
        began = phase_start('normal')
        with isolated_model_state(model, seed=case['seed'], training=False, device=device):
            normal = run_stage0_rollout_optimized(sampler, model, features, mode='normal', **kwargs)
            normal_outputs = [value.detach().cpu().clone() for value in normal['outputs']]
            del normal
        phase_end('normal', began)
        paths, original_values, original_logs, b1s, observations = {}, {}, {}, {}, {}
        for method in ('combined', 'reference'):
            _synchronize(device); path_started = time.monotonic()
            old, original_values[method], original_logs[method], b1s[method] = original(method)
            aux, generated, entry, details = auxiliary(method, normal_outputs)
            _stage(guard, method + '.merge')
            total = _sum_gradients(old, aux, guard, storage)
            paths[method] = {'original_total': old, 'rollout_weighted': aux, 'total': total}
            observations[method] = (generated, entry, details)
            _synchronize(device); timings[method + '.two_branch'] = time.monotonic() - path_started
        _stage(guard, 'compare')
        comparisons = {stage: _compare(named, paths['reference'][stage], paths['combined'][stage], frozen, guard)
                       for stage in STAGES}
        generated, entry, details = observations['combined']
        ref_generated, ref_entry, ref_details = observations['reference']
        same_generated = generated.dtype == ref_generated.dtype and generated.tobytes() == ref_generated.tobytes()
        same_entry = ((entry is None and ref_entry is None) or
                      (entry is not None and ref_entry is not None and entry.dtype == ref_entry.dtype
                       and entry.shape == ref_entry.shape and entry.tobytes() == ref_entry.tobytes()))
        if (not all(row['matches'] for row in comparisons.values()) or not same_generated or not same_entry
                or b1s['combined'] != b1s['reference'] or original_values['combined'] != original_values['reference']
                or details['endpoint_losses'] != ref_details['endpoint_losses']):
            raise RuntimeError('Fresh parameter-coordinate/None/output/B1 equivalence failed; tolerances are unchanged')
        counts = dict(FIELD_COUNTS[case['mode']])
        for method in ('combined', 'reference'):
            actual = sum(value for key, value in field_phases.items() if key.startswith(method + '.'))
            if actual != counts[method]:
                raise RuntimeError('Complete field-call count mismatch: ' + method)
        if field_phases['normal'] != counts['normal'] or guard.calls != counts['total']:
            raise RuntimeError('Complete normal/combined/reference field-call total mismatch')
        counts.update(cfm_forward_calls_outside_guard=2, cfm_parameter_vjps_outside_guard=2,
                      combined_rollout_parameter_vjps=1, reference_rollout_parameter_vjps=8)
        raw = {'schema': RAW_SCHEMA,
               'parameters': [{'name': name, 'shape': list(p.shape), 'dtype': str(p.dtype).removeprefix('torch.'),
                               'numel': p.numel()} for name, p in named], 'gradients': paths}
        report = {'schema': REPORT_SCHEMA, 'case': dict(case), 'device': device.type,
                  'dtype': str(named[0][1].dtype).removeprefix('torch.'), 'recipe_id': RECIPE_ID,
                  'coefficients': dict(COEFFICIENTS), 'tolerances': dict(frozen), 'counts': counts,
                  'field_call_phases': field_phases, 'timing_seconds': timings,
                  'gradient_comparison': comparisons, 'raw_gradient_storage': plan,
                  'raw_gradient_storage_bytes': sum(_bytes(vector) for path in paths.values() for vector in path.values()),
                  'raw_gradient_storage_peak_bytes': guard.peak_gradient_bytes,
                  'b0_sha256': b0, 'b1_sha256': b1s, 'original_loss': original_values,
                  'cfm_loss_log': original_logs,
                  'parity': {'normal_checkpoint_max_abs_by_window': details['parity_max_abs_by_window'],
                             'normal_checkpoint_atol': 1e-5, 'combined_reference_generated_bitwise': same_generated,
                             'combined_reference_entry_bitwise': same_entry, 'combined_reference_b1_bitwise': True},
                  'array_value_sha256': {'committed': nested_tensor_hash(generated), 'entry_history': nested_tensor_hash(entry)},
                  'objective_definition': details['objective_definition'], 'supports': details['supports'],
                  'metrics': details['metrics'], 'endpoint_losses': details['endpoint_losses'],
                  'local_gradient_ownership': details['local_gradient_ownership'],
                  'original_parameter_vjps_per_path': 1, 'one_shared_backward': False,
                  'parameter_grad_assignment': False, 'clip_applied': False, 'optimizer_updates': 0,
                  'training_authorized': False, 'quality_admission': 'NOT_EVALUATED'}
    finally:
        _stage(guard, 'state_after')
        after = _state_hashes(model, optimizer, device, guard)
        if after != before or any(parameter.grad is not None for _, parameter in named):
            raise RuntimeError('Zero-update model/Adam/execution mutation; fail closed without full parameter/Adam restore')
    report.update(state_unchanged=True, state_observations={'before': before, 'after': after, 'unchanged': True,
        'full_parameter_adam_snapshot_saved': False,
        'mutation_recovery': 'buffers/modes/RNG isolated; parameter/Adam mutation fails closed without full restore'})
    report['timing_seconds']['whole_case'] = time.monotonic() - started
    report['cost'] = {
        'elapsed_seconds': report['timing_seconds']['whole_case'],
        'host_rss_peak_bytes': guard.peak_rss,
        'cpu_gradient_storage_peak_bytes': guard.peak_gradient_bytes,
        'cuda_allocated_peak_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
        'cuda_reserved_peak_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else 0,
    }
    guard.check()
    return report, generated, entry, raw
