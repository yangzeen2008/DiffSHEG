"""CPU-only zero-update composition of original and rollout parameter VJPs.

The train graph is consumed before its BN buffers are restored. The eval
rollout graph is then built and consumed at B0. This is two branch VJPs, not
one shared backward, and never assigns .grad, clips, or calls optimizer.step.
No checkpoint, dataset, device transfer, or research-model loader is provided.
"""
from contextlib import contextmanager
from copy import deepcopy
import math
from numbers import Real
import random
import time

import numpy as np
import torch

from utils.rollout_objectives import COMPONENTS
from utils.rollout_stage0_runtime import isolated_model_state, nested_tensor_hash


ENGINEERING_RECIPE_ID = 'engineering_uniform_eighth_v1'
ENGINEERING_COEFFICIENTS = tuple((name, 0.125) for name in COMPONENTS)
_FLAGS = ('expression_only', 'expCondition_gesture_only', 'gesture_only')


def _parameters(model):
    values = tuple(model.named_parameters())
    if not values or any(not parameter.requires_grad for _, parameter in values):
        raise ValueError('This CPU contract requires a nonempty, fully trainable model')
    if len({id(parameter) for _, parameter in values}) != len(values):
        raise ValueError('Duplicate parameter identities are unsupported')
    if any(parameter.device.type != 'cpu' or parameter.dtype not in (torch.float32, torch.float64)
           for _, parameter in values):
        raise ValueError('CPU float32/float64 parameters are required; CUDA is not admitted')
    return values


def validate_coefficients(losses, coefficients):
    """Require explicit finite coefficients; omitted and zero are different.

    A zero coefficient excludes the term from both the scalar graph and its
    gradient reference. It must not create fake connected-zero gradients.
    """
    if not isinstance(losses, dict) or not losses:
        raise ValueError('A nonempty named scalar-loss dictionary is required')
    if not isinstance(coefficients, dict) or set(coefficients) != set(losses):
        raise ValueError('Coefficient names must exactly match the loss names')
    for name, coefficient in coefficients.items():
        if isinstance(coefficient, bool) or not isinstance(coefficient, Real) or not math.isfinite(coefficient):
            raise ValueError('Coefficients must be finite real numbers: ' + name)
    if not any(value != 0 for value in coefficients.values()):
        raise ValueError('An all-zero combination is not a VJP contract')
    for name, loss in losses.items():
        if (not isinstance(loss, torch.Tensor) or loss.device.type != 'cpu'
                or not loss.is_floating_point() or loss.numel() != 1):
            raise ValueError('Every objective must be a floating CPU scalar: ' + name)
        if not torch.isfinite(loss).all():
            raise FloatingPointError('Nonfinite objective: ' + name)


def weighted_scalar(losses, coefficients):
    validate_coefficients(losses, coefficients)
    result = None
    for name, loss in losses.items():
        coefficient = coefficients[name]
        if coefficient != 0:
            term = loss * float(coefficient)
            result = term if result is None else result + term
    if not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite weighted objective')
    return result


def parameter_vjp(loss, named_parameters, *, retain_graph=False):
    """Keep None, connected zero, dtype and parameter order without .grad."""
    named_parameters = tuple(named_parameters)
    validate_coefficients({'objective': loss}, {'objective': 1.})
    parameters = tuple(parameter for _, parameter in named_parameters)
    gradients = (torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=retain_graph)
                 if loss.requires_grad else (None,) * len(parameters))
    result = []
    for (name, parameter), gradient in zip(named_parameters, gradients):
        if gradient is None:
            result.append(None)
        elif not torch.isfinite(gradient).all():
            raise FloatingPointError('Nonfinite parameter gradient: ' + name)
        else:
            result.append(gradient.detach().clone())
    return tuple(result)


def add_weighted_gradients(named_parameters, gradients_by_component, coefficients):
    """Linear accumulation in declared component order, preserving connection."""
    named_parameters = tuple(named_parameters)
    if not gradients_by_component or set(gradients_by_component) != set(coefficients):
        raise ValueError('Gradient component and coefficient identities must match')
    dummy = {name: torch.tensor(0.) for name in gradients_by_component}
    validate_coefficients(dummy, coefficients)
    result = [None] * len(named_parameters)
    for component, gradients in gradients_by_component.items():
        if len(gradients) != len(named_parameters):
            raise ValueError('Parameter count mismatch: ' + component)
        weight = float(coefficients[component])
        for index, ((name, parameter), gradient) in enumerate(zip(named_parameters, gradients)):
            if gradient is not None:
                if (not isinstance(gradient, torch.Tensor) or gradient.shape != parameter.shape
                        or gradient.dtype != parameter.dtype or gradient.device != parameter.device):
                    raise ValueError('Gradient shape/dtype/device mismatch: ' + name)
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError('Nonfinite reference gradient: ' + name)
            if weight == 0 or gradient is None:
                continue
            term = gradient * weight
            result[index] = term if result[index] is None else result[index] + term
    if any(value is not None and not torch.isfinite(value).all() for value in result):
        raise FloatingPointError('Nonfinite accumulated gradient')
    return tuple(result)


def compare_parameter_gradients(named_parameters, expected, actual, *, rtol, atol):
    """Compare every coordinate and exact None topology, rather than only norms."""
    named_parameters = tuple(named_parameters)
    if len(expected) != len(named_parameters) or len(actual) != len(named_parameters):
        raise ValueError('Parameter gradient sequence length mismatch')
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0
           for value in (rtol, atol)):
        raise ValueError('Gradient tolerances must be finite and nonnegative')
    entries, count = [], 0
    for (name, parameter), left, right in zip(named_parameters, expected, actual):
        connection = left is not None and right is not None
        entry = {'parameter': name, 'elements': parameter.numel(),
                 'reference_connected': left is not None, 'actual_connected': right is not None,
                 'matches': (left is None) == (right is None)}
        if connection:
            for value in (left, right):
                if value.shape != parameter.shape or value.dtype != parameter.dtype or value.device != parameter.device:
                    raise ValueError('Comparison gradient identity mismatch: ' + name)
                if not torch.isfinite(value).all():
                    raise FloatingPointError('Nonfinite comparison gradient: ' + name)
            difference = (left - right).abs()
            allowed = float(atol) + float(rtol) * left.abs()
            entry.update(max_abs_difference=float(difference.max()),
                         reference_l2=float(left.double().norm()), actual_l2=float(right.double().norm()),
                         reference_connected_zero=bool(torch.count_nonzero(left) == 0),
                         actual_connected_zero=bool(torch.count_nonzero(right) == 0),
                         matches=bool((difference <= allowed).all()))
            count += parameter.numel()
        entries.append(entry)
    return {'matches': all(entry['matches'] for entry in entries),
            'compared_gradient_elements': count, 'parameter_tensors': len(entries),
            'disconnected_tensors': sum(not entry['reference_connected'] for entry in entries),
            'connected_zero_tensors': sum(entry.get('reference_connected_zero', False) for entry in entries),
            'rtol': float(rtol), 'atol': float(atol), 'parameters': entries}


def _buffer_values(model):
    return {name: value.detach().clone() for name, value in model.named_buffers()}


def _option_state(model):
    return {name: {flag: getattr(module.opt, flag) for flag in _FLAGS if hasattr(module.opt, flag)}
            for name, module in model.named_modules() if hasattr(module, 'opt')}


def cpu_state_hash(model, optimizer):
    """Values of complete model/Adam, .grad, mixed modes, flags and three RNGs."""
    return nested_tensor_hash({'model': model.state_dict(), 'adam': optimizer.state_dict(),
                              'grad': {name: parameter.grad for name, parameter in model.named_parameters()},
                              'modes': {name: module.training for name, module in model.named_modules()},
                              'flags': _option_state(model), 'python_rng': random.getstate(),
                              'numpy_rng': np.random.get_state(), 'torch_cpu_rng': torch.random.get_rng_state()})


def _validate_adam(model, optimizer):
    parameters = _parameters(model)
    values = tuple(parameter for _, parameter in parameters)
    grouped = [parameter for group in optimizer.param_groups for parameter in group['params']]
    if (not isinstance(optimizer, torch.optim.Adam) or len(grouped) != len(values)
            or {id(parameter) for parameter in grouped} != {id(parameter) for parameter in values}
            or set(optimizer.state) != set(values)):
        raise ValueError('Complete Adam with exact model parameter coverage is required')
    for name, parameter in parameters:
        state = optimizer.state[parameter]
        for key in ('exp_avg', 'exp_avg_sq'):
            if (key not in state or state[key].shape != parameter.shape or state[key].dtype != parameter.dtype
                    or state[key].device.type != 'cpu' or not torch.isfinite(state[key]).all()):
                raise ValueError('Invalid Adam tensor: ' + name + '/' + key)
        if bool((state['exp_avg_sq'] < 0).any()):
            raise ValueError('Negative Adam second moment: ' + name)
        step = state.get('step')
        if not isinstance(step, torch.Tensor) or step.device.type != 'cpu' or step.numel() != 1:
            raise ValueError('CPU scalar Adam step required: ' + name)
        number = float(step)
        if not math.isfinite(number) or number < 0 or not number.is_integer():
            raise ValueError('Finite nonnegative integer Adam step required: ' + name)
        if parameter.grad is not None:
            raise ValueError('Existing .grad is forbidden in the zero-update contract')
    if any(buffer.device.type != 'cpu' for buffer in model.buffers()):
        raise ValueError('CPU buffers are required')
    return parameters


@contextmanager
def cpu_zero_update_transaction(model, optimizer, *, max_snapshot_bytes=64 << 20):
    """Restore state on failure and reject mutation instead of silently passing.

    Snapshots are intentionally bounded to tiny CPU fixtures. This API is not
    an admitted research-checkpoint execution path. Tensor version counters are
    not rewound; all branch graphs must be consumed before restoring buffers.
    """
    _validate_adam(model, optimizer)
    if type(max_snapshot_bytes) is not int or max_snapshot_bytes < 1:
        raise ValueError('A positive CPU snapshot budget is required')
    model_state, optimizer_state = model.state_dict(), optimizer.state_dict()
    def size(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, dict):
            return sum(size(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(size(item) for item in value)
        return 0
    if size(model_state) + size(optimizer_state) > max_snapshot_bytes:
        raise ValueError('CPU state snapshot exceeds the tiny-model budget')
    state, adam = deepcopy(model_state), deepcopy(optimizer_state)
    modes = [(module, module.training) for module in model.modules()]
    options = [(module.opt, {key: getattr(module.opt, key) for key in _FLAGS if hasattr(module.opt, key)})
               for module in model.modules() if hasattr(module, 'opt')]
    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone()
    before = cpu_state_hash(model, optimizer)
    try:
        yield
        if cpu_state_hash(model, optimizer) != before:
            raise RuntimeError('Zero-update state changed; restored and rejected')
    finally:
        # Values are restored only after branch autograd has finished/unwound.
        current = model.state_dict()
        if set(current) != set(state):
            raise RuntimeError('Model state structure changed; automatic restoration is unsupported')
        with torch.no_grad():
            for name, value in current.items():
                # Never bump an unchanged buffer's version just because another
                # parameter/buffer failed the transaction. Consumed branch
                # graphs are not reused, and outside retained graphs are not
                # part of this API's contract.
                if not torch.equal(value, state[name]):
                    value.copy_(state[name])
        if nested_tensor_hash(optimizer.state_dict()) != nested_tensor_hash(adam):
            optimizer.load_state_dict(adam)
        for parameter in model.parameters():
            parameter.grad = None
        for module, training in modes:
            module.training = training
        for opt, flags in options:
            for key, value in flags.items():
                setattr(opt, key, value)
        random.setstate(py_rng); np.random.set_state(np_rng); torch.random.set_rng_state(torch_rng)
        if cpu_state_hash(model, optimizer) != before:
            raise RuntimeError('CPU zero-update restoration failed')


def evaluate_two_branch_zero_update(model, optimizer, original_builder, rollout_builder, *,
                                   coefficients, seed, method='combined'):
    """Consume train-original then B0-eval-rollout; return detached raw vectors.

    Builders receive only the model. The rollout builder returns a dictionary
    with losses, metadata and optional detached observations. The reference
    method consumes each active endpoint VJP separately on the same graph.
    The combined method consumes the weighted endpoint scalar exactly once.
    """
    if method not in ('combined', 'reference'):
        raise ValueError('method must be combined or reference')
    if type(seed) is not int or not 0 <= seed < 2**63 - 1000000:
        raise ValueError('A bounded nonnegative integer seed is required')
    named = _validate_adam(model, optimizer)
    before = cpu_state_hash(model, optimizer)
    b0 = _buffer_values(model)
    start = time.monotonic()
    with cpu_zero_update_transaction(model, optimizer), torch.enable_grad():
        with isolated_model_state(model, seed=seed + 1000000, training=True, device='cpu'):
            original_loss = original_builder(model)
            original = parameter_vjp(original_loss, named)
            if not any(gradient is not None for gradient in original):
                raise ValueError('Original objective has no model-parameter connection')
            original_value = float(original_loss.detach())
            b1 = _buffer_values(model)
            del original_loss  # No unconsumed train graph crosses the B0 restore.
        if nested_tensor_hash(_buffer_values(model)) != nested_tensor_hash(b0):
            raise RuntimeError('Original branch failed to restore B0 before rollout')
        cfm_done = time.monotonic()
        with isolated_model_state(model, seed=seed, training=False, device='cpu'):
            branch = rollout_builder(model)
            losses = branch['losses']
            validate_coefficients(losses, coefficients)
            if tuple(losses) != COMPONENTS:
                raise ValueError('Exactly the eight ordered endpoint components are required')
            if not all(loss.requires_grad for loss in losses.values()):
                raise ValueError('All endpoint graphs must be live; detached losses are rejected')
            values = {name: float(loss.detach()) for name, loss in losses.items()}
            active = [name for name in losses if coefficients[name] != 0]
            if method == 'combined':
                auxiliary = parameter_vjp(weighted_scalar(losses, coefficients), named)
                rollout_vjps = 1
            else:
                components = {}
                for index, name in enumerate(active):
                    components[name] = parameter_vjp(losses[name], named, retain_graph=index + 1 < len(active))
                auxiliary = add_weighted_gradients(named, components, {name: coefficients[name] for name in active})
                rollout_vjps = len(active)
            if not any(gradient is not None for gradient in auxiliary):
                raise ValueError('Weighted rollout objective has no model-parameter connection')
            metadata = deepcopy(branch.get('metadata', {}))
            observations = {name: tensor.detach().clone() for name, tensor in branch.get('observations', {}).items()}
            del losses, branch
        total = add_weighted_gradients(named, {'original_total': original, 'rollout_weighted': auxiliary},
                                       {'original_total': 1., 'rollout_weighted': 1.})
    after = cpu_state_hash(model, optimizer)
    return {'gradients': {'original_total': original, 'rollout_weighted': auxiliary, 'total': total},
            'post_original_buffers': b1, 'observations': observations,
            'report': {'method': method, 'device': 'cpu', 'original_parameter_vjps': 1,
                       'rollout_parameter_vjps': rollout_vjps, 'total_parameter_vjps': 1 + rollout_vjps,
                       'one_shared_backward': False, 'original_loss': original_value, 'endpoint_losses': values,
                       'coefficients': dict(coefficients), 'b0_sha256': nested_tensor_hash(b0),
                       'b1_sha256': nested_tensor_hash(b1), 'state_before_sha256': before,
                       'state_after_sha256': after, 'state_unchanged': before == after,
                       'optimizer_updates': 0, 'parameter_grad_assignment': False,
                       'clip_applied': False, 'quality_admission': 'NOT_EVALUATED',
                       'training_authorized': False, 'metadata': metadata,
                       'original_branch_seconds': cfm_done - start, 'whole_case_seconds': time.monotonic() - start}}
