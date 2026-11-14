"""Dormant per-key zero-update observer; no torch import, model or CLI.

Only buffer values are cloned for rollback. Parameters and Adam are described
by exact byte digests; this is not a checkpoint or a parameter recovery tool.
The caller supplies torch in an independently owned, bounded worker.
"""
import hashlib
import json
import math
import os
from pathlib import Path


BN_PATHS = ('encoder_exp.hubert_encoder.1', 'encoder_ges.hubert_encoder.1')
BN_FIELDS = ('running_mean', 'running_var', 'num_batches_tracked')


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _tensor(torch, value):
    cpu = value.detach().to('cpu').contiguous()
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return dict(kind='tensor', dtype=str(value.dtype), shape=list(value.shape),
                device=str(value.device), sha256=hashlib.sha256(raw).hexdigest())


def _tree(torch, value, path='$', rows=None):
    """Record typed containers and leaves, including Adam param-group settings."""
    if rows is None:
        rows = {}
    if torch.is_tensor(value):
        rows[path] = _tensor(torch, value)
    elif isinstance(value, dict):
        keys = []
        for key in value:
            _require(type(key) in (str, int), 'Unsupported optimizer dictionary key')
            keys.append(json.dumps([type(key).__name__, key], separators=(',', ':')))
        rows[path] = dict(kind='dict', keys=sorted(keys))
        for key, encoded in zip(value, keys):
            _tree(torch, value[key], path+'/'+encoded, rows)
    elif type(value) in (list, tuple):
        rows[path] = dict(kind=type(value).__name__, length=len(value))
        for index, item in enumerate(value):
            _tree(torch, item, path+'/'+str(index), rows)
    else:
        _require(value is None or type(value) in (str, int, float, bool),
                 'Unsupported optimizer scalar')
        _require(type(value) is not float or math.isfinite(value), 'Nonfinite optimizer scalar')
        # JSON text preserves scalar type, signed zero and exact Python float repr.
        rows[path] = dict(kind=type(value).__name__, value_json=json.dumps(value, allow_nan=False))
    return rows


def _diff(before, after):
    return dict(added=sorted(after.keys()-before.keys()),
                removed=sorted(before.keys()-after.keys()),
                changed=sorted(key for key in before.keys() & after.keys() if before[key] != after[key]))


def _same(delta):
    return not any(delta.values())


class ZeroStateObserver:
    """Use begin before the fixed forward, finish in its unconditional finally.

    Running statistics are only audited for finite/shape/nonnegative variance and
    exact call-count increments. This does not certify their statistical quality
    or recompute BatchNorm's recurrence. Other buffers must be byte-identical.
    """

    def __init__(self, torch, model, optimizer, output, check):
        self.torch, self.model, self.optimizer = torch, model, optimizer
        self.output, self.check = Path(output), check
        self.hooks = []
        self.saved_buffers = None
        self.before = None
        self.calls = {name: 0 for name in BN_PATHS}
        self.modules = dict(model.named_modules())
        self.finished = False

    def _snapshot(self):
        self.check()
        parameters = {name: dict(_tensor(self.torch, p), requires_grad=p.requires_grad)
                      for name, p in self.model.named_parameters(remove_duplicate=False)}
        buffers = {name: _tensor(self.torch, b)
                   for name, b in self.model.named_buffers(remove_duplicate=False)}
        # Fail closed for extra state or an unclassified persistent state entry.
        state_keys = set(self.model.state_dict())
        _require(state_keys <= (parameters.keys() | buffers.keys()), 'Unclassified model state')
        adam = _tree(self.torch, self.optimizer.state_dict())
        modes = {name: module.training for name, module in self.model.named_modules()}
        bn_config = {name: dict(type=type(self.modules[name]).__name__,
                               eps=self.modules[name].eps, momentum=self.modules[name].momentum,
                               track_running_stats=self.modules[name].track_running_stats,
                               affine=self.modules[name].affine)
                     for name in BN_PATHS}
        return dict(parameters=parameters, Adam=adam, buffers=buffers,
                    persistent_state_keys=sorted(state_keys), module_training=modes,
                    BN_config=bn_config,
                    grad_nonempty=sorted(name for name, p in self.model.named_parameters() if p.grad is not None))

    def begin(self):
        _require(self.before is None and self.saved_buffers is None, 'Observer single-use begin')
        actual_bn = {name for name, module in self.modules.items()
                     if isinstance(module, self.torch.nn.modules.batchnorm._BatchNorm)}
        _require(actual_bn == set(BN_PATHS), 'Exact archived HuBERT BatchNorm module scope')
        for name in BN_PATHS:
            module = self.modules[name]
            _require(type(module) is self.torch.nn.BatchNorm1d and module.training
                     and module.track_running_stats, 'Original training BatchNorm required')
            _require(all(getattr(module, key) is not None for key in BN_FIELDS), 'Missing BN buffer')
        self.saved_buffers = {name: buffer.detach().to('cpu').clone()
                              for name, buffer in self.model.named_buffers(remove_duplicate=False)}
        self.buffer_objects = dict(self.model.named_buffers(remove_duplicate=False))
        self.parameter_objects = dict(self.model.named_parameters(remove_duplicate=False))
        self.before = self._snapshot()
        _write(self.output/'state_before_v1.json', self.before)
        for name in BN_PATHS:
            def count(module, args, key=name):
                self.calls[key] += 1
            self.hooks.append(self.modules[name].register_forward_pre_hook(count))

    def finish(self, execution_error=None):
        _require(not self.finished, 'Observer single-use finish')
        self.finished = True
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        errors = []
        receipt = dict(status='STOP_STATE_OBSERVATION_INCOMPLETE', execution_error=execution_error,
                       BN_forward_calls=self.calls, parameter_and_Adam_restoration_attempted=False)
        rollback = dict(status='NOT_ATTEMPTED')
        try:
            _require(self.before is not None, 'No completed pre-forward state snapshot')
            after = self._snapshot()
            # Persist every post-state group before interpreting any failed invariant.
            _write(self.output/'state_after_v1.json', after)
            deltas = {key: _diff(self.before[key], after[key]) for key in ('parameters', 'Adam', 'buffers')}
            receipt.update(deltas=deltas)
            for key in ('parameters', 'Adam'):
                if not _same(deltas[key]):
                    errors.append(key+' changed without update')
            current_parameters = dict(self.model.named_parameters(remove_duplicate=False))
            if current_parameters.keys() != self.parameter_objects.keys() or any(
                    current_parameters[name] is not value for name, value in self.parameter_objects.items()):
                errors.append('Parameter object topology changed')
            if after['module_training'] != self.before['module_training']:
                errors.append('Module train/eval mode changed')
            if after['BN_config'] != self.before['BN_config']:
                errors.append('BatchNorm configuration changed')
            if after['persistent_state_keys'] != self.before['persistent_state_keys']:
                errors.append('Persistent state layout changed')
            if self.before['grad_nonempty'] or after['grad_nonempty']:
                errors.append('Gradient buffers must remain empty')
            if deltas['buffers']['added'] or deltas['buffers']['removed']:
                errors.append('Buffer layout changed')
            allowed = {name+'.'+key for name in BN_PATHS for key in BN_FIELDS}
            unexpected = sorted(set(deltas['buffers']['changed'])-allowed)
            if unexpected:
                errors.append('Non-BN buffers changed: '+str(unexpected))
            bn_audit = {}
            for name in BN_PATHS:
                module = self.modules[name]
                old_count = int(self.saved_buffers[name+'.num_batches_tracked'].item())
                new_count = int(module.num_batches_tracked.item())
                item = dict(before_count=old_count, after_count=new_count, calls=self.calls[name])
                if self.calls[name] < 1 or new_count-old_count != self.calls[name]:
                    errors.append('BN counter/call mismatch: '+name)
                for key in BN_FIELDS:
                    full = name+'.'+key
                    b, a = self.before['buffers'][full], after['buffers'][full]
                    if any(a[k] != b[k] for k in ('kind', 'dtype', 'shape', 'device')):
                        errors.append('BN metadata changed: '+full)
                    if not bool(self.torch.isfinite(getattr(module, key)).all()):
                        errors.append('Nonfinite BN buffer: '+full)
                if not bool((module.running_var >= 0).all()):
                    errors.append('Negative BN variance: '+name)
                bn_audit[name] = item
            steps = {int(value['step']) for value in self.optimizer.state.values()}
            if steps != {1510}:
                errors.append('Original Adam step1510 changed')
            receipt.update(BN_audit=bn_audit, Adam_steps=sorted(steps), unexpected_buffer_changes=unexpected,
                           statistical_recurrence_recomputed=False)
        except BaseException as exc:
            errors.append(type(exc).__name__+': '+str(exc))
        finally:
            # Roll back buffers even on a failed forward, failed audit or failed IO.
            try:
                _require(self.saved_buffers is not None, 'No buffer rollback snapshot')
                current = dict(self.model.named_buffers(remove_duplicate=False))
                _require(current.keys() == self.buffer_objects.keys(), 'Rollback buffer topology')
                with self.torch.no_grad():
                    for name, old in self.saved_buffers.items():
                        buffer = current[name]
                        _require(buffer is self.buffer_objects[name] and buffer.shape == old.shape
                                 and buffer.dtype == old.dtype, 'Rollback buffer identity: '+name)
                        buffer.copy_(old)
                restored = {name: _tensor(self.torch, b) for name, b in current.items()}
                expected = self.before['buffers'] if self.before is not None else {
                    name: dict(_tensor(self.torch, old), device=str(current[name].device))
                    for name, old in self.saved_buffers.items()}
                delta = _diff(expected, restored)
                _require(_same(delta), 'Rollback buffer byte equality')
                rollback = dict(status='RESTORED_EXACT_BUFFER_BYTES', buffers=restored, delta=delta)
            except BaseException as exc:
                rollback = dict(status='STOP_BUFFER_RESTORE_FAILED', error=type(exc).__name__+': '+str(exc))
                errors.append(rollback['error'])
            finally:
                # No full parameter or Adam copy is retained by the observer.
                self.saved_buffers = None
            receipt.update(errors=errors, buffer_rollback_status=rollback['status'])
            receipt['status'] = ('PASS_PARAMETER_ADAM_INVARIANCE_BUFFER_AUDIT_AND_ROLLBACK'
                                 if not errors and execution_error is None else 'STOP_STATE_OBSERVATION')
            _write(self.output/'buffer_rollback_v1.json', rollback)
            _write(self.output/'state_observation_v1.json', receipt)
        _require(receipt['status'].startswith('PASS_'), 'State observer STOP; see per-key receipts')
        return receipt
