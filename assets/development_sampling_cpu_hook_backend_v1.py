"""Explicit CPU fixture with a registered stdlib model hook.

Synthetic NumPy conditions and outputs exercise the full-window adapter API.
No existing bank, checkpoint, scientific output, Torch, device, native process
or admission capability is used. CPU model-body observations are independent
of the Monitor's pre-hook counter and do not represent DiffSHEG model calls.
"""
from __future__ import annotations

import hashlib
import json

SCHEMA = 'development_sampling_cpu_hook_backend_v1'
SHAPE = (4, 34, 192)


class CpuBackendError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise CpuBackendError(message)


class CpuParameter:
    def __init__(self, values):
        self.values = list(values)
        self.requires_grad = False
        self.grad = None


class CpuHook:
    def __init__(self, hooks, number):
        self._hooks = hooks
        self.id = number

    def remove(self):
        self._hooks.pop(self.id, None)


class CpuModel:
    """The body is a counted CPU callback; no neural inference is simulated."""
    def __init__(self):
        self._forward_pre_hooks = {}
        self._next_hook_id = 1
        self.training = False
        self.closed = False
        self.body_calls = 0
        self.named_cpu_parameters = {'field_scale': CpuParameter((0.25, -0.5))}
        self.named_cpu_buffers = {'normalization_offset': [1.0, 0.0]}

    def register_forward_pre_hook(self, callback):
        require(not self.closed and callable(callback), 'Live CPU hook callback required')
        number = self._next_hook_id
        self._next_hook_id += 1
        self._forward_pre_hooks[number] = callback
        return CpuHook(self._forward_pre_hooks, number)

    def modules(self):
        return (self,)

    def parameters(self):
        return tuple(self.named_cpu_parameters[name] for name in sorted(self.named_cpu_parameters))

    def __call__(self, *inputs):
        require(not self.closed, 'Closed CPU model cannot enter its body')
        for callback in tuple(self._forward_pre_hooks.values()):
            callback(self, inputs)
        self.body_calls += 1
        return None

    def state(self):
        return dict(parameters={name: list(parameter.values)
                    for name, parameter in sorted(self.named_cpu_parameters.items())},
                    buffers={name: list(values)
                    for name, values in sorted(self.named_cpu_buffers.items())})


class CpuHookBackend:
    fixture_only = True

    def __init__(self, monitor, *, fixture_only=True):
        require(type(fixture_only) is bool and fixture_only is True,
                'Only explicitly declared CPU fixture construction is supported')
        require(getattr(monitor, 'fixture_only', None) is True,
                'CPU backend requires a CPU fixture Monitor')
        require(callable(getattr(monitor, 'close_registered_backend', None)),
                'Reviewed registered-backend cleanup interface required')
        self.monitor = monitor
        self.closed = False
        self.close_count = 0
        self.optimizer_updates = 0
        self.gradients = False
        self.wi = None
        self._seed = None
        self.model = CpuModel()
        self.hook = self.model.register_forward_pre_hook(monitor.before_forward)
        monitor.bind_registered_model_hook(self.model, self.hook)
        import numpy as np
        self.np = np
        self.bank = monitor.action('cpu_fixture:synthetic_bank', lambda: dict(
            mel=np.zeros((4, 16, 34, 128), dtype=np.float32),
            hubert=np.zeros((4, 16, 34, 1024), dtype=np.float32),
            speaker=np.zeros((4, 16, 1), dtype=np.int32)))
        self.bank['speaker'][:] = np.arange(4, dtype=np.int32)[:, None, None]
        self.assert_readonly()

    @property
    def body_calls(self):
        return self.model.body_calls

    @property
    def cpu_body_calls(self):
        return self.model.body_calls

    def _live(self):
        require(not self.closed and not self.model.closed, 'CPU backend has already closed')

    def prepare(self, wi, prefix):
        self._live()
        self.assert_readonly()
        from assets.development_sampling_full_backend_v1 import prepare_arrays
        prepared = self.monitor.action('cpu_fixture:prepare_arrays',
            lambda: prepare_arrays(self.bank, wi, prefix, fixture_only=True))
        self.wi = wi
        self._seed = None
        return prepared

    def seed(self, value):
        self._live()
        from assets.development_sampling_full_backend_v1 import validate_seed
        validate_seed(value, self.wi)
        self.monitor.check('cpu_fixture:seed')
        self._seed = value

    def sample(self, steps, prepared):
        self._live()
        require(type(steps) is int and steps in (50, 25), 'Only CPU RK4-count50/25 fixtures')
        require(type(prepared) is dict and prepared.get('window_index') == self.wi
                and prepared.get('fixture_only') is True and prepared.get('gt_used') is False,
                'Current explicitly synthetic prepared conditions required')
        require(type(self._seed) is int, 'Prepare and prescribed seed must precede CPU sampling')
        self.assert_readonly()
        # These are actual stdlib CPU calls, independently counted after the
        # registered pre-hook returns. They are not a real RK4 integration.
        for _ in range(4 * steps):
            self.model(steps, self._seed, prepared['window_index'])
        def output():
            np = self.np
            value = np.random.default_rng(self._seed).standard_normal(SHAPE).astype(np.float32)
            value *= np.float32(50 / steps)
            if self.wi:
                value[:, :20] = prepared['context'][:, :20]
            return value
        result = self.monitor.action('cpu_fixture:deterministic_output', output)
        self.assert_readonly()
        return result

    def to_numpy(self, value):
        self._live()
        np = self.np
        require(type(value) is np.ndarray and value.shape == SHAPE
                and value.dtype == np.float32 and np.isfinite(value).all(),
                'Finite synthetic float32[4,34,192] output required')
        return self.monitor.action('cpu_fixture:output_copy', value.copy)

    def synchronize(self):
        self._live()
        self.monitor.check('cpu_fixture:synchronous_cpu')

    def state_hash(self):
        self._live()
        raw = json.dumps(self.model.state(), sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode('utf8')
        return hashlib.sha256(raw).hexdigest()

    def assert_readonly(self):
        self._live()
        require(not self.model.training and not any(module.training for module in self.model.modules())
                and not any(parameter.requires_grad or parameter.grad is not None
                            for parameter in self.model.parameters())
                and self.gradients is False and type(self.optimizer_updates) is int
                and self.optimizer_updates == 0,
                'CPU eval/gradient/update zero contract violated')

    def _close_core(self):
        self.close_count += 1
        self.hook.remove()
        self.model.closed = True
        self.closed = True
        self.bank = None

    def close(self):
        if self.closed:
            return
        return self.monitor.close_registered_backend(self.model, self.hook, self._close_core)


def describe():
    return dict(schema=SCHEMA, status='EXPLICIT_CPU_HOOK_FIXTURE_ONLY',
        fixture_only=True, gpu_capability_issued=False, actual_ready=False,
        actual_model_calls=0, model_calls=0, cpu_fixture_model_body_calls=0,
        arrays_decoded=False, existing_bank_loaded=False, checkpoint_loaded=False,
        cuda_api_calls=0, optimizer_updates=0, training_authorized=False,
        numerical_rk4_integration=False)


if __name__ == '__main__':
    print(json.dumps(describe(), sort_keys=True))
