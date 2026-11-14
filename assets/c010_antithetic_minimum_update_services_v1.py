"""Dormant, independent one-Adam-update roles; never widen a zero-update grant.

CPU preparation only. No launcher, grant issuer, Torch import or activation.
Python audit hooks and API wrappers are not an OS sandbox.
"""
from contextlib import contextmanager, ExitStack
import copy
import os
from pathlib import Path
import time
import types
from unittest.mock import patch

from assets.c010_antithetic_learning_backend_v1 import require
from assets.c010_antithetic_probe_identity_v2 import BoundIdentity
from assets.c010_antithetic_probe_services_v1 import ProbeIO, ProbeServices, canonical_sha

PER_ARM = dict(root_calls=4, VJPs=4, updates=1, diagnostic_snapshots=1)


class MinimumUpdateLease:
    def __init__(self, grant, contract, *, identity=None, clock=time.monotonic):
        self.grant, self.contract = copy.deepcopy(grant), copy.deepcopy(contract)
        self.clock = clock
        require(grant['schema'] == 'c010_minimum_update_grant_v1'
                and contract['schema'] == 'c010_minimum_update_scope_v1', 'Independent minimum-update schemas')
        self.identity = BoundIdentity(grant) if identity is None else identity

    def activate(self, *args, **kwargs):
        raise RuntimeError('MINIMUM_UPDATE_ROLE_PREPARED_NO_CURRENT_ACTIVATION')

    def check(self, action):
        g, c = self.grant, self.contract
        require(g['contract_sha256'] == canonical_sha(c) and g['nonce'] == c['nonce'], 'Current minimum-update contract')
        require(c['stage'] in ('MINSTEP_I', 'MINSTEP_AT') and g['stage'] == c['stage']
                and g['scope'] == 'ONE_ORIGINAL_ADAM_UPDATE', 'One independently restored arm only')
        require(c['training_authorized'] is True and c['minimum_update_only'] is True
                and c['generation_authorized'] is False and c['scoring_authorized'] is False,
                'Minimum update cannot authorize generation/scoring or unrestricted training')
        require(c['per_arm'] == PER_ARM and c['root'] == g['root'] and c['owner'] == g['owner'],
                'Exact one-update budget and ownership')
        observed = self.identity()
        require(observed['current'] == g['worker'] and g['owner'] in observed['ancestors'], 'Actual registered identity')
        require(c['owner_started'] <= self.clock() < c['deadline'], 'Fixed minimum-update deadline')
        require(action in {'FILESYSTEM', 'PUBLISH', 'TELEMETRY', 'MINIMUM_UPDATE',
                           'CHECKPOINT_ROUNDTRIP', 'COLD_RESTORE_'+c['stage'].removeprefix('MINSTEP_')},
                'No broader training or evaluation action')
        return dict(stage=c['stage'], scope=g['scope'], worker=g['worker'])


# Only the checkpoint prefix differs from the frozen IO policy. Exact new
# snapshot names are additionally required below; all other code is identical.
_open_code = ProbeIO.authorize_open.__code__
require(_open_code.co_consts.count('probe_roundtrip_') == 1, 'One frozen checkpoint prefix seam')
_minimum_open = types.FunctionType(_open_code.replace(co_consts=tuple(
    'minimum_update_' if v == 'probe_roundtrip_' else v for v in _open_code.co_consts)),
    ProbeIO.authorize_open.__globals__)


class MinimumUpdateIO(ProbeIO):
    def authorize_open(self, path, mode='r', flags=0):
        p = self._path(path)
        writing = any(ch in (mode or '') for ch in 'wax+') or bool(flags &
                  (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and '.tar' in p.suffixes:
            arm = self.lease.contract['stage'].removeprefix('MINSTEP_')
            target = self.root/'evidence'/('minimum_update_'+arm+'.tar')
            if p not in (target, Path(str(target)+'.partial')):
                self._deny('Only the current arm minimum-update snapshot may be written')
        return _minimum_open(self, p, mode, flags)


class MinimumUpdateAPIs:
    """Four VJPs, two pairs, one original clip/Adam and one save per arm.

Counters consume attempts before external calls, including a failing step.
The bound runtime supplies the original clip and selected optimizer identity.
"""
    ORDER = ('PAIR_0', 'PAIR_1', 'UPDATE', 'ROUNDTRIP')

    def __init__(self, torch_module, *, fixture_only=False):
        self.torch, self.fixture_only = torch_module, fixture_only
        self.stack, self.mode, self.cursor = ExitStack(), None, 0
        self.grad_attempts = self.grad_completed = self.optimizer_constructions = 0
        self.clip_attempts = self.clip_completed = self.step_attempts = self.step_completed = self.save_attempts = 0
        self.failed, self.bound = False, False

    def _require(self, ok, message):
        if not ok:
            self.failed = True
            require(False, message)

    def install(self):
        t = self.torch
        grad, save, init, adam_step = t.autograd.grad, t.save, t.optim.Optimizer.__init__, t.optim.Adam.step
        def forbidden(*args, **kwargs):
            self._require(False, 'Only original bound minimum-update APIs are permitted')
        def counted_init(instance, *args, **kwargs):
            self._require(not self.failed and self.mode is None and self.optimizer_constructions == 0,
                          'One restored optimizer construction only')
            self.optimizer_constructions += 1
            return init(instance, *args, **kwargs)
        def counted_grad(*args, **kwargs):
            limit = 2 if self.mode == 'PAIR_0' else 4
            self._require(not self.failed and self.bound and self.mode in ('PAIR_0', 'PAIR_1')
                          and self.grad_attempts < limit, 'Two VJPs per exact pair')
            self.grad_attempts += 1
            value = grad(*args, **kwargs)
            self.grad_completed += 1
            return value
        def counted_step(instance, *args, **kwargs):
            self._require(not self.failed and self.mode == 'UPDATE' and instance is self.optimizer
                          and not args and not kwargs and self.clip_completed == 1 and self.step_attempts == 0
                          and self.counter.phase == 'STEPPING' and self.counter.step_attempts == 1,
                          'One bound original Adam after accumulated clipping; no closure')
            self.step_attempts += 1
            value = adam_step(instance)
            self.step_completed += 1
            return value
        def counted_save(*args, **kwargs):
            self._require(not self.failed and self.mode == 'ROUNDTRIP' and self.save_attempts == 0
                          and self.step_completed == 1 and self.counter.steps_completed == 1,
                          'One post-update diagnostic serialization')
            self.save_attempts += 1
            return save(*args, **kwargs)
        try:
            for obj, name, value in [(t.Tensor, 'backward', forbidden), (t.autograd, 'backward', forbidden),
                (t.optim.Optimizer, 'step', forbidden), (t.optim.Adam, 'step', counted_step),
                (t.optim.Optimizer, '__init__', counted_init), (t.autograd, 'grad', counted_grad), (t, 'save', counted_save)]:
                self.stack.enter_context(patch.object(obj, name, value))
        except BaseException:
            self.stack.close()
            raise
        return self

    def bind_runtime(self, runtime):
        self._require(not self.bound and self.optimizer_constructions == 1
                      and bool(runtime.counter.synthetic) == self.fixture_only,
                      'Bind one current restored runtime, never synthetic in a real role')
        self.bound, self.runtime, self.counter = True, runtime, runtime.counter
        self.optimizer = runtime.trainer.opt_encoder
        self._require(isinstance(self.optimizer, self.torch.optim.Adam), 'Original Adam identity')
        original_clip = runtime.original_clip
        def counted_clip(networks):
            self._require(not self.failed and self.mode == 'UPDATE' and self.clip_attempts == 0
                          and self.counter.phase == 'CLIPPED' and self.counter.clip_calls == 1,
                          'One original clipping call after full accumulation')
            self.clip_attempts += 1
            value = original_clip(networks)
            self.clip_completed += 1
            return value
        self.stack.enter_context(patch.object(runtime, 'original_clip', counted_clip))

    @contextmanager
    def action(self, name):
        self._require(not self.failed and self.bound and self.mode is None and self.cursor < len(self.ORDER)
                      and name == self.ORDER[self.cursor], 'Minimum-update actions in exact order, without retry')
        if name == 'UPDATE':
            c = self.counter
            self._require(c.phase == 'READY' and c.cursor == 2 and c.root_calls == c.vjps_completed == c.vjp_attempts == 4
                          and c.clip_calls == c.step_attempts == c.steps_completed == 0
                          and self.grad_attempts == self.grad_completed == 4,
                          'Two completed original microbatches before any update')
        if name == 'ROUNDTRIP':
            self._require(self.counter.phase == 'IDLE' and self.counter.steps_completed == 1
                          and self.clip_completed == self.step_completed == 1, 'One clean update before snapshot')
        self.mode = name
        self.cursor += 1  # Even a failed action consumes its slot.
        try:
            yield
            target = 2 if name == 'PAIR_0' else 4
            if name in ('PAIR_0', 'PAIR_1'):
                self._require(self.grad_attempts == self.grad_completed == target, 'Exact successful pair VJPs')
            elif name == 'UPDATE':
                self._require(self.clip_completed == self.step_completed == 1
                              and self.counter.steps_completed == 1, 'Exact successful original update')
            else:
                self._require(self.save_attempts == 1, 'Exact diagnostic save')
        except BaseException:
            self.failed = True
            raise
        finally:
            self.mode = None

    def receipt(self):
        return {n: getattr(self, n) for n in ('optimizer_constructions', 'grad_attempts', 'grad_completed',
                'clip_attempts', 'clip_completed', 'step_attempts', 'step_completed', 'save_attempts', 'failed')}

    def close(self): self.stack.close()


class MinimumUpdateServices(ProbeServices):
    def initialize(self, *args, **kwargs):
        raise RuntimeError('MINIMUM_UPDATE_SERVICES_PREPARED_NO_CURRENT_ACTIVATION')

    _original = ProbeServices._initialize_owned
    _initialize_owned = types.FunctionType(_original.__code__, dict(_original.__globals__, ProbeIO=MinimumUpdateIO),
                                           _original.__name__, _original.__defaults__, _original.__closure__)

    def authorize(self, role):
        arm = self.lease.contract['stage'].removeprefix('MINSTEP_')
        return self.lease.check('COLD_RESTORE_'+arm if role == 'TRAIN_'+arm else role)

    def check(self, backend=None):
        self.lease.check('TELEMETRY')
        if backend is not None and self.guard is None:
            self.probe.attach(backend.torch, backend.device)
            self.guard = MinimumUpdateAPIs(backend.torch).install()
        self.budget.check()
