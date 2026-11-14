"""Process-bound roles and IO for a proposed ZERO-UPDATE learning-path probe.

No grant issuer, neural imports or activation. Public activation stays closed.
Only the new stdlib registration fixture may exercise live IO at this stage.
Python audit hooks are not an OS sandbox and do not intercept all native IO.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

from assets.c010_antithetic_learning_backend_v1 import Budget, Limits, OwnedOutput, require
from assets.c010_owned_dependency_io_v1 import OwnedDependencyIO


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def actual_identity():
    import psutil
    p = psutil.Process()
    return dict(current=dict(pid=p.pid, create_time=p.create_time()),
                ancestors=[dict(pid=q.pid, create_time=q.create_time()) for q in p.parents()])


class ProbeLease:
    """Checks an owner-supplied grant; cannot issue or expand one."""
    def __init__(self, grant, contract, *, identity=actual_identity, clock=time.monotonic):
        self.grant, self.contract = copy.deepcopy(grant), copy.deepcopy(contract)
        self.identity, self.clock = identity, clock

    def activate(self, *args, **kwargs):
        raise RuntimeError('PROBE_ACTIVATION_DISABLED_NO_CURRENT_START')

    def check(self, action):
        g, c = self.grant, self.contract
        require(g['schema'] == 'c010_zero_update_probe_grant_v1'
            and g['contract_sha256'] == canonical_sha(c) and g['nonce'] == c['nonce'], 'Current probe contract/nonce')
        require(c['stage'] in ('PROBE_I', 'PROBE_AT') and g['stage'] == c['stage']
            and g['scope'] == 'RESTORE_AND_ZERO_UPDATE_ONLY', 'Only a named zero-update scope')
        require(c['training_authorized'] is False and c['generation_authorized'] is False
                and c['scoring_authorized'] is False, 'Probe cannot authorize training/generation/scoring')
        require(g['root'] == c['root'] and c['owner'] == g['owner'], 'Exact owner/root binding')
        observed = self.identity()
        require(observed['current'] == g['worker'] and g['owner'] in observed['ancestors'],
                'Actual creation-time-matched worker and owner ancestry')
        require(c['owner_started'] <= self.clock() < c['deadline'], 'Fixed probe deadline')
        require(action in {'FILESYSTEM', 'PUBLISH', 'TELEMETRY', 'PROBE_PAIR', 'CHECKPOINT_ROUNDTRIP',
                            'COLD_RESTORE_'+c['stage'].removeprefix('PROBE_')}, 'No parameter update or evaluation capability')
        return dict(stage=c['stage'], scope=g['scope'], worker=g['worker'])


class ProbeIO(OwnedDependencyIO):
    def __init__(self, lease, *, read_files=(), cache_read_roots=(), code_roots=(), fixture_only=False):
        super().__init__(lease.contract['root'], payload_allowlist=read_files)
        self.lease = lease
        self.read_files = {Path(p).resolve() for p in read_files}
        self.read_roots = tuple(Path(p).resolve() for p in cache_read_roots)
        self.code_roots = tuple(Path(p).resolve() for p in code_roots)
        self.fixture_only, self.local = fixture_only, threading.local()
        self.denied = 0
        self.sealed = set()
        self.research_suffixes = {'.tar', '.pt', '.pth', '.npz', '.npy', '.mdb', '.bvh', '.rng', '.ckpt'}

    def _deny(self, message):
        self.denied += 1
        raise PermissionError(message)

    def authorize_open(self, path, mode='r', flags=0):
        self.lease.check('FILESYSTEM')
        p = Path(path).resolve()
        if 'sealed' in str(p).lower(): self._deny('Sealed material is outside this probe')
        writing = any(ch in (mode or '') for ch in 'wax+') or bool(flags &
                  (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            if not p.is_relative_to(self.root): self._deny('Write outside current worker root')
            if p in self.sealed: self._deny('Published evidence is read-only')
            if '.tar' in p.suffixes and not p.name.startswith('probe_roundtrip_'):
                self._deny('Probe may not write trained endpoints')
            if any(part in ('captures', 'metrics', 'fixed_risk', 'scoring_inputs', 'quality_decision') for part in p.parts):
                self._deny('Generation/scoring outputs forbidden in zero-update role')
            return
        if p.is_relative_to(self.root): return
        if p in self.read_files or any(p.is_relative_to(r) for r in self.read_roots):
            self.payload_opens.append(str(p))
            return
        if set(p.suffixes) & self.research_suffixes:
            self._deny('Unselected research payload')
        if any(p.is_relative_to(r) for r in self.code_roots): return
        self._deny('Read outside declared code, metadata and original train inputs')

    def _mutation(self, event, paths):
        self.lease.check('FILESYSTEM')
        paths = list(paths)
        if any(self._path(path, fd) in self.sealed for path, fd in paths):
            self._deny('Published evidence cannot be deleted, renamed or changed')
        return super()._mutation(event, paths)

    def audit(self, event, args):
        if getattr(self.local, 'active', False): return
        self.local.active = True
        try:
            if event == 'open':
                if isinstance(args[0], int):
                    if args[0] not in (0, 1, 2): self._deny('Undeclared descriptor open')
                    return
                return self.authorize_open(args[0], args[1], args[2])
            if event == 'os.link':
                self.lease.check('FILESYSTEM')
                if any(fd not in (None, -1) for fd in args[2:]): self._deny('Directory-relative publication forbidden')
                source, target = self._path(args[0]), self._path(args[1])
                if not (source.is_relative_to(self.root) and target.is_relative_to(self.root)
                        and source.name == target.name+'.partial' and source.parent == target.parent):
                    self._deny('Only exclusive owned partial publication links')
                self.authorize_open(target, 'xb', os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                return
            if event.startswith(('subprocess.', 'os.system')):
                self._deny('Probe worker may not spawn descendants')
            return super().audit(event, args)
        finally:
            self.local.active = False

    def install_minimal_fixture(self):
        require(self.fixture_only and not self.installed, 'New stdlib fixture only')
        self.lease.check('FILESYSTEM')
        self.installed = True
        sys.addaudithook(self.audit)

    def seal(self, path):
        p = Path(path).resolve()
        require(p.is_relative_to(self.root) and p.is_file(), 'Seal current output only')
        self.sealed.add(p)


class ZeroUpdateAPIs:
    """Dormant Torch guard. Fixture tests inject a non-neural API facade."""
    def __init__(self, torch_module):
        self.torch = torch_module
        self.stack, self.mode = ExitStack(), None
        self.grad_attempts = self.optimizer_constructions = self.save_attempts = 0
        self.actions_used = set()

    def install(self):
        t = self.torch
        grad, save, optimizer_init = t.autograd.grad, t.save, t.optim.Optimizer.__init__
        def forbidden(*args, **kwargs): raise RuntimeError('ZERO_UPDATE_API_FORBIDDEN')
        def counted_grad(*args, **kwargs):
            require(self.mode == 'PAIR' and self.grad_attempts < 2, 'Exactly two probe VJPs, no extra backward')
            self.grad_attempts += 1
            return grad(*args, **kwargs)
        def counted_init(instance, *args, **kwargs):
            require(self.optimizer_constructions == 0, 'Only one restored original optimizer')
            self.optimizer_constructions += 1
            return optimizer_init(instance, *args, **kwargs)
        def counted_save(*args, **kwargs):
            require(self.mode == 'ROUNDTRIP' and self.save_attempts == 0, 'One diagnostic snapshot only')
            self.save_attempts += 1
            return save(*args, **kwargs)
        try:
            for obj, name, value in [(t.Tensor, 'backward', forbidden), (t.autograd, 'backward', forbidden),
                (t.optim.Optimizer, 'step', forbidden), (t.optim.Adam, 'step', forbidden),
                (t.optim.Optimizer, '__init__', counted_init), (t.autograd, 'grad', counted_grad), (t, 'save', counted_save)]:
                self.stack.enter_context(patch.object(obj, name, value))
        except BaseException:
            self.stack.close()
            raise
        return self

    @contextmanager
    def action(self, name):
        require(self.mode is None and name in ('PAIR', 'ROUNDTRIP') and name not in self.actions_used,
                'One attempt per bounded probe action')
        self.actions_used.add(name)
        self.mode = name
        try: yield
        finally: self.mode = None

    def close(self): self.stack.close()


class ProbeServices:
    """Concrete zero-update services for the previously wired cold factory.

    Initialization is private and dormant. Training/evaluation services do not
    inherit a broader capability from this class.
    """
    def initialize(self, *args, **kwargs):
        raise RuntimeError('PROBE_SERVICES_DISABLED_NO_CURRENT_ACTIVATION')

    def _initialize_owned(self, lease, definition, *, probe, budget, output):
        lease.check('PUBLISH')
        require(lease.contract['definition_sha256'] == canonical_sha(definition), 'Exact bound probe services definition')
        require(asdict(budget.limits) == definition['limits'], 'No runtime budget widening')
        self.lease, self.definition = lease, copy.deepcopy(definition)
        self.probe, self.budget, self.output = probe, budget, output
        self.backend_spec = copy.deepcopy(definition['backend_spec'])
        self.helper_bindings = copy.deepcopy(definition['helper_bindings'])
        self.current_worker_identity = copy.deepcopy(lease.grant['worker'])
        self.root = Path(lease.contract['root']).resolve()
        self.guard, self.sequence = None, 0
        self._publishing, self._last_telemetry = False, float('-inf')
        require(budget.started == lease.contract['owner_started'], 'Budget uses original owner clock')
        self._raw_probe, budget.probe = budget.probe, self._sample_and_publish
        self.io = ProbeIO(lease, read_files=definition['read_files'],
            cache_read_roots=definition['train_read_roots'], code_roots=definition['code_roots'])
        require(all(Path(p).resolve().is_relative_to(Path(self.backend_spec['cache_root']).resolve()/'train')
                    for p in definition['train_read_roots']), 'Original train only; no val/heldout read tree')
        for name in ('bootstrap.json', 'bootstrap.json.ready', 'grant.json', 'grant.json.ready',
                     'registration.json', 'registration.json.ready'):
            path = self.root/name
            if path.is_file(): self.io.seal(path)
        self.io.install()  # Dependency routing and Python audit BEFORE neural imports.
        return self

    def authorize(self, role):
        arm = self.lease.contract['stage'].removeprefix('PROBE_')
        if role == 'TRAIN_'+arm:
            # Frozen cold factory uses this name; it grants RESTORATION ONLY.
            return self.lease.check('COLD_RESTORE_'+arm)
        return self.lease.check(role)

    def read_bound_json(self, name):
        self.lease.check('FILESYSTEM')
        binding = self.definition['metadata'][name]
        p = Path(binding['path'])
        raw = p.read_bytes()
        require(len(raw) <= 1 << 20 and len(raw) == binding['bytes']
            and hashlib.sha256(raw).hexdigest() == binding['sha256'], 'Bound probe metadata: '+name)
        return json.loads(raw)

    def exclusive_cold_root(self, arm):
        self.authorize('TRAIN_'+arm)
        path = self.root/'cold'
        path.mkdir(exist_ok=False)
        return path

    def exclusive_learning_root(self, *args):
        raise RuntimeError('ZERO_UPDATE_HAS_NO_TRAINING_OUTPUT_SCOPE')

    def new_evaluation_context(self, *args, **kwargs):
        raise RuntimeError('ZERO_UPDATE_HAS_NO_EVALUATION_SCOPE')

    def setup_json(self, arm, relative, value):
        self.authorize('TRAIN_'+arm)
        return self._json('metadata/'+arm+'/'+relative, value)

    def _json(self, relative, value):
        result = self.output.json(relative, value)
        self.io.seal(result['path'])
        return result

    def event(self, name, **fields):
        self.lease.check('PUBLISH')
        self.sequence += 1
        return self._json('events/%06d.json'%self.sequence, dict(event=name, **fields))

    def check(self, backend=None):
        self.lease.check('TELEMETRY')
        if backend is not None and self.guard is None:
            self.probe.attach(backend.torch, backend.device)
            self.guard = ZeroUpdateAPIs(backend.torch).install()
        self.budget.check()

    def _sample_and_publish(self):
        values = self._raw_probe()
        if not self._publishing and time.monotonic()-self._last_telemetry >= 1:
            self._publishing = True
            try:
                self.lease.check('TELEMETRY')
                self.sequence += 1
                c, g = self.lease.contract, self.lease.grant
                self._json('telemetry/%08d.json'%self.sequence,
                    dict(stage=c['stage'], nonce=c['nonce'], contract_sha256=g['contract_sha256'],
                         worker=self.current_worker_identity, sequence=self.sequence, **values))
                self._last_telemetry = time.monotonic()
            finally:
                self._publishing = False
        return values

    def close(self):
        if self.guard is not None: self.guard.close()
