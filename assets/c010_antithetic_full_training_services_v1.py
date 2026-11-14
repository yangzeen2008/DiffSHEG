"""Independent five-epoch training scopes, dormant until formal admission.

No Torch import, launcher, grant issuer or current activation. Do not widen
the consumed minimum-update roles. Python guards are not an OS sandbox.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import copy
import os
from pathlib import Path
import time
import types
from unittest.mock import patch

from assets.c010_antithetic_learning_backend_v1 import Budget, Limits, require
from assets.c010_antithetic_probe_identity_v2 import BoundIdentity
from assets.c010_antithetic_probe_services_v1 import ProbeIO, ProbeServices, canonical_sha
from utils.c010_antithetic_learning_cpu_v1 import BatchPlan

PER_ARM = dict(root_calls=3010, VJPs=3010, updates=755, epoch_checkpoints=5)
FULL_LIMITS = dict(total_seconds=10800, setup_seconds=900, arm_seconds=2700,
    evaluation_seconds=4200, cleanup_seconds=300, host_rss_bytes=16<<30,
    cuda_allocated_bytes=10<<30, cuda_reserved_bytes=11<<30,
    output_bytes=32<<30, checkpoint_bytes=3<<30)


class FullTrainingLease:
    def __init__(self, grant, contract, *, identity=None, clock=time.monotonic):
        require(grant['schema'] == 'c010_full_pair_train_grant_v1'
                and contract['schema'] == 'c010_full_pair_train_scope_v1', 'Distinct full-training schemas')
        self.grant, self.contract = copy.deepcopy(grant), copy.deepcopy(contract)
        self.identity, self.clock = BoundIdentity(grant) if identity is None else identity, clock

    def activate(self, *args, **kwargs):
        raise RuntimeError('FULL_TRAINING_ROLE_DISABLED_NO_FORMAL_START_OR_CURRENT_GRANT')

    def check(self, action):
        g, c = self.grant, self.contract
        require(g['contract_sha256'] == canonical_sha(c) and g['nonce'] == c['nonce'], 'Current full-training binding')
        require(c['stage'] in ('TRAIN_I', 'TRAIN_AT') and c['stage'] == g['stage']
                and g['scope'] == 'ONE_FIXED_FIVE_EPOCH_TRAIN_ARM', 'One fixed complete training arm')
        require(c['formal_start_authorized'] is True and c['training_authorized'] is True
                and c['full_pair_training_only'] is True and c['generation_authorized'] is False
                and c['scoring_authorized'] is False, 'Formal start and training-only capability')
        require(c['per_arm'] == PER_ARM and all(type(c['per_arm'][k]) is int for k in PER_ARM)
                and c['epochs'] == [10,11,12,13,14] and c['limits'] == FULL_LIMITS,
                'Exact original full design and resource protection')
        require(c['root'] == g['root'] and c['owner'] == g['owner'], 'Exact owner/root')
        observed = self.identity()
        require(observed['current'] == g['worker'] and g['owner'] in observed['ancestors'], 'Actual registered ownership')
        require(c['deadline'] == min(c['stage_started']+2700, c['owner_started']+10800-300)
                and c['owner_started'] <= c['stage_started'] <= self.clock() < c['deadline'],
                'Original issued role and global deadlines')
        arm = c['stage'].removeprefix('TRAIN_')
        require(action in {'FILESYSTEM','PUBLISH','TELEMETRY','LEARNING_SCOPE','EPOCH_CHECKPOINT','COLD_RESTORE_'+arm},
                'No evaluation, extra training or resume action')
        return dict(stage=c['stage'], scope=g['scope'], worker=g['worker'])


class FixedTrainingBudget(Budget):
    def __init__(self, limits, probe, *, lease, started, clock=time.monotonic):
        require(asdict(limits) == FULL_LIMITS and started == lease.contract['owner_started'], 'Original fixed full budget')
        lease.check('PUBLISH')
        self.lease = lease
        super().__init__(limits, probe, started=started, clock=clock)
        self.stage_deadline = min(lease.contract['deadline'], self.deadline-limits.cleanup_seconds)

    def stage_start(self, name, seconds):
        self.lease.check('TELEMETRY')
        require(name == self.lease.contract['stage'] and 0 < seconds <= self.limits.arm_seconds,
                'Only the issued full-training stage')
        self.stage = name
        self.stage_deadline = min(self.stage_deadline, self.lease.contract['deadline'],
                                  self.clock()+seconds, self.deadline-self.limits.cleanup_seconds)
        self.check()  # Restoration time cannot be added back by the legacy loop.


_open_code = ProbeIO.authorize_open.__code__
require(_open_code.co_consts.count('probe_roundtrip_') == 1, 'One original checkpoint-prefix seam')
_epoch_open = types.FunctionType(_open_code.replace(co_consts=tuple(
    'e' if v == 'probe_roundtrip_' else v for v in _open_code.co_consts)), ProbeIO.authorize_open.__globals__)


class FullTrainingIO(ProbeIO):
    def authorize_open(self, path, mode='r', flags=0):
        p = self._path(path)
        writing = any(ch in (mode or '') for ch in 'wax+') or bool(flags &
                  (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and set(p.suffixes) & (self.research_suffixes | {'.lmdb'}):
            arm = self.lease.contract['stage'].removeprefix('TRAIN_')
            targets = [self.root/'evidence'/'learning'/arm/('e%03d.tar'%epoch) for epoch in range(10,15)]
            allowed = set(targets+[Path(str(v)+'.partial') for v in targets])
            if p not in allowed: self._deny('Only the current five exact epoch checkpoints and partials')
        return _epoch_open(self, p, mode, flags)

    def _mutation(self, event, paths):
        paths = list(paths)
        # Rename/truncate/metadata changes must not bypass the exact open targets.
        # The inherited audit already routes exclusive partial links through open.
        for path, fd in paths:
            self.authorize_open(self._path(path, fd), 'wb', os.O_WRONLY)
        return super()._mutation(event, paths)


class FullTrainingAPIs:
    """Guard the existing numerical runtime; cadence only, no new optimizer math."""
    def __init__(self, torch_module, *, fixture_only=False):
        self.torch, self.fixture_only = torch_module, fixture_only
        self.stack, self.mode = ExitStack(), None
        self.failed = self.bound = False
        self.optimizer_constructions = self.grad_attempts = self.grad_completed = 0
        self.clip_attempts = self.clip_completed = self.step_attempts = self.step_completed = 0
        self.save_attempts = self.save_completed = self.pairs_attempted = self.pairs_completed = 0
        self.checkpoints_attempted = self.epochs_completed = 0

    def _require(self, ok, message):
        if not ok:
            self.failed = True
            require(False, message)

    def install(self):
        t = self.torch
        grad, save, init, adam_step = t.autograd.grad, t.save, t.optim.Optimizer.__init__, t.optim.Adam.step
        def forbidden(*args, **kwargs): self._require(False, 'Undeclared full-training API')
        def counted_init(instance, *args, **kwargs):
            self._require(not self.failed and self.mode is None and self.optimizer_constructions == 0,
                          'One original restored optimizer only')
            self.optimizer_constructions += 1
            return init(instance, *args, **kwargs)
        def counted_grad(*args, **kwargs):
            self._require(not self.failed and self.bound and self.mode == 'PAIR'
                          and self.grad_attempts < self.pair_grad_start+2 and self.grad_attempts < 3010,
                          'Two VJPs per current pair within exact full quota')
            self.grad_attempts += 1
            value = grad(*args, **kwargs); self.grad_completed += 1
            return value
        def counted_step(instance, *args, **kwargs):
            self._require(not self.failed and self.mode == 'UPDATE' and instance is self.optimizer
                          and not args and not kwargs and self.step_attempts == self.step_completed < 755
                          and self.clip_completed == self.step_completed+1
                          and self.counter.phase == 'STEPPING'
                          and self.counter.step_attempts == self.step_completed+1,
                          'One bound original Adam at the current accumulated boundary')
            self.step_attempts += 1
            value = adam_step(instance); self.step_completed += 1
            return value
        def counted_save(*args, **kwargs):
            self._require(not self.failed and self.mode == 'CHECKPOINT'
                          and self.save_attempts == self.epochs_completed < 5
                          and self.checkpoints_attempted == self.epochs_completed+1,
                          'One original save at each exact clean epoch')
            self.save_attempts += 1
            value = save(*args, **kwargs); self.save_completed += 1
            return value
        try:
            for obj, name, value in [(t.Tensor,'backward',forbidden),(t.autograd,'backward',forbidden),
                (t.optim.Optimizer,'step',forbidden),(t.optim.Adam,'step',counted_step),
                (t.optim.Optimizer,'__init__',counted_init),(t.autograd,'grad',counted_grad),(t,'save',counted_save)]:
                self.stack.enter_context(patch.object(obj,name,value))
        except BaseException:
            self.stack.close(); raise
        return self

    def bind_runtime(self, runtime):
        self._require(not self.bound and self.optimizer_constructions == 1
                      and runtime.counter.plan == BatchPlan()
                      and bool(runtime.counter.synthetic) == self.fixture_only, 'One current full-plan runtime')
        self.bound, self.runtime, self.counter = True, runtime, runtime.counter
        self.optimizer = runtime.trainer.opt_encoder
        self._require(isinstance(self.optimizer,self.torch.optim.Adam),'Original Adam identity')
        clip = runtime.original_clip
        def counted_clip(networks):
            self._require(not self.failed and self.mode == 'UPDATE'
                          and self.clip_attempts == self.clip_completed == self.step_completed
                          and self.counter.phase == 'CLIPPED' and self.counter.clip_calls == self.step_completed+1
                          and len(networks) == 1 and networks[0] is runtime.trainer.encoder,
                          'Original network clipping once at the current boundary')
            self.clip_attempts += 1
            value = clip(networks); self.clip_completed += 1
            return value
        self.stack.enter_context(patch.object(runtime,'original_clip',counted_clip))

    @contextmanager
    def _action(self, name):
        self._require(not self.failed and self.bound and self.mode is None,'Single non-overlapping training action')
        self.mode = name
        try: yield
        except BaseException:
            self.failed = True
            raise
        finally: self.mode = None

    @contextmanager
    def pair(self, key):
        c, index = self.counter, self.pairs_completed
        self._require(self.pairs_attempted == index < 1505 and c.plan.key(index) == key
                      and self.epochs_completed == index//c.plan.batches
                      and self.save_completed == self.epochs_completed
                      and c.cursor == index and c.phase == 'PAIR' and c.branch == 0
                      and c.root_calls == c.vjp_attempts == c.vjps_completed == 2*index
                      and self.grad_attempts == self.grad_completed == 2*index
                      and c.steps_completed == self.step_completed == self.clip_completed,
                      'Exact next two-branch microbatch')
        self.pairs_attempted += 1; self.pair_grad_start = self.grad_attempts
        with self._action('PAIR'):
            yield
            self._require(c.cursor == index+1 and c.root_calls == c.vjp_attempts == c.vjps_completed == 2*(index+1)
                          and self.grad_attempts == self.grad_completed == 2*(index+1)
                          and c.phase == ('READY' if c.plan.micro(*key)[2] else 'IDLE'),
                          'Current pair must complete exactly two actual VJPs')
            self.pairs_completed += 1

    @contextmanager
    def update(self):
        c, before = self.counter, self.step_completed
        self._require(c.phase == 'READY' and c.cursor == self.pairs_completed and c.cursor > 0
                      and c.plan.micro(*c.plan.key(c.cursor-1))[2]
                      and c.root_calls == c.vjp_attempts == c.vjps_completed == self.grad_completed == self.grad_attempts == 2*self.pairs_completed
                      and c.clip_calls == c.step_attempts == c.steps_completed == self.clip_completed == self.step_attempts == before < 755,
                      'Only a fully accumulated original update boundary')
        with self._action('UPDATE'):
            yield
            self._require(c.phase == 'IDLE' and c.steps_completed == self.step_completed == self.clip_completed == before+1,
                          'Original update and CUDA completion must agree')

    @contextmanager
    def checkpoint(self, epoch):
        c = self.counter
        self._require(self.checkpoints_attempted == self.epochs_completed < 5
                      and epoch == c.plan.epochs[self.epochs_completed], 'Exact next epoch save, no retry')
        c.clean_epoch(epoch)
        self._require(c.cursor == self.pairs_completed and c.root_calls == self.grad_completed == 2*c.cursor
                      and c.steps_completed == self.step_completed == self.clip_completed
                      and self.save_attempts == self.save_completed == self.epochs_completed,
                      'Clean original epoch before serialization')
        self.checkpoints_attempted += 1
        with self._action('CHECKPOINT'):
            yield
            self._require(self.save_attempts == self.save_completed == self.epochs_completed+1,
                          'Exactly one successful original serialization')
            self.epochs_completed += 1

    def verify_complete(self):
        self._require(not self.failed and self.mode is None and self.pairs_attempted == self.pairs_completed == 1505
                      and self.grad_attempts == self.grad_completed == 3010
                      and self.clip_attempts == self.clip_completed == self.step_attempts == self.step_completed == 755
                      and self.checkpoints_attempted == self.save_attempts == self.save_completed == self.epochs_completed == 5,
                      'Exact whole-arm API footprint')
        self.counter.clean_epoch(14)
        return self.receipt()

    def receipt(self):
        return {k:getattr(self,k) for k in ('optimizer_constructions','grad_attempts','grad_completed',
            'clip_attempts','clip_completed','step_attempts','step_completed','save_attempts','save_completed',
            'pairs_attempted','pairs_completed','checkpoints_attempted','epochs_completed','failed')}

    def close(self):
        self.stack.close()
        self.runtime = self.optimizer = self.counter = None
        self.bound = False


class FullTrainingServices(ProbeServices):
    def initialize(self,*args,**kwargs):
        raise RuntimeError('FULL_TRAINING_SERVICES_DISABLED_NO_FORMAL_START_OR_OWNER')

    _original = ProbeServices._initialize_owned
    _initialize_core = types.FunctionType(_original.__code__,dict(_original.__globals__,ProbeIO=FullTrainingIO),
                                          _original.__name__,_original.__defaults__,_original.__closure__)

    def _initialize_owned(self,lease,definition,*,probe,budget,output):
        require(isinstance(budget,FixedTrainingBudget) and budget.lease is lease,'Issued absolute-deadline budget required')
        require(definition['limits'] == FULL_LIMITS,'Exact reviewed full resources')
        return self._initialize_core(lease,definition,probe=probe,budget=budget,output=output)

    def authorize(self,role):
        arm = self.lease.contract['stage'].removeprefix('TRAIN_')
        return self.lease.check('COLD_RESTORE_'+arm if role == 'TRAIN_'+arm else role)

    def exclusive_learning_root(self,arm):
        self.lease.check('LEARNING_SCOPE')
        require(arm == self.lease.contract['stage'].removeprefix('TRAIN_'),'Current training arm output')
        path = self.root/'evidence'/'learning'
        path.mkdir(parents=True,exist_ok=False)
        return path

    def check(self,backend=None):
        self.lease.check('TELEMETRY')
        if backend is not None and self.guard is None:
            self.probe.attach(backend.torch,backend.device)
            self.guard = FullTrainingAPIs(backend.torch).install()
        self.budget.check()
