"""Dormant adapter for an independently restored original nine-term trainer.

No Torch import, weight/data IO, cold restore, role issuer or launcher. Public
run is closed unconditionally. CPU fixtures may exercise only new control IO.
Actual Torch branches, updates and serialization below are code, not evidence.
"""
import ast
import copy
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time

from utils.c010_antithetic_learning_cpu_v1 import BatchPlan, PairSchedule


class LearningStop(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise LearningStop(message)


def compile_original_clip(source, sha256, namespace):
    """Bind the archived static clip body; never substitute the CPU norm."""
    require(hashlib.sha256(source.encode('utf-8')).hexdigest() == sha256, 'Original trainer source SHA')
    classes = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'DDPMTrainer_beat']
    require(len(classes) == 1, 'Unique archived trainer')
    functions = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == 'clip_norm']
    require(len(functions) == 1 and [ast.unparse(v) for v in functions[0].decorator_list] == ['staticmethod'],
            'Original static clip declaration')
    fn = copy.deepcopy(functions[0])
    fn.decorator_list = []
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                 '<bound-original-learning-clip>', 'exec'), scope)
    return scope['clip_norm']


@dataclass(frozen=True)
class Limits:
    total_seconds: int = 10800
    setup_seconds: int = 900
    arm_seconds: int = 2700
    evaluation_seconds: int = 4200
    cleanup_seconds: int = 300
    host_rss_bytes: int = 16 << 30
    cuda_allocated_bytes: int = 10 << 30
    cuda_reserved_bytes: int = 11 << 30
    output_bytes: int = 32 << 30
    checkpoint_bytes: int = 3 << 30


class Budget:
    """Cooperative checks; independent OS supervision is not supplied here."""
    def __init__(self, limits, probe, *, started, clock=time.monotonic):
        self.limits, self.probe, self.clock, self.started = limits, probe, clock, started
        self.deadline = started+limits.total_seconds
        self.stage_deadline, self.stage = self.deadline, 'UNSET'
        self.maxima = dict(host_rss_bytes=0, cuda_allocated_bytes=0, cuda_reserved_bytes=0)

    def stage_start(self, name, seconds):
        require(seconds > 0, 'Positive stage deadline required')
        self.stage, self.stage_deadline = name, min(self.deadline, self.clock()+seconds)
        self.check()

    def check(self):
        now = self.clock()
        require(now < self.deadline and now < self.stage_deadline, 'Fixed total/stage deadline exceeded')
        values = self.probe()
        for key in self.maxima:
            value = values[key]
            require(type(value) is int and value >= 0, 'Actual resource sample required: '+key)
            self.maxima[key] = max(self.maxima[key], value)
            require(value <= getattr(self.limits, key), 'Resource cap exceeded: '+key)


class _QuotaStream(io.RawIOBase):
    def __init__(self, sink, path, maximum):
        super().__init__()
        self.sink, self.maximum, self.count = sink, maximum, 0
        self.raw = path.open('xb')

    def writable(self): return True
    def seekable(self): return False
    def tell(self): return self.count

    def write(self, data):
        self.sink.budget.check()
        size = len(data)
        require(self.count+size <= self.maximum, 'Per-file output cap')
        require(self.sink.written+size <= self.sink.budget.limits.output_bytes, 'Owned output byte cap')
        n = self.raw.write(data)
        self.count += n
        self.sink.written += n
        require(n == size, 'Short checkpoint write')
        return n

    def flush(self):
        if not self.raw.closed:
            self.raw.flush()

    def close(self):
        if not self.closed:
            try:
                super().close()
            finally:
                self.raw.close()


class OwnedOutput:
    """Fresh exclusive root; failed .partial files remain evidence, no retry."""
    def __init__(self, root, budget):
        self.root, self.budget = Path(root).resolve(), budget
        require(not self.root.exists(), 'Output root must be new and exclusive')
        self.root.mkdir(parents=True)
        self.written, self.failed = 0, False

    def publish(self, relative, serializer, *, checkpoint=False):
        require(not self.failed, 'Output sink stopped; no retry')
        target = (self.root/relative).resolve()
        require(target.is_relative_to(self.root) and target != self.root, 'Output path outside owned root')
        require(not target.exists(), 'Cannot overwrite existing evidence')
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name+'.partial')
        maximum = self.budget.limits.checkpoint_bytes if checkpoint else 1 << 20
        try:
            self.budget.check()
            with _QuotaStream(self, partial, maximum) as stream:
                serializer(stream)
                stream.flush()
                os.fsync(stream.raw.fileno())
            self.budget.check()
            # Exclusive publication: link fails if target appeared; never replace it.
            os.link(partial, target)
            partial.unlink()
            h = hashlib.sha256()
            with target.open('rb') as stream:
                for block in iter(lambda: stream.read(1 << 20), b''):
                    self.budget.check()
                    h.update(block)
            return dict(path=str(target), bytes=target.stat().st_size, sha256=h.hexdigest())
        except BaseException:
            self.failed = True
            raise

    def json(self, relative, value):
        raw = (json.dumps(value, allow_nan=False, indent=2)+'\n').encode('utf-8')
        return self.publish(relative, lambda stream: stream.write(raw))


class Counters:
    def __init__(self, plan, *, synthetic):
        self.plan, self.synthetic = plan, synthetic
        self.cursor = self.root_calls = self.vjp_attempts = self.vjps_completed = 0
        self.step_attempts = self.steps_completed = self.clip_calls = 0
        self.phase, self.branch = 'IDLE', 0
        self.possible_partial_step = False

    def begin_pair(self, epoch, micro):
        require(self.phase == 'IDLE' and self.plan.key(self.cursor) == (epoch, micro), 'Exact next pair required')
        self.phase, self.branch = 'PAIR', 0
        self.boundary = self.plan.micro(epoch, micro)[2]

    def begin_branch(self, index):
        require(self.phase == 'PAIR' and index == self.branch, 'No overlapping or reordered graphs')
        self.anchor = self.root_calls, self.vjp_attempts, self.vjps_completed
        self.phase = 'GRAPH'

    def root(self):
        require(self.phase == 'GRAPH' and self.root_calls == self.anchor[0], 'One actual root per branch')
        self.root_calls += 1

    def vjp_start(self):
        require(self.phase == 'GRAPH' and self.root_calls == self.anchor[0]+1
            and self.vjp_attempts == self.anchor[1], 'One VJP after root required')
        self.vjp_attempts += 1

    def vjp_end(self):
        require(self.phase == 'GRAPH' and self.vjps_completed == self.anchor[2]
            and self.vjp_attempts == self.anchor[1]+1, 'Unexpected VJP completion')
        self.vjps_completed += 1

    def end_branch(self):
        require(self.phase == 'GRAPH' and (self.root_calls, self.vjp_attempts, self.vjps_completed)
            == tuple(v+1 for v in self.anchor), 'Branch must complete one root and VJP')
        self.phase, self.branch = 'PAIR', self.branch+1

    def commit_pair(self):
        require(self.phase == 'PAIR' and self.branch == 2, 'Both graphs released before commit')
        self.cursor += 1
        self.phase = 'READY' if self.boundary else 'IDLE'

    def clip_start(self):
        require(self.phase == 'READY', 'No branch clipping or partial accumulation')
        self.clip_calls += 1
        self.phase = 'CLIPPED'

    def step_start(self):
        require(self.phase == 'CLIPPED', 'Exactly one original clip before Adam')
        self.step_attempts += 1
        self.possible_partial_step, self.phase = True, 'STEPPING'

    def step_end(self):
        require(self.phase == 'STEPPING', 'Unexpected Adam completion')
        self.steps_completed += 1
        self.possible_partial_step, self.phase = False, 'IDLE'

    def clean_epoch(self, epoch):
        target = (self.plan.epochs.index(epoch)+1)*self.plan.batches
        require(self.phase == 'IDLE' and self.cursor == target and
            self.steps_completed == (self.plan.epochs.index(epoch)+1)*self.plan.updates_per_epoch,
            'Checkpoint requires complete clean epoch')

    def receipt(self):
        return dict(counter_origin='CPU_FIXTURE_ONLY' if self.synthetic else 'REAL_BRANCH_HOOKS',
            completed_microbatches=self.cursor, root_calls=self.root_calls,
            VJP_attempts=self.vjp_attempts, VJPs_completed=self.vjps_completed,
            clip_calls=self.clip_calls, step_attempts=self.step_attempts, steps_completed=self.steps_completed,
            possible_partial_step=self.possible_partial_step,
            actual_research_updates=0 if self.synthetic else self.steps_completed)


def _versions(model, optimizer):
    parameters = tuple((n, id(p), p.data_ptr(), p._version) for n, p in model.named_parameters())
    moments = tuple((id(p), k, id(v), v._version) for p, state in optimizer.state.items()
                    for k, v in state.items() if hasattr(v, '_version'))
    return parameters, moments


class TensorPairState:
    """Real tensor/identity handling, dormant until a restored runtime exists."""
    BN = ('encoder_exp.hubert_encoder.1', 'encoder_ges.hubert_encoder.1')

    def __init__(self, runtime):
        from assets.c010_antithetic_components_v1 import PlainOptionState
        self.r = runtime
        t, torch = runtime.trainer, runtime.torch
        self.model = t.encoder
        self.modules = dict(self.model.named_modules())
        bn = {n: m for n, m in self.modules.items()
              if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)}
        require(set(bn) == set(self.BN) and all(m.training and m.track_running_stats for m in bn.values()),
                'Original two tracked train-mode BN modules required')
        self.allowed = {name+'.'+f for name in self.BN for f in ('running_mean', 'running_var', 'num_batches_tracked')}
        self.modes = {n: m.training for n, m in self.modules.items()}
        owners = [t, t.diffusion]+[m for m in self.modules.values() if hasattr(m, 'opt')]
        self.bindings = [(o, o.opt) for o in owners if hasattr(o, 'opt')]
        namespaces = list({id(o): o for _, o in self.bindings}.values())
        self.options = PlainOptionState(namespaces, immutable_types=(torch.device,))
        self.graph_entry = dict(vars(t))  # Shallow references; never copy parameters/optimizer.
        self.version_entry = _versions(self.model, t.opt_encoder)
        self.entry = self.capture()
        require(self.allowed <= set(self.entry['buffers']), 'Missing original BN buffers')

    def capture(self):
        return dict(buffers={n: b.detach().clone() for n, b in self.model.named_buffers()},
                    rng=self.r.backend._rng(), rng_digest=self.r.backend._rng_hash())

    def verify_after_branch(self):
        torch = self.r.torch
        require(_versions(self.model, self.r.trainer.opt_encoder) == self.version_entry,
                'Parameter or Adam mutation inside paired forward/VJP')
        require(dict(self.model.named_modules()).keys() == self.modules.keys() and
                all(m.training == self.modes[n] for n, m in self.model.named_modules()), 'Module modes/layout changed')
        current = dict(self.model.named_buffers())
        require(current.keys() == self.entry['buffers'].keys(), 'Unregistered buffer')
        for n, b in current.items():
            old = self.entry['buffers'][n]
            require(b.shape == old.shape and b.dtype == old.dtype and b.device == old.device,
                    'Buffer schema changed: '+n)
            require(bool(torch.isfinite(b).all()), 'Nonfinite buffer: '+n)
            if n not in self.allowed:
                require(torch.equal(b, old), 'Unexpected non-BN buffer write: '+n)
        for n in self.BN:
            key = n+'.num_batches_tracked'
            require(int(current[key])-int(self.entry['buffers'][key]) == 1, 'BN must advance once per branch')

    def restore_aux(self):
        self.options.restore()
        for owner, options in self.bindings:
            owner.opt = options
        t = self.r.trainer
        vars(t).clear()
        vars(t).update(self.graph_entry)
        require(all(vars(t)[k] is v for k, v in self.graph_entry.items()), 'Graph references not restored')

    def restore(self, state):
        current = dict(self.model.named_buffers())
        require(current.keys() == state['buffers'].keys(), 'Cannot restore changed buffer schema')
        with self.r.torch.no_grad():
            for n, saved in state['buffers'].items():
                current[n].copy_(saved)
        self.r.backend._restore_rng(state['rng'])
        self.restore_aux()
        require(all(self.r.torch.equal(current[n], b) for n, b in state['buffers'].items())
            and self.r.backend._rng_hash() == state['rng_digest'], 'Buffer/RNG restoration mismatch')
        require(_versions(self.model, self.r.trainer.opt_encoder) == self.version_entry,
                'State restoration must never change parameters or Adam')


class TorchPairedRuntime:
    """Adapter of a supplied original trainer; does not construct/restore it."""
    synthetic_only = False

    def __init__(self, backend, *, trainer_source, trainer_sha256, trainer_namespace,
                 flow_source, flow_sha256, flow_namespace, authenticated_layout):
        from assets.c010_antithetic_nine_term_adapter_v1 import _original_methods
        self.backend, self.trainer, self.torch = backend, backend.trainer, backend.torch
        self.methods = _original_methods(trainer_source, trainer_sha256, trainer_namespace)
        self.original_clip = compile_original_clip(trainer_source, trainer_sha256, trainer_namespace)
        self.trainer_sha256 = trainer_sha256
        self.flow = flow_source, flow_sha256, flow_namespace
        self.parameters = tuple(self.trainer.encoder.named_parameters())
        require([(n, list(p.shape)) for n, p in self.parameters] == authenticated_layout,
                'Exact independently authenticated full parameter layout required')
        require(all(p.requires_grad and p.dtype == self.torch.float32 for _, p in self.parameters), 'Original FP32 scope')
        require([id(p) for g in self.trainer.opt_encoder.param_groups for p in g['params']]
                == [id(p) for _, p in self.parameters], 'Original Adam parameter identity/order')
        require(all(g['lr'] == 2e-5 for g in self.trainer.opt_encoder.param_groups), 'Fixed learning rate')
        require(getattr(backend, 'training_hook', None) is None, 'Restoration hook must be released by new owner')
        require(backend.nested_hash(self.trainer.encoder.state_dict()) == backend.protocol['parent_model_sha256']
            and backend.nested_hash(self.trainer.opt_encoder.state_dict()['state'])
                == backend.protocol['parent_adam_state_sha256']
            and {int(v['step']) for v in self.trainer.opt_encoder.state.values()} == {1510},
                'Actual original E9/Adam1510 authentication before learning')
        self.batch, self.hook = None, None

    def attach_counter(self, counter):
        self.counter = counter
        self.hook = self.trainer.encoder.register_forward_pre_hook(lambda *args: counter.root())

    def begin_epoch(self, epoch):
        self.trainer.epoch = epoch
        self.trainer.train_mode()
        self.trainer.opt_encoder.zero_grad(set_to_none=True)

    def seed_other(self, seed):
        # NumPy legacy interface is 32-bit; Python/Torch use the full 63-bit seed.
        random.seed(seed)
        self.backend.np.random.seed(seed % 2**32)
        self.torch.default_generator.manual_seed(seed)
        with self.torch.cuda.device(self.backend.device):
            self.torch.cuda.manual_seed(seed)

    def prepare_batch(self, positions):
        batch = self.torch.utils.data.default_collate([self.backend.dataset[i] for i in positions])
        self.batch = dict(motion=self.torch.cat((batch['pose_axis_angle'], batch['facial']), -1),
            aud_feat=batch['aud_feat'], pretrain_aud_feat=batch['pretrain_aud_feat'],
            id=batch['id'], sem=batch['sem'])
        require(tuple(self.batch['motion'].shape) == (len(positions), 34, 192), 'Exact current microbatch shape')

    def _gradient_branch(self, noise, times, divisor, budget):
        from assets.c010_antithetic_components_v1 import FixedBridgeInputs, installed_fixed_training_loss
        from utils.c010_auxiliary_bundle_prepare_v1 import ORIGINAL_TERMS
        torch, t, data = self.torch, self.trainer, self.batch
        # Readonly NumPy tapes are copied before Torch ownership/device transfer.
        z = torch.from_numpy(noise.copy()).to(self.backend.device)
        tau = torch.from_numpy(times.copy()).to(self.backend.device)
        tape = FixedBridgeInputs(z, tau, torch, expected_shape=noise.shape)
        del z, tau
        grads = None
        try:
            with installed_fixed_training_loss(t.diffusion, *self.flow, tape):
                t.in_sem = data['sem'].to(self.backend.device)
                self.methods['forward'](t, [data['aud_feat'], data['motion'], t.one_hot(data['id'], t.opt.speaker_dim)],
                    add_cond={'pretrain_aud_feat': data['pretrain_aud_feat'].to(self.backend.device)}, inpaint_dict={})
                self.methods['backward_G'](t)  # Original loss construction, not backward().
                require(set(t.loss_terms) == set(ORIGINAL_TERMS), 'Complete original nine terms required')
                terms = tuple(t.loss_terms.values())
                require(all(v.ndim == 0 and v.dtype == torch.float32 and bool(torch.isfinite(v)) for v in terms)
                    and bool(torch.isfinite(t.final_loss)), 'Finite nine FP32 losses')
                self.counter.vjp_start()
                grads = torch.autograd.grad(t.final_loss/float(divisor), terms+tuple(p for _, p in self.parameters),
                    allow_unused=True, create_graph=False, retain_graph=False)
                self.counter.vjp_end()
                require(all(g is not None and torch.equal(g, torch.full_like(v, 1/float(divisor)))
                        for v, g in zip(terms, grads[:9])), 'All nine term adjoints must equal paired loss weight')
                require(len(grads) == len(self.parameters)+9, 'Full-network VJP layout')
                with torch.no_grad():
                    for (_, p), g in zip(self.parameters, grads[9:]):
                        budget.check()
                        require(g is not None and g.shape == p.shape and g.dtype == p.dtype
                            and bool(torch.isfinite(g).all()), 'Finite gradient for every original parameter')
                        if p.grad is None:
                            p.grad = g.detach()
                        else:
                            p.grad.add_(g)
        finally:
            del grads

    def paired_microbatch(self, draw, div, budget):
        self.seed_other(draw.other_seed)
        state = TensorPairState(self)
        first = None
        try:
            for index, noise in enumerate((draw.first, draw.second)):
                if index:
                    state.restore(state.entry)
                self.counter.begin_branch(index)
                budget.check()
                self._gradient_branch(noise, draw.times, 2*div, budget)
                self.torch.cuda.synchronize(self.backend.device)
                state.verify_after_branch()
                state.restore_aux()  # Release loss/output graph references before next branch.
                if not index:
                    first = state.capture()
                self.counter.end_branch()
                budget.check()
            state.restore(first)
            self.counter.commit_pair()
        except BaseException as primary:
            cleanup_errors = []
            try:
                state.restore(state.entry)
            except BaseException as cleanup:
                cleanup_errors.append(dict(stage='pair_state', type=type(cleanup).__name__, message=str(cleanup)))
            try:
                self.trainer.opt_encoder.zero_grad(set_to_none=True)
            except BaseException as cleanup:
                cleanup_errors.append(dict(stage='pair_gradients', type=type(cleanup).__name__, message=str(cleanup)))
            self.last_pair_failure = dict(primary=dict(type=type(primary).__name__, message=str(primary)),
                                          cleanup_errors=cleanup_errors)
            raise
        finally:
            self.batch = None
            del first, state

    def optimizer_boundary(self, budget):
        budget.check()
        self.counter.clip_start()
        self.original_clip([self.trainer.encoder])  # Bound original Torch FP32 clip/error_if_nonfinite.
        budget.check()
        self.counter.step_start()
        self.trainer.opt_encoder.step()  # Exactly once; errors retain possible_partial_step.
        self.torch.cuda.synchronize(self.backend.device)
        self.counter.step_end()
        self.trainer.opt_encoder.zero_grad(set_to_none=True)
        budget.check()

    def checkpoint(self, arm, epoch, schedule, output):
        t = self.trainer
        require(all(p.grad is None for _, p in self.parameters), 'No partial gradient checkpoint')
        require({int(v['step']) for v in t.opt_encoder.state.values()} == {1510+self.counter.steps_completed},
                'Actual Adam step/counter mismatch')
        config = {k: (copy.deepcopy(v) if type(v) in (bool, int, float, str, type(None), list, tuple, dict)
                      else str(v)) for k, v in vars(t.opt).items()}
        config.update(gradient_accumulation_weighting='sample_mean_v1', paired_learning_arm=arm,
                      paired_learning_diagnostic_only=True)
        state = dict(encoder=t.encoder.state_dict(), opt_encoder=t.opt_encoder.state_dict(),
            ep=epoch, total_it=3010+(epoch-9)*schedule.plan.batches, config=config,
            selection=dict(diagnostic_only=True, default_promotion=False),
            paired_learning=dict(counters=self.counter.receipt(), schedule_cursor=schedule.cursor,
                PCG64_states={k: copy.deepcopy(v.bit_generator.state) for k, v in schedule.streams.items()},
                seed_conversion='Python/Torch full63; NumPy legacy seed modulo2**32',
                rng=self.backend._rng(), parent=dict(model_sha256=self.backend.protocol['parent_model_sha256'],
                    Adam_state_sha256=self.backend.protocol['parent_adam_state_sha256'], Adam_step=1510),
                original_sources=dict(trainer_sha256=self.trainer_sha256,
                                      flow_sha256=self.flow[1]), automatic_resume=False))
        try:
            return output.publish(arm+'/e%03d.tar'%epoch, lambda stream: self.torch.save(state, stream), checkpoint=True)
        finally:
            del state  # No retained deep copy of either arm or serialized checkpoint.

    def close(self):
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        self.batch = None
        self.trainer.opt_encoder.zero_grad(set_to_none=True)


class DisabledLearningBackend:
    def run(self, *args, **kwargs):
        raise LearningStop('REAL_PAIRED_LEARNING_DISABLED_NO_ACTIVATION_OR_OWNER')

    def describe(self):
        return dict(status='REAL_PAIRED_LEARNING_CODE_ONLY_NOT_RUN', execution_enabled=False,
                    training_authorized=False, automatic_retry=False, queue=[])

    def exercise_cpu_fixture(self, runtime, *, arm, plan, orders, budget, output):
        require(getattr(runtime, 'synthetic_only', False) is True, 'CPU fixtures only; no real adapter dispatch')
        return self._train_restored_arm(runtime, arm=arm, plan=plan, orders=orders, budget=budget, output=output)

    def _train_restored_arm(self, runtime, *, arm, plan, orders, budget, output):
        """Dormant body; no factory, permit, public real dispatch or auto-next-arm."""
        require(arm in ('I', 'AT') and len(orders) == len(plan.epochs), 'Fixed arm/order plan')
        for order in orders:
            require(len(order) == plan.samples and sorted(order) == list(range(plan.samples)), 'Full permutation required')
        counter = Counters(plan, synthetic=runtime.synthetic_only)
        checkpoints, error, cleanup_error = [], None, None
        try:
            budget.stage_start('TRAIN_'+arm, budget.limits.arm_seconds)
            schedule = PairSchedule(arm, plan)
            runtime.attach_counter(counter)
            for epoch, order in zip(plan.epochs, orders):
                runtime.begin_epoch(epoch)
                for index in range(plan.batches):
                    budget.check()
                    draw = schedule.next(epoch, index)
                    size, div, boundary = plan.micro(epoch, index)
                    positions = order[index*plan.batch_size:index*plan.batch_size+size]
                    runtime.prepare_batch(positions)
                    counter.begin_pair(epoch, index)
                    runtime.paired_microbatch(draw, div, budget)
                    if boundary:
                        runtime.optimizer_boundary(budget)
                counter.clean_epoch(epoch)
                checkpoints.append(runtime.checkpoint(arm, epoch, schedule, output))
            require(counter.root_calls == counter.vjps_completed == len(plan.epochs)*plan.batches*2
                and counter.steps_completed == plan.updates_per_epoch*len(plan.epochs), 'Exact terminal counters')
        except BaseException as exc:
            error = dict(type=type(exc).__name__, message=str(exc))
        finally:
            try:
                runtime.close()
            except BaseException as exc:
                cleanup_error = dict(type=type(exc).__name__, message=str(exc))
        return dict(status='STOP' if error or cleanup_error else 'PASS_CPU_FIXTURE_ONLY' if runtime.synthetic_only
                    else 'PASS_TRAINING_ARM_ONLY_NOT_QUALITY', arm=arm, error=error, cleanup_error=cleanup_error,
                    counters=counter.receipt(), clean_checkpoints=checkpoints, automatic_retry=False, queue=[])
