"""CPU reference components for the new paired-learning semantics.

No Torch import, research data, optimizer, model adapter, launcher or admission.
The synthetic runner is deliberately restricted to caller-owned CPU fixtures.
NumPy PCG64/FP32 is this schedule's explicit algorithm, not Torch RNG replay.
"""
import copy
from dataclasses import dataclass
import hashlib
import json
import math


SEEDS = dict(first_endpoint=2026110711, independent_second_endpoint=2026110712,
             flow_time=2026110713, other_randomness=2026110714)
CHUNK = 262144


def _np():
    import numpy
    return numpy


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class CPUStop(RuntimeError):
    pass


@dataclass(frozen=True)
class BatchPlan:
    samples: int = 38468
    batch_size: int = 128
    accumulation: int = 2
    epochs: tuple = (10, 11, 12, 13, 14)

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in
               (self.samples, self.batch_size, self.accumulation)):
            raise ValueError('Positive integer batch dimensions required')
        if not self.epochs or tuple(sorted(set(self.epochs))) != self.epochs:
            raise ValueError('Unique ordered epochs required')

    @property
    def batches(self):
        return (self.samples + self.batch_size - 1) // self.batch_size

    @property
    def updates_per_epoch(self):
        return (self.batches + self.accumulation - 1) // self.accumulation

    def micro(self, epoch, index):
        if epoch not in self.epochs or not 0 <= index < self.batches:
            raise CPUStop('Unexpected epoch or microbatch')
        size = min(self.batch_size, self.samples-index*self.batch_size)
        start = index // self.accumulation * self.accumulation
        end = min(start+self.accumulation, self.batches)
        group_samples = min(self.samples, end*self.batch_size)-start*self.batch_size
        return size, group_samples/size, index+1 == end

    def key(self, cursor):
        if not 0 <= cursor < len(self.epochs)*self.batches:
            raise CPUStop('Schedule exhausted')
        return self.epochs[cursor//self.batches], cursor % self.batches


@dataclass(frozen=True)
class PairDraw:
    key: tuple
    first: object
    second: object
    times: object
    other_seed: int
    receipt: dict


class PairSchedule:
    def __init__(self, arm, plan=None, frames=34, channels=192):
        if arm not in ('I', 'AT') or frames <= 0 or channels <= 0:
            raise ValueError('Declared arm and positive shape required')
        np = _np()
        self.arm, self.plan = arm, plan or BatchPlan()
        self.frames, self.channels = frames, channels
        self.streams = {k: np.random.Generator(np.random.PCG64(v)) for k, v in SEEDS.items()}
        self.cursor, self.failed = 0, False

    def next(self, epoch, microbatch):
        if self.failed:
            raise CPUStop('Schedule is stopped; no retry')
        try:
            if (epoch, microbatch) != self.plan.key(self.cursor):
                raise CPUStop('Only the next exact microbatch may consume randomness')
            np = _np()
            size, _, _ = self.plan.micro(epoch, microbatch)
            shape = (size, self.frames, self.channels)
            first = self.streams['first_endpoint'].standard_normal(shape, dtype=np.float32)
            second = (-first if self.arm == 'AT' else
                self.streams['independent_second_endpoint'].standard_normal(shape, dtype=np.float32))
            times = self.streams['flow_time'].random(size, dtype=np.float32)
            seed = int(self.streams['other_randomness'].integers(0, 2**63, dtype=np.int64))
            for value in (first, second, times):
                value.flags.writeable = False
            self.cursor += 1
            receipt = dict(algorithm='NumPy-PCG64-standard_normal-float32', numpy_version=np.__version__,
                key=[epoch, microbatch], shape=list(shape), arm=self.arm, other_seed=seed,
                first_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
                second_sha256=hashlib.sha256(second.tobytes()).hexdigest(),
                times_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
                state_digests={k: _digest(v.bit_generator.state) for k, v in self.streams.items()})
            return PairDraw((epoch, microbatch), first, second, times, seed, receipt)
        except BaseException:
            self.failed = True
            raise


class PairAccumulator:
    """NumPy FP32 reference; emits clipped vectors, never updates parameters.

    Each incoming array is caller-owned and is not retained. The completed
    accumulator transfers ownership on take_update; callers must release it
    before materializing the next update in a bounded future implementation.
    """
    def __init__(self, shapes, plan=None, clip=.5, allowed_none=()):
        self.plan = plan or BatchPlan()
        self.shapes = {k: tuple(v) for k, v in shapes.items()}
        if not self.shapes or any(any(type(n) is not int or n <= 0 for n in s)
                                  for s in self.shapes.values()):
            raise ValueError('Named positive parameter shapes required')
        if not math.isfinite(clip) or clip <= 0 or not set(allowed_none) <= set(shapes):
            raise ValueError('Valid clipping and declared None layout required')
        self.allowed_none = set(allowed_none)
        self.clip, self.cursor, self.phase = clip, 0, 'IDLE'
        self.accum = None
        self.branch = self.emitted_slots = self.branch_calls = self.clip_calls = 0

    def abort(self):
        self.phase, self.accum = 'STOPPED', None

    def _require(self, ok, message):
        if not ok:
            self.abort()
            raise CPUStop(message)

    def begin(self, epoch, index, actual_size):
        self._require(self.phase == 'IDLE', 'Previous pair/update is incomplete or stopped')
        try:
            self._require((epoch, index) == self.plan.key(self.cursor), 'Accumulator order mismatch')
            size, div, self.boundary = self.plan.micro(epoch, index)
            self._require(actual_size == size, 'Actual tail size differs from plan')
            self.weight = 1/(2*div)
            if self.accum is None:
                np = _np()
                self.accum = {k: (None if k in self.allowed_none else np.zeros(v, np.float32))
                              for k, v in self.shapes.items()}
            self.branch, self.phase = 0, 'PAIR'
        except BaseException:
            self.abort()
            raise

    def add_branch(self, branch, gradients):
        np = _np()
        self._require(self.phase == 'PAIR' and branch == self.branch, 'Two branches in exact order required')
        self._require(set(gradients) == set(self.shapes), 'Missing or extra gradient name')
        # Validate the whole return before adding any component.
        for k, shape in self.shapes.items():
            g = gradients[k]
            self._require((g is None) == (k in self.allowed_none), 'Declared None layout changed: '+k)
            if g is not None:
                self._require(isinstance(g, np.ndarray) and g.dtype == np.float32 and g.shape == shape
                    and g.flags.c_contiguous, 'Expected contiguous FP32 gradient: '+k)
                self._require(bool(np.isfinite(g).all()), 'Nonfinite gradient: '+k)
        scratch = np.empty(CHUNK, np.float32)
        for k, g in gradients.items():
            if g is None:
                continue
            dst, src = self.accum[k].reshape(-1), g.reshape(-1)
            for i in range(0, src.size, CHUNK):
                n = min(CHUNK, src.size-i)
                np.multiply(src[i:i+n], np.float32(self.weight), out=scratch[:n])
                np.add(dst[i:i+n], scratch[:n], out=dst[i:i+n])
        self.branch += 1
        self.branch_calls += 1
        if self.branch == 2:
            self.cursor += 1
            self.phase = 'READY' if self.boundary else 'IDLE'

    def take_update(self):
        self._require(self.phase == 'READY', 'Cannot clip a branch or incomplete accumulation')
        np = _np()
        energy = 0.0
        for g in self.accum.values():
            if g is None:
                continue
            flat = g.reshape(-1)
            for i in range(0, flat.size, CHUNK):
                part = flat[i:i+CHUNK].astype(np.float64)
                energy += float(np.dot(part, part))
        norm = math.sqrt(energy)
        self._require(math.isfinite(norm), 'Nonfinite accumulated norm')
        factor = min(1., self.clip/(norm+1e-6))
        for g in self.accum.values():
            if g is not None:
                np.multiply(g, np.float32(factor), out=g)
        result, self.accum, self.phase = self.accum, None, 'IDLE'
        self.emitted_slots += 1
        self.clip_calls += 1
        return result, dict(norm_before_clip=norm, clip_factor=factor, slot=self.emitted_slots,
                           real_optimizer_updates=0, reference_norm_precision='FP64_not_Torch_bitwise')

    def verify_complete(self):
        expected = len(self.plan.epochs)*self.plan.updates_per_epoch
        self._require(self.phase == 'IDLE' and self.accum is None and
            self.cursor == len(self.plan.epochs)*self.plan.batches and self.emitted_slots == expected,
            'Full declared schedule and all output slots required')
        return dict(microbatches=self.cursor, synthetic_gradient_returns=self.branch_calls,
                    emitted_update_slots=self.emitted_slots, clip_calls=self.clip_calls,
                    real_optimizer_updates=0)


def _snapshot(adapter):
    np = _np()
    state = adapter.snapshot_mutable()
    if set(state) != {'buffers', 'other_rng', 'aux'}:
        raise CPUStop('Only buffers/other_rng/declared aux may be snapshotted')
    if set(state['buffers']) != set(adapter.buffer_shapes):
        raise CPUStop('Unregistered mutable buffer')
    if set(state['aux']) != set(adapter.aux_names):
        raise CPUStop('Unregistered auxiliary mutable field')
    for k, v in state['buffers'].items():
        if not isinstance(v, np.ndarray) or v.shape != tuple(adapter.buffer_shapes[k]) or not np.isfinite(v).all():
            raise CPUStop('Mutable buffer shape/finite check: '+k)
    return copy.deepcopy(state)


def _state_equal(a, b):
    np = _np()
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_state_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def run_synthetic_microbatch(adapter, draw, accumulator):
    """Only CPU fixtures; graph-free supplied numbers, no autodiff or model.

    Snapshot hooks never receive model parameters or optimizer state. On a
    failure mutable state is restored, but parameters are never rolled back;
    any early parameter change is a fatal mismatch, not a retry opportunity.
    """
    if getattr(adapter, 'synthetic_only', False) is not True:
        raise CPUStop('Real training adapter is not implemented or admitted')
    entry = None
    receipt = dict(first_buffers_committed=False, synthetic_branch_calls=0, synthetic_branches_completed=0,
                   cleanup_errors=[], real_model_calls=0, real_VJPs=0, real_updates=0)
    try:
        adapter.seed_other(draw.other_seed)
        entry = _snapshot(adapter)
        token = adapter.parameter_token()
        accumulator.begin(*draw.key, len(draw.times))
        first_state = None
        for index, noise in enumerate((draw.first, draw.second)):
            if index:
                adapter.restore_mutable(copy.deepcopy(entry))
                if not _state_equal(_snapshot(adapter), entry):
                    raise CPUStop('Second branch entry restoration mismatch')
            receipt['synthetic_branch_calls'] += 1
            gradients = adapter.evaluate(noise, draw.times)
            receipt['synthetic_branches_completed'] += 1
            if adapter.parameter_token() != token:
                raise CPUStop('Parameters changed before paired gradients completed')
            accumulator.add_branch(index, gradients)
            del gradients
            current = _snapshot(adapter)
            if any(current['buffers'][k].dtype != entry['buffers'][k].dtype for k in entry['buffers']):
                raise CPUStop('Mutable buffer dtype changed')
            if not index:
                first_state = current
        # Aux graph/options belong to the microbatch entry, not a retained graph.
        first_state['aux'] = entry['aux']
        adapter.restore_mutable(first_state)
        if not _state_equal(_snapshot(adapter), first_state):
            raise CPUStop('First branch mutable-state commit mismatch')
        if adapter.parameter_token() != token:
            raise CPUStop('Mutable-state commit changed parameters')
        receipt['first_buffers_committed'] = True
        return receipt
    except BaseException:
        accumulator.abort()
        if entry is not None:
            try:
                adapter.restore_mutable(entry)
                if not _state_equal(_snapshot(adapter), entry):
                    raise CPUStop('Failed-pair mutable-state restoration mismatch')
            except BaseException as cleanup:
                receipt['cleanup_errors'].append(type(cleanup).__name__+': '+str(cleanup))
        raise
    finally:
        adapter.last_receipt = receipt


def static_lifecycle(coordinates, largest_parameter_numel, checkpoint_bytes):
    """Accounting only: no arrays/weights/device query or memory reservation."""
    if min(coordinates, largest_parameter_numel, checkpoint_bytes) <= 0:
        raise ValueError('Positive bound metadata required')
    p = coordinates*4
    return dict(parameter_FP32_bytes=p, Adam_moments_FP32_bytes=2*p,
        accumulator_FP32_bytes=p, one_returned_gradient_FP32_bytes=p,
        known_training_tensor_floor_bytes=5*p,
        gradient_add_scratch_bytes=CHUNK*4, reference_norm_scratch_bytes=CHUNK*8,
        largest_parameter_FP32_bytes=largest_parameter_numel*4,
        checkpoint_file_bytes=checkpoint_bytes, two_final_checkpoint_file_scenario_bytes=2*checkpoint_bytes,
        five_clean_epochs_two_arms_file_scenario_bytes=10*checkpoint_bytes,
        no_second_graph_retention=True, no_per_step_gradient_vector_files=True,
        unresolved=['activation_and_backward_workspace_at_batch128', 'Adam_step_temporary_policy',
                    'actual_buffers_and_aux_snapshots', 'CPU_checkpoint_serialization_overlap',
                    'LMDB_and_host_staging_residency', 'generated_capture_and_score_output_bytes'],
        certified_upper_bound=False, runtime_caps=None, execution_enabled=False,
        training_authorized=False)
