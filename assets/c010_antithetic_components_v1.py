"""Private fixed-bridge and streamed-readout components, without a launcher.

Importing this module does not import torch/numpy or open research payloads.
Tensor operations are supplied by the caller; numpy is loaded only for binary
gradient IO/reduction. No parameter update or model-observation entry exists.
"""
import ast
from contextlib import ExitStack, closing, contextmanager
import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import types


LABELS = tuple(f'z{i}_{sign}' for i in range(1, 5) for sign in ('plus', 'minus'))
MEANS = ('A1', 'A2', 'A3', 'A4', 'I1', 'I2')
_MISSING = object()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()


def _np():
    import numpy
    return numpy


class FixedBridgeInputs:
    """Single-use, caller-owned tensor tape. It never draws random numbers."""
    def __init__(self, noise, times, tensor_ops, *, expected_shape):
        self.ops = tensor_ops
        self.shape = tuple(expected_shape)
        if len(self.shape) != 3 or min(self.shape) <= 0:
            raise ValueError('Exact positive batch/time/channel shape required')
        if tuple(noise.shape) != self.shape or tuple(times.shape) != (self.shape[0],):
            raise ValueError('Fixed bridge shape mismatch')
        if noise.dtype != tensor_ops.float32 or times.dtype != tensor_ops.float32:
            raise ValueError('Original FP32 bridge only')
        if noise.device != times.device or noise.requires_grad or times.requires_grad:
            raise ValueError('Detached inputs on one device required')
        if not bool(tensor_ops.isfinite(noise).all()) or not bool(tensor_ops.isfinite(times).all()):
            raise ValueError('Nonfinite bridge input')
        if not bool(((times >= 0) & (times < 1)).all()):
            raise ValueError('Training flow times must be in [0,1)')
        self.noise = noise.detach().clone()
        self.times = times.detach().clone()
        self.noise_calls = self.time_calls = 0

    def _check(self, x0):
        if tuple(x0.shape) != self.shape or x0.dtype != self.noise.dtype or x0.device != self.noise.device:
            raise ValueError('Actual bridge shape/dtype/device differs from fixed tape')

    def take_noise(self, x0):
        self._check(x0)
        if self.noise_calls or self.time_calls:
            raise RuntimeError('Fixed noise can be consumed exactly once before time')
        self.noise_calls += 1
        return self.noise.clone()

    def take_time(self, x0):
        self._check(x0)
        if self.noise_calls != 1 or self.time_calls:
            raise RuntimeError('Fixed time must follow the one noise read')
        self.time_calls += 1
        return self.times.clone()

    def verify_complete(self):
        if (self.noise_calls, self.time_calls) != (1, 1):
            raise RuntimeError('Incomplete fixed-bridge consumption')


def compile_fixed_training_loss(source_text, expected_sha256, namespace, tape):
    """Compile one private method after replacing exactly two known draw sites."""
    if hashlib.sha256(source_text.encode('utf-8')).hexdigest() != expected_sha256:
        raise ValueError('Bound FlowMatching source mismatch')
    tree = ast.parse(source_text)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlowMatching']
    if len(classes) != 1:
        raise ValueError('Unique original FlowMatching class required')
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == 'training_losses']
    if len(methods) != 1 or methods[0].decorator_list:
        raise ValueError('Unique undecorated training_losses required')
    original = methods[0]
    fn = copy.deepcopy(original)
    provider = '__c010_private_fixed_bridge_inputs'
    if provider in namespace or any(isinstance(n, ast.Name) and n.id == provider for n in ast.walk(fn)):
        raise ValueError('Private provider name collision')
    expected = {
        'x1': ast.parse('torch.randn_like(x0)', mode='eval').body,
        't_continuous': ast.parse('torch.rand(batch_size, device=x0.device)', mode='eval').body,
    }
    saved = []
    for target, rhs in expected.items():
        nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and
                 any(isinstance(t, ast.Name) and t.id == target for t in n.targets)]
        if len(nodes) != 1 or ast.dump(nodes[0].value) != ast.dump(rhs):
            raise ValueError('Original bridge draw site changed: ' + target)
        node = nodes[0]
        saved.append((node, copy.deepcopy(node.value)))
        method = 'take_noise' if target == 'x1' else 'take_time'
        node.value = ast.copy_location(ast.Call(
            func=ast.Attribute(value=ast.Name(id=provider, ctx=ast.Load()), attr=method, ctx=ast.Load()),
            args=[ast.Name(id='x0', ctx=ast.Load())], keywords=[]), node.value)
    changed_dump = ast.dump(fn)
    for node, rhs in saved:
        node.value = rhs
    if ast.dump(fn) != ast.dump(original):
        raise AssertionError('Unexpected numerical AST change')
    # Reapply the two replacements after the complete outside-site comparison.
    for (node, _), method in zip(saved, ('take_noise', 'take_time')):
        node.value = ast.copy_location(ast.Call(
            func=ast.Attribute(value=ast.Name(id=provider, ctx=ast.Load()), attr=method, ctx=ast.Load()),
            args=[ast.Name(id='x0', ctx=ast.Load())], keywords=[]), node.value)
    if ast.dump(fn) != changed_dump:
        raise AssertionError('Injection AST is not reproducible')
    private = dict(namespace)
    private[provider] = tape
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(module, '<c010-private-fixed-bridge>', 'exec'), private)
    func = private['training_losses']
    func.__c010_fixed_bridge__ = True
    return func


@contextmanager
def installed_fixed_training_loss(instance, source_text, expected_sha256, namespace, tape):
    if getattr(instance.training_losses, '__c010_fixed_bridge__', False):
        raise RuntimeError('Nested bridge injection is forbidden')
    original_slot = vars(instance).get('training_losses', _MISSING)
    fn = compile_fixed_training_loss(source_text, expected_sha256, namespace, tape)
    instance.training_losses = types.MethodType(fn, instance)
    try:
        yield tape
        tape.verify_complete()
    finally:
        if original_slot is _MISSING:
            vars(instance).pop('training_losses', None)
        else:
            instance.training_losses = original_slot


class PlainOptionState:
    """Restore owned plain containers in place, preserving their alias graph."""
    def __init__(self, namespaces, *, immutable_types=()):
        self.nodes = []
        self.seen = set()
        self.immutable_types = tuple(immutable_types)
        for namespace in namespaces:
            self._visit(vars(namespace))

    def _visit(self, value):
        if value is None or type(value) in (bool, int, float, str, bytes):
            return
        if self.immutable_types and isinstance(value, self.immutable_types):
            return
        if type(value) not in (dict, list, tuple):
            raise TypeError('Nonplain option value needs explicit immutable policy: ' + type(value).__name__)
        if id(value) in self.seen:
            return
        self.seen.add(id(value))
        if type(value) is dict:
            entries = list(value.items())
            self.nodes.append((value, entries))
            for key, child in entries:
                self._visit(key)
                self._visit(child)
        elif type(value) is list:
            self.nodes.append((value, list(value)))
            for child in value:
                self._visit(child)
        else:
            for child in value:
                self._visit(child)

    def restore(self):
        for node, entries in self.nodes:
            if type(node) is dict:
                node.clear()
                node.update(entries)
            else:
                node[:] = entries
        for node, entries in self.nodes:
            if type(node) is dict:
                if len(node) != len(entries) or any(key not in node or node[key] is not value for key, value in entries):
                    raise RuntimeError('Option dictionary restoration failed')
            elif len(node) != len(entries) or any(a is not b for a, b in zip(node, entries)):
                raise RuntimeError('Option list restoration failed')


class BranchCleanupError(RuntimeError):
    pass


class BranchTransaction:
    """Compose new options/RNG/graph cleanup with a supplied buffer guard.

Does not itself authenticate model state or restore tensor contents. That is
the supplied guard/input observer's role. Primary exceptions are preserved.
"""
    def __init__(self, *, option_bindings, graph_owner, capture_rng, restore_rng,
                 branch_rng, guard_factory, immutable_option_types=(), rng_digest=None):
        self.bindings = [(owner, name, getattr(owner, name)) for owner, name in option_bindings]
        namespaces = list({id(v): v for _, _, v in self.bindings}.values())
        self.options = PlainOptionState(namespaces, immutable_types=immutable_option_types)
        self.graph_owner = graph_owner
        self.graph_slots = dict(vars(graph_owner))
        self.capture_rng, self.restore_rng = capture_rng, restore_rng
        self.branch_rng, self.guard_factory = branch_rng, guard_factory
        self.rng_digest = rng_digest
        self.guard = None
        self.entry_rng = None
        self.closed = False
        self.entered = False
        self.receipt = dict(cleanup_errors=[], buffer_guard=None, options_restored=False,
                            graph_references_restored=False, RNG_restored=False,
                            tensor_content_rollback_claimed=False)

    def __enter__(self):
        if self.entered:
            raise RuntimeError('Branch transaction is single-use')
        self.entered = True
        self.entry_rng = self.capture_rng()
        try:
            self.guard = self.guard_factory()
            self.restore_rng(self.branch_rng)
            if self.rng_digest:
                self.receipt['branch_start_rng'] = self.rng_digest(self.capture_rng())
            return self
        except BaseException:
            self._finish()
            raise

    def _finish(self):
        if self.closed:
            return
        self.closed = True
        def attempt(label, action):
            try:
                return action()
            except BaseException as exc:
                self.receipt['cleanup_errors'].append(dict(stage=label, type=type(exc).__name__, message=str(exc)))
                return None
        if self.rng_digest:
            attempt('body_rng_digest', lambda: self.receipt.update(body_end_rng=self.rng_digest(self.capture_rng())))
        if self.guard is not None:
            result = attempt('buffer_guard', self.guard.finish)
            self.receipt['buffer_guard'] = result if result is not None else getattr(self.guard, 'receipt', None)
        def restore_options():
            self.options.restore()
            for owner, name, namespace in self.bindings:
                setattr(owner, name, namespace)
            self.receipt['options_restored'] = all(getattr(o, n) is v for o, n, v in self.bindings)
        attempt('options', restore_options)
        def restore_graph():
            vars(self.graph_owner).clear()
            vars(self.graph_owner).update(self.graph_slots)
            self.receipt['graph_references_restored'] = (
                vars(self.graph_owner).keys() == self.graph_slots.keys() and
                all(vars(self.graph_owner)[k] is v for k, v in self.graph_slots.items()))
        attempt('graph_references', restore_graph)
        if self.entry_rng is not None:
            def restore_entry_rng():
                self.restore_rng(self.entry_rng)
                if self.rng_digest and self.rng_digest(self.capture_rng()) != self.rng_digest(self.entry_rng):
                    raise RuntimeError('Entry RNG did not restore')
                self.receipt['RNG_restored'] = True
            attempt('RNG', restore_entry_rng)

    def __exit__(self, exc_type, exc, tb):
        self._finish()
        if exc_type is None and self.receipt['cleanup_errors']:
            raise BranchCleanupError(str(self.receipt['cleanup_errors']))
        return False


def _layout(parameters):
    result, offset, names = [], 0, set()
    for name, shape in parameters:
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('Unique parameter names required')
        shape = tuple(shape)
        if any(type(d) is not int or d < 0 for d in shape):
            raise ValueError('Invalid parameter shape')
        size = math.prod(shape)
        result.append(dict(name=name, shape=list(shape), offset=offset, numel=size))
        offset += size
        names.add(name)
    if not result or offset <= 0:
        raise ValueError('Nonempty parameter layout required')
    return result, offset


class GradientStoreWriter:
    """Exclusive flat FP32 files. A missing completion index means partial."""
    def __init__(self, root, parameters, *, max_vector_bytes, max_total_bytes, block_coordinates=262144):
        self.layout, self.size = _layout(parameters)
        if type(block_coordinates) is not int or not 0 < block_coordinates <= 262144:
            raise ValueError('Bounded positive chunk size required')
        if self.size * 4 > max_vector_bytes or max_total_bytes < self.size * 4:
            raise ValueError('Gradient layout exceeds quota')
        self.root = Path(root).resolve()
        self.root.mkdir(exist_ok=False)
        self.block = block_coordinates
        self.max_total = int(max_total_bytes)
        self.written = 0
        self.active = None
        self.layout_digest = _digest(self.layout)
        self._json('layout.json', dict(schema='c010_gradient_layout_v1', parameters=self.layout,
            coordinates=self.size, dtype='<f4', layout_digest=self.layout_digest))

    def _bytes(self, stream, value):
        if self.written + len(value) > self.max_total:
            raise ValueError('Total gradient-store quota exceeded')
        count = stream.write(value)
        if count != len(value):
            raise OSError('Short gradient-store write')
        self.written += count

    def _json(self, name, value):
        raw = (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
        if len(raw) > 1 << 20:
            raise ValueError('Metadata file too large')
        with (self.root / name).open('xb') as f:
            self._bytes(f, raw)

    def write(self, label, gradients):
        if label not in LABELS:
            raise ValueError('Fixed branch label required')
        np = _np()
        it = iter(gradients)
        active, digest = [], hashlib.sha256()
        target = self.root / (label + '.fp32.bin')
        with target.open('xb') as f:
            for i, entry in enumerate(self.layout):
                try:
                    value = next(it)
                except StopIteration as exc:
                    raise ValueError('Missing gradient parameter') from exc
                present = value is not None
                active.append(present)
                if self.active is not None and present != self.active[i]:
                    raise ValueError('Branch None-gradient pattern differs')
                if present:
                    if not isinstance(value, np.ndarray) or value.dtype.str != '<f4' or tuple(value.shape) != tuple(entry['shape']) or not value.flags.c_contiguous:
                        raise ValueError('Exact contiguous FP32 gradient shape required')
                    flat = value.reshape(-1)
                for start in range(0, entry['numel'], self.block):
                    count = min(self.block, entry['numel'] - start)
                    if present:
                        chunk = flat[start:start+count]
                        if not np.isfinite(chunk).all():
                            raise ValueError('Nonfinite gradient')
                        raw = chunk.tobytes()
                    else:
                        raw = bytes(count * 4)
                    self._bytes(f, raw)
                    digest.update(raw)
            if next(it, _MISSING) is not _MISSING:
                raise ValueError('Unexpected extra gradient parameter')
            if not any(active):
                raise ValueError('No active gradient parameters')
            f.flush()
        if target.stat().st_size != self.size * 4:
            raise ValueError('Gradient file size mismatch')
        self._json(label + '.json', dict(schema='c010_gradient_vector_v1', label=label,
            layout_digest=self.layout_digest, active=active, bytes=self.size*4,
            sha256=digest.hexdigest(), complete=True))
        if self.active is None:
            self.active = active


def _read_json(path):
    if path.stat().st_size > 1 << 20:
        raise ValueError('Unbounded gradient metadata')
    return json.loads(path.read_text(encoding='utf-8'))


def _store_metadata(root, expected_layout_digest):
    root = Path(root).resolve()
    meta = _read_json(root/'layout.json')
    if meta.get('schema') != 'c010_gradient_layout_v1' or meta.get('dtype') != '<f4':
        raise ValueError('Gradient layout schema mismatch')
    layout, size = _layout((p['name'], p['shape']) for p in meta['parameters'])
    if layout != meta['parameters'] or size != meta['coordinates'] or _digest(layout) != expected_layout_digest or meta['layout_digest'] != expected_layout_digest:
        raise ValueError('Gradient layout binding mismatch')
    vectors = [_read_json(root/(label+'.json')) for label in LABELS]
    for label, vector in zip(LABELS, vectors):
        if (vector.get('schema') != 'c010_gradient_vector_v1' or vector.get('label') != label or
            vector.get('layout_digest') != expected_layout_digest or vector.get('complete') is not True or
            vector.get('bytes') != size*4 or len(vector.get('active', [])) != len(layout) or
            any(type(v) is not bool for v in vector['active'])):
            raise ValueError('Incomplete or mismatched gradient branch')
        if (root/(label+'.fp32.bin')).stat().st_size != size*4:
            raise ValueError('Truncated or extended gradient file')
    active = vectors[0]['active']
    if not any(active) or any(v['active'] != active for v in vectors):
        raise ValueError('Branch None-gradient patterns differ')
    return root, layout, vectors, active


def _scan(root, layout, vectors, active, block):
    np = _np()
    with ExitStack() as stack:
        streams = [stack.enter_context((root/(label+'.fp32.bin')).open('rb', buffering=0)) for label in LABELS]
        hashes = [hashlib.sha256() for _ in streams]
        for entry, present in zip(layout, active):
            for start in range(0, entry['numel'], block):
                count = min(block, entry['numel'] - start)
                values = []
                for stream, sha in zip(streams, hashes):
                    raw = stream.read(count*4)
                    if len(raw) != count*4:
                        raise ValueError('Short gradient read')
                    sha.update(raw)
                    array = np.frombuffer(raw, dtype='<f4')
                    if not np.isfinite(array).all() or (not present and np.any(array != 0)):
                        raise ValueError('Nonfinite gradient or nonzero inactive slot')
                    values.append(array.astype(np.float64))
                yield entry, present, start, count, values
        for stream, sha, vector in zip(streams, hashes, vectors):
            if stream.read(1) or sha.hexdigest() != vector['sha256']:
                raise ValueError('Gradient content binding mismatch')


class _Sum:
    def __init__(self):
        self.total = self.correction = 0.0

    def add(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('Nonfinite readout')
        adjusted = value - self.correction
        total = self.total + adjusted
        self.correction = (total - self.total) - adjusted
        self.total = total


def _sq(value):
    return float(_np().dot(value, value))


def _means(values):
    return [(values[2*k]+values[2*k+1])/2 for k in range(4)] + [
        (values[0]+values[2])/2, (values[4]+values[6])/2]


@dataclass(frozen=True)
class AdamReadout:
    learning_rate: float
    beta1: float
    beta2: float
    eps: float
    source_step: int
    clip_max_norm: float = .5
    clip_epsilon: float = 1e-6
    weight_decay: float = 0.
    foreach: bool = False
    amsgrad: bool = False
    maximize: bool = False

    def validate(self):
        values = (self.learning_rate, self.beta1, self.beta2, self.eps, self.clip_max_norm, self.clip_epsilon)
        if (not all(math.isfinite(v) for v in values) or self.learning_rate <= 0 or self.eps <= 0 or
            not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1 or
            type(self.source_step) is not int or self.source_step < 0 or
            self.clip_max_norm <= 0 or self.clip_epsilon <= 0 or self.weight_decay != 0 or
            self.foreach is not False or self.amsgrad is not False or self.maximize is not False):
            raise ValueError('Unsupported Adam readout configuration')


def streamed_readout(root, expected_layout_digest, moment_reader, adam, *, block_coordinates=262144):
    """Two content-verified scans, returning scalars only.

moment_reader(name,start,count) returns read-only (m,v,source_step) arrays.
Inactive parameters never call it. This is FP64 formula arithmetic, not an
optimizer instance, CUDA replay, update proposal export or quality decision.
"""
    np = _np()
    adam.validate()
    if type(block_coordinates) is not int or not 0 < block_coordinates <= 262144:
        raise ValueError('Bounded positive reduction block required')
    root, layout, vectors, active = _store_metadata(root, expected_layout_digest)
    norms = [_Sum() for _ in MEANS]
    even, odd = _Sum(), _Sum()
    with closing(_scan(root, layout, vectors, active, block_coordinates)) as chunks:
        for entry, present, start, count, values in chunks:
            estimates = _means(values)
            mean = sum(estimates[:4])/4
            even.add(sum(_sq(a-mean) for a in estimates[:4])/3)
            odd.add(sum(_sq((values[2*k]-values[2*k+1])/2) for k in range(4))/4)
            for total, estimate in zip(norms, estimates):
                total.add(_sq(estimate))
    scales = [min(1., adam.clip_max_norm/(math.sqrt(n.total)+adam.clip_epsilon)) for n in norms]
    direction_norms = [_Sum() for _ in MEANS]
    candidate_variance, control_variance = _Sum(), _Sum()
    c1, c2 = 1-adam.beta1**(adam.source_step+1), 1-adam.beta2**(adam.source_step+1)
    moment_calls = 0
    with closing(_scan(root, layout, vectors, active, block_coordinates)) as chunks:
        for entry, present, start, count, values in chunks:
            if not present:
                continue
            m, v, step = moment_reader(entry['name'], start, count)
            m, v = np.asarray(m, dtype=np.float64), np.asarray(v, dtype=np.float64)
            if (m.shape != (count,) or v.shape != (count,) or not np.isfinite(m).all() or
                not np.isfinite(v).all() or np.any(v < 0) or step != adam.source_step):
                raise ValueError('Original Adam moment block mismatch')
            moment_calls += 1
            directions = []
            for gradient, scale in zip(_means(values), scales):
                g = gradient * scale
                first = adam.beta1*m + (1-adam.beta1)*g
                second = adam.beta2*v + (1-adam.beta2)*g*g
                u = -adam.learning_rate*(first/c1)/(np.sqrt(second/c2)+adam.eps)
                if not np.isfinite(u).all():
                    raise ValueError('Nonfinite Adam formula direction')
                directions.append(u)
            center = sum(directions[:4])/4
            candidate_variance.add(sum(_sq(u-center) for u in directions[:4])/3)
            control_variance.add(_sq(directions[4]-directions[5])/2)
            for total, value in zip(direction_norms, directions):
                total.add(_sq(value))
    raw_independent = (even.total+odd.total)/2
    return dict(schema='c010_antithetic_streamed_readout_v1',
        layout_digest=expected_layout_digest, coordinates=sum(p['numel'] for p in layout),
        active_parameters=sum(active), None_parameter_names=[p['name'] for p, flag in zip(layout, active) if not flag],
        raw=dict(V_even_sample=even.total, V_odd_sample=odd.total,
            independent_two_draw_variance_estimate=raw_independent,
            antithetic_over_independent=None if raw_independent == 0 else even.total/raw_independent),
        averaged_gradient_L2={name:math.sqrt(v.total) for name, v in zip(MEANS, norms)},
        clipping_scales=dict(zip(MEANS, scales)),
        Adam_formula=dict(candidate_sample_trace_variance=candidate_variance.total,
            independent_control_sample_trace_variance=control_variance.total,
            candidate_over_control=None if control_variance.total == 0 else candidate_variance.total/control_variance.total,
            L2={name:math.sqrt(v.total) for name, v in zip(MEANS, direction_norms)},
            source_step_unchanged=adam.source_step, mathematical_bias_correction_step=adam.source_step+1,
            moment_blocks_read=moment_calls, precision='FP64 on stored FP32 inputs; no CUDA replay'),
        verified_gradient_content_passes=2, maximum_chunk_coordinates=block_coordinates,
        optimizer_updates=0, direction_vectors_exported=False,
        independent_population_evidence=False, quality_admission=False)


def run_real_observation(*args, **kwargs):
    raise RuntimeError('Components only: no research model, VJP, owner or activation entry is implemented')
