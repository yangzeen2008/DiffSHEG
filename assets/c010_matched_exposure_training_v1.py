"""Matched-exposure data/short-training adapter; no activation on import.

Legacy I/AT are process/output slots ONLY. Both scientific arms use the exact
independent-double-noise I estimator. Neural methods are reused, not redefined.
This file issues no process, execution contract, or admission on its own.
"""
import ast
from contextlib import contextmanager
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import types

from assets.c010_antithetic_learning_backend_v1 import Budget, Limits, require
from assets import c010_antithetic_full_training_services_v1 as T
from assets.c010_antithetic_probe_services_v1 import ProbeServices, ProbeIO, canonical_sha
from assets.c010_antithetic_probe_identity_v2 import BoundIdentity
from utils import c010_antithetic_learning_cpu_v1 as S

SLOTS = {'I': 'Expose88', 'AT': 'Expose99'}
INDICES = {'I': [0, 1, 2, 3], 'AT': [1000, 1001, 1002, 1003]}
SEEDS = dict(first_endpoint=2026110811, independent_second_endpoint=2026110812,
             flow_time=2026110813, other_randomness=2026110814)
SHORT_LIMITS = dict(total_seconds=7200, setup_seconds=300, arm_seconds=900,
    evaluation_seconds=4200, cleanup_seconds=300, host_rss_bytes=16 << 30,
    cuda_allocated_bytes=10 << 30, cuda_reserved_bytes=11 << 30,
    output_bytes=32 << 30, checkpoint_bytes=3 << 30)
PER_ARM = dict(root_calls=120, VJPs=120, updates=30, epoch_checkpoints=1)


def short_plan():
    return S.BatchPlan(samples=7680, batch_size=128, accumulation=2, epochs=(10,))


def clone(fn, **changes):
    value = types.FunctionType(fn.__code__, dict(fn.__globals__, **changes),
                               fn.__name__, fn.__defaults__, fn.__closure__)
    value.__kwdefaults__ = copy.copy(fn.__kwdefaults__)
    return value


class IndependentSchedule(S.PairSchedule):
    # The original next() and FP32 PCG64 operations are inherited verbatim.
    __init__ = clone(S.PairSchedule.__init__, SEEDS=SEEDS)


def schedule_for_both_slots(arm, plan):
    require(arm in SLOTS and plan == short_plan(), 'Exact independent-I short plan')
    return IndependentSchedule('I', plan)


def row_address(position):
    require(type(position) is int and 0 <= position < 7680, 'Logical presentation index')
    micro, slot = divmod(position, 128)
    return ('exposure', slot % 4) if slot < 16 else ('background', micro * 112 + slot - 16)


class MixedDataset:
    """Four owned windows plus unchanged original Dataset background items.

    No val Dataset is constructed. The original bounded train mapping stays
    owned by this wrapper and is closed by the original cold-factory finally.
    """
    def __init__(self, original, bank, background, torch_module):
        require(len(original) == 38468 and len(background) == 6720
                and len(set(background)) == 6720
                and all(type(i) is int and 0 <= i < 38468 for i in background),
                'One unmodified epoch10 background prefix')
        self.original, self.bank, self.background, self.torch = original, bank, tuple(background), torch_module
        self.exposure_reads = [0] * 4
        self.background_reads = self.total_reads = 0

    def __len__(self):
        return 7680

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __getitem__(self, position):
        kind, index = row_address(position)
        self.total_reads += 1
        if kind == 'background':
            self.background_reads += 1
            return self.original[self.background[index]]
        self.exposure_reads[index] += 1
        b, tensor = self.bank, self.torch.from_numpy
        # Recovery compared this normalized motion to the original Dataset.
        # No denormalization/re-normalization or dtype promotion is inserted.
        return dict(pose_axis_angle=tensor(b['motion'][index, :, :141].copy()),
                    facial=tensor(b['motion'][index, :, 141:].copy()),
                    aud_feat=tensor(b['aud_feat'][index].copy()),
                    pretrain_aud_feat=tensor(b['pretrain_aud_feat'][index].copy()),
                    id=tensor(b['id'][index].copy()), sem=tensor(b['sem'][index].copy()))

    def verify_complete(self):
        require(self.total_reads == 7680 and self.exposure_reads == [240] * 4
                and self.background_reads == 6720, 'Exact frozen exposure/background dose')
        return dict(row_presentations=self.total_reads, exposure_per_window=self.exposure_reads,
                    background_presentations=self.background_reads, unique_exposure_union_frames=64)


def attach_mixed_dataset(backend, services, arm):
    np, torch = backend.np, backend.torch
    expected = services.definition['exposure_bank']
    require(expected['scientific_arm'] == SLOTS[arm]
            and expected['allowed_training_role_only'] == SLOTS[arm], 'One role-specific bank')
    binding = expected['binding']; p = Path(binding['path']).resolve()
    require(p in services.io.read_files and p.stat().st_size == binding['bytes'], 'Exact declared bank input')
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    require(h == binding['sha256'], 'Actual four-window bank SHA')
    from assets.c010_matched_exposure_materials_v1 import array_hash
    with np.load(p, allow_pickle=False) as z:
        require(set(z.files) == set(expected['identity']['array_hashes']), 'No extra bank members')
        bank = {key: z[key].copy() for key in z.files}
    for key, value in bank.items():
        require(list(value.shape) == expected['identity']['shapes'][key]
                and value.dtype.str == expected['identity']['dtypes'][key]
                and array_hash(value) == expected['identity']['array_hashes'][key], 'Bank array identity: ' + key)
    require(bank['indices'].tolist() == INDICES[arm] and np.array_equal(bank['id'], np.zeros((4, 1), np.int32)),
            'Only the authorized four windows and original person0')
    original = backend.dataset
    require(np.array_equal(bank['aa_mean'], np.asarray(original.mean_pose_axis_angle, dtype=np.float32))
            and np.array_equal(bank['aa_std'], np.asarray(np.maximum(original.std_pose_axis_angle, .01), dtype=np.float32))
            and np.array_equal(bank['face_mean'], np.asarray(original.mean_facial, dtype=np.float32))
            and np.array_equal(bank['face_std'], np.asarray(original.std_facial, dtype=np.float32)),
            'Same effective original axis/face statistics; never recompute')
    background_np = torch.randperm(38468, generator=torch.Generator(device='cpu').manual_seed(620935)).numpy()[:6720]
    background = background_np.tolist()
    backend.dataset = MixedDataset(original, bank, background, torch)
    return dict(scientific_arm=SLOTS[arm], legacy_process_slot=arm, estimator='independent_double_noise_I',
                bank_binding=binding, conditions_sha256=expected['identity']['conditions_sha256'],
                background_indices_sha256=hashlib.sha256(background_np.tobytes()).hexdigest(),
                background_seed=620935, background_size=6720, independent_stream_seeds=SEEDS,
                bank_array_identity_verified=True, original_parent_restored_before_mixed_provider=True)


def cold_factory_type():
    from assets import c010_antithetic_pair_cold_v1 as C
    from assets.c010_antithetic_full_pair_once_lan_v4 import platform_cold_type
    tree = ast.parse(Path(C.__file__).read_text('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ColdArmFactory')
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_open_body'))
    original = copy.deepcopy(method)
    method.decorator_list = []
    edits = []
    for node in ast.walk(method):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == 'text':
                require(ast.dump(node.value) == ast.dump(ast.parse("{n:p.read_text(encoding='utf-8') for n,p in paths.items()}", mode='eval').body), 'Original source-read seam')
                node.value = ast.parse("{n:p.read_bytes().decode('utf-8') for n,p in paths.items()}", mode='eval').body
                edits.append('byte_preserving_source_read')
            elif name == 'orders_np':
                node.value = ast.parse('[np.arange(7680,dtype=np.int64)]', mode='eval').body
                edits.append('logical_short_order')
            elif name == 'anchor':
                for child in ast.walk(node.value):
                    if isinstance(child, ast.Constant) and type(child.value) is int and child.value in (2026110711, 2026110713, 2026110714):
                        child.value += 100
                edits.append('fresh_stream_metadata')
    order_assign = next(n for n in ast.walk(method) if isinstance(n, ast.Assign)
                        and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'orders_np')
    # Insert only the input-provider replacement, after independently validated restore/runtime.
    for node in ast.walk(method):
        if isinstance(node, ast.Try) and order_assign in node.body:
            at = node.body.index(order_assign)
            node.body.insert(at, ast.parse('exposure_receipt=attach_mixed_dataset(b,services,arm)').body[0])
            anchor = next(n for n in node.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'anchor')
            node.body.insert(node.body.index(anchor) + 1, ast.parse('anchor["matched_exposure"]=exposure_receipt').body[0])
    require(edits == ['byte_preserving_source_read', 'logical_short_order', 'fresh_stream_metadata'], 'Only declared cold-factory metadata/data seams')
    def masked(body):
        body = copy.deepcopy(body); body.decorator_list = []
        class Mask(ast.NodeTransformer):
            def visit_Assign(self, node):
                if len(node.targets) == 1:
                    target = ast.unparse(node.targets[0])
                    if target == 'exposure_receipt' or target == "anchor['matched_exposure']":
                        return None
                    if target in ('text', 'orders_np'):
                        node.value = ast.Constant('DECLARED_' + target)
                return self.generic_visit(node)
            def visit_Constant(self, node):
                if type(node.value) is int and node.value in (2026110711,2026110713,2026110714,2026110811,2026110813,2026110814):
                    node.value = 'DECLARED_STREAM_' + str(node.value % 10)
                return node
        return ast.dump(Mask().visit(body), include_attributes=False)
    require(masked(original) == masked(method), 'All cold operations outside declared input/metadata/source-read seams unchanged')
    ns = dict(vars(C), compile_private_cold_type=platform_cold_type, attach_mixed_dataset=attach_mixed_dataset)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<matched-exposure-cold>', 'exec'), ns)
    return type('MatchedExposureColdFactory', (C.ColdArmFactory,), {'_open_body': contextmanager(ns['_open_body'])})


def short_API_type():
    tree = ast.parse(Path(T.__file__).read_text('utf-8'))
    cls = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FullTrainingAPIs'))
    original = copy.deepcopy(cls)
    mapping = {3010: 120, 755: 30, 1505: 60, 5: 1, 14: 10}
    count = 0
    for node in ast.walk(cls):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value in mapping:
            node.value = mapping[node.value]; count += 1
    masked = copy.deepcopy(cls)
    for before, after in zip(ast.walk(original), ast.walk(masked)):
        if isinstance(before, ast.Constant) and type(before.value) is int and before.value in mapping:
            after.value = before.value
    require(ast.dump(original) == ast.dump(masked) and count > 0, 'Only original API quota constants changed')
    ns = dict(vars(T), BatchPlan=short_plan)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), '<matched-exposure-short-API>', 'exec'), ns)
    return ns['FullTrainingAPIs']


class MatchedTrainingLease:
    def __init__(self, grant, contract, *, identity=None, clock=None):
        import time
        self.grant, self.contract = copy.deepcopy(grant), copy.deepcopy(contract)
        self.identity = BoundIdentity(grant) if identity is None else identity
        self.clock = time.monotonic if clock is None else clock

    def check(self, action):
        g, c = self.grant, self.contract
        require(g['schema'] == 'c010_matched_exposure_training_grant_v1'
                and c['schema'] == 'c010_matched_exposure_training_contract_v1'
                and g['contract_sha256'] == canonical_sha(c) and g['nonce'] == c['nonce'], 'New independent current training contract')
        arm = c['stage'].removeprefix('TRAIN_')
        require(arm in SLOTS and g['stage'] == c['stage'] and c['scientific_arm'] == SLOTS[arm]
                and g['scope'] == 'ONE_FIXED_MATCHED_EXPOSURE_30_UPDATE_ARM', 'Exact one scientific arm')
        require(c['training_authorized'] is True and c['generation_authorized'] is False
                and c['scoring_authorized'] is False and c['formal_start_authorized'] is True,
                'Training only standing-authorized bounded scientific scope')
        require(c['limits'] == SHORT_LIMITS and c['per_arm'] == PER_ARM and c['epochs'] == [10]
                and c['estimator'] == 'independent_double_noise_I' and c['stream_seeds'] == SEEDS,
                'Exact frozen dose, original nine-term estimator and resources')
        require(c['root'] == g['root'] and c['owner'] == g['owner'], 'Exact own worker root/owner')
        observed = self.identity()
        require(observed['current'] == g['worker'] and g['owner'] in observed['ancestors'], 'Bound actual creation lineage')
        require(c['deadline'] == min(c['stage_started'] + 900, c['owner_started'] + 7200 - 300)
                and c['owner_started'] <= c['stage_started'] <= self.clock() < c['deadline'], 'Fixed issued short-stage/global clock')
        require(action in {'FILESYSTEM', 'PUBLISH', 'TELEMETRY', 'LEARNING_SCOPE', 'EPOCH_CHECKPOINT', 'COLD_RESTORE_' + arm},
                'No other bank, generation or evaluation role')
        return dict(stage=c['stage'], scientific_arm=SLOTS[arm], worker=g['worker'])


class MatchedTrainingBudget(Budget):
    def __init__(self, limits, probe, *, lease, started, clock=None):
        import time
        require(asdict(limits) == SHORT_LIMITS and started == lease.contract['owner_started'], 'Frozen independent budget')
        self.lease = lease
        lease.check('PUBLISH')
        super().__init__(limits, probe, started=started, clock=time.monotonic if clock is None else clock)
        self.stage_deadline = lease.contract['deadline']

    def stage_start(self, name, seconds):
        self.lease.check('TELEMETRY')
        require(name == self.lease.contract['stage'] and seconds == 900, 'Only issued short training stage')
        self.stage = name
        self.stage_deadline = min(self.stage_deadline, self.clock() + seconds, self.deadline - 300)
        self.check()


_probe_code = ProbeIO.authorize_open.__code__
require(_probe_code.co_consts.count('probe_roundtrip_') == 1, 'One checkpoint-prefix seam')
_short_open = types.FunctionType(_probe_code.replace(co_consts=tuple('update' if x == 'probe_roundtrip_' else x
                                 for x in _probe_code.co_consts)), ProbeIO.authorize_open.__globals__)


class MatchedTrainingIO(T.FullTrainingIO):
    def authorize_open(self, path, mode='r', flags=0):
        p = self._path(path)
        writing = any(ch in (mode or '') for ch in 'wax+') or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and set(p.suffixes) & (self.research_suffixes | {'.lmdb'}):
            arm = self.lease.contract['stage'].removeprefix('TRAIN_')
            target = self.root/'evidence/learning'/arm/'update0030.tar'
            if p not in {target, Path(str(target) + '.partial')}:
                self._deny('Only the exact fixed update0030 snapshot and partial')
        return _short_open(self, p, mode, flags)


class MatchedTrainingServices(ProbeServices):
    _initialize_core = clone(ProbeServices._initialize_owned, ProbeIO=MatchedTrainingIO)

    def _initialize_owned(self, lease, definition, *, probe, budget, output):
        require(isinstance(budget, MatchedTrainingBudget) and budget.lease is lease
                and definition['limits'] == SHORT_LIMITS, 'Issued independent short scope')
        arm = lease.contract['stage'].removeprefix('TRAIN_')
        own = definition['exposure_bank']['binding']['path']
        require(definition['exposure_bank']['scientific_arm'] == SLOTS[arm]
                and own in definition['read_files'], 'Only own exact exposure bank bound')
        for p in definition['read_files']:
            require(not (Path(p).suffix == '.npz' and p != own), 'No all-dev or other-bank array input')
        return self._initialize_core(lease, definition, probe=probe, budget=budget, output=output)

    def authorize(self, role):
        arm = self.lease.contract['stage'].removeprefix('TRAIN_')
        return self.lease.check('COLD_RESTORE_' + arm if role == 'TRAIN_' + arm else role)

    def exclusive_learning_root(self, arm):
        self.lease.check('LEARNING_SCOPE')
        require(arm == self.lease.contract['stage'].removeprefix('TRAIN_'), 'Only own output')
        path = self.root/'evidence/learning'
        require(not path.exists(), 'New exclusive output, never reuse old root')
        return path

    def check(self, backend=None):
        self.lease.check('TELEMETRY')
        if backend is not None and self.guard is None:
            self.probe.attach(backend.torch, backend.device)
            self.guard = short_API_type()(backend.torch).install()
        self.budget.check()


class TrainingHostState:
    """Actual role-entry/exit witness; never certifies a past failed worker."""
    def __init__(self, services):
        import numpy as np
        import torch
        from utils.c010_auxiliary_bundle_real_backend_v1 import RealBackend
        from assets.c010_antithetic_full_pair_once_lan_v4 import flags
        require(torch.cuda.is_available(), 'Original CUDA training host')
        View = type('RNGView', (), {'_rng': RealBackend._rng, '_restore_rng': RealBackend._restore_rng,
                                   '_rng_hash': RealBackend._rng_hash})
        self.view = View(); self.view.np, self.view.torch, self.view.device = np, torch, torch.device('cuda:0')
        services.probe.attach(torch, self.view.device)
        self.flags_fn, self.before_flags = flags, flags(torch)
        self.before = self.view._rng(); self.before_digest = self.view._rng_hash()
        self.numpy_errors = np.geterr()
        services.host_restoration = dict(status='PENDING_ACTUAL_EXIT_WITNESS', RNG_restored=None, flags_restored=None)
        services.budget.check()

    def restore(self, services):
        t, np = self.view.torch, self.view.np
        self.view._restore_rng(self.before)
        f = self.before_flags
        t.set_num_threads(f['threads']); t.use_deterministic_algorithms(f['deterministic'], warn_only=f['warn'])
        t.backends.cudnn.benchmark = f['benchmark']; t.backends.cudnn.deterministic = f['cudnn']
        t.backends.cuda.matmul.allow_tf32 = f['matmul_tf32']; t.backends.cudnn.allow_tf32 = f['cudnn_tf32']
        np.seterr(**self.numpy_errors)
        after = self.view._rng_hash()
        services.host_restoration = dict(status='OBSERVED_CURRENT_TRAINING_ROLE_EXIT', RNG_restored=after == self.before_digest,
            flags_restored=self.flags_fn(t) == f, numpy_error_flags_restored=np.geterr() == self.numpy_errors,
            before_RNG_sha256=self.before_digest, after_RNG_sha256=after, flags_before=f, flags_after=self.flags_fn(t))
        require(services.host_restoration['RNG_restored'] and services.host_restoration['flags_restored']
                and services.host_restoration['numpy_error_flags_restored'], 'Actual current training RNG/flags restoration')


def checkpoint_method():
    from assets.c010_antithetic_learning_backend_v1 import TorchPairedRuntime
    # Only checkpoint output-name and semantic metadata change, never serialization content math.
    tree = ast.parse(Path(__import__('assets.c010_antithetic_learning_backend_v1', fromlist=['x']).__file__).read_text('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TorchPairedRuntime')
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'checkpoint'))
    original = copy.deepcopy(method)
    changed = 0
    for node in ast.walk(method):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'output.publish':
            require(ast.dump(node.args[0]) == ast.dump(ast.parse("arm+'/e%03d.tar'%epoch", mode='eval').body), 'Exact checkpoint naming seam')
            node.args[0] = ast.parse("arm+'/update0030.tar'", mode='eval').body; changed += 1
        if isinstance(node, ast.keyword) and node.arg == 'paired_learning_arm':
            require(ast.unparse(node.value) == 'arm', 'Legacy estimator label seam')
            node.value = ast.Constant('I'); changed += 1
    require(changed == 2, 'Only current fixed endpoint path/estimator metadata')
    masked = copy.deepcopy(method)
    for node in ast.walk(masked):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'output.publish':
            node.args[0] = ast.parse("arm+'/e%03d.tar'%epoch", mode='eval').body
        if isinstance(node, ast.keyword) and node.arg == 'paired_learning_arm':
            node.value = ast.Name(id='arm',ctx=ast.Load())
    require(ast.dump(original)==ast.dump(masked),'All original checkpoint state/RNG/Adam serialization operations unchanged')
    ns = dict(TorchPairedRuntime.checkpoint.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<matched-exposure-snapshot>', 'exec'), ns)
    return ns['checkpoint']


def train_stage(services, arm, family):
    from assets.c010_antithetic_learning_backend_v1 import DisabledLearningBackend, OwnedOutput
    from assets.c010_antithetic_full_training_port_v1 import ScopedTrainingRuntime
    checkpoint = checkpoint_method()
    loop = clone(DisabledLearningBackend._train_restored_arm, PairSchedule=schedule_for_both_slots)
    host = None
    try:
        services.lease.check('LEARNING_SCOPE')
        host = TrainingHostState(services)
        with cold_factory_type()()._open_body(services, arm) as (runtime, orders, anchor):
            runtime.checkpoint = types.MethodType(checkpoint, runtime)
            scoped = ScopedTrainingRuntime(runtime, services)
            output = OwnedOutput(services.exclusive_learning_root(arm), services.budget)
            result = loop(DisabledLearningBackend(), scoped, arm=arm, plan=short_plan(), orders=orders,
                          budget=services.budget, output=output)
            endpoint = None
            if result['status'] == 'PASS_TRAINING_ARM_ONLY_NOT_QUALITY':
                services.guard.verify_complete()
                dose = runtime.backend.dataset.verify_complete()
                require(len(result['clean_checkpoints']) == 1, 'Only fixed update0030 snapshot')
                endpoint = dict(result['clean_checkpoints'][0], source_arm=arm, scientific_arm=SLOTS[arm],
                    estimator='independent_double_noise_I', family=family, epoch=10, total_it=3070,
                    additional_updates=30, fixed_update_endpoint=30,
                    model_sha256=runtime.backend.nested_hash(runtime.trainer.encoder.state_dict()))
            else:
                dose = None
            c = result['counters']
            return dict(status=result['status'], arm=arm, scientific_arm=SLOTS[arm], estimator='independent_double_noise_I',
                family=family, worker=services.current_worker_identity, restore_anchor=anchor, endpoint=endpoint,
                restore_parent_sha256=services.backend_spec['parent']['sha256'], loaded_from='ORIGINAL_PARENT_ONLY',
                counts=dict(root_calls=c['root_calls'], VJPs=c['VJPs_completed'], updates=c['steps_completed'], Adam_step=1510+c['steps_completed']),
                native_counters=c, API_counts=services.guard.receipt(), raw_learning_result=result, dose=dose,
                possible_partial_step=c['possible_partial_step'], actual_updates_certified=None if c['possible_partial_step'] else c['steps_completed'],
                generation=0, quality_scores=0, automatic_retry=False, automatic_resume=False, queue=[])
    finally:
        try:
            services.close()
        finally:
            if host is not None:
                host.restore(services)
