"""E178 one owned, new-source cold RK4/50 cost probe; default is metadata only.

The independent loader does not call a legacy runner or its constructor. Its
front door is the current staged target/stop review, followed by a live owned
worker, current model-material hashes and device/software identity. This file
has not loaded a checkpoint or executed CUDA during CPU preparation.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import ModuleType, SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'development_sampling_source_cost_worker_v1'
PRODUCER = 'assets/probe_development_sampling_source_cost_v4.py'
PROOF_ROOT = 'logs/e180_development_sampling_metadata_integration_20261011/current_gpu_proofs'
OWNED_OUT = PROOF_ROOT + '/source_cost_owned_v1'
CAPS = dict(wall_seconds=900, field_calls=200, cuda_allocated_bytes=2 << 30,
    host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
SHAPE = (4, 34, 192)
CLIPS = ['1_wayne_0_114_114', '2_scott_0_104_104', '3_solomon_0_81_81', '4_lawrence_0_87_87']
ENCODER = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
SEED = 144123
MODEL_SOURCE_NAMES = ('models/__init__.py', 'models/transformer.py', 'models/flow_matching.py',
    'datasets/__init__.py', 'datasets/rotation_converter.py', 'utils/__init__.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py')
SPEC = dict(solver='rk4', precision='float32', batch_size=4, clips=CLIPS,
    window_index=0, source_local_window_index=10, source_start_frame15=100,
    seed=SEED, steps=50, shape=list(SHAPE), cold_first=True, prefix=None,
    gt_prefix=False, own_history=False, warmup_calls=0, expected_field_calls=200,
    optimizer_updates=0, training_authorized=False, sealed_holdout_read=False,
    postprocessing=False, automatic_retries=0, budget_extension=False)
REAL_BACKEND_IMPLEMENTED = True
REAL_GPU_EXECUTION_PERFORMED = False
TIMING_SCOPE = ('Synchronized cold sampler using precomputed Mel/HuBERT; includes first-call '
    'kernels and forward-observer overhead. Material hashes, loading, preparation, seeding, '
    'D2H, model state checks, final report publication and cleanup are outside sampling time and inside '
    'the one inclusive owned job budget. CUDA maxima include the whole fresh owned job, '
    'including loading, and are never reset. Forward-observer telemetry and same-file I/O waits '
    'during sampling are included in sampling time. One cold window is not full-chain efficiency.')


class SourceCostError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise SourceCostError(message)


def canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise SourceCostError('Finite JSON metadata required') from error


def same(left, right):
    return canonical(left) == canonical(right)


def strict_loads(raw):
    require(type(raw) is str and len(raw.encode('utf8')) <= 1 << 20, 'Bounded JSON text')
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    try:
        result = json.loads(raw, object_pairs_hook=pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(SourceCostError('Nonfinite JSON number')))
        canonical(result); return result
    except (TypeError, ValueError, RecursionError) as error:
        raise SourceCostError('Strict finite JSON required') from error


def finite(value, *, minimum=0, maximum=None):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum
        and (maximum is None or value <= maximum), 'Typed finite numeric bound')
    return value


def integer(value, *, minimum=0, maximum=None):
    require(type(value) is int and value >= minimum and (maximum is None or value <= maximum),
        'Typed integer bound')
    return value


def confined(rel, root=ROOT):
    require(type(rel) is str and rel and '\\' not in rel and ':' not in rel,
        'Relative POSIX path required')
    part = Path(rel); base = Path(root).resolve(); path = base / part
    require(not part.is_absolute() and '..' not in part.parts and part.as_posix() == rel
        and path.resolve().is_relative_to(base)
        and not any(p.is_symlink() for p in [path, *path.parents]), 'Confined regular path')
    return path


def file_binding(path, root=ROOT, check=lambda: None):
    path = Path(path); check()
    require(path.is_file() and not path.is_symlink(), 'Regular material/source file required')
    before = path.stat(); result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            check(); result.update(block)
    after = path.stat(); check()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
        'Material/source changed while hashing')
    return dict(path=path.relative_to(Path(root)).as_posix(), bytes=after.st_size, sha256=result.hexdigest())


def verify_file(binding, *, root=ROOT, check=lambda: None):
    require(type(binding) is dict and set(binding) == {'path', 'bytes', 'sha256'}, 'Exact binding')
    integer(binding['bytes'], minimum=0)
    require(type(binding['sha256']) is str and re.fullmatch('[0-9a-f]{64}', binding['sha256']), 'SHA identity')
    require(same(file_binding(confined(binding['path'], root), root, check), binding),
        'Current material/source identity differs: ' + binding['path'])


def current_permission(request=None, *, root=ROOT):
    """Call the concrete staged verifier; never accept a caller callback/capability."""
    if str(Path(root)) not in sys.path:
        sys.path.insert(0, str(Path(root)))
    from assets import development_sampling_preprobe_v4 as staged
    result = staged.verify_preprobe(request, root=Path(root))
    require(type(result) is dict and result.get('status') == 'LIMITED_COLD200_PERMISSION'
        and result.get('fixture_only') is False and result.get('execution_ready') is False
        and result.get('preprobe_metadata_passed') is True
        and result.get('cold_probe_field_calls') == 200 and type(result.get('cold_probe_field_calls')) is int,
        'Current reviewed target/owned-stop evidence required before cold200 worker')
    return result


def validate_owned_context(environment, *, output, owner_observation, worker_observation,
                           ancestors, now_monotonic, now_epoch):
    """Pure typed validation. Production observations come from live psutil processes."""
    require(type(environment) is dict and type(ancestors) is list, 'Owned context objects')
    nonce = environment.get('DIFFSHEG_OWNER_NONCE')
    require(type(nonce) is str and re.fullmatch('[0-9a-f]{32}', nonce), 'Owned nonce')
    for value in (owner_observation, worker_observation, *ancestors):
        require(type(value) is dict and set(value) == {'pid', 'create_time'}, 'PID/create-time pair')
        integer(value['pid'], minimum=1); finite(value['create_time'], minimum=1)
    try:
        raw_pid = environment['DIFFSHEG_OWNER_PID']
        require(type(raw_pid) is str and re.fullmatch('[1-9][0-9]*', raw_pid), 'Owner PID environment')
        owner_pid = int(raw_pid)
        owner_created = float(environment['DIFFSHEG_OWNER_CREATE_TIME'])
        started = float(environment['DIFFSHEG_OWNER_STARTED_MONOTONIC'])
        launch_epoch = float(environment['DIFFSHEG_OWNER_WORKER_START_EPOCH'])
        wall = float(environment['DIFFSHEG_OWNER_WALL_SECONDS'])
        caps = strict_loads(environment['DIFFSHEG_OWNER_CAPS_JSON'])
    except (KeyError, TypeError, ValueError) as error:
        raise SourceCostError('Complete typed owner context required') from error
    finite(owner_created, minimum=1); finite(started); finite(launch_epoch, minimum=1); finite(wall, minimum=1)
    finite(now_monotonic); finite(now_epoch, minimum=1)
    require(same(caps, CAPS) and wall == CAPS['wall_seconds'], 'Fixed source-cost owner caps')
    require(owner_observation == dict(pid=owner_pid, create_time=owner_created)
        and owner_observation in ancestors and worker_observation['pid'] != owner_pid,
        'Live distinct owner ancestor and exact owner birth required')
    require(owner_created <= launch_epoch <= worker_observation['create_time'] <= now_epoch
        and now_epoch-worker_observation['create_time'] < CAPS['wall_seconds'], 'Fresh owned child creation')
    require(started <= now_monotonic < started + wall, 'Inclusive original owner deadline')
    require(environment.get('DIFFSHEG_OWNER_OUTPUT_DIR') == str(Path(output).resolve()),
        'Fixed parent/worker output scope')
    return dict(nonce=nonce, owner=copy.deepcopy(owner_observation), worker=copy.deepcopy(worker_observation),
        started_monotonic=started, launch_epoch=launch_epoch, resource_caps=copy.deepcopy(CAPS))


def observe_owned_context(output):
    """No process library is imported until current_permission has succeeded."""
    import psutil
    process = psutil.Process(os.getpid())
    owner = psutil.Process(int(os.environ.get('DIFFSHEG_OWNER_PID', '0')))
    require(owner.is_running() and owner.status() != psutil.STATUS_ZOMBIE, 'Live owner required')
    row = lambda value: dict(pid=value.pid, create_time=value.create_time())
    return validate_owned_context(dict(os.environ), output=output, owner_observation=row(owner),
        worker_observation=row(process), ancestors=[row(p) for p in process.parents()],
        now_monotonic=time.monotonic(), now_epoch=time.time())


def stop_requested(path, owner):
    if not Path(path).exists():
        return False
    require(Path(path).is_file() and not Path(path).is_symlink()
        and 0 < Path(path).stat().st_size <= 16384, 'Regular bounded owned stop request')
    record = strict_loads(Path(path).read_text(encoding='utf8'))
    require(record.get('nonce') == owner['nonce'] and record.get('owner_pid') == owner['owner']['pid'],
        'Stop request nonce/owner join')
    return True


class CostMonitor:
    """Every entered actual model forward shares the original owner deadline."""
    def __init__(self, *, started, clock=time.monotonic, stop_reader=lambda: False,
                 resource_reader=None, telemetry=None, fixture_only=False):
        self.started = finite(started); self.clock = clock; self.stop_reader = stop_reader
        self.resource_reader = resource_reader; self.telemetry = telemetry
        self.fixture_only = fixture_only; self.field_calls = 0; self.indices = []
        self.raw_export_bytes = 0; self.peaks = dict(cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=0)
        self.check('monitor_started')

    def check(self, stage='check'):
        now = finite(self.clock())
        require(self.started <= now < self.started + CAPS['wall_seconds'], 'Inclusive wall deadline exhausted')
        require(not self.stop_reader(), 'Owned supervisor requested stop')
        integer(self.field_calls, maximum=200); integer(self.raw_export_bytes, maximum=CAPS['raw_export_bytes'])
        if self.resource_reader is not None:
            values = self.resource_reader()
            require(type(values) is dict and set(values) == set(self.peaks), 'Exact resource telemetry')
            for key, value in values.items():
                integer(value); self.peaks[key] = max(self.peaks[key], value)
            require(values['cuda_reserved_bytes'] >= values['cuda_allocated_bytes'], 'CUDA reserved below allocated')
            require(values['cuda_allocated_bytes'] <= CAPS['cuda_allocated_bytes']
                and values['host_rss_bytes'] <= CAPS['host_rss_bytes'], 'Owned CPU/CUDA resource cap')
        if self.telemetry is not None:
            self.telemetry(self)

    def before_forward(self, *unused):
        self.check('before_actual_forward')
        require(self.field_calls < 200, 'Next actual model forward exceeds 200 cap')
        self.field_calls += 1; self.indices.append(self.field_calls)
        self.check('actual_forward_entered')

    def reserve_export(self, encoded_bytes):
        integer(encoded_bytes); self.raw_export_bytes += encoded_bytes
        self.check('encoded_export_reserved')


def run_cold200(backend, monitor, *, clock=time.monotonic):
    """One cold window; backend owns actual hook counts, no archived replay/GT."""
    try:
        require(type(getattr(backend, 'fixture_only', None)) is bool
            and backend.fixture_only is monitor.fixture_only, 'Explicit backend/monitor provenance')
        monitor.check('model_identity_before'); backend.assert_readonly()
        before = backend.state_hash()
        require(before == ENCODER, 'Expected complete historical encoder state before sampling')
        require(monitor.field_calls == 0, 'Cold cost has zero prior calls/warmups')
        prepared = backend.prepare(0, None)
        backend.seed(SEED); backend.synchronize(); monitor.check('prepared')
        started = finite(clock()); prediction = backend.sample(50, prepared)
        backend.synchronize(); seconds = finite(clock()) - started
        require(math.isfinite(seconds) and seconds > 0, 'Positive synchronized sampling time')
        monitor.check('sample_returned')
        require(monitor.field_calls == 200 and monitor.indices == list(range(1, 201)),
            'Exactly 200 actually observed model forwards required')
        backend.validate_output(prediction)
        backend.assert_readonly(); after = backend.state_hash()
        require(before == after == ENCODER, 'No model parameter/buffer mutation allowed')
        monitor.check('identity_after')
        result = dict(solver='rk4', precision='float32', batch_size=4, clips=list(CLIPS),
            window_index=0, seed=SEED, steps=50, shape=list(SHAPE), cold_first=True,
            prefix=None, gt_prefix=False, own_history=False, warmup_calls=0,
            actual_field_calls=200, field_call_indices=list(monitor.indices), optimizer_updates=0,
            optimizer_present=False, gradients_present=False, model_training=False,
            sealed_holdout_read=False, postprocessing=False, finite_output=True,
            output_dtype='float32', output_shape=list(SHAPE), model_hash_before=before,
            model_hash_after=after, material_rechecked_by_worker=not backend.fixture_only,
            sampling_seconds=seconds, cuda_allocated_peak_bytes=monitor.peaks['cuda_allocated_bytes'],
            cuda_reserved_peak_bytes=monitor.peaks['cuda_reserved_bytes'])
    finally:
        backend.close()
    monitor.check('backend_cleanup_returned')
    return dict(schema=SCHEMA, status=('FIXTURE_COLD200_ONLY' if backend.fixture_only else
        'COLD200_WORKER_COMPLETE_REQUIRES_PARENT_CLEANUP'), fixture_only=backend.fixture_only,
        observations=result, backend_cleanup_returned=True, parent_cleanup_verified=False,
        model_calls=0 if backend.fixture_only else 200, synthetic_field_calls=200 if backend.fixture_only else 0,
        timing_scope=TIMING_SCOPE, training_authorized=False, optimizer_updates=0,
        new_generated_quality_evaluated=False, full_sampling_completion_proven=False)


def validate_observations(observations, *, execution_seconds, fixture_only=False):
    """Parent checks every E177 source-cost scalar, never infers calls from steps."""
    expected = dict(solver='rk4', precision='float32', batch_size=4, clips=list(CLIPS),
        window_index=0, seed=SEED, steps=50, shape=list(SHAPE), cold_first=True,
        prefix=None, gt_prefix=False, own_history=False, warmup_calls=0,
        actual_field_calls=200, field_call_indices=list(range(1, 201)), optimizer_updates=0,
        optimizer_present=False, gradients_present=False, model_training=False,
        sealed_holdout_read=False, postprocessing=False, finite_output=True,
        output_dtype='float32', output_shape=list(SHAPE), model_hash_before=ENCODER,
        model_hash_after=ENCODER, material_rechecked_by_worker=not fixture_only)
    extra = ('sampling_seconds', 'cuda_allocated_peak_bytes', 'cuda_reserved_peak_bytes')
    require(type(observations) is dict and set(observations) == set(expected).union(extra), 'Exact cost observations')
    require(same({key:observations[key] for key in expected}, expected), 'Fixed current source/cold/readonly/actual200 contract')
    finite(observations['sampling_seconds'], minimum=0, maximum=execution_seconds)
    require(observations['sampling_seconds'] > 0, 'Positive sampler time')
    allocated = integer(observations['cuda_allocated_peak_bytes'], minimum=0 if fixture_only else 1,
        maximum=CAPS['cuda_allocated_bytes'])
    integer(observations['cuda_reserved_peak_bytes'], minimum=allocated)
    return observations


def validate_parent_worker_report(report, receipt, permission, *, report_binding,
                                 artifact_bindings, source_before, expected_bank_audit):
    require(type(artifact_bindings) is list and report_binding in artifact_bindings,
        'Worker report exact owned supervisor artifact binding')
    require(type(report) is dict and report.get('status') == 'COLD200_WORKER_COMPLETE_REQUIRES_PARENT_CLEANUP'
        and report.get('fixture_only') is False and report.get('nonce') == receipt['nonce']
        and dict(pid=report.get('worker_pid'), create_time=report.get('worker_create_time')) in receipt['owned_identities']
        and same(dict(pid=report.get('worker_pid'), create_time=report.get('worker_create_time')), receipt['worker'])
        and type(report.get('worker_pid')) is int and type(report.get('worker_create_time')) in (int, float)
        and report.get('owner_pid') == receipt['owner']['pid'] and type(report.get('owner_pid')) is int,
        'Actual worker PID/birth/nonce/owner parent join')
    require(report.get('backend_cleanup_returned') is True and report.get('parent_cleanup_verified') is False
        and type(report.get('model_calls')) is int and report['model_calls'] == 200
        and type(report.get('synthetic_field_calls')) is int and report['synthetic_field_calls'] == 0
        and report.get('training_authorized') is False and report.get('optimizer_updates') == 0
        and type(report.get('optimizer_updates')) is int
        and report.get('new_generated_quality_evaluated') is False and report.get('full_sampling_completion_proven') is False,
        'Cold worker success has no parent-cleanup/science/training promotion')
    require(same(report.get('identity'), permission['identity'])
        and same(report.get('source_producer'), source_before)
        and same(report.get('model_material_preparation'), permission['material'])
        and same(report.get('bank_audit'), expected_bank_audit), 'Worker target/material/source/physical input audit joins')
    validate_observations(report['observations'], execution_seconds=receipt['execution_elapsed_seconds'])
    validate_metadata_publication_summary(report.get('metadata_publication'))
    return report


def metadata_publication_summary():
    return dict(schema='development_sampling_metadata_publication_summary_v1',
        scope='RESOURCE_PUBLICATIONS_BEFORE_REPORT_EXPORT_RESERVE', successful_publications=0,
        total_io_attempts=0, same_io_retries=0, maximum_attempts_observed=0,
        requested_wait_seconds=0., automatic_task_retries=0, budget_extension=False)


def validate_metadata_publication_summary(value):
    expected = set(metadata_publication_summary())
    require(type(value) is dict and set(value) == expected, 'Exact bounded publication summary')
    require(value['schema'] == 'development_sampling_metadata_publication_summary_v1'
        and value['scope'] == 'RESOURCE_PUBLICATIONS_BEFORE_REPORT_EXPORT_RESERVE'
        and type(value['automatic_task_retries']) is int and value['automatic_task_retries'] == 0
        and value['budget_extension'] is False, 'Metadata summary cannot renew or retry model task')
    count = integer(value['successful_publications'], minimum=1)
    attempts = integer(value['total_io_attempts'], minimum=count, maximum=5*count)
    integer(value['same_io_retries'], minimum=0, maximum=4*count)
    require(value['same_io_retries'] == attempts-count, 'Same I/O retry count joins successful attempts')
    integer(value['maximum_attempts_observed'], minimum=1, maximum=5)
    finite(value['requested_wait_seconds'], minimum=0, maximum=.075*count+.000001)
    return value


def validate_durable_owned_capture(capture, output, *, root=ROOT):
    """Bind actual native supervision and every raw member before parent use."""
    output = Path(output)
    capture_path = output / 'owned_capture.json'
    require(capture_path.is_file() and not capture_path.is_symlink()
        and 0 < capture_path.stat().st_size <= 1 << 20, 'Bounded durable owned capture required')
    original = file_binding(capture_path, root)
    durable = strict_loads(capture_path.read_text(encoding='utf8'))
    require(same(capture, durable) and capture.get('source_unchanged') is True
        and capture.get('fixture_only') is False and capture.get('cpu_only') is False
        and capture.get('supervision_error') is None and capture.get('launch_count') == 1
        and type(capture.get('launch_count')) is int and capture.get('automatic_retries') == 0
        and type(capture.get('automatic_retries')) is int and capture.get('budget_extension') is False,
        'Returned/durable real native capture identity, unchanged sources and one-shot execution')
    sources = capture.get('source_bindings')
    require(type(sources) is list and len(sources) == 4, 'Exact owned supervisor/source helper set')
    expected_sources = {'assets/probe_development_sampling_owned_stop_v4.py',
        'assets/development_condition_bank_supervisor_v1.py', 'utils/rollout_process_supervisor.py',
        'assets/development_sampling_shared_metadata_v5.py'}
    require({row.get('path') for row in sources} == expected_sources, 'Closed native supervision source whitelist')
    members = []
    for key in ('raw_log_bindings', 'worker_artifact_bindings'):
        require(type(capture.get(key)) is list and capture[key], 'Durable raw capture member bindings')
        members.extend(capture[key])
    require(len({row.get('path') for row in members}) == len(members), 'Unique durable capture members')
    require(all(confined(row['path'], root).parent.resolve() == output.resolve() for row in members),
        'Every native raw member is a fixed owned direct child')
    expected_members = {'worker_stdout.log', 'worker_stderr.log', 'worker_report.json', 'worker_resources.json'}
    require({Path(row['path']).name for row in members} == expected_members,
        'Successful cost has logs, one worker report and final resources; pending/extras reject')
    bound = [original, *sources, *members]
    for row in bound:
        verify_file(row, root=root)
    require(same(strict_loads(capture_path.read_text(encoding='utf8')), durable),
        'Durable native capture changed during membership/source hashing')
    for row in bound:
        verify_file(row, root=root)
    return bound


def nested_tensor_hash(value, torch):
    """Copy the historical encoder byte convention, without importing old runner."""
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(str((str(item.dtype), tuple(item.shape))).encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(repr((type(item).__name__, item)).encode())
    visit(value)
    return digest.hexdigest()


def verify_model_material(material, *, root=ROOT, check=lambda: None):
    require(type(material) is dict and material.get('schema') == 'development_sampling_model_material_preparation_v1'
        and material.get('fixture_only') is False
        and material.get('expected_encoder_sha256') == ENCODER
        and material.get('checkpoint_bytes_current_verified') is False
        and material.get('encoder_current_verified') is False and material.get('model_imported') is False
        and material.get('requires_worker_material_recheck') is True, 'Reviewed preparation metadata is not current weights')
    source_hashes = material['model_source_hashes']
    require(type(source_hashes) is dict and set(source_hashes) == set(MODEL_SOURCE_NAMES), 'Exact model source whitelist')
    for rel, sha in source_hashes.items():
        require(type(sha) is str and re.fullmatch('[0-9a-f]{64}', sha), 'Model source SHA')
        require(file_binding(confined(rel, root), root, check)['sha256'] == sha, 'Current model source changed')
    for name in ('config', 'checkpoint'):
        verify_file(material[name], root=root, check=check)


def observe_cuda_resources(torch, device, host_rss_bytes):
    """Allocator high-water marks include transient forwards and loading; no reset."""
    current_allocated = integer(int(torch.cuda.memory_allocated(device)))
    current_reserved = integer(int(torch.cuda.memory_reserved(device)))
    maximum_allocated = integer(int(torch.cuda.max_memory_allocated(device)))
    maximum_reserved = integer(int(torch.cuda.max_memory_reserved(device)))
    require(current_allocated <= maximum_allocated and current_reserved <= maximum_reserved
        and current_reserved >= current_allocated, 'Current CUDA telemetry joins native high-water marks')
    return dict(cuda_allocated_bytes=maximum_allocated, cuda_reserved_bytes=maximum_reserved,
        host_rss_bytes=integer(host_rss_bytes))


def import_inference_modules(root):
    """Fresh owned-process package shells avoid unrelated data/trainer initializers.

    Only the six hash-bound inference modules are imported. No old module or
    global is modified; these new package objects live only in this worker.
    """
    require(not any(name == package or name.startswith(package + '.')
        for name in sys.modules for package in ('models', 'datasets', 'utils')),
        'Inference packages must be fresh before isolated loader import')
    for name in ('models', 'datasets', 'utils'):
        package = ModuleType(name); package.__path__ = [str(Path(root) / name)]
        package.__package__ = name; sys.modules[name] = package
    model = importlib.import_module('models.transformer').UniDiffuser
    sampler = importlib.import_module('models.flow_matching').FlowMatching
    require(not any(name == 'trainers' or name.startswith('trainers.') for name in sys.modules),
        'No trainer imported by independent inference loader')
    return model, sampler


class TorchColdBackend:
    fixture_only = False

    def initialize(self, permission, bank, monitor, *, root=ROOT):
        """Called only by build_real_backend after real stage and live-owner gates."""
        import numpy as np
        self.monitor = monitor; self.root = Path(root)
        self.device = None; self.closed = False; self.hook = None
        for key, shape, dtype in (('mel', (4, 16, 34, 128), np.float32),
            ('hubert', (4, 16, 34, 1024), np.float32), ('speaker', (4, 16, 1), np.int32),
            ('aa_mean', (141,), np.float32), ('aa_std', (141,), np.float32)):
            value = bank[key]
            require(type(value) is np.ndarray and value.shape == shape and value.dtype == dtype
                and np.isfinite(value).all(), 'Current source-bound bank dimensions: ' + key)
        require(np.array_equal(bank['speaker'][:, 0, 0], np.arange(4, dtype=np.int32)), 'Four source speaker identities')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        from assets import probe_development_sampling_target_v4 as target
        expected = permission['identity']
        require('torch' not in sys.modules, 'Fresh CUDA runtime before physical UUID selection')
        import subprocess
        monitor.check('physical_target_query_before')
        query = subprocess.run(['nvidia-smi', '-i', expected['gpu_uuid'],
            '--query-gpu=index,uuid,name,driver_version', '--format=csv,noheader,nounits'],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=max(.001, min(10., monitor.started + CAPS['wall_seconds'] - monitor.clock())), shell=False)
        require(len(query.stderr.encode('utf8')) <= 16384, 'Bounded NVIDIA query stderr')
        first = query.stdout.split(',')[0].strip()
        require(re.fullmatch(r'\d{1,2}', first) is not None, 'Physical NVIDIA index')
        chosen = target.parse_nvidia_rows(query.stdout, int(first))
        require(chosen['uuid'] == expected['gpu_uuid'] and chosen['name'] == expected['gpu_name'],
            'Current NVIDIA physical UUID/name differs from reviewed target')
        os.environ['CUDA_VISIBLE_DEVICES'] = chosen['uuid']; os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        monitor.check('physical_target_query_after')
        import torch
        self.torch = torch; self.device = torch.device('cuda', 0)
        require(expected['device_index'] == 0 and torch.cuda.is_available() and torch.cuda.device_count() == 1,
            'Exactly one reviewed physical CUDA device')
        torch.cuda.set_device(self.device)
        require(torch.cuda.get_device_name(0) == expected['gpu_name'], 'CUDA name joins reviewed NVIDIA device')
        torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False; torch.set_default_dtype(torch.float32)
        torch.set_num_threads(4); torch.set_grad_enabled(False)
        host, boot = target.current_host_boot_identity()
        software = dict(python='.'.join(map(str, sys.version_info[:3])), torch=str(torch.__version__),
            cuda=str(torch.version.cuda), cudnn=str(torch.backends.cudnn.version()), driver=chosen['driver'])
        flags = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
            allow_tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
            training=False, grad_enabled=torch.is_grad_enabled())
        require(host == expected['host_id'] and boot == expected['boot_id']
            and same(software, expected['software']) and same(flags, expected['deterministic_flags']),
            'Current host/boot/software/deterministic flags differ from reviewed target')
        torch.cuda.set_per_process_memory_fraction(min(1., CAPS['cuda_allocated_bytes'] /
            torch.cuda.get_device_properties(self.device).total_memory), self.device)
        import psutil
        process = psutil.Process(os.getpid())
        monitor.resource_reader = lambda: observe_cuda_resources(torch, self.device, int(process.memory_info().rss))
        monitor.check('cuda_target_verified')
        UniDiffuser, FlowMatching = import_inference_modules(root)
        config = json.loads(confined(permission['material']['config']['path'], root).read_text(encoding='utf8'))
        opt = SimpleNamespace(**config)
        opt.mode, opt.is_train, opt.device = 'test', False, self.device
        opt.resume, opt.reset_lr, opt.new_cache, opt.rebuild_motion_cache = False, False, False, False
        opt.fm_solver, opt.fm_sample_steps = 'rk4', 50
        opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength = 0, 0., 0.
        opt.visualize_unify_x0_step, opt.mean_pose_path, opt.batch_size = 0, None, 4
        self.opt = opt
        self.model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
        monitor.check('encoder_constructed')
        checkpoint = confined(permission['material']['checkpoint']['path'], root)
        state = torch.load(str(checkpoint), map_location='cpu', mmap=True, weights_only=True)
        require(type(state) is dict and 'encoder' in state and nested_tensor_hash(state['encoder'], torch) == ENCODER,
            'Current checkpoint complete encoder hash differs')
        self.model.load_state_dict(state['encoder'], strict=True); del state
        self.model.requires_grad_(False); self.model.eval(); self.model.to(self.device)
        require(self.state_hash() == ENCODER, 'Current loaded complete model hash differs')
        self.diffusion = FlowMatching(opt); self.diffusion.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        require(self.diffusion.solver == 'rk4' and self.diffusion.sample_steps == 50
            and self.diffusion.transition_blend == 0 and self.diffusion.rotation_speed_limit_deg == 0
            and self.diffusion.rotation_smoothing_strength == 0, 'Cold RK4/50/postprocessing settings')
        self.hook = self.model.register_forward_pre_hook(monitor.before_forward)
        self.mel = torch.from_numpy(bank['mel'][:, 0].copy()).to(self.device)
        self.hubert = torch.from_numpy(bank['hubert'][:, 0].copy()).to(self.device)
        self.speaker = torch.from_numpy(bank['speaker'][:, 0].copy()).to(self.device)
        self.assert_readonly(); monitor.check('independent_backend_loaded')
        return self

    def prepare(self, wi, prefix):
        require(type(wi) is int and wi == 0 and prefix is None, 'Only cold source-selected window0 without history')
        torch = self.torch
        context = torch.zeros(SHAPE, dtype=torch.float32, device=self.device)
        mask = torch.zeros(SHAPE, dtype=torch.bool, device=self.device)
        condition = dict(gt=context, outpainting_mask=mask)
        kwargs = dict(audio_emb=self.mel, length=torch.full((4,), 34, dtype=torch.long, device=self.device),
            person_id=torch.nn.functional.one_hot(self.speaker.long().reshape(-1), num_classes=self.opt.speaker_dim).float(),
            add_cond=dict(pretrain_aud_feat=self.hubert), y=condition, pe_type=self.opt.PE)
        return dict(condition=condition, kwargs=kwargs)

    def seed(self, value):
        require(type(value) is int and value == SEED, 'Fixed cold seed')
        import random
        import numpy as np
        random.seed(value); np.random.seed(value)
        self.torch.manual_seed(value); self.torch.cuda.manual_seed_all(value)

    def synchronize(self):
        self.torch.cuda.synchronize(self.device)

    def sample(self, steps, prepared):
        require(type(steps) is int and steps == 50, 'Fixed RK4/50 only')
        with self.torch.no_grad():
            return self.diffusion.sample_with_inpaint(self.model, SHAPE, model_kwargs=prepared['kwargs'],
                inpaint_dict=prepared['condition'], progress=False, device=self.device)

    def validate_output(self, value):
        require(isinstance(value, self.torch.Tensor) and tuple(value.shape) == SHAPE
            and value.dtype == self.torch.float32 and bool(self.torch.isfinite(value).all()),
            'Finite current float32[4,34,192] output')

    def state_hash(self):
        self.monitor.check('state_hash_before')
        value = nested_tensor_hash(self.model.state_dict(), self.torch)
        self.monitor.check('state_hash_after'); return value

    def assert_readonly(self):
        require(not self.model.training and not any(module.training for module in self.model.modules())
            and not any(p.requires_grad or p.grad is not None for p in self.model.parameters())
            and not self.torch.is_grad_enabled()
            and not any(name == 'trainers' or name.startswith('trainers.') for name in sys.modules),
            'Eval/all-module/gradient/trainer zero-update contract')

    def close(self):
        if getattr(self, 'closed', False):
            return
        self.closed = True
        if getattr(self, 'hook', None) is not None:
            self.hook.remove()
        for name in ('model', 'diffusion', 'mel', 'hubert', 'speaker'):
            if hasattr(self, name):
                delattr(self, name)
        import gc
        gc.collect()
        if hasattr(self, 'torch') and self.device is not None:
            self.torch.cuda.empty_cache(); self.torch.cuda.synchronize(self.device)


def build_real_backend(request, bank, monitor, *, root=ROOT, output):
    require(monitor.fixture_only is False, 'Real factory cannot use fixture monitor')
    permission = current_permission(request, root=root)
    owner = observe_owned_context(output)
    require(owner['started_monotonic'] == monitor.started, 'Owner/monitor common inclusive start')
    verify_model_material(permission['material'], root=root, check=lambda: monitor.check('current_material_hashing'))
    require(same(current_permission(request, root=root), permission), 'Staged target/material changed before model import')
    backend = TorchColdBackend()
    try:
        return backend.initialize(permission, bank, monitor, root=root), permission
    except BaseException:
        backend.close(); raise


def publish_json_new(path, value, monitor):
    from assets import development_sampling_shared_metadata_v5 as shared
    payload = (canonical(value)+'\n').encode('utf8')
    monitor.reserve_export(len(payload))
    try:
        return shared.publish_json_metadata(path, value, deadline=monitor.started+CAPS['wall_seconds'],
            owned_stop_reader=monitor.stop_reader, first_only=True, clock=monitor.clock)
    except shared.SharedMetadataError as failure:
        wrapped = SourceCostError(str(failure))
        if hasattr(failure, 'metadata_publish_receipt'):
            wrapped.metadata_publish_receipt = failure.metadata_publish_receipt
        if hasattr(failure, 'metadata_replace_receipt'):
            wrapped.metadata_replace_receipt = failure.metadata_replace_receipt
        raise wrapped from failure


def emit_metadata_io_fact(receipt, *, monitor, stage):
    """One final or failed metadata fact in the already-owned stderr artifact."""
    from assets import development_sampling_shared_metadata_v5 as shared
    shared._check_publication(monitor.started+CAPS['wall_seconds'], monitor.stop_reader, monitor.clock)
    raw = canonical(dict(schema='development_sampling_metadata_io_fact_v1', stage=stage,
        publication=receipt, automatic_task_retries=0, budget_extension=False))+'\n'
    require(len(raw.encode('utf8')) <= 16384, 'One metadata I/O fact bounded to 16KiB')
    sys.stderr.write(raw); sys.stderr.flush()
    shared._check_publication(monitor.started+CAPS['wall_seconds'], monitor.stop_reader, monitor.clock)


def emit_failed_metadata_io_fact(failure, stage):
    """Retain original failure type even when diagnostic stderr itself fails."""
    fact = getattr(failure, 'metadata_publish_receipt', None)
    if fact is not None:
        try:
            raw = canonical(dict(schema='development_sampling_metadata_io_failure_v1',
                stage=stage, publication=fact))+'\n'
            require(len(raw.encode('utf8')) <= 16384, 'Failed metadata I/O fact bounded to 16KiB')
            sys.stderr.write(raw); sys.stderr.flush()
        except BaseException as diagnostic_failure:
            fact['diagnostic_stderr_failure'] = repr(diagnostic_failure)


def publish_parent_evidence(raw_path, proof_path, raw, *, root=ROOT, final_check,
                            previous_encoded_bytes, fsync=os.fsync):
    """Exclusive seals; every failed canonical publication is retained as rejected."""
    raw_path, proof_path = Path(raw_path), Path(proof_path)
    require(raw_path.name == 'source_cost_capture.json' and proof_path.name == 'source_cost.json'
        and raw_path.parent.resolve() == proof_path.parent.resolve()
        and raw_path.resolve().is_relative_to(Path(root).resolve())
        and not raw_path.is_symlink() and not proof_path.is_symlink(), 'Fixed confined parent evidence pair')
    require(not raw_path.exists() and not proof_path.exists(), 'Parent evidence refuses overwrite/resume')
    integer(previous_encoded_bytes, maximum=CAPS['raw_export_bytes'])
    created = []; written_bytes = previous_encoded_bytes
    def write(path, value):
        nonlocal written_bytes
        payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf8')
        require(0 < len(payload) <= 1 << 20, 'Bounded parent evidence metadata')
        require(written_bytes + len(payload) <= CAPS['raw_export_bytes'], 'Aggregate export cap before next parent seal')
        with path.open('xb') as stream:
            stat = os.fstat(stream.fileno())
            created.append(dict(path=path, device=stat.st_dev, inode=stat.st_ino))
            stream.write(payload); stream.flush(); fsync(stream.fileno())
        written_bytes += len(payload)
        return len(payload)
    try:
        raw_size = write(raw_path, raw)
        proof = dict(raw, schema='development_sampling_admission_evidence_v1', raw_capture=file_binding(raw_path, root))
        proof_size = write(proof_path, proof)
        require(previous_encoded_bytes + raw_size + proof_size <= CAPS['raw_export_bytes'],
            'Exact worker/control-plane/raw/proof aggregate export cap')
        proof_binding = file_binding(proof_path, root)
        final_check()
        require(same(file_binding(raw_path, root), proof['raw_capture'])
            and same(file_binding(proof_path, root), proof_binding), 'Parent raw/proof bytes changed during publication checks')
        final_check()
        return proof
    except BaseException:
        for member in reversed(created):
            path = member['path']
            if path.exists():
                stat = os.stat(path, follow_symlinks=False)
                if path.is_symlink() or (stat.st_dev, stat.st_ino) != (member['device'], member['inode']):
                    continue
                rejected = path.with_name(path.name + '.rejected.' + uuid.uuid4().hex)
                require(not rejected.exists() and rejected.parent.resolve() == path.parent.resolve(),
                    'Fresh same-directory rejected evidence name')
                os.rename(path, rejected)
        raise


def worker(request, *, root=ROOT):
    permission = current_permission(request, root=root)
    output = confined(OWNED_OUT, root)
    owner = observe_owned_context(output)
    require(output.is_dir(), 'Parent-created owned output required')
    print(json.dumps(dict(schema='development_sampling_owned_worker_identity_v1', nonce=owner['nonce'],
        owner_pid=owner['owner']['pid'], pid=os.getpid())), flush=True)
    from assets import development_sampling_shared_metadata_v5 as shared
    publication_summary = metadata_publication_summary()
    def telemetry(monitor):
        payload = dict(schema='development_sampling_owned_resources_v1', nonce=owner['nonce'],
            owner_pid=owner['owner']['pid'], worker_pid=os.getpid(), field_calls=monitor.field_calls,
            cuda_allocated_bytes=monitor.peaks['cuda_allocated_bytes'], cuda_reserved_bytes=monitor.peaks['cuda_reserved_bytes'])
        try:
            published = shared.publish_json_metadata(output/'worker_resources.json', payload,
                deadline=monitor.started+CAPS['wall_seconds'], owned_stop_reader=monitor.stop_reader,
                clock=monitor.clock)
        except BaseException as failure:
            # Failure facts must survive expired clocks/STOP; emission does not
            # retry I/O, worker, model, or enter monitor.check recursively.
            emit_failed_metadata_io_fact(failure, 'resources')
            raise
        io = published['publication_io']; count = len(io['attempts'])
        publication_summary['successful_publications'] += 1
        publication_summary['total_io_attempts'] += count
        publication_summary['same_io_retries'] += count-1
        publication_summary['maximum_attempts_observed'] = max(publication_summary['maximum_attempts_observed'], count)
        publication_summary['requested_wait_seconds'] += sum(row['requested_seconds'] for row in io['waits'])
    monitor = CostMonitor(started=owner['started_monotonic'],
        stop_reader=lambda: stop_requested(output / 'stop_requested.json', owner), telemetry=telemetry)
    from assets import prepare_development_sampling_v1 as adapter
    protocol = adapter.strict_json(confined(permission['context']['protocol']['path'], root))
    bank, audit = adapter.load_bank(protocol, root=root, check=lambda: monitor.check('source_bank_validation'))
    card = adapter.strict_json(confined(permission['context']['data_card']['path'], root))
    require(same(audit, card['array_audit']), 'Current full physical input audit equals independently reviewed E175 card')
    require(same(current_permission(request, root=root), permission), 'Current admission changed during bank load')
    backend, current = build_real_backend(request, bank, monitor, root=root, output=output)
    result = run_cold200(backend, monitor)
    verify_model_material(current['material'], root=root, check=lambda: monitor.check('material_rechecked_after'))
    require(same(current_permission(request, root=root), permission), 'Source/target/staged review changed during cold probe')
    require(same(observe_owned_context(output), owner), 'Live owned context changed during worker')
    result.update(nonce=owner['nonce'], owner_pid=owner['owner']['pid'], worker_pid=os.getpid(),
        worker_create_time=owner['worker']['create_time'], identity=current['identity'],
        source_producer=file_binding(confined(PRODUCER, root), root, lambda: monitor.check('producer_recheck')),
        bank_audit=audit, model_material_preparation=current['material'],
        inclusive_elapsed_seconds=time.monotonic()-monitor.started,
        observed_resource_peaks=copy.deepcopy(monitor.peaks),
        metadata_publication=copy.deepcopy(publication_summary))
    try:
        publication = publish_json_new(output/'worker_report.json', result, monitor)
        emit_metadata_io_fact(publication, monitor=monitor, stage='final_report')
    except BaseException as failure:
        emit_failed_metadata_io_fact(failure, 'report')
        raise
    return result


def produce_source_cost(request=None, *, root=ROOT):
    permission = current_permission(request, root=root)
    source_before = file_binding(confined(PRODUCER, root), root)
    from assets import probe_development_sampling_owned_stop_v4 as owned
    output = confined(OWNED_OUT, root)
    require(not output.exists(), 'Fresh one-shot source-cost output required')
    if request is None:
        from assets import development_sampling_admission_v4 as admission
        request = admission.strict_json(confined(permission['request_binding']['path'], root))
    require(type(request) is dict, 'Concrete staged request must be supplied for worker')
    request_path = confined(PROOF_ROOT + '/source_cost_request.json', root)
    require(not request_path.exists(), 'Fresh source-cost request required')
    # Control-plane metadata is saved only after real reviewed stage admission.
    request_path.parent.mkdir(parents=True, exist_ok=True)
    with request_path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(request, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    command = [sys.executable, '-B', str(confined(PRODUCER, root)), '--owned-worker', '--request', str(request_path)]
    capture = owned.supervise_owned_worker(command, output, caps=CAPS, cpu_only=False)
    owned_capture_bindings = validate_durable_owned_capture(capture, output, root=root)
    receipt = capture['supervisor']
    require(receipt['completed'] is True and receipt['cleanup_verified'] is True
        and receipt['worker_returncode'] == 0 and receipt['stop_reason'] is None,
        'Owned cold worker success and native cleanup required')
    permission_after = current_permission(request, root=root)
    require(same(permission, permission_after), 'Current staged proofs changed before parent seal')
    report_path = output / 'worker_report.json'
    require(report_path.is_file() and 0 < report_path.stat().st_size <= 1 << 20, 'Bounded current owned worker report')
    report_binding = file_binding(report_path, root)
    report = strict_loads(report_path.read_text(encoding='utf8'))
    from assets import development_sampling_admission_v4 as admission
    card = admission.strict_json(confined(permission['context']['data_card']['path'], root))
    validate_parent_worker_report(report, receipt, permission, report_binding=report_binding,
        artifact_bindings=capture['worker_artifact_bindings'], source_before=source_before,
        expected_bank_audit=card['array_audit'])
    issued = capture['issued_utc']; expires = permission['expires_utc']
    admission.fresh(dict(issued_utc=issued, expires_utc=expires), time.time())
    admission.owned_shape(receipt, completed=True, stop_reason=None, caps=CAPS,
        issued_epoch=admission.utc_epoch(issued))
    require(receipt['elapsed_seconds'] < CAPS['wall_seconds']
        and receipt['observed_worker_tree_peak_rss_bytes'] <= CAPS['host_rss_bytes'], 'Successful owned job inside original caps')
    validate_observations(report['observations'], execution_seconds=receipt['execution_elapsed_seconds'])
    require(same(report['source_producer'], source_before)
        and same(file_binding(confined(PRODUCER, root), root), source_before), 'Same current source producer before/worker/parent')
    raw = dict(schema='development_sampling_admission_raw_capture_v1', kind='source_cost', fixture_only=False,
        context_nonce=permission['context_nonce'], issued_utc=issued, expires_utc=expires,
        identity=permission['identity'], producer=source_before,
        supervisor=receipt, observations=report['observations'])
    raw_path = confined(PROOF_ROOT + '/source_cost_capture.json', root)
    proof_path = confined(PROOF_ROOT + '/source_cost.json', root)
    def final_check():
        require(same(current_permission(request, root=root), permission), 'Staged target/source changed during evidence seal')
        require(same(file_binding(report_path, root), report_binding)
            and same(file_binding(confined(PRODUCER, root), root), source_before), 'Current worker/source evidence changed during seal')
        for row in owned_capture_bindings:
            verify_file(row, root=root)
        require(same(validate_durable_owned_capture(capture, output, root=root), owned_capture_bindings),
            'Durable native supervision/members/source snapshot unchanged at parent seal')
        admission.fresh(dict(issued_utc=issued, expires_utc=expires), time.time())
        require(time.monotonic() - receipt['started_monotonic'] < CAPS['wall_seconds'], 'Parent seal shares original cost deadline')
    publish_parent_evidence(raw_path, proof_path, raw, root=root, final_check=final_check,
        previous_encoded_bytes=receipt['aggregate_encoded_bytes'] + request_path.stat().st_size)
    return dict(status='SOURCE_COLD200_PRODUCED_REQUIRES_INDEPENDENT_REVIEW', proof=file_binding(proof_path, root),
        actual_field_calls=200, training_authorized=False, optimizer_updates=0, execution_ready=False,
        full_sampling_completion_proven=False, new_generated_quality_evaluated=False)


class FixtureBackend:
    """Synthetic counters/shapes only; not a learned E9 model or cost measurement."""
    fixture_only = True
    def __init__(self, monitor, *, clock, calls=200, mutate=False, output_shape=SHAPE,
                 output_dtype='float32', nonfinite=False, gradients=False, raising=False):
        self.monitor = monitor; self.clock = clock; self.calls = calls; self.mutate = mutate
        self.output_shape = output_shape; self.output_dtype = output_dtype; self.nonfinite = nonfinite
        self.gradients = gradients; self.raising = raising; self.close_count = 0; self.sampled = False
        self.preparations = []; self.seeds = []; self.synchronizations = 0

    def assert_readonly(self):
        require(not self.gradients, 'Fixture gradients must be absent')

    def state_hash(self):
        return '0'*64 if self.sampled and self.mutate else ENCODER

    def prepare(self, wi, prefix):
        require(type(wi) is int and wi == 0 and prefix is None, 'Fixture cold-only preparation')
        self.preparations.append((wi, prefix)); return dict(cold=True)

    def seed(self, seed):
        require(type(seed) is int and seed == SEED, 'Fixture fixed seed'); self.seeds.append(seed)

    def synchronize(self):
        self.synchronizations += 1

    def sample(self, steps, prepared):
        require(type(steps) is int and steps == 50 and prepared == dict(cold=True), 'Fixture fixed cold RK4/50')
        self.sampled = True
        for _ in range(self.calls):
            self.monitor.before_forward()
        if self.raising:
            raise SourceCostError('Synthetic sample interruption')
        self.clock.advance(.25)
        return dict(shape=self.output_shape, dtype=self.output_dtype, finite=not self.nonfinite)

    def validate_output(self, value):
        require(value == dict(shape=SHAPE, dtype='float32', finite=True), 'Fixture exact output contract')

    def close(self):
        self.close_count += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--owned-worker', action='store_true')
    parser.add_argument('--request')
    args = parser.parse_args(argv)
    require(not (args.execute and args.owned_worker), 'Choose parent or owned worker mode')
    request = None
    if args.request:
        from assets import development_sampling_admission_v4 as admission
        request = admission.strict_json(Path(args.request))
    if args.owned_worker:
        worker(request)
    elif args.execute:
        print(json.dumps(produce_source_cost(request), sort_keys=True, allow_nan=False))
    else:
        print(json.dumps(dict(status='SOURCE_COST_PRODUCER_CPU_PREPARED_NO_EXECUTION', spec=SPEC,
            resource_caps=CAPS, real_backend_implemented=True, real_gpu_execution_performed=False,
            numpy_imported='numpy' in sys.modules, torch_imported='torch' in sys.modules,
            process_library_imported='psutil' in sys.modules, arrays_decoded=False, checkpoint_read=False,
            model_calls=0, cuda_calls=0, process_launches=0, output_written=False,
            training_authorized=False, optimizer_updates=0, execution_ready=False,
            full_sampling_completion_proven=False, new_generated_quality_evaluated=False), sort_keys=True))


if __name__ == '__main__':
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    main()
