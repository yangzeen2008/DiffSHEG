"""A one-shot original-batch4 cold RK4/50 cost and replay probe.

The default validates only, without Torch, model imports or output. Execution
uses a fresh owned worker, the frozen E167 backend, and durable observations.
It is only a four-clip, one-window replay/cost observation, never a quality or
whole-chain efficiency comparison. No automatic retry or budget extension.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import errno
from pathlib import Path
import sys
import time
import uuid
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'assets') not in sys.path:
    sys.path.insert(0, str(ROOT / 'assets'))
from assets import run_e9_solver_comparison as core

SCHEMA = 'e9_batch4_cost_probe_v1'
OUT_REL = 'bvh_output/official_diffsheg/e9_batch4_cost_probe_v1'
SHAPE = (4, 34, 192)
EXPECTED_HASH = '22a09f4aa982c1cb300f812d0f2d688a9c0c4d26356bbb8345008fc0e3789935'
EXPECTED_ENCODER = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
JOURNAL_SCHEMA = 'e9_batch4_cost_probe_durable_v1'
HEARTBEAT_WRITE_POLICY = dict(maximum_replace_attempts=5,
    retry_wait_seconds=[.005, .01, .02, .04], transient_windows_errors=[5, 32, 33],
    same_inclusive_wall_deadline=True, owned_stop_checked=True,
    model_job_retries=0, persistent_failure='FAIL_CLOSED')
CAPS = dict(wall_seconds=120, field_calls=200, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
CASE_ID = 'e171_batch4_single_cold_window_cost_probe'
TIMING_SCOPE = ('Synchronized first original-batch4 sampling using precomputed Mel/HuBERT; includes '
                'first-sampling kernels and observer overhead; excludes loading, '
                'condition preparation, D2H and durable saves. All excluded stages '
                'remain in the inclusive 120-second wall budget.')
COMPLETE = 'COMPLETE_BATCH4_COLD_WINDOW_COST_PROBE_REQUIRES_REVIEW'
PARTIAL = 'PARTIAL_NO_COMPLETE_SCIENTIFIC_RESULT'


def require(value, message):
    if not value:
        raise core.IncompleteRun(message)


def contract_module():
    from assets import e9_batch4_cost_probe_contract_v1
    return e9_batch4_cost_probe_contract_v1


def read_json(path):
    require(Path(path).stat().st_size <= CAPS['raw_export_bytes'], 'JSON input byte cap')
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, 'Duplicate JSON field')
            result[key] = value
        return result
    def floating(value):
        number = float(value)
        require(math.isfinite(number), 'Nonfinite JSON float')
        return number
    result = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs,
                      parse_float=floating, parse_constant=lambda _: require(False, 'Nonfinite JSON'))
    require(isinstance(result, dict), 'JSON object required')
    return result


def make_protocol(backend_protocol=None, *, root=ROOT):
    return contract_module().make_protocol(backend_protocol, root=root)


def validate_protocol(path, *, root=ROOT, verify_files=True, check=None, require_ready=False):
    return contract_module().validate_protocol(path, root=root, verify_files=verify_files,
                                               check=check, require_ready=require_ready)


def confined_output(output, *, root=ROOT):
    root = Path(root).resolve()
    expected = root / OUT_REL / 'runtime'
    require(Path(output).absolute() == expected.absolute(), 'Only fresh batch4 single-window runtime is admitted')
    current = expected
    while current != root:
        require(not current.is_symlink(), 'Output ancestor symlink')
        current = current.parent
    require(expected.resolve() == expected.absolute(), 'Resolved output escapes fixed scope')
    return expected


class Batch4TorchBackend(core.TorchBackend):
    """Keep the frozen E9 loader and owned target gate; use local batch4 shapes.

    The caller validates the new full bank contract before constructing this
    backend. These defensive dimensions are checked before the base class can
    import Torch. No frozen module shape or global is ever changed.
    """
    def __init__(self, backend_protocol, bank, monitor, *, root=ROOT):
        core.require_execution_ready(backend_protocol)
        for key, shape, dtype in (('mel', (4, 16, 34, 128), np.float32),
                                  ('hubert', (4, 16, 34, 1024), np.float32),
                                  ('speaker', (4, 16, 1), np.int32),
                                  ('aa_mean', (141,), np.float32), ('aa_std', (141,), np.float32)):
            value = np.asarray(bank[key])
            require(value.shape == shape and value.dtype == dtype and np.isfinite(value).all(),
                    'New batch4 feature/stat dimensions: ' + key)
        super().__init__(backend_protocol, bank, monitor, root=root)
        # Independent runtime options only. Model dimensions and weights have
        # already been loaded from the unchanged historical E9 identity.
        self.opt.batch_size = 4
        self.assert_readonly()

    def prepare(self, wi, prefix):
        require(type(wi) is int and wi == 0 and prefix is None, 'Only cold window0 without prefix is admitted')
        torch = self.torch
        context = torch.zeros(SHAPE, dtype=torch.float32, device=self.device)
        mask = torch.zeros(SHAPE, dtype=torch.bool, device=self.device)
        condition = dict(gt=context, outpainting_mask=mask)
        kwargs = dict(audio_emb=self.mel[:, wi],
            length=torch.full((4,), 34, dtype=torch.long, device=self.device),
            person_id=torch.nn.functional.one_hot(self.speaker[:, wi].long().reshape(-1),
                num_classes=self.opt.speaker_dim).float(),
            add_cond=dict(pretrain_aud_feat=self.hubert[:, wi]), y=condition, pe_type=self.opt.PE)
        return dict(condition=condition, kwargs=kwargs)

    def sample(self, steps, prepared):
        require(type(steps) is int and steps == 50, 'Only fixed RK4/50 is admitted')
        self.diffusion.sample_steps = 50
        with self.torch.no_grad():
            return self.diffusion.sample_with_inpaint(self.model, SHAPE,
                model_kwargs=prepared['kwargs'], inpaint_dict=prepared['condition'],
                progress=False, device=self.device)


class Batch4Journal:
    """New batch4 schema, copied durable exclusive publication controls."""
    def __init__(self, output, monitor, *, fixture_only):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.monitor = monitor
        self.fixture_only = fixture_only
        self.window_count = self.chain_count = 0

    def publish(self, name, payload):
        require(name and '/' not in name and '\\' not in name and ':' not in name
                and name not in ('.', '..') and Path(name).name == name, 'Confined milestone filename')
        self.monitor.reserve_export(len(payload))
        path, pending = self.output/name, self.output/(name+'.pending')
        require(not path.exists(), 'Milestone destination already exists')
        with pending.open('xb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        self.monitor.check('milestone_saved_before_publication')
        os.link(pending, path)
        try:
            self.monitor.check('milestone_published')
        except BaseException:
            path.unlink()
            raise
        pending.unlink()
        return dict(path=name, sha256=core.file_hash(path), bytes=path.stat().st_size)

    def json(self, name, value):
        value = {**value, 'schema': JOURNAL_SCHEMA, 'fixture_only': self.fixture_only}
        return self.publish(name, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf-8'))

    def begin_window(self, metadata):
        number = self.window_count + 1
        require(number == 1, 'Only one cold batch4 window admitted')
        self.json('window_%04d_started.json'%number, dict(status='WINDOW_STARTED_NOT_COMPLETE',
            window_number=number, actual_field_calls_before=self.monitor.field_calls, **metadata))
        return number

    def complete_window(self, number, array, metadata, seconds, calls):
        require(number == 1 and self.window_count == 0, 'Only one durable completed window')
        require(array.shape == SHAPE and array.dtype == np.float32 and np.isfinite(array).all(), 'Durable batch4 output dimensions')
        buffer = io.BytesIO(); np.savez(buffer, output=array)
        output = self.publish('window_0001_output.npz', buffer.getvalue())
        record = self.json('window_0001_complete.json', dict(status='WINDOW_COMPLETE_ONLY_NOT_EXPERIMENT_COMPLETE',
            window_number=number, actual_field_calls=self.monitor.field_calls, window_field_calls=calls,
            sampling_seconds=seconds, normalized_sha256=core.array_hash(array), output=output,
            resources=self.monitor.receipt(), **metadata))
        self.window_count += 1
        return record


def inspect_milestones(output, *, fixture_only=None):
    """Only complete new batch4 records are decoded, after SHA/byte gates."""
    output, windows = Path(output), []
    for path in sorted(output.glob('window_*_complete.json')):
        require(not path.is_symlink(), 'Regular completed window record')
        record = read_json(path)
        require(record['schema'] == JOURNAL_SCHEMA and type(record.get('fixture_only')) is bool,
                'New batch4 milestone schema')
        require(fixture_only is None or record['fixture_only'] is fixture_only, 'Fixture observation cannot become production')
        member = record['output']
        require(set(member) == {'path', 'sha256', 'bytes'}
                and member['path'] == 'window_0001_output.npz', 'Output binding escapes milestone directory')
        array_path = output/member['path']
        require(array_path.is_file() and not array_path.is_symlink() and type(member['bytes']) is int
                and array_path.stat().st_size == member['bytes'] <= CAPS['raw_export_bytes']
                and core.file_hash(array_path) == member['sha256'], 'Milestone output identity changed')
        with zipfile.ZipFile(array_path) as archive:
            entries = archive.infolist()
            require(len(entries) == 1 and entries[0].filename == 'output.npy' and not entries[0].flag_bits & 1
                    and entries[0].file_size <= np.prod(SHAPE)*4+16384, 'Bounded batch4 NPZ member')
        with np.load(array_path, allow_pickle=False, max_header_size=16384) as bank:
            require(set(bank.files) == {'output'}, 'Milestone NPZ schema')
            array = bank['output']
        require(array.shape == SHAPE and array.dtype == np.float32 and np.isfinite(array).all()
                and core.array_hash(array) == record['normalized_sha256'], 'Milestone output array identity')
        require(all(type(record.get(key)) is int for key in ('window_number', 'steps', 'seed', 'seed_base',
                    'window_index', 'repetition'))
                and record['status'] == 'WINDOW_COMPLETE_ONLY_NOT_EXPERIMENT_COMPLETE'
                and record['window_number'] == 1 and record['steps'] == 50 and record['seed'] == record['seed_base'] == 144123
                and record['window_index'] == record['repetition'] == 0 and record['kind'] == 'cold_cost_probe'
                and record['own_history'] is False and record['warmup'] is False
                and type(record['window_field_calls']) is int and record['window_field_calls'] == 200
                and type(record['actual_field_calls']) is int and record['actual_field_calls'] == 200
                and type(record['sampling_seconds']) in (int, float) and math.isfinite(record['sampling_seconds'])
                and record['sampling_seconds'] > 0, 'Fixed cold batch4 milestone timing/NFE/schedule')
        windows.append(record)
    require(len(windows) <= 1, 'At most one completed batch4 window')
    return windows


def validate_resource_snapshot(value):
    require(isinstance(value, dict), 'Resource snapshot object required')
    for name in ('actual_field_calls', 'raw_export_bytes', 'peak_cuda_allocated_bytes',
                 'peak_cuda_reserved_bytes', 'peak_host_rss_bytes'):
        require(type(value.get(name)) is int and value[name] >= 0, 'Resource snapshot integer: ' + name)
    require(value['actual_field_calls'] == 200 and value['raw_export_bytes'] <= CAPS['raw_export_bytes']
            and value['peak_cuda_allocated_bytes'] <= CAPS['cuda_allocated_bytes']
            and value['peak_host_rss_bytes'] <= CAPS['host_rss_bytes']
            and value['peak_cuda_reserved_bytes'] >= value['peak_cuda_allocated_bytes'], 'Resource snapshot bounds')
    seconds = value.get('inclusive_elapsed_seconds')
    require(type(seconds) in (int, float) and math.isfinite(seconds) and 0 <= seconds < CAPS['wall_seconds'],
            'Resource snapshot inclusive deadline')


def validate_probe_result(value, window_binding, sampling_seconds):
    require(value.get('status') == 'BATCH4_COLD_WINDOW_COMPLETE_REQUIRES_PARENT_CLEANUP'
            and value.get('timing_scope') == TIMING_SCOPE and value.get('window') == window_binding
            and type(value.get('sampling_seconds')) in (int, float)
            and value['sampling_seconds'] == sampling_seconds, 'Sealed worker timing/window binding')
    for key, expected in (('field_calls', 200), ('raw_coordinate_count', 26112), ('seed', 144123),
                          ('steps', 50), ('window_index', 0), ('warmups', 0), ('repetitions', 1),
                          ('optimizer_updates', 0), ('model_updates', 0)):
        require(type(value.get(key)) is int and value[key] == expected, 'Sealed worker integer: ' + key)
    require(value.get('output_shape') == list(SHAPE)
            and value.get('model_hash_before') == value.get('model_hash_after') == EXPECTED_ENCODER
            and value.get('gradients_absent') is True and value.get('state_unchanged') is True
            and value.get('bitwise_first_window_replay') is True and value.get('normalized_sha256') == EXPECTED_HASH
            and value.get('optimizer_constructed') is False and value.get('training_authorized') is False,
            'Sealed readonly/replay identity mismatch')
    validate_resource_snapshot(value.get('resources'))
    stages = value.get('sampling_substage_seconds')
    require(isinstance(stages, dict) and stages.get('synchronized_sampling') == sampling_seconds
            and all(type(seconds) in (int, float) and math.isfinite(seconds) and 0 <= seconds < CAPS['wall_seconds']
                    for seconds in stages.values()), 'Sealed sampling phase durations')


def publish_json(path, value, monitor):
    """Budget actual encoded root JSON with exclusive, durable publication."""
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf-8')
    monitor.reserve_export(len(payload))
    path, pending = Path(path), Path(path).with_name(Path(path).name+'.pending')
    require(not path.exists(), 'Root artifact refuses overwrite')
    with pending.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    monitor.check('root_artifact_saved')
    os.link(pending, path)
    try:
        monitor.check('root_artifact_published')
    except BaseException:
        path.unlink()
        raise
    pending.unlink()


def publish_finish(path, value, monitor):
    """Final finish publication with no heartbeat after the last reported seq.

    Caller predicts the one heartbeat emitted by reserve_export. Direct wall
    and owned-stop checks after the write avoid creating a later heartbeat.
    """
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf-8')
    monitor.reserve_export(len(payload))
    path, pending = Path(path), Path(path).with_name(Path(path).name+'.pending')
    require(not path.exists(), 'Finish refuses overwrite')
    def admitted():
        require(monitor.clock()-monitor.started < monitor.caps['wall_seconds'], 'Inclusive deadline during finish publication')
        require(monitor.stop_reader is None or not monitor.stop_reader(), 'Owned stop during finish publication')
    admitted()
    with pending.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    admitted(); os.link(pending, path)
    try:
        admitted()
    except BaseException:
        path.unlink()
        raise
    pending.unlink()


class ProbeMonitor(core.BudgetMonitor):
    def before_forward(self, *unused):
        # The base admission increments the registered pre-hook count once.
        super().before_forward(*unused)
        # Publish every actual registered call number; an interrupted call is
        # labelled entered, and is never a completed sampler observation.
        self.check('sampling_nfe_entered_%03d' % self.field_calls)


def bounded_replace_telemetry(path, value, *, started, stop_reader,
                              clock=time.monotonic, sleeper=time.sleep,
                              replace=None, windows=None):
    """Bounded Windows sharing retries consume the original worker wall budget.

    A retry is only one filesystem operation, never another model job. Direct
    wall/stop checks deliberately avoid monitor.check(), whose heartbeat would
    recursively invoke this writer. Other errors and persistent failures escape.
    """
    replace = os.replace if replace is None else replace
    windows = os.name == 'nt' if windows is None else windows
    temporary = Path(path).with_name(Path(path).name + '.' + uuid.uuid4().hex + '.tmp')
    waits = HEARTBEAT_WRITE_POLICY['retry_wait_seconds']
    def admitted():
        require(clock() - started < CAPS['wall_seconds'], 'Inclusive wall budget exhausted while saving heartbeat')
        require(not stop_reader(), 'Owned supervisor requested stop while saving heartbeat')
    try:
        admitted()
        core.write_new_json(temporary, value)
        for attempt in range(HEARTBEAT_WRITE_POLICY['maximum_replace_attempts']):
            admitted()
            try:
                replace(temporary, path)
                return attempt + 1
            except OSError as error:
                winerror = getattr(error, 'winerror', None)
                transient = windows and (winerror in HEARTBEAT_WRITE_POLICY['transient_windows_errors']
                    or (winerror is None and error.errno in (errno.EACCES, errno.EPERM)))
                if not transient or attempt == len(waits):
                    raise
                admitted()
                require(clock() - started + waits[attempt] < CAPS['wall_seconds'],
                        'Inclusive wall budget cannot admit heartbeat retry wait')
                sleeper(waits[attempt])
                admitted()
    finally:
        if temporary.exists():
            temporary.unlink()


def run_probe(bank, archived_bank, backend, monitor, journal, *, clock=time.monotonic):
    require(set(archived_bank) == {'seed144123', 'seed244123'}, 'Fixed archived batch4 seed keys')
    archived = np.asarray(archived_bank['seed144123'])
    require(archived.shape == (4, 16, 34, 192) and archived.dtype == np.float32
            and np.isfinite(archived).all(), 'Archived original batch4 E9 bank schema')
    expected = archived[:, 0]
    require(core.array_hash(expected) == EXPECTED_HASH, 'Archived batch4 first-window raw identity')
    phase_seconds = {}
    phase_start = clock()
    monitor.check('model_hash_before')
    state_before = backend.state_hash()
    require(state_before == EXPECTED_ENCODER, 'Historical E9 encoder before sampling differs')
    monitor.check('model_hash_before_complete')
    journal.json('model_identity_before.json', dict(status='MODEL_IDENTITY_BEFORE_SAMPLING',
                 model_hash_before=state_before, optimizer_updates=0))
    phase_seconds['model_hash_before_and_seal'] = clock() - phase_start
    metadata = dict(steps=50, seed=144123, seed_base=144123, window_index=0,
                    repetition=0, kind='cold_cost_probe', own_history=False, warmup=False)
    number = journal.begin_window(metadata)
    phase_start = clock()
    monitor.check('condition_prepare')
    prepared = backend.prepare(0, None)
    backend.seed(144123)
    backend.synchronize()
    phase_seconds['condition_prepare_seed_initial_synchronize'] = clock() - phase_start
    started = clock()
    count_before = monitor.field_calls
    prediction = backend.sample(50, prepared)
    backend.synchronize()
    seconds = clock() - started
    calls = monitor.field_calls - count_before
    monitor.check('sample_complete')
    require(calls == 200 and monitor.field_calls == 200, 'Exactly 200 observed RK4 field calls required')
    require(math.isfinite(seconds) and seconds > 0, 'Positive synchronized sampling seconds required')
    phase_seconds['synchronized_sampling'] = seconds
    phase_start = clock()
    array = np.asarray(backend.to_numpy(prediction))
    require(array.shape == SHAPE and array.dtype == np.float32
            and np.isfinite(array).all(), 'Finite float32[4,34,192] output required')
    array = array.copy()
    phase_seconds['d2h_shape_validation_and_copy'] = clock() - phase_start
    phase_start = clock()
    # Persist the successful sampling immediately, before potentially expensive
    # model hashing, source validation, replay judgement or cleanup.
    saved = journal.complete_window(number, array, metadata, seconds, calls)
    phase_seconds['durable_window_output_and_record'] = clock() - phase_start
    phase_start = clock()
    replay = core.same_float32_bytes(array, expected)
    journal.json('first_window_replay.json', dict(status='REPLAY_ACCEPTED' if replay else 'REPLAY_REJECTED',
        bitwise_first_window_replay=replay, actual_field_calls=monitor.field_calls,
        normalized_sha256=core.array_hash(array), expected_normalized_sha256=EXPECTED_HASH))
    require(replay, 'Cold first-window bitwise replay differs')
    backend.assert_readonly()
    monitor.check('model_hash_after')
    state_after = backend.state_hash()
    monitor.check('model_hash_after_complete')
    require(state_before == state_after == EXPECTED_ENCODER, 'Model parameters or buffers changed')
    phase_seconds['replay_readonly_model_hash_after_and_seal'] = clock() - phase_start
    result = dict(status='BATCH4_COLD_WINDOW_COMPLETE_REQUIRES_PARENT_CLEANUP', field_calls=200,
                  sampling_seconds=seconds, timing_scope=TIMING_SCOPE,
                  output_shape=list(SHAPE), raw_coordinate_count=26112,
                  seed=144123, steps=50, window_index=0, warmups=0, repetitions=1,
                  model_hash_before=state_before, model_hash_after=state_after,
                  state_unchanged=True, gradients_absent=True,
                  bitwise_first_window_replay=True, normalized_sha256=core.array_hash(array),
                  optimizer_constructed=False, optimizer_updates=0, model_updates=0,
                  training_authorized=False, resources=monitor.receipt(), window=saved)
    result['sampling_substage_seconds'] = phase_seconds
    journal.json('readonly_replay_complete.json', result)
    return result


def worker(protocol_path, output):
    # Reject CPU-prepared/unready entry before any journal or heartbeat writes,
    # even if a caller supplied a syntactically valid owned-worker environment.
    admitted = validate_protocol(protocol_path, verify_files=False, require_ready=True)
    core.require_execution_ready(admitted)
    output = confined_output(output)
    require(os.environ.get('DIFFSHEG_SUPERVISOR_DIR') == str(output)
            and bool(os.environ.get('DIFFSHEG_SUPERVISOR_NONCE')), 'Owned worker nonce/scope required')
    nonce = os.environ['DIFFSHEG_SUPERVISOR_NONCE']
    started = float(os.environ['DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC'])
    seq = 0
    monitor = None
    def heartbeat(stage, resources, now):
        nonlocal seq
        seq += 1
        bounded_replace_telemetry(output / 'heartbeat.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), seq=seq, case_id=CASE_ID, stage=stage, monotonic_seconds=now,
            cuda_allocated_bytes=resources['cuda_allocated_bytes'], cuda_reserved_bytes=resources['cuda_reserved_bytes'],
            cpu_gradient_storage_bytes=0, optimizer_updates=0), started=started,
            stop_reader=lambda: (output / 'stop_requested.json').exists())
    monitor = ProbeMonitor(started=started, caps=CAPS, heartbeat=heartbeat,
                           stop_reader=lambda: (output / 'stop_requested.json').exists())
    monitor.check('loading_before_protocol_validation')
    backend = None
    phase_seconds = {}
    journal = Batch4Journal(output / 'milestones', monitor, fixture_only=False)
    try:
        phase_start = time.monotonic()
        original_sha = core.file_hash(protocol_path)
        protocol = validate_protocol(protocol_path, check=lambda: monitor.check('input_identity_hashing'))
        core.require_execution_ready(protocol)
        phase_seconds['worker_initial_identity_validation'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        bank, archive = contract_module().load_bank(protocol, root=ROOT,
                                                    check=lambda: monitor.check('bank_load'))
        phase_seconds['bank_load_and_validation'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        backend = Batch4TorchBackend(protocol['backend_identity_protocol'], bank, monitor)
        phase_seconds['framework_checkpoint_model_features_initialization'] = time.monotonic() - phase_start
        journal.json('backend_ready.json', dict(status='BACKEND_READY_NO_SAMPLING_YET',
                     phase_seconds=phase_seconds, actual_field_calls=0, resources=monitor.receipt()))
        phase_start = time.monotonic()
        result = run_probe(bank, archive, backend, monitor, journal)
        phase_seconds['single_window_and_durable_evidence'] = time.monotonic() - phase_start
        expected_model = protocol['backend_identity_protocol']['historical_identity']['encoder_state_sha256']
        require(result['model_hash_before'] == result['model_hash_after'] == expected_model, 'Loaded encoder identity differs')
        # Rehash frozen files after sampling, within the same inclusive budget.
        phase_start = time.monotonic()
        current = validate_protocol(protocol_path, check=lambda: monitor.check('final_identity_hashing'))
        require(current == protocol and core.file_hash(protocol_path) == original_sha, 'Raw protocol changed during run')
        phase_seconds['worker_final_identity_validation'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        backend.assert_readonly()
        backend.close()
        backend = None
        monitor.check('cleanup_complete')
        phase_seconds['backend_readonly_cleanup'] = time.monotonic() - phase_start
        result['worker_phase_seconds'] = phase_seconds
        journal.json('worker_sampling_report.json', {**result, 'protocol_sha256': original_sha,
                      'nonce': nonce, 'worker_pid': os.getpid(), 'resources': monitor.receipt()})
        publish_json(output / 'worker_report.json', {**result,
            'protocol_sha256': original_sha, 'nonce': nonce, 'worker_pid': os.getpid(), 'resources': monitor.receipt()}, monitor)
        monitor.check('worker_finished')
        # reserve_export emits exactly one last heartbeat before writing finish.
        publish_finish(output / 'worker_finish.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), status='WORKER_COMPLETE_REQUIRES_REVIEW', case_ids=[CASE_ID],
            optimizer_updates=0, training_authorized=False, heartbeat_seq=seq+1), monitor)
    except BaseException as error:
        # Exclusive failure is independent of an exhausted cooperative budget.
        # It never promotes pending/unsealed data to completed observations.
        core.write_new_json(output / 'failure.json', dict(status=PARTIAL, error_type=type(error).__name__,
            error=str(error), resources=monitor.receipt(), optimizer_updates=0,
            completed_worker_phase_seconds=phase_seconds,
            training_authorized=False, automatic_retries=0, budget_extension=False))
        if backend is not None:
            try:
                backend.close()
            except BaseException as cleanup_error:
                core.write_new_json(output / 'worker_cleanup_failure.json', dict(
                    error_type=type(cleanup_error).__name__, error=str(cleanup_error), status=PARTIAL))
        raise


def terminal_manifest(output, protocol_path, receipt, *, started, clock=time.monotonic, fixture_only=False):
    """Parent seals only after owned cleanup; post-stop bookkeeping cannot PASS."""
    entered = clock()
    output = Path(output)
    journal_dir = output / 'milestones'
    windows = inspect_milestones(journal_dir, fixture_only=fixture_only) if journal_dir.exists() else []
    protocol_sha = core.file_hash(protocol_path)
    require(len(windows) <= 1, 'Unexpected additional windows')
    report_path = output / 'worker_report.json'
    complete = False
    result = read_json(report_path) if report_path.exists() else None
    replay_path = journal_dir / 'first_window_replay.json'
    replay_record = read_json(replay_path) if replay_path.exists() else None
    readonly_path = journal_dir / 'readonly_replay_complete.json'
    readonly_record = read_json(readonly_path) if readonly_path.exists() else None
    before_path = journal_dir / 'model_identity_before.json'
    before_record = read_json(before_path) if before_path.exists() else None
    observed_replay = replay_record.get('bitwise_first_window_replay') if replay_record else None
    observed_unchanged = readonly_record.get('state_unchanged') if readonly_record else None
    expected_encoder = EXPECTED_ENCODER
    for record in (replay_record, readonly_record, before_record):
        if record is not None:
            require(record.get('schema') == JOURNAL_SCHEMA and record.get('fixture_only') is fixture_only,
                    'Parent accepts only this new journal/provenance')
    if readonly_record is not None:
        require(readonly_record.get('field_calls') == 200
                and readonly_record.get('model_hash_before') == readonly_record.get('model_hash_after') == expected_encoder
                and readonly_record.get('gradients_absent') is True
                and readonly_record.get('state_unchanged') is True
                and readonly_record.get('bitwise_first_window_replay') is True
                and readonly_record.get('normalized_sha256') == EXPECTED_HASH, 'Sealed readonly/replay identity mismatch')
        require(len(windows) == 1, 'Readonly acceptance requires a completed window')
    if windows:
        window_path = journal_dir / 'window_0001_complete.json'
        window_binding = dict(path=window_path.name, sha256=core.file_hash(window_path), bytes=window_path.stat().st_size)
        validate_resource_snapshot(windows[0].get('resources'))
        if readonly_record is not None:
            validate_probe_result(readonly_record, window_binding, windows[0]['sampling_seconds'])
        if result is not None:
            validate_probe_result(result, window_binding, windows[0]['sampling_seconds'])
    if observed_replay is True:
        require(replay_record.get('status') == 'REPLAY_ACCEPTED'
                and type(replay_record.get('actual_field_calls')) is int and replay_record['actual_field_calls'] == 200
                and replay_record.get('normalized_sha256') == replay_record.get('expected_normalized_sha256') == EXPECTED_HASH,
                'Replay acceptance raw identity/count differs')
    if before_record is not None:
        require(before_record.get('status') == 'MODEL_IDENTITY_BEFORE_SAMPLING'
                and before_record.get('model_hash_before') == EXPECTED_ENCODER
                and type(before_record.get('optimizer_updates')) is int and before_record['optimizer_updates'] == 0,
                'Historical model before identity differs')
    started_record = read_json(output / 'execution_started.json')
    require(started_record['protocol_sha256'] == protocol_sha, 'Parent raw protocol identity changed')
    if result is not None:
        complete = (receipt.get('completed') is True and receipt.get('cleanup_verified') is True
                    and receipt.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW'
                    and result.get('protocol_sha256') == protocol_sha and len(windows) == 1
                    and result.get('field_calls') == 200 and result.get('bitwise_first_window_replay') is True
                    and result.get('state_unchanged') is True and result.get('gradients_absent') is True
                    and result.get('model_hash_before') == result.get('model_hash_after') == EXPECTED_ENCODER
                    and result.get('normalized_sha256') == EXPECTED_HASH
                    and result.get('optimizer_updates') == 0 and result.get('model_updates') == 0
                    and result.get('training_authorized') is False
                    and result.get('optimizer_constructed') is False
                    and result.get('output_shape') == list(SHAPE) and result.get('raw_coordinate_count') == 26112
                    and result.get('seed') == 144123 and result.get('steps') == 50
                    and result.get('window_index') == 0 and result.get('warmups') == 0 and result.get('repetitions') == 1
                    and receipt.get('optimizer_updates') == 0 and receipt.get('training_authorized') is False
                    and type(receipt.get('optimizer_updates')) is int
                    and all(type(receipt.get(field, [])) is list and not receipt.get(field, [])
                            for field in ('remaining_running_pids', 'remaining_zombie_pids', 'cleanup_errors'))
                    and observed_replay is True and observed_unchanged is True
                    and before_record is not None
                    and not any((output/name).exists() for name in ('failure.json', 'worker_cleanup_failure.json',
                        'parent_failure.json', 'stop_requested.json'))
                    and not any(output.rglob('*.pending'))
                    and clock() - started < CAPS['wall_seconds'])
    if complete:
        finish = output / 'worker_finish.json'
        require(finish.is_file() and core.file_hash(finish) == receipt['finish_sha256'], 'Parent finish binding mismatch')
        finish_value = read_json(finish)
        require(finish_value.get('schema_version') == 1 and finish_value.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW'
                and finish_value.get('nonce') == receipt.get('nonce') == result.get('nonce')
                and isinstance(finish_value.get('nonce'), str) and bool(finish_value['nonce'])
                and type(finish_value.get('pid')) is int and finish_value['pid'] > 0
                and type(receipt.get('pid')) is int and receipt['pid'] > 0
                and type(receipt.get('telemetry_pid')) is int and receipt['telemetry_pid'] > 0
                and type(result.get('worker_pid')) is int
                and finish_value.get('pid') == receipt['telemetry_pid'] == result.get('worker_pid')
                and type(finish_value.get('heartbeat_seq')) is int and finish_value['heartbeat_seq'] > 0
                and type(receipt.get('heartbeat_seq')) is int and finish_value.get('heartbeat_seq') == receipt.get('heartbeat_seq')
                and finish_value.get('case_ids') == [CASE_ID]
                and type(finish_value.get('optimizer_updates')) is int and finish_value.get('optimizer_updates') == 0
                and finish_value.get('training_authorized') is False,
                'Owned finish identity/heartbeat/read-only join')
        require(windows[0]['normalized_sha256'] == EXPECTED_HASH
                and windows[0]['steps'] == 50 and windows[0]['seed'] == 144123
                and windows[0]['window_index'] == 0 and windows[0]['window_field_calls'] == 200
                and windows[0]['actual_field_calls'] == 200, 'Parent cold-window binding mismatch')
    inventory = {}
    for path in sorted(output.rglob('*')):
        require(not path.is_symlink(), 'Terminal inventory refuses symlink')
        if path.is_file() and not path.name.endswith('.pending'):
            name = path.relative_to(output).as_posix()
            inventory[name] = dict(path=name, sha256=core.file_hash(path), bytes=path.stat().st_size)
    value = dict(schema=SCHEMA, fixture_only=fixture_only, status=COMPLETE if complete else PARTIAL,
        completed=complete, cleanup_verified=receipt.get('cleanup_verified') is True,
        protocol_sha256=protocol_sha, supervisor_status=receipt.get('status'), stop_reason=receipt.get('stop_reason'),
        completed_windows=len(windows), actual_field_calls=200 if complete else None,
        proven_field_calls_through_last_completed_window=windows[-1]['actual_field_calls'] if windows else 0,
        incomplete_hook_calls='Entered pre-hook calls are progress only; unfinished forwards/sampler remain unproven',
        sampling_seconds=windows[0]['sampling_seconds'] if windows else None, timing_scope=TIMING_SCOPE,
        output_shape=list(SHAPE), raw_coordinate_count=26112,
        seed=144123, steps=50, window_index=0, warmups=0, repetitions=1,
        bitwise_first_window_replay=observed_replay, state_unchanged=observed_unchanged,
        replay_acceptance_provenance='milestones/first_window_replay.json' if replay_record else None,
        readonly_acceptance_provenance='milestones/readonly_replay_complete.json' if readonly_record else None,
        model_hash_before=(readonly_record or before_record or {}).get('model_hash_before'),
        model_hash_after=(readonly_record or {}).get('model_hash_after'),
        optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False,
        quality_comparison_accepted=False, scientific_acceptance=False,
        pending_files=[p.relative_to(output).as_posix() for p in sorted(output.rglob('*.pending'))],
        inventory=inventory, inclusive_elapsed_seconds=clock() - started,
        terminal_bookkeeping_seconds=clock() - entered)
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) + len(payload) <= CAPS['raw_export_bytes'], 'Terminal export cap')
    path = output / 'terminal_manifest.json'
    pending = output / 'terminal_manifest.json.pending'
    with pending.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    # Bookkeeping may persist a PARTIAL after a stop, but no complete name can
    # be admitted beyond the original inclusive budget.
    if complete and clock() - started >= CAPS['wall_seconds']:
        value.update(status=PARTIAL, completed=False, actual_field_calls=None,
                     stop_reason='INCLUSIVE_DEADLINE_DURING_PARENT_PUBLICATION',
                     inclusive_elapsed_seconds=clock() - started)
        pending.unlink()
        payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
        with pending.open('xb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    os.link(pending, path)
    if value['completed'] and clock() - started >= CAPS['wall_seconds']:
        path.unlink()
        # Leave pending for inspection, never expose a late complete.
        raise core.IncompleteRun('Inclusive deadline at final publication; only pending terminal remains')
    pending.unlink()
    return value


def execute(protocol_path, output):
    started = time.monotonic()
    protocol_path = Path(protocol_path).resolve()
    monitor = core.BudgetMonitor(started=started, caps=CAPS)
    protocol = validate_protocol(protocol_path, check=lambda: monitor.check('parent_identity_hashing'))
    core.require_execution_ready(protocol)
    output = confined_output(output)
    output.mkdir(parents=True, exist_ok=False)
    core.write_new_json(output / 'execution_started.json', dict(status='IN_PROGRESS_NOT_ACCEPTED',
        schema=SCHEMA, protocol_sha256=core.file_hash(protocol_path), started_monotonic=started,
        parent_initial_validation_seconds=time.monotonic() - started,
        spec=protocol['spec'], resource_caps=CAPS, optimizer_updates=0, training_authorized=False))
    from utils.rollout_process_supervisor import supervise_worker
    receipt = supervise_worker([sys.executable, '-B', str(Path(__file__).resolve()),
        '--protocol', str(protocol_path), '--worker', '--output', str(output)], output,
        dict(wall_time_seconds=120, case_wall_time_seconds=120, host_rss_bytes=8 << 30,
             cuda_allocated_bytes=2 << 30, cpu_gradient_storage_bytes=1,
             case_ids=[CASE_ID], aggregate_started_monotonic=started), cwd=ROOT)
    try:
        return terminal_manifest(output, protocol_path, receipt, started=started)
    except BaseException as error:
        core.write_new_json(output / 'parent_failure.json', dict(status=PARTIAL,
            error_type=type(error).__name__, error=str(error), cleanup_verified=receipt.get('cleanup_verified'),
            optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prepare-from-backend', type=Path,
                        help='CPU-only preparation from an unready archived backend protocol')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(sum(bool(x) for x in (args.prepare_from_backend, args.execute, args.worker)) <= 1, 'Choose one mode')
    if args.prepare_from_backend:
        backend = core.contract_module().validate_protocol(args.prepare_from_backend, root=ROOT)
        require(backend['execution_ready'] is False and backend['target_preflight'] is None,
                'Preparation only admits CPU prepared backend; no target proof reuse')
        protocol = make_protocol(backend)
        args.protocol.parent.mkdir(parents=True, exist_ok=True)
        core.write_new_json(args.protocol, protocol)
        validate_protocol(args.protocol)
        print(json.dumps(dict(status='CPU_BATCH4_COST_PROBE_PREPARED_NOT_EXECUTABLE', protocol_sha256=core.file_hash(args.protocol),
              execution_ready=False, output_written=True, model_calls=0, checkpoint_loaded=False)))
    elif args.execute or args.worker:
        args.output = args.output or ROOT/OUT_REL/'runtime'
        if args.worker:
            worker(args.protocol, args.output)
        else:
            result = execute(args.protocol, args.output)
            print(json.dumps(result, sort_keys=True))
    else:
        protocol = validate_protocol(args.protocol)
        print(json.dumps(dict(status='PROTOCOL_VALIDATED_NO_EXECUTION', execution_ready=protocol['execution_ready'],
              torch_imported='torch' in sys.modules, checkpoint_loaded=False, model_calls=0,
              output_written=False, training_authorized=False, optimizer_updates=0)))


if __name__ == '__main__':
    main()
