"""A versioned, one-shot cold RK4/50 window cost probe.

The default validates only, without Torch, model imports or output. Execution
uses a fresh owned worker, the frozen E167 backend, and durable observations.
It is only a two-clip, one-window replay/cost observation, never a quality or
whole-chain efficiency comparison. No automatic retry or budget extension.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import errno
from pathlib import Path
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'assets') not in sys.path:
    sys.path.insert(0, str(ROOT / 'assets'))
from assets import run_e9_solver_comparison as core

SCHEMA = 'e9_single_window_cost_probe_v2'
OUT_REL = 'bvh_output/official_diffsheg/e9_single_window_cost_probe_v2'
DESIGN_REL = 'logs/e167_solver_comparison_local_gpu_20261011/single_window_cost_probe_design_v1.json'
DURABLE_REL = 'logs/e167_solver_comparison_local_gpu_20261011/run_e167_observable_v2.py'
NEW_SOURCES = ('assets/run_e9_single_window_cost_probe_v2.py',
               'tests/regression/e9_single_window_cost_probe_v2_checks.py', DURABLE_REL)
HEARTBEAT_WRITE_POLICY = dict(maximum_replace_attempts=5,
    retry_wait_seconds=[.005, .01, .02, .04], transient_windows_errors=[5, 32, 33],
    same_inclusive_wall_deadline=True, owned_stop_checked=True,
    model_job_retries=0, persistent_failure='FAIL_CLOSED')
CAPS = dict(wall_seconds=120, field_calls=200, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
CASE_ID = 'e9_single_cold_window_cost_probe'
EXPECTED_HASH = '7770739533a1b1547dd92685c6f33c8b58d6737b83e9c238445c8cf92b829e6d'
SPEC = dict(seed=144123, window_index=0, steps=50, solver='rk4', shape=[2, 34, 192],
            warmups=0, repetitions=1, expected_field_calls=200,
            expected_output_raw_sha256=EXPECTED_HASH, own_history=False,
            training_authorized=False, optimizer_updates=0, automatic_retries=0,
            budget_extension=False)
TIMING_SCOPE = ('Synchronized first sampling using precomputed Mel/HuBERT; includes '
                'first-sampling kernels and observer overhead; excludes loading, '
                'condition preparation, D2H and durable saves. All excluded stages '
                'remain in the inclusive 120-second wall budget.')
COMPLETE = 'COMPLETE_COLD_WINDOW_COST_PROBE_REQUIRES_REVIEW'
PARTIAL = 'PARTIAL_NO_COMPLETE_SCIENTIFIC_RESULT'


def require(value, message):
    if not value:
        raise core.IncompleteRun(message)


def durable_module():
    spec = importlib.util.spec_from_file_location('e167_durable_for_single_cost_probe', ROOT / DURABLE_REL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, 'Duplicate JSON field')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs,
                      parse_constant=lambda _: require(False, 'Nonfinite JSON'))


def make_protocol(backend_protocol, *, root=ROOT):
    """CPU preparation from a freshly verified, separately saved target identity."""
    contract = core.contract_module()
    contract.validate_structure(backend_protocol, root=root, verify_files=True)
    if backend_protocol['execution_ready']:
        core.require_execution_ready(backend_protocol)
        core.verify_target_stop_proof(backend_protocol, root=root)
    design = read_json(Path(root) / DESIGN_REL)
    require(design['frozen_E167_sources'] == backend_protocol['source_hashes'], 'Backend differs from the 80 frozen sources')
    require(design['input_bindings'] == backend_protocol['inputs'], 'Backend inputs differ from frozen design')
    require(design['expected_output_raw_sha256'] == EXPECTED_HASH, 'Design replay identity')
    sources = dict(design['frozen_E167_sources'])
    sources.update({rel: contract.sha256_file(Path(root) / rel) for rel in NEW_SOURCES})
    require(sources[DURABLE_REL] == design['observable_runner_sha256'], 'Durable helper drift')
    return dict(schema=SCHEMA, status=('FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN'
                if backend_protocol['execution_ready'] else 'CPU_ONLY_PREPARED_NOT_EXECUTABLE'),
                execution_ready=backend_protocol['execution_ready'],
                target_preflight=copy.deepcopy(backend_protocol['target_preflight']),
                output_dir=OUT_REL, spec=copy.deepcopy(SPEC), resource_caps=copy.deepcopy(CAPS),
                timing_scope=TIMING_SCOPE, heartbeat_write_policy=copy.deepcopy(HEARTBEAT_WRITE_POLICY),
                design=contract.binding(DESIGN_REL, root),
                source_hashes=sources, backend_identity_protocol=copy.deepcopy(backend_protocol),
                scientific_scope=design['scientific_scope'])


def validate_protocol(path, *, root=ROOT, verify_files=True, check=None):
    check = check or (lambda: None)
    check()
    value = read_json(path)
    keys = {'schema', 'status', 'execution_ready', 'target_preflight', 'output_dir', 'spec',
            'resource_caps', 'timing_scope', 'heartbeat_write_policy', 'design', 'source_hashes',
            'backend_identity_protocol', 'scientific_scope'}
    require(set(value) == keys and value['schema'] == SCHEMA, 'Single-window protocol schema')
    require(value['output_dir'] == OUT_REL, 'Single-window output scope')
    contract = core.contract_module()
    require(contract.frozen_equal(value['spec'], SPEC) and contract.frozen_equal(value['resource_caps'], CAPS), 'Frozen probe spec/budget changed')
    require(value['timing_scope'] == TIMING_SCOPE, 'Timing scope changed')
    require(contract.frozen_equal(value['heartbeat_write_policy'], HEARTBEAT_WRITE_POLICY), 'Heartbeat write policy changed')
    backend = value['backend_identity_protocol']
    contract.validate_structure(backend, root=root, verify_files=verify_files, check=check)
    require(value['execution_ready'] == backend['execution_ready']
            and value['target_preflight'] == backend['target_preflight'], 'Nested target admission mismatch')
    require(value['status'] == ('FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN'
            if value['execution_ready'] else 'CPU_ONLY_PREPARED_NOT_EXECUTABLE'), 'Single-window admission status')
    require(value['design']['path'] == DESIGN_REL, 'Frozen design path')
    if verify_files:
        contract.verify_binding(value['design'], root, check=check)
    design = read_json(Path(root) / DESIGN_REL)
    require(value['scientific_scope'] == design['scientific_scope'], 'Scientific scope drift')
    require(backend['inputs'] == design['input_bindings'] and backend['source_hashes'] == design['frozen_E167_sources'], 'Frozen backend identity changed')
    sources = value['source_hashes']
    require(set(sources) == set(design['frozen_E167_sources']) | set(NEW_SOURCES), 'Probe source whitelist')
    require({k: sources[k] for k in design['frozen_E167_sources']} == design['frozen_E167_sources'], 'Frozen E167 source binding changed')
    require(sources[DURABLE_REL] == design['observable_runner_sha256'], 'Frozen durable helper hash')
    if verify_files:
        # This includes the checkpoint as streamed bytes, never deserialization.
        for member in backend['inputs'].values():
            contract.verify_binding(member, root, check=check)
        for rel, expected in sources.items():
            require(contract.sha256_file(contract.relative_path(rel, root), check=check) == expected, 'Probe source changed: ' + rel)
        if value['execution_ready']:
            core.verify_target_stop_proof(backend, root=root)
    check()
    return value


def confined_output(output, *, root=ROOT):
    root = Path(root).resolve()
    expected = root / OUT_REL / 'runtime'
    require(Path(output).absolute() == expected.absolute(), 'Only fresh single-window runtime is admitted')
    current = expected
    while current != root:
        require(not current.is_symlink(), 'Output ancestor symlink')
        current = current.parent
    require(expected.resolve() == expected.absolute(), 'Resolved output escapes fixed scope')
    return expected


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


def run_probe(bank, backend, monitor, journal, *, clock=time.monotonic):
    archived = np.asarray(bank['archived_e9'])
    require(archived.shape == core.OUTPUT_SHAPE and archived.dtype == np.float32
            and np.isfinite(archived).all(), 'Archived E9 bank schema')
    expected = archived[0, :, 0]
    require(core.array_hash(expected) == EXPECTED_HASH, 'Archived first-window raw identity')
    phase_seconds = {}
    phase_start = clock()
    monitor.check('model_hash_before')
    state_before = backend.state_hash()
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
    require(array.shape == core.SHAPE and array.dtype == np.float32
            and np.isfinite(array).all(), 'Finite float32[2,34,192] output required')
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
    require(state_before == state_after, 'Model parameters or buffers changed')
    phase_seconds['replay_readonly_model_hash_after_and_seal'] = clock() - phase_start
    result = dict(status='COLD_WINDOW_COMPLETE_REQUIRES_PARENT_CLEANUP', field_calls=200,
                  sampling_seconds=seconds, timing_scope=TIMING_SCOPE,
                  model_hash_before=state_before, model_hash_after=state_after,
                  state_unchanged=True, gradients_absent=True,
                  bitwise_first_window_replay=True, normalized_sha256=core.array_hash(array),
                  optimizer_constructed=False, optimizer_updates=0, model_updates=0,
                  training_authorized=False, resources=monitor.receipt(), window=saved)
    result['sampling_substage_seconds'] = phase_seconds
    journal.json('readonly_replay_complete.json', result)
    return result


def worker(protocol_path, output):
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
    journal = durable_module().DurableJournal(output / 'milestones', monitor, fixture_only=False)
    try:
        phase_start = time.monotonic()
        original_sha = core.file_hash(protocol_path)
        protocol = validate_protocol(protocol_path, check=lambda: monitor.check('input_identity_hashing'))
        core.require_execution_ready(protocol)
        phase_seconds['worker_initial_identity_validation'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        bank = core.contract_module().load_bank(protocol['backend_identity_protocol'], root=ROOT,
                                                check=lambda: monitor.check('bank_load'))
        phase_seconds['bank_load_and_validation'] = time.monotonic() - phase_start
        phase_start = time.monotonic()
        backend = core.TorchBackend(protocol['backend_identity_protocol'], bank, monitor)
        phase_seconds['framework_checkpoint_model_features_initialization'] = time.monotonic() - phase_start
        journal.json('backend_ready.json', dict(status='BACKEND_READY_NO_SAMPLING_YET',
                     phase_seconds=phase_seconds, actual_field_calls=0, resources=monitor.receipt()))
        phase_start = time.monotonic()
        result = run_probe(bank, backend, monitor, journal)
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
        core.write_new_json(output / 'worker_report.json', {**result,
            'protocol_sha256': original_sha, 'nonce': nonce, 'worker_pid': os.getpid(), 'resources': monitor.receipt()})
        monitor.check('worker_finished')
        core.write_new_json(output / 'worker_finish.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), status='WORKER_COMPLETE_REQUIRES_REVIEW', case_ids=[CASE_ID],
            optimizer_updates=0, training_authorized=False, heartbeat_seq=seq))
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
    windows = durable_module().inspect_milestones(journal_dir) if journal_dir.exists() else []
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
    expected_encoder = core.contract_module().HISTORICAL_IDENTITY['encoder_state_sha256']
    if readonly_record is not None:
        require(readonly_record.get('field_calls') == 200
                and readonly_record.get('model_hash_before') == readonly_record.get('model_hash_after') == expected_encoder
                and readonly_record.get('gradients_absent') is True
                and readonly_record.get('bitwise_first_window_replay') is True
                and readonly_record.get('normalized_sha256') == EXPECTED_HASH, 'Sealed readonly/replay identity mismatch')
    started_record = read_json(output / 'execution_started.json')
    require(started_record['protocol_sha256'] == protocol_sha, 'Parent raw protocol identity changed')
    if result is not None:
        complete = (receipt.get('completed') is True and receipt.get('cleanup_verified') is True
                    and receipt.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW'
                    and result.get('protocol_sha256') == protocol_sha and len(windows) == 1
                    and result.get('field_calls') == 200 and result.get('bitwise_first_window_replay') is True
                    and result.get('state_unchanged') is True and result.get('gradients_absent') is True
                    and result.get('model_hash_before') == result.get('model_hash_after')
                    and result.get('normalized_sha256') == EXPECTED_HASH
                    and result.get('optimizer_updates') == 0 and result.get('model_updates') == 0
                    and result.get('training_authorized') is False
                    and observed_replay is True and observed_unchanged is True
                    and clock() - started < CAPS['wall_seconds'])
    if complete:
        finish = output / 'worker_finish.json'
        require(finish.is_file() and core.file_hash(finish) == receipt['finish_sha256'], 'Parent finish binding mismatch')
        require(windows[0]['normalized_sha256'] == EXPECTED_HASH
                and windows[0]['steps'] == 50 and windows[0]['seed'] == 144123
                and windows[0]['window_index'] == 0 and windows[0]['window_field_calls'] == 200
                and windows[0]['actual_field_calls'] == 200, 'Parent cold-window binding mismatch')
    inventory = {}
    for path in sorted(output.rglob('*')):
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
        spec=SPEC, resource_caps=CAPS, optimizer_updates=0, training_authorized=False))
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
        print(json.dumps(dict(status='CPU_SINGLE_WINDOW_V2_PREPARED_NOT_EXECUTABLE', protocol_sha256=core.file_hash(args.protocol),
              execution_ready=False, output_written=True, model_calls=0, checkpoint_loaded=False)))
    elif args.execute or args.worker:
        require(args.output is not None, 'Fixed fresh output is required')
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
