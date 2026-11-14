"""One complete, read-only E9 RK4/50-versus-25 own-history quality comparison.

The default validates only. A separately frozen target protocol admits one
owned job; no training, continuation, automatic retry or budget extension.
Durable observations are not completion until the parent verifies cleanup.
"""
from __future__ import annotations

import argparse
import copy
import errno
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import run_e9_solver_comparison as core

SCHEMA = 'e9_solver_closed_loop_quality_first_v2'
OUT_REL = 'bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2'
DURABLE_REL = 'logs/e167_solver_comparison_local_gpu_20261011/run_e167_observable_v2.py'
HEARTBEAT_SOURCE_REL = 'assets/run_e9_single_window_cost_probe_v2.py'
NEW_SOURCES = ('assets/run_e9_solver_quality_first_v2.py',
    'tests/regression/e9_solver_quality_first_v2_checks.py',
    'assets/analyze_e9_solver_quality_first_v2.py',
    'tests/regression/e9_solver_quality_first_v2_metrics_checks.py',
    DURABLE_REL, HEARTBEAT_SOURCE_REL)
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
EXPECTED_CALLS = 9900
CASE_ID = 'e9_quality_first_readonly_sampling'
COMPLETE = 'COMPLETE_QUALITY_FIRST_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW'
PARTIAL = 'PARTIAL_NO_COMPLETE_SCIENTIFIC_RESULT'
SPEC = dict(solver='rk4', precision='float32', steps=[50, 25], seeds=[144123, 244123],
    clips=['2_scott_0_26_26', '4_lawrence_0_108_108'], batch_size=2, windows_per_chain=16,
    shape=[2, 34, 192], output_shape=[2, 2, 16, 34, 192], repetitions=1,
    warmups=[50, 25], completed_windows=66, completed_chains=4,
    field_calls_quality=9600, field_calls_warmups=300, field_calls_expected=9900,
    first_commit=[0, 30], later_commit=[20, 30], next_history=[10, 30], lookahead=[30, 34],
    committed_frames=180, paired_seed_rule='seed_base + window_index',
    schedule='50 warmup; both complete 50 chains; full bitwise replay gate; 25 warmup; both complete 25 chains',
    replay_gate='bitwise_all_windows_both_seeds_step50_before_any_step25', own_generated_history=True,
    postprocessing=dict(release_blend=0, angular_speed_limit=0, smoothing=0),
    optimizer_updates=0, training_authorized=False, sealed_holdout_read=False,
    automatic_retries=0, budget_extension=False, formal_main_table_admitted=False,
    default_promotion_authorized=False)
HEARTBEAT_WRITE_POLICY = dict(maximum_replace_attempts=5,
    retry_wait_seconds=[.005, .01, .02, .04], transient_windows_errors=[5, 32, 33],
    same_inclusive_wall_deadline=True, owned_stop_checked=True,
    model_job_retries=0, persistent_failure='FAIL_CLOSED')
TIMING_SCOPE = ('Synchronized sampler using precomputed Mel/HuBERT; excludes '
    'loading, condition preparation, D2H and durable saves; includes observer '
    'overhead. All excluded stages consume the inclusive 900-second budget. '
    'One repetition is descriptive timing only, not end-to-end latency.')
SCIENTIFIC_SCOPE = ('Fixed E9, two already-open training clips and two seeds; '
    'complete native RK4/50 and RK4/25 own-history chains, raw outputs. '
    'Windows and seeds are not independent source samples; no noninferiority, '
    'naturalness, population diversity, generalization or formal efficiency claim.')


def require(value, message):
    if not value:
        raise core.IncompleteRun(message)


def read_json(path):
    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, 'Duplicate JSON field')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs,
        parse_constant=lambda _: require(False, 'Nonfinite JSON'))


def durable_module():
    spec = importlib.util.spec_from_file_location('e167_durable_for_quality_first', ROOT / DURABLE_REL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_protocol(backend_protocol, *, root=ROOT):
    contract = core.contract_module()
    contract.validate_structure(backend_protocol, root=root, verify_files=True)
    if backend_protocol['execution_ready']:
        core.require_execution_ready(backend_protocol)
        core.verify_target_stop_proof(backend_protocol, root=root)
    sources = dict(backend_protocol['source_hashes'])
    sources.update({rel: contract.sha256_file(Path(root) / rel) for rel in NEW_SOURCES})
    return dict(schema=SCHEMA, output_dir=OUT_REL,
        status=('FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN' if backend_protocol['execution_ready']
                else 'CPU_ONLY_PREPARED_NOT_EXECUTABLE'),
        execution_ready=backend_protocol['execution_ready'],
        target_preflight=copy.deepcopy(backend_protocol['target_preflight']),
        spec=copy.deepcopy(SPEC), resource_caps=copy.deepcopy(CAPS),
        heartbeat_write_policy=copy.deepcopy(HEARTBEAT_WRITE_POLICY),
        timing_scope=TIMING_SCOPE, scientific_scope=SCIENTIFIC_SCOPE,
        source_hashes=sources, backend_identity_protocol=copy.deepcopy(backend_protocol))


def validate_protocol(path, *, root=ROOT, verify_files=True, check=None):
    check = check or (lambda: None)
    check()
    value = read_json(path)
    require(set(value) == {'schema', 'output_dir', 'status', 'execution_ready', 'target_preflight',
        'spec', 'resource_caps', 'heartbeat_write_policy', 'timing_scope', 'scientific_scope',
        'source_hashes', 'backend_identity_protocol'}, 'Quality-first protocol fields')
    require(value['schema'] == SCHEMA and value['output_dir'] == OUT_REL, 'Quality-first protocol scope')
    contract = core.contract_module()
    for field, expected in (('spec', SPEC), ('resource_caps', CAPS),
        ('heartbeat_write_policy', HEARTBEAT_WRITE_POLICY), ('timing_scope', TIMING_SCOPE),
        ('scientific_scope', SCIENTIFIC_SCOPE)):
        require(contract.frozen_equal(value[field], expected), 'Frozen quality-first field changed: ' + field)
    backend = value['backend_identity_protocol']
    contract.validate_structure(backend, root=root, verify_files=verify_files, check=check)
    require(value['execution_ready'] == backend['execution_ready']
        and value['target_preflight'] == backend['target_preflight'], 'Nested target admission differs')
    require(value['status'] == ('FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN' if value['execution_ready']
        else 'CPU_ONLY_PREPARED_NOT_EXECUTABLE'), 'Quality-first readiness status')
    sources = value['source_hashes']
    require(set(sources) == set(backend['source_hashes']) | set(NEW_SOURCES), 'Source whitelist differs')
    require({rel: sources[rel] for rel in backend['source_hashes']} == backend['source_hashes'],
            'Frozen backend source identity differs')
    if verify_files:
        for member in backend['inputs'].values():
            contract.verify_binding(member, root, check=check)
        for rel, expected in sources.items():
            require(contract.sha256_file(contract.relative_path(rel, root), check=check) == expected,
                    'Quality-first source changed: ' + rel)
        if value['execution_ready']:
            core.require_execution_ready(value)
            core.verify_target_stop_proof(backend, root=root)
    check()
    return value


def confined_output(output, *, root=ROOT):
    root = Path(root).resolve()
    expected = root / OUT_REL / 'runtime'
    require(Path(output).absolute() == expected.absolute(), 'Only fresh quality-first runtime admitted')
    current = expected
    while current != root:
        require(not current.is_symlink(), 'Output ancestor symlink')
        current = current.parent
    require(expected.resolve() == expected.absolute(), 'Resolved output leaves fixed scope')
    return expected


def bounded_replace_telemetry(path, value, *, started, stop_reader,
    clock=time.monotonic, sleeper=time.sleep, replace=None, windows=None):
    """Same bounded sharing policy as the frozen v2 writer, using this 900s cap.

    The original aggregate start is never reset. Filesystem retries cannot
    retry a model job or extend its deadline. Nontransient errors escape.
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


class QualityMonitor(core.BudgetMonitor):
    def before_forward(self, *unused):
        super().before_forward(*unused)
        self.check('sampling_nfe_entered_%05d' % self.field_calls)


def run_comparison(bank, backend, monitor, journal, *, clock=time.monotonic):
    """Injectable complete one-repeat schedule; every accepted window is sealed."""
    archived = np.asarray(bank['archived_e9'])
    require(archived.shape == core.OUTPUT_SHAPE and archived.dtype == np.float32
        and np.isfinite(archived).all(), 'Archived E9 output bank schema')
    outputs = {f'step_{steps}': np.full(core.OUTPUT_SHAPE, np.nan, np.float32) for steps in core.STEPS}
    completed = {f'step_{steps}': np.zeros((2, 16), bool) for steps in core.STEPS}
    timing = dict(status='WORKER_TIMING_DESCRIPTIVE_ONLY', repetitions=[], warmups=[],
        timing_scope=TIMING_SCOPE, timing_scope_id='sampling_precomputed_features',
        replay_accepted=False, model_updates=0, actual_field_calls=0,
        repeat_output_equality='NOT_EVALUATED_SINGLE_REPETITION')
    monitor.check('model_hash_before')
    state_before = backend.state_hash()
    monitor.check('model_hash_before_complete')
    journal.json('model_identity_before.json', dict(status='MODEL_IDENTITY_BEFORE_SAMPLING',
        model_hash_before=state_before, optimizer_updates=0))

    def sample_window(steps, seed, wi, prefix, *, kind, seed_base):
        metadata = dict(steps=steps, seed=seed, seed_base=seed_base, window_index=wi,
            repetition=0 if kind == 'chain' else None, kind=kind,
            own_history=kind == 'chain', prefix_raw_sha256=core.array_hash(prefix) if prefix is not None else None,
            commit_slice=[0, 30] if wi == 0 else [20, 30], lookahead_discarded=4)
        number = journal.begin_window(metadata)
        monitor.check('condition_prepare')
        prepared = backend.prepare(wi, None if prefix is None else prefix.copy())
        backend.seed(seed)
        backend.synchronize()
        entered, before = clock(), monitor.field_calls
        prediction = backend.sample(steps, prepared)
        backend.synchronize()
        seconds, calls = clock() - entered, monitor.field_calls - before
        monitor.check('sample_complete')
        require(calls == 4 * steps, 'Observed RK4 field calls differ')
        require(math.isfinite(seconds) and seconds > 0, 'Positive synchronized sampling duration required')
        array = np.asarray(backend.to_numpy(prediction))
        require(array.shape == core.SHAPE and array.dtype == np.float32
            and np.isfinite(array).all(), 'Finite float32[2,34,192] sampler output required')
        require(prefix is None or core.same_float32_bytes(array[:, :20], prefix),
                'Own-history prefix not preserved bitwise')
        array = array.copy()
        record = journal.complete_window(number, array, metadata, seconds, calls)
        return array, seconds, calls, record

    def warmup(steps):
        _, seconds, calls, _ = sample_window(steps, core.SEEDS[0], 0, None,
            kind='warmup', seed_base=core.SEEDS[0])
        timing['warmups'].append(dict(steps=steps, seed=core.SEEDS[0], window_index=0,
                                     field_calls=calls, sampling_seconds=seconds))

    def chains(steps):
        for si, seed_base in enumerate(core.SEEDS):
            previous, rows, durations, counts, records = None, [], [], [], []
            for wi in range(16):
                prefix = None if previous is None else previous[:, 10:30]
                previous, seconds, calls, record = sample_window(steps, seed_base + wi, wi, prefix,
                    kind='chain', seed_base=seed_base)
                rows.append(previous); durations.append(seconds); counts.append(calls); records.append(record)
                outputs[f'step_{steps}'][si, :, wi] = previous
                completed[f'step_{steps}'][si, wi] = True
                timing['actual_field_calls'] = monitor.field_calls
            chain = np.stack(rows, axis=1)
            row = dict(steps=steps, seed=seed_base, repetition=0, window_seconds=durations,
                window_field_calls=counts, sampling_seconds=float(sum(durations)),
                first_window_seconds=durations[0], later_windows_seconds=float(sum(durations[1:])),
                normalized_sha256=core.array_hash(chain))
            timing['repetitions'].append(row)
            journal.complete_chain(row, records)

    warmup(50)
    chains(50)
    replay = core.same_float32_bytes(outputs['step_50'], archived)
    journal.json('replay_gate.json', dict(status='REPLAY_ACCEPTED' if replay else 'REPLAY_REJECTED',
        bitwise_both_seeds_all_windows=replay, actual_field_calls=monitor.field_calls,
        normalized_sha256=core.array_hash(outputs['step_50']),
        archived_normalized_sha256=core.array_hash(archived), step25_calls_started=False))
    require(replay, 'Full RK4/50 archive replay differs; no RK4/25 calls admitted')
    timing['replay_accepted'] = True
    warmup(25)
    chains(25)
    backend.assert_readonly()
    monitor.check('model_hash_after')
    state_after = backend.state_hash()
    monitor.check('model_hash_after_complete')
    require(state_before == state_after, 'Model parameters or buffers changed')
    require(monitor.field_calls == EXPECTED_CALLS, 'Final observed field-call count differs from 9900')
    require(all(mask.all() for mask in completed.values()), 'Incomplete quality output bank')
    require(journal.window_count == 66 and journal.chain_count == 4, 'Incomplete durable window/chain support')
    timing.update(actual_field_calls=monitor.field_calls, model_hash_before=state_before,
                  model_hash_after=state_after, state_unchanged=True)
    journal.json('sampling_complete.json', dict(status='SAMPLING_COMPLETE_REQUIRES_PARENT_CLEANUP_AND_REVIEW',
        field_calls=EXPECTED_CALLS, windows=66, chains=4, replay_accepted=True,
        state_unchanged=True, gradients_absent=True, model_hash_before=state_before,
        model_hash_after=state_after, timing=timing, resources=monitor.receipt()))
    return dict(normalized_outputs=outputs, timing=timing, completed=completed,
                model_hash_before=state_before, model_hash_after=state_after)


def publish_budgeted(path, payload, monitor):
    monitor.reserve_export(len(payload))
    path = Path(path)
    pending = path.with_name(path.name + '.pending')
    require(not path.exists(), 'Export destination already exists')
    with pending.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    monitor.check('export_saved_before_publication')
    os.link(pending, path)
    try:
        monitor.check('export_published')
    except BaseException:
        path.unlink()
        raise
    pending.unlink()


def publish_json(path, value, monitor):
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')
    publish_budgeted(path, payload, monitor)


def worker(protocol_path, output):
    output = confined_output(output)
    require(os.environ.get('DIFFSHEG_SUPERVISOR_DIR') == str(output)
        and bool(os.environ.get('DIFFSHEG_SUPERVISOR_NONCE')), 'Owned worker nonce and scope required')
    nonce = os.environ['DIFFSHEG_SUPERVISOR_NONCE']
    started = float(os.environ['DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC'])
    seq, backend = 0, None
    def heartbeat(stage, resources, now):
        nonlocal seq
        seq += 1
        bounded_replace_telemetry(output / 'heartbeat.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), seq=seq, case_id=CASE_ID, stage=stage, monotonic_seconds=now,
            cuda_allocated_bytes=resources['cuda_allocated_bytes'], cuda_reserved_bytes=resources['cuda_reserved_bytes'],
            cpu_gradient_storage_bytes=0, optimizer_updates=0), started=started,
            stop_reader=lambda: (output / 'stop_requested.json').exists())
    monitor = QualityMonitor(started=started, caps=CAPS, heartbeat=heartbeat,
        stop_reader=lambda: (output / 'stop_requested.json').exists())
    journal = durable_module().DurableJournal(output / 'milestones', monitor, fixture_only=False)
    phase_seconds = {}
    try:
        monitor.check('loading_before_protocol_validation')
        entered = time.monotonic()
        original_sha = core.file_hash(protocol_path)
        protocol = validate_protocol(protocol_path, check=lambda: monitor.check('input_identity_hashing'))
        core.require_execution_ready(protocol)
        phase_seconds['initial_identity_validation'] = time.monotonic() - entered
        entered = time.monotonic()
        bank = core.contract_module().load_bank(protocol['backend_identity_protocol'], root=ROOT,
            check=lambda: monitor.check('bank_load'))
        phase_seconds['bank_load'] = time.monotonic() - entered
        entered = time.monotonic()
        backend = core.TorchBackend(protocol['backend_identity_protocol'], bank, monitor)
        phase_seconds['backend_initialization'] = time.monotonic() - entered
        journal.json('backend_ready.json', dict(status='BACKEND_READY_NO_SAMPLING_YET',
            actual_field_calls=0, resources=monitor.receipt(), phase_seconds=phase_seconds))
        entered = time.monotonic()
        result = run_comparison(bank, backend, monitor, journal)
        phase_seconds['sampling_and_durable_observation'] = time.monotonic() - entered
        expected = protocol['backend_identity_protocol']['historical_identity']['encoder_state_sha256']
        require(result['model_hash_before'] == result['model_hash_after'] == expected, 'Loaded encoder identity differs')
        entered = time.monotonic()
        current = validate_protocol(protocol_path, check=lambda: monitor.check('final_identity_hashing'))
        require(current == protocol and core.file_hash(protocol_path) == original_sha, 'Raw frozen protocol changed')
        phase_seconds['final_identity_validation'] = time.monotonic() - entered
        buffer = io.BytesIO()
        np.savez(buffer, **result['normalized_outputs'])
        publish_budgeted(output / 'normalized_outputs.npz', buffer.getvalue(), monitor)
        publish_json(output / 'timing.json', result['timing'], monitor)
        backend.assert_readonly(); backend.close(); backend = None
        monitor.check('cleanup_complete')
        report = dict(status='WORKER_COMPLETE_REQUIRES_REVIEW', field_calls=EXPECTED_CALLS,
            completed_windows=66, completed_chains=4, state_unchanged=True, gradients_absent=True,
            optimizer_constructed=False, optimizer_updates=0, model_updates=0,
            replay_accepted=True, training_authorized=False, model_hash_before=result['model_hash_before'],
            model_hash_after=result['model_hash_after'], protocol_sha256=original_sha,
            nonce=nonce, worker_pid=os.getpid(), worker_phase_seconds=phase_seconds, resources=monitor.receipt())
        publish_json(output / 'worker_report.json', report, monitor)
        publish_json(output / 'resources.json', monitor.receipt(), monitor)
        monitor.check('worker_finished')
        # This final write must not issue another heartbeat: the supervisor
        # requires finish.heartbeat_seq to match its last observed heartbeat.
        core.write_new_json(output / 'worker_finish.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), status='WORKER_COMPLETE_REQUIRES_REVIEW', case_ids=[CASE_ID],
            optimizer_updates=0, training_authorized=False, heartbeat_seq=seq))
    except BaseException as error:
        core.write_new_json(output / 'failure.json', dict(status=PARTIAL, error_type=type(error).__name__,
            error=str(error), resources=monitor.receipt(), completed_worker_phase_seconds=phase_seconds,
            optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False))
        if backend is not None:
            try:
                backend.close()
            except BaseException as cleanup_error:
                core.write_new_json(output / 'worker_cleanup_failure.json', dict(status=PARTIAL,
                    error_type=type(cleanup_error).__name__, error=str(cleanup_error)))
        raise


def _inventory(output):
    return {name: dict(path=name, sha256=core.file_hash(output / name), bytes=(output / name).stat().st_size)
        for name in ('normalized_outputs.npz', 'timing.json', 'worker_report.json',
                     'resources.json', 'worker_finish.json', 'supervisor_receipt.json')}


def terminal_manifest(output, protocol_path, receipt, *, started, clock=time.monotonic, fixture_only=False):
    """After cleanup, admit complete bytes inside the original aggregate wall."""
    entered, output = clock(), Path(output)
    journal_dir = output / 'milestones'
    windows = durable_module().inspect_milestones(journal_dir) if journal_dir.exists() else []
    chains = sorted(journal_dir.glob('chain_*_complete.json'))
    replay_path, marker_path = journal_dir / 'replay_gate.json', journal_dir / 'sampling_complete.json'
    replay = read_json(replay_path) if replay_path.exists() else None
    marker = read_json(marker_path) if marker_path.exists() else None
    report_path = output / 'worker_report.json'
    report = read_json(report_path) if report_path.exists() else None
    expected = core.contract_module().HISTORICAL_IDENTITY['encoder_state_sha256']
    protocol_sha = core.file_hash(protocol_path)
    started_record = read_json(output / 'execution_started.json')
    require(started_record['protocol_sha256'] == protocol_sha, 'Parent raw protocol identity differs')
    require(len(windows) <= 66 and len(chains) <= 4, 'Unexpected additional completed support')
    complete = bool(receipt.get('completed') is True and receipt.get('cleanup_verified') is True
        and receipt.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW' and receipt.get('optimizer_updates') == 0
        and all(type(receipt.get(field, [])) is list and not receipt.get(field, [])
            for field in ('remaining_running_pids', 'remaining_zombie_pids', 'cleanup_errors'))
        and report and marker and replay and len(windows) == 66 and len(chains) == 4
        and report.get('protocol_sha256') == protocol_sha
        and report.get('field_calls') == EXPECTED_CALLS and marker.get('field_calls') == EXPECTED_CALLS
        and report.get('model_hash_before') == report.get('model_hash_after') == expected
        and marker.get('model_hash_before') == marker.get('model_hash_after') == expected
        and report.get('state_unchanged') is True and report.get('gradients_absent') is True
        and marker.get('state_unchanged') is True and marker.get('gradients_absent') is True
        and replay.get('bitwise_both_seeds_all_windows') is True and replay.get('step25_calls_started') is False
        and replay.get('actual_field_calls') == 6600 and marker.get('windows') == 66 and marker.get('chains') == 4
        and report.get('model_updates') == 0 and report.get('optimizer_updates') == 0
        and report.get('optimizer_constructed') is False and report.get('training_authorized') is False
        and not (output / 'failure.json').exists() and clock() - started < CAPS['wall_seconds'])
    completion = None
    if complete:
        inventory = _inventory(output)
        require(inventory['worker_finish.json']['sha256'] == receipt.get('finish_sha256'), 'Parent finish SHA differs')
        aliases = dict(normalized_outputs='normalized_outputs.npz', timing='timing.json',
            worker_report='worker_report.json', resources='resources.json',
            worker_finished='worker_finish.json', supervisor='supervisor_receipt.json')
        completion = dict(schema=SCHEMA, status=COMPLETE, completed=True,
            field_calls=EXPECTED_CALLS, model_updates=0, optimizer_updates=0, training_authorized=False,
            replay_accepted=True, state_unchanged=True, model_hash_before=expected, model_hash_after=expected,
            completed_windows=66, completed_chains=4, protocol_sha256=protocol_sha,
            inventory=inventory, hashes={**{key: inventory[name]['sha256'] for key, name in aliases.items()}, 'protocol': protocol_sha},
            inclusive_elapsed_seconds=clock() - started, scientific_quality_accepted=False,
            formal_main_table_admitted=False, default_changed=False)
        # Validate exported support independently of the worker's status text.
        from assets import analyze_e9_solver_quality_first_v2 as metrics
        with np.load(output / 'normalized_outputs.npz', allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        metrics.timing_report(read_json(output / 'timing.json'), arrays, completion)
        require(core.array_hash(arrays['step_50']) == replay.get('normalized_sha256')
            == replay.get('archived_normalized_sha256'), 'Exported full50 replay SHA differs')
        require(windows[-1]['actual_field_calls'] == EXPECTED_CALLS, 'Durable total calls differ')
        schedule = [(50, core.SEEDS[0], 0, 'warmup')]
        schedule += [(50, seed, wi, 'chain') for seed in core.SEEDS for wi in range(16)]
        schedule += [(25, core.SEEDS[0], 0, 'warmup')]
        schedule += [(25, seed, wi, 'chain') for seed in core.SEEDS for wi in range(16)]
        for row, (steps, seed_base, wi, kind) in zip(windows, schedule):
            require((row['steps'], row['seed_base'], row['window_index'], row['kind'])
                == (steps, seed_base, wi, kind) and row['seed'] == seed_base + wi
                and row['repetition'] == (0 if kind == 'chain' else None)
                and row['own_history'] is (kind == 'chain')
                and row['commit_slice'] == ([0, 30] if wi == 0 else [20, 30])
                and row['lookahead_discarded'] == 4, 'Durable window schedule/commit differs')
            si = core.SEEDS.index(seed_base)
            prefix = arrays['step_' + str(steps)][si, :, wi - 1, 10:30] if wi else None
            require(row['prefix_raw_sha256'] == (core.array_hash(prefix) if prefix is not None else None),
                    'Durable prefix identity differs')
        chain_windows = [row for row in windows if row['kind'] == 'chain']
        require(len(chain_windows) == 64, 'Durable quality window support differs')
        for row in chain_windows:
            si = core.SEEDS.index(row['seed_base'])
            with np.load(journal_dir / row['output']['path'], allow_pickle=False) as data:
                require(core.same_float32_bytes(data['output'], arrays['step_' + str(row['steps'])][si, :, row['window_index']]),
                        'Exported window differs from its durable binding')
        for path, (steps, seed_base) in zip(chains, [(s, seed) for s in core.STEPS for seed in core.SEEDS]):
            row = read_json(path)
            require((row['steps'], row['seed'], row['repetition']) == (steps, seed_base, 0)
                and row['normalized_sha256'] == core.array_hash(arrays['step_' + str(steps)][core.SEEDS.index(seed_base)]),
                    'Durable chain identity differs')
            support = [r for r in chain_windows if r['steps'] == steps and r['seed_base'] == seed_base]
            expected_members = [dict(path='window_%04d_complete.json' % r['window_number'],
                sha256=core.file_hash(journal_dir / ('window_%04d_complete.json' % r['window_number'])),
                bytes=(journal_dir / ('window_%04d_complete.json' % r['window_number'])).stat().st_size) for r in support]
            require(row['windows'] == expected_members, 'Durable chain window bindings differ')
        if clock() - started >= CAPS['wall_seconds']:
            complete, completion = False, None
    value = dict(schema=SCHEMA, fixture_only=fixture_only, status=COMPLETE if complete else PARTIAL,
        completed=complete, cleanup_verified=receipt.get('cleanup_verified') is True,
        supervisor_status=receipt.get('status'), stop_reason=receipt.get('stop_reason'), protocol_sha256=protocol_sha,
        completed_windows=len(windows), completed_chains=len(chains), actual_field_calls=EXPECTED_CALLS if complete else None,
        proven_field_calls_through_last_completed_window=windows[-1]['actual_field_calls'] if windows else 0,
        active_or_unsealed_window_calls='UNKNOWN_UNLESS_INDEPENDENTLY_RECORDED',
        replay_accepted=replay.get('bitwise_both_seeds_all_windows') if replay else None,
        windows=[dict(path='milestones/window_%04d_complete.json' % row['window_number'],
            sha256=core.file_hash(journal_dir / ('window_%04d_complete.json' % row['window_number']))) for row in windows],
        pending_files=[p.relative_to(output).as_posix() for p in sorted(output.rglob('*.pending'))],
        optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False,
        scientific_acceptance=False, inclusive_elapsed_seconds=clock() - started,
        terminal_bookkeeping_seconds=clock() - entered)
    value['inventory'] = {p.relative_to(output).as_posix(): dict(path=p.relative_to(output).as_posix(),
        sha256=core.file_hash(p), bytes=p.stat().st_size) for p in sorted(output.rglob('*'))
        if p.is_file() and not p.name.endswith('.pending')}
    # Both parent records are counted with all actual encoded artifacts. The
    # complete name is exclusively published last, then deadline checked again.
    terminal_payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    completion_payload = ((json.dumps(completion, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
                          if completion else b'')
    require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
        + len(terminal_payload) + len(completion_payload) <= CAPS['raw_export_bytes'], 'Parent total export cap')
    terminal_pending = output / 'terminal_manifest.json.pending'
    with terminal_pending.open('xb') as stream:
        stream.write(terminal_payload); stream.flush(); os.fsync(stream.fileno())
    if completion:
        if clock() - started >= CAPS['wall_seconds']:
            raise core.IncompleteRun('Inclusive deadline before complete publication')
        pending = output / 'runtime_completion.json.pending'
        with pending.open('xb') as stream:
            stream.write(completion_payload); stream.flush(); os.fsync(stream.fileno())
        require(clock() - started < CAPS['wall_seconds'], 'Inclusive deadline before completion link')
        os.link(terminal_pending, output / 'terminal_manifest.json')
        os.link(pending, output / 'runtime_completion.json')
        if clock() - started >= CAPS['wall_seconds']:
            (output / 'runtime_completion.json').unlink()
            (output / 'terminal_manifest.json').unlink()
            raise core.IncompleteRun('Inclusive deadline during completion publication')
        pending.unlink()
    else:
        os.link(terminal_pending, output / 'terminal_manifest.json')
    terminal_pending.unlink()
    return value


def execute(protocol_path, output):
    started = time.monotonic()
    protocol_path = Path(protocol_path).resolve()
    monitor = core.BudgetMonitor(started=started, caps=CAPS)
    protocol = validate_protocol(protocol_path, check=lambda: monitor.check('parent_identity_hashing'))
    core.require_execution_ready(protocol)
    output = confined_output(output)
    output.mkdir(parents=True, exist_ok=False)
    core.write_new_json(output / 'execution_started.json', dict(schema=SCHEMA, status='IN_PROGRESS_NOT_ACCEPTED',
        protocol_sha256=core.file_hash(protocol_path), started_monotonic=started,
        parent_initial_validation_seconds=time.monotonic() - started, spec=SPEC, resource_caps=CAPS,
        optimizer_updates=0, training_authorized=False))
    from utils.rollout_process_supervisor import supervise_worker
    receipt = supervise_worker([sys.executable, '-B', str(Path(__file__).resolve()),
        '--protocol', str(protocol_path), '--worker', '--output', str(output)], output,
        dict(wall_time_seconds=900, case_wall_time_seconds=900, host_rss_bytes=8 << 30,
            cuda_allocated_bytes=2 << 30, cpu_gradient_storage_bytes=1, case_ids=[CASE_ID],
            aggregate_started_monotonic=started), cwd=ROOT)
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
    parser.add_argument('--prepare-from-backend', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(sum(bool(x) for x in (args.prepare_from_backend, args.execute, args.worker)) <= 1, 'Choose one mode')
    if args.prepare_from_backend:
        backend = core.contract_module().validate_protocol(args.prepare_from_backend, root=ROOT)
        require(backend['execution_ready'] is False and backend['target_preflight'] is None,
                'CPU preparation requires unready backend, not a reused target proof')
        value = make_protocol(backend)
        args.protocol.parent.mkdir(parents=True, exist_ok=True)
        core.write_new_json(args.protocol, value)
        validate_protocol(args.protocol)
        print(json.dumps(dict(status='CPU_QUALITY_FIRST_PREPARED_NOT_EXECUTABLE',
            protocol_sha256=core.file_hash(args.protocol), execution_ready=False,
            model_calls=0, torch_imported='torch' in sys.modules, checkpoint_loaded=False)))
    elif args.execute or args.worker:
        require(args.output is not None, 'Fixed fresh output required')
        if args.worker:
            worker(args.protocol, args.output)
        else:
            print(json.dumps(execute(args.protocol, args.output), sort_keys=True))
    else:
        value = validate_protocol(args.protocol)
        print(json.dumps(dict(status='PROTOCOL_VALIDATED_NO_EXECUTION', execution_ready=value['execution_ready'],
            torch_imported='torch' in sys.modules, checkpoint_loaded=False, model_calls=0,
            output_written=False, training_authorized=False, optimizer_updates=0)))


if __name__ == '__main__':
    main()
