"""One original-batch4, read-only E9 RK4/50-versus-25 own-history comparison.

The default validates only. A separately frozen target protocol admits one
owned job; no training, continuation, automatic retry or budget extension.
Durable observations are not completion until the parent verifies cleanup.
"""
from __future__ import annotations

import argparse
import errno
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
from assets import run_e9_batch4_cost_probe_v1 as cold

SCHEMA = 'e9_batch4_quality_first_v1'
OUT_REL = 'bvh_output/official_diffsheg/e9_batch4_quality_first_v1'
SHAPE = (4, 34, 192)
OUTPUT_SHAPE = (2, 4, 16, 34, 192)
SEEDS, STEPS = (144123, 244123), (50, 25)
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
EXPECTED_CALLS = 9900
EXPECTED_ENCODER = cold.EXPECTED_ENCODER
CASE_ID = 'e172_batch4_quality_first_readonly_sampling'
COMPLETE = 'COMPLETE_BATCH4_QUALITY_FIRST_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW'
PARTIAL = 'PARTIAL_NO_COMPLETE_SCIENTIFIC_RESULT'
JOURNAL_SCHEMA = 'e9_batch4_quality_first_durable_v1'
CLEANUP_EMPTY_FIELDS = ('remaining_running_pids', 'remaining_zombie_pids',
                        'remaining_running', 'remaining_zombie', 'cleanup_errors')
HEARTBEAT_WRITE_POLICY = dict(maximum_replace_attempts=5,
    retry_wait_seconds=[.005, .01, .02, .04], transient_windows_errors=[5, 32, 33],
    same_inclusive_wall_deadline=True, owned_stop_checked=True,
    model_job_retries=0, persistent_failure='FAIL_CLOSED')
TIMING_SCOPE = ('Synchronized sampler using precomputed Mel/HuBERT; excludes '
    'loading, condition preparation, D2H and durable saves; includes observer '
    'overhead. All excluded stages consume the inclusive 900-second budget. '
    'One repetition is descriptive timing only, not end-to-end latency.')



def require(value, message):
    if not value:
        raise core.IncompleteRun(message)


read_json = cold.read_json


def contract_module():
    from assets import e9_batch4_quality_first_contract_v1
    return e9_batch4_quality_first_contract_v1


def make_protocol(backend_protocol=None, *, root=ROOT):
    return contract_module().make_protocol(backend_protocol, root=root)


def validate_protocol(path, *, root=ROOT, verify_files=True, check=None, require_ready=False):
    return contract_module().validate_protocol(path, root=root, verify_files=verify_files,
                                               check=check, require_ready=require_ready)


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


def run_comparison(bank, archived_bank, backend, monitor, journal, *, clock=time.monotonic):
    """Injectable complete one-repeat schedule; every accepted window is sealed."""
    require(set(archived_bank) == {'seed144123', 'seed244123'}, 'Two archive seeds required')
    archived = np.stack([archived_bank['seed%d' % seed] for seed in SEEDS])
    require(archived.shape == OUTPUT_SHAPE and archived.dtype == np.float32
        and np.isfinite(archived).all(), 'Archived E9 output bank schema')
    outputs = {f'step_{steps}': np.full(OUTPUT_SHAPE, np.nan, np.float32) for steps in STEPS}
    completed = {f'step_{steps}': np.zeros((2, 16), bool) for steps in STEPS}
    timing = dict(status='WORKER_TIMING_DESCRIPTIVE_ONLY', repetitions=[], warmups=[],
        timing_scope=TIMING_SCOPE, timing_scope_id='sampling_precomputed_features',
        replay_accepted=False, model_updates=0, actual_field_calls=0,
        repeat_output_equality='NOT_EVALUATED_SINGLE_REPETITION')
    monitor.check('model_hash_before')
    state_before = backend.state_hash()
    require(state_before == EXPECTED_ENCODER, 'Historical encoder state before sampling differs')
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
        require(array.shape == SHAPE and array.dtype == np.float32
            and np.isfinite(array).all(), 'Finite float32[4,34,192] sampler output required')
        require(prefix is None or core.same_float32_bytes(array[:, :20], prefix),
                'Own-history prefix not preserved bitwise')
        array = array.copy()
        record = journal.complete_window(number, array, metadata, seconds, calls)
        return array, seconds, calls, record

    def warmup(steps):
        _, seconds, calls, _ = sample_window(steps, SEEDS[0], 0, None,
            kind='warmup', seed_base=SEEDS[0])
        timing['warmups'].append(dict(steps=steps, seed=SEEDS[0], window_index=0,
                                     field_calls=calls, sampling_seconds=seconds))

    def chains(steps):
        for si, seed_base in enumerate(SEEDS):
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


def _pending_files(output):
    """An orphan stage is partial; a byte-identical hardlink alias is harmless."""
    orphan, aliases = [], []
    for path in sorted(Path(output).rglob('*.pending')):
        final = path.with_name(path.name[:-8])
        if final.is_file() and not path.is_symlink() and not final.is_symlink() and os.path.samefile(path, final):
            require(path.stat().st_size == final.stat().st_size and core.file_hash(path) == core.file_hash(final),
                    'Pending alias raw identity')
            aliases.append(path.relative_to(output).as_posix())
        else:
            orphan.append(path.relative_to(output).as_posix())
    return orphan, aliases


def _inventory(output, check=None):
    check = check or (lambda: None)
    result = {}
    for path in sorted(Path(output).rglob('*')):
        check()
        require(not path.is_symlink(), 'Runtime inventory refuses symlinks')
        if path.is_file() and path.name not in ('terminal_manifest.json', 'runtime_completion.json') and not path.name.endswith('.pending'):
            rel = path.relative_to(output).as_posix()
            result[rel] = dict(path=rel, sha256=core.file_hash(path), bytes=path.stat().st_size)
    return result


def _owned_join(output, protocol_sha, receipt):
    """Administrative joins must pass before decoding any model output array."""
    require(receipt.get('schema_version') == 1 and receipt.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW'
            and receipt.get('completed') is True and receipt.get('cleanup_verified') is True
            and type(receipt.get('exit_code')) is int and receipt['exit_code'] == 0
            and receipt.get('stop_reason') is None and receipt.get('training_authorized') is False
            and type(receipt.get('optimizer_updates')) is int and receipt['optimizer_updates'] == 0
            and receipt.get('automatic_retries') == 0 and receipt.get('budget_extension') is False,
            'Owned successful no-update supervisor completion required')
    for key in CLEANUP_EMPTY_FIELDS:
        require(type(receipt.get(key, [])) is list and not receipt.get(key, []), 'Owned cleanup absence: '+key)
    finish = read_json(output/'worker_finish.json')
    heartbeat = read_json(output/'heartbeat.json')
    report = read_json(output/'worker_report.json')
    started = read_json(output/'execution_started.json')
    require(started.get('schema') == SCHEMA and started.get('protocol_sha256') == protocol_sha
            and started.get('resource_caps') == CAPS and started.get('optimizer_updates') == 0
            and started.get('training_authorized') is False, 'Parent frozen start join')
    require(core.file_hash(output/'worker_finish.json') == receipt.get('finish_sha256'), 'Parent finish SHA differs')
    nonce = finish.get('nonce')
    pid, seq = finish.get('pid'), finish.get('heartbeat_seq')
    require(isinstance(nonce, str) and bool(nonce) and nonce == receipt.get('nonce') == report.get('nonce') == heartbeat.get('nonce')
            and type(pid) is int and pid > 0 and type(seq) is int and seq > 0
            and all(type(value) is int and value == pid for value in (receipt.get('telemetry_pid'), report.get('worker_pid'), heartbeat.get('pid')))
            and type(receipt.get('pid')) is int and receipt['pid'] > 0
            and all(type(value) is int and value == seq for value in (receipt.get('heartbeat_seq'), heartbeat.get('seq')))
            and finish.get('schema_version') == heartbeat.get('schema_version') == 1
            and finish.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW'
            and finish.get('case_ids') == [CASE_ID] and heartbeat.get('case_id') == CASE_ID
            and finish.get('training_authorized') is False and finish.get('optimizer_updates') == 0
            and heartbeat.get('cpu_gradient_storage_bytes') == heartbeat.get('optimizer_updates') == 0,
            'Owned nonce/PID/finish/heartbeat/read-only join')
    budget = receipt.get('budget')
    require(isinstance(budget, dict) and budget.get('wall_time_seconds') == budget.get('case_wall_time_seconds') == 900
            and budget.get('host_rss_bytes') == CAPS['host_rss_bytes']
            and budget.get('cuda_allocated_bytes') == CAPS['cuda_allocated_bytes']
            and budget.get('cpu_gradient_storage_bytes') == 1 and budget.get('case_ids') == [CASE_ID]
            and budget.get('aggregate_started_monotonic') == started.get('started_monotonic') == receipt.get('started_monotonic'),
            'Owned aggregate budget/start join')
    for key, cap in (('process_tree_peak_rss_bytes', CAPS['host_rss_bytes']),
                     ('peak_reported_cuda_allocated_bytes', CAPS['cuda_allocated_bytes']),
                     ('peak_reported_cpu_gradient_storage_bytes', 0)):
        require(type(receipt.get(key)) is int and 0 <= receipt[key] <= cap, 'Supervisor resource bounds: '+key)
    require(type(receipt.get('elapsed_seconds')) in (int, float) and math.isfinite(receipt['elapsed_seconds'])
            and 0 <= receipt['elapsed_seconds'] < 900, 'Supervisor inclusive deadline')
    for value in (report,):
        require(value.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW' and value.get('protocol_sha256') == protocol_sha
                and value.get('field_calls') == EXPECTED_CALLS and type(value.get('field_calls')) is int
                and value.get('completed_windows') == 66 and value.get('completed_chains') == 4
                and value.get('model_hash_before') == value.get('model_hash_after') == EXPECTED_ENCODER
                and value.get('state_unchanged') is True and value.get('gradients_absent') is True
                and value.get('replay_accepted') is True and value.get('optimizer_constructed') is False
                and value.get('training_authorized') is False
                and all(type(value.get(key)) is int and value[key] == 0 for key in ('optimizer_updates', 'model_updates')),
                'Worker read-only support and model identity')
        phases = value.get('worker_phase_seconds')
        require(isinstance(phases, dict) and set(phases) == {'initial_identity_validation', 'bank_load',
            'backend_initialization', 'sampling_and_durable_observation', 'final_identity_validation',
            'final_exports', 'backend_readonly_cleanup'}
            and all(type(seconds) in (int, float) and math.isfinite(seconds) and 0 <= seconds < 900
                    for seconds in phases.values()), 'Worker phase scope/timing')
        validate_resources(value.get('resources'), calls=EXPECTED_CALLS)
    validate_resources(read_json(output/'resources.json'), calls=EXPECTED_CALLS)
    return report


def _validate_timing(timing, arrays, windows):
    require(timing.get('status') == 'WORKER_TIMING_DESCRIPTIVE_ONLY'
            and timing.get('timing_scope') == TIMING_SCOPE and timing.get('timing_scope_id') == 'sampling_precomputed_features'
            and timing.get('replay_accepted') is True and timing.get('state_unchanged') is True
            and timing.get('model_hash_before') == timing.get('model_hash_after') == EXPECTED_ENCODER
            and type(timing.get('actual_field_calls')) is int and timing['actual_field_calls'] == EXPECTED_CALLS
            and timing.get('model_updates') == 0
            and timing.get('repeat_output_equality') == 'NOT_EVALUATED_SINGLE_REPETITION', 'Descriptive timing identity/scope')
    warmups, rows = timing.get('warmups'), timing.get('repetitions')
    require(type(warmups) is list and len(warmups) == 2 and type(rows) is list and len(rows) == 4,
            'Exactly two warmups and four single-repetition timing rows')
    for row, steps, window in zip(warmups, STEPS, (windows[0], windows[33])):
        require(set(row) == {'steps', 'seed', 'window_index', 'field_calls', 'sampling_seconds'}
                and row['steps'] == steps and row['seed'] == SEEDS[0] and row['window_index'] == 0
                and row['field_calls'] == 4*steps and row['sampling_seconds'] == window['sampling_seconds'],
                'Warmup timing joins durable window')
    for row, (steps, seed) in zip(rows, [(s, seed) for s in STEPS for seed in SEEDS]):
        support = [w for w in windows if w['kind'] == 'chain' and w['steps'] == steps and w['seed_base'] == seed]
        durations = [w['sampling_seconds'] for w in support]
        require(type(row.get('steps')) is int and row['steps'] == steps and row.get('seed') == seed
                and type(row.get('repetition')) is int and row['repetition'] == 0
                and row.get('window_seconds') == durations and row.get('window_field_calls') == [4*steps]*16
                and row.get('sampling_seconds') == float(sum(durations))
                and row.get('first_window_seconds') == durations[0] and row.get('later_windows_seconds') == float(sum(durations[1:]))
                and row.get('normalized_sha256') == core.array_hash(arrays['step_%d' % steps][SEEDS.index(seed)]),
                'Complete chain timing/durable output join')


def _validate_support(output, protocol_path, receipt, *, fixture_only, check=None):
    """Verify administration and all bindings before any output-array decoding."""
    output, protocol_path = Path(output), Path(protocol_path)
    check = check or (lambda: None)
    protocol_sha = core.file_hash(protocol_path)
    protocol = None if fixture_only else validate_protocol(protocol_path, check=check, require_ready=True)
    orphan, aliases = _pending_files(output)
    require(not orphan and not any((output/name).exists() for name in
        ('failure.json', 'parent_failure.json', 'worker_cleanup_failure.json', 'stop_requested.json')),
        'Failed/partial/staged runtime cannot be complete')
    require(read_json(output/'supervisor_receipt.json') == receipt, 'Raw supervisor receipt changed')
    report = _owned_join(output, protocol_sha, receipt)
    journal = output/'milestones'
    windows = inspect_milestones(journal, fixture_only=fixture_only, decode_arrays=False, check=check)
    require(len(windows) == 66, 'Complete window support required before arrays')
    before, replay, marker = [read_json(journal/name) for name in
        ('model_identity_before.json', 'replay_gate.json', 'sampling_complete.json')]
    for row in (before, replay, marker):
        require(row.get('schema') == JOURNAL_SCHEMA and row.get('fixture_only') is fixture_only,
                'Complete journal provenance before arrays')
    require(before.get('model_hash_before') == EXPECTED_ENCODER and before.get('optimizer_updates') == 0,
            'Historical model before identity')
    require(replay.get('status') == 'REPLAY_ACCEPTED' and replay.get('bitwise_both_seeds_all_windows') is True
            and type(replay.get('actual_field_calls')) is int and replay['actual_field_calls'] == 6600
            and replay.get('step25_calls_started') is False
            and replay.get('normalized_sha256') == replay.get('archived_normalized_sha256'), 'Full50-before25 replay gate')
    require(marker.get('status') == 'SAMPLING_COMPLETE_REQUIRES_PARENT_CLEANUP_AND_REVIEW'
            and marker.get('field_calls') == EXPECTED_CALLS and marker.get('windows') == 66 and marker.get('chains') == 4
            and marker.get('replay_accepted') is True and marker.get('state_unchanged') is True
            and marker.get('gradients_absent') is True
            and marker.get('model_hash_before') == marker.get('model_hash_after') == EXPECTED_ENCODER,
            'Complete sampling marker identity')
    validate_resources(marker.get('resources'), calls=EXPECTED_CALLS)
    chain_paths = sorted(journal.glob('chain_*_complete.json'))
    require([p.name for p in chain_paths] == ['chain_%02d_complete.json' % i for i in range(1, 5)],
            'Four consecutive complete chain records before arrays')
    chain_rows = []
    for index, (path, (steps, seed)) in enumerate(zip(chain_paths, [(s, seed) for s in STEPS for seed in SEEDS]), 1):
        row = read_json(path)
        support = [w for w in windows if w['kind'] == 'chain' and w['steps'] == steps and w['seed_base'] == seed]
        expected_members = [_binding(journal/('window_%04d_complete.json' % w['window_number'])) for w in support]
        require(row.get('schema') == JOURNAL_SCHEMA and row.get('fixture_only') is fixture_only
                and row.get('status') == 'CHAIN_COMPLETE_ONLY_NOT_EXPERIMENT_COMPLETE'
                and row.get('chain_number') == index and row.get('steps') == steps and row.get('seed') == seed
                and row.get('repetition') == 0 and row.get('windows') == expected_members
                and row.get('actual_field_calls') == support[-1]['actual_field_calls'], 'Durable chain bindings before arrays')
        chain_rows.append(row)
    inventory = _inventory(output, check)
    require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) <= CAPS['raw_export_bytes'],
            'Actual encoded runtime export cap')
    # All prior checks consume only administrative JSON and file bytes. Arrays
    # below become admissible only after the complete-support and cleanup gate.
    arrays = _load_npz(output/'normalized_outputs.npz', {key: OUTPUT_SHAPE for key in ('step_50', 'step_25')}, check)
    require(core.array_hash(arrays['step_50']) == replay['normalized_sha256'], 'Exported full50 replay hash')
    for si, seed in enumerate(SEEDS):
        require(core.array_hash(arrays['step_50'][si]) == contract_module().EXPECTED_ARCHIVE_SHA['seed%d' % seed],
                'Each archived batch4 full50 chain raw identity')
    for row in windows:
        check()
        si, steps, wi = SEEDS.index(row['seed_base']), row['steps'], row['window_index']
        expected = arrays['step_%d' % steps][si, :, wi]
        prefix = arrays['step_%d' % steps][si, :, wi-1, 10:30] if wi else None
        require(row.get('prefix_raw_sha256') == (core.array_hash(prefix) if prefix is not None else None),
                'Durable own-history prefix binding')
        observed = _load_npz(journal/row['output']['path'], {'output': SHAPE}, check)['output']
        require(core.array_hash(observed) == row['normalized_sha256'] and core.same_float32_bytes(observed, expected),
                'Exported output differs from durable window')
        require(prefix is None or core.same_float32_bytes(observed[:, :20], prefix), 'Own-history raw prefix continuity')
    for row in chain_rows:
        chain = arrays['step_%d' % row['steps']][SEEDS.index(row['seed'])]
        require(row.get('normalized_sha256') == core.array_hash(chain), 'Durable complete chain raw identity')
    timing = read_json(output/'timing.json')
    require(marker.get('timing') == timing, 'Sampling marker/final timing binding')
    _validate_timing(timing, arrays, windows)
    check()
    return dict(arrays=arrays, timing=timing, protocol=protocol, inventory=inventory,
                windows=windows, report=report, pending_aliases=aliases,
                paths={key: str(output/name) for key, name in dict(normalized_outputs='normalized_outputs.npz',
                    timing='timing.json', worker_report='worker_report.json', resources='resources.json',
                    worker_finish='worker_finish.json', supervisor='supervisor_receipt.json').items()})


def validate_completed_runtime(run_dir, completion, protocol_path, *, check=None):
    """Strict no-model post-seal gate for independent CPU scientific scoring."""
    check = check or (lambda: None)
    output = confined_output(run_dir)
    sealed = read_json(output/'runtime_completion.json')
    terminal = read_json(output/'terminal_manifest.json')
    require(sealed == completion and sealed.get('schema') == terminal.get('schema') == SCHEMA
            and sealed.get('status') == terminal.get('status') == COMPLETE
            and sealed.get('completed') is terminal.get('completed') is True
            and terminal.get('fixture_only') is False and sealed.get('field_calls') == EXPECTED_CALLS
            and sealed.get('completed_windows') == terminal.get('completed_windows') == 66
            and sealed.get('completed_chains') == terminal.get('completed_chains') == 4
            and sealed.get('protocol_sha256') == terminal.get('protocol_sha256') == core.file_hash(protocol_path)
            and sealed.get('optimizer_updates') == 0 and sealed.get('model_updates') == 0
            and sealed.get('training_authorized') is False and sealed.get('replay_accepted') is True
            and sealed.get('state_unchanged') is True and sealed.get('model_hash_before') == sealed.get('model_hash_after') == EXPECTED_ENCODER,
            'Actual complete parent seals required before arrays')
    require(type(terminal.get('actual_field_calls')) is int and terminal['actual_field_calls'] == EXPECTED_CALLS
            and terminal.get('cleanup_verified') is True and terminal.get('training_authorized') is False
            and terminal.get('automatic_retries') == 0 and terminal.get('budget_extension') is False
            and terminal.get('scientific_acceptance') is False and terminal.get('replay_accepted') is True
            and sealed.get('scientific_quality_accepted') is False and sealed.get('formal_main_table_admitted') is False
            and sealed.get('default_changed') is False, 'Complete seals retain bounded scientific scope')
    for row in (sealed, terminal):
        seconds = row.get('inclusive_elapsed_seconds')
        require(type(seconds) in (int, float) and math.isfinite(seconds) and 0 <= seconds < 900,
                'Complete parent inclusive budget')
    inventory = _inventory(output, check)
    require(sealed.get('inventory') == terminal.get('inventory') == inventory, 'All sealed runtime bytes verified before arrays')
    aliases = dict(normalized_outputs='normalized_outputs.npz', timing='timing.json',
        worker_report='worker_report.json', resources='resources.json', worker_finished='worker_finish.json',
        supervisor='supervisor_receipt.json')
    require(sealed.get('hashes') == {**{key: inventory[name]['sha256'] for key, name in aliases.items()},
        'protocol': core.file_hash(protocol_path)}, 'Complete seal alias/hash identity')
    receipt = read_json(output/'supervisor_receipt.json')
    result = _validate_support(output, protocol_path, receipt, fixture_only=False, check=check)
    require(result['inventory'] == inventory, 'Runtime changed during independent complete gate')
    return result


def terminal_manifest(output, protocol_path, receipt, *, started, clock=time.monotonic, fixture_only=False):
    """Inclusive parent completion is published only after all owned cleanup."""
    output = Path(output); entered = clock()
    journal = output/'milestones'
    windows = inspect_milestones(journal, fixture_only=fixture_only, decode_arrays=False) if journal.exists() else []
    chains = sorted(journal.glob('chain_*_complete.json')) if journal.exists() else []
    protocol_sha = core.file_hash(protocol_path)
    started_record = read_json(output/'execution_started.json')
    require(started_record.get('protocol_sha256') == protocol_sha, 'Parent raw protocol identity differs')
    candidate = bool(receipt.get('completed') is True and receipt.get('cleanup_verified') is True
        and receipt.get('status') == 'WORKER_COMPLETE_REQUIRES_REVIEW'
        and all(type(receipt.get(k, [])) is list and not receipt.get(k, [])
                for k in CLEANUP_EMPTY_FIELDS)
        and len(windows) == 66 and len(chains) == 4 and clock()-started < CAPS['wall_seconds']
        and not any((output/name).exists() for name in ('failure.json', 'parent_failure.json', 'worker_cleanup_failure.json', 'stop_requested.json')))
    support = None
    if candidate:
        def admitted():
            require(clock()-started < CAPS['wall_seconds'], 'Inclusive deadline during parent verification')
        support = _validate_support(output, protocol_path, receipt, fixture_only=fixture_only, check=admitted)
    inventory = support['inventory'] if support else _inventory(output)
    orphan, aliases = _pending_files(output)
    complete = bool(support is not None and not orphan and clock()-started < CAPS['wall_seconds'])
    completion = None
    if complete:
        alias_names = dict(normalized_outputs='normalized_outputs.npz', timing='timing.json',
            worker_report='worker_report.json', resources='resources.json', worker_finished='worker_finish.json',
            supervisor='supervisor_receipt.json')
        completion = dict(schema=SCHEMA, status=COMPLETE, completed=True, field_calls=EXPECTED_CALLS,
            model_updates=0, optimizer_updates=0, training_authorized=False, replay_accepted=True,
            state_unchanged=True, model_hash_before=EXPECTED_ENCODER, model_hash_after=EXPECTED_ENCODER,
            completed_windows=66, completed_chains=4, protocol_sha256=protocol_sha, inventory=inventory,
            hashes={**{key: inventory[name]['sha256'] for key, name in alias_names.items()}, 'protocol': protocol_sha},
            inclusive_elapsed_seconds=clock()-started, scientific_quality_accepted=False,
            formal_main_table_admitted=False, default_changed=False)
    value = dict(schema=SCHEMA, fixture_only=fixture_only, status=COMPLETE if complete else PARTIAL,
        completed=complete, cleanup_verified=receipt.get('cleanup_verified') is True,
        supervisor_status=receipt.get('status'), stop_reason=receipt.get('stop_reason'), protocol_sha256=protocol_sha,
        completed_windows=len(windows), completed_chains=len(chains), actual_field_calls=EXPECTED_CALLS if complete else None,
        proven_field_calls_through_last_completed_window=windows[-1]['actual_field_calls'] if windows else 0,
        active_or_unsealed_window_calls='UNKNOWN_UNLESS_INDEPENDENTLY_RECORDED',
        replay_accepted=True if complete else None,
        optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False,
        scientific_acceptance=False, pending_files=orphan, pending_hardlink_aliases=aliases,
        inventory=inventory, inclusive_elapsed_seconds=clock()-started,
        terminal_bookkeeping_seconds=clock()-entered)
    terminal_payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    complete_payload = ((json.dumps(completion, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
                        if completion else b'')
    require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())+len(terminal_payload)+len(complete_payload)
            <= CAPS['raw_export_bytes'], 'Parent actual encoded total export cap')
    terminal_pending = output/'terminal_manifest.json.pending'
    with terminal_pending.open('xb') as stream:
        stream.write(terminal_payload); stream.flush(); os.fsync(stream.fileno())
    if completion:
        require(clock()-started < CAPS['wall_seconds'], 'Inclusive deadline before complete publication')
        pending = output/'runtime_completion.json.pending'
        with pending.open('xb') as stream:
            stream.write(complete_payload); stream.flush(); os.fsync(stream.fileno())
        require(clock()-started < CAPS['wall_seconds'], 'Inclusive deadline before completion link')
        os.link(terminal_pending, output/'terminal_manifest.json')
        os.link(pending, output/'runtime_completion.json')
        if clock()-started >= CAPS['wall_seconds']:
            (output/'runtime_completion.json').unlink(); (output/'terminal_manifest.json').unlink()
            raise core.IncompleteRun('Inclusive deadline during completion publication')
        pending.unlink()
    else:
        os.link(terminal_pending, output/'terminal_manifest.json')
    terminal_pending.unlink()
    if completion and clock()-started >= CAPS['wall_seconds']:
        # Cleanup of the staged names also consumes the original inclusive
        # deadline. A slow final filesystem operation cannot leave a PASS.
        (output/'runtime_completion.json').unlink()
        (output/'terminal_manifest.json').unlink()
        raise core.IncompleteRun('Inclusive deadline during final publication cleanup')
    return value


def execute(protocol_path, output):
    started = time.monotonic()
    protocol_path = Path(protocol_path).resolve()
    monitor = core.BudgetMonitor(started=started, caps=CAPS)
    protocol = validate_protocol(protocol_path, check=lambda: monitor.check('parent_identity_hashing'), require_ready=True)
    core.require_execution_ready(protocol)
    require(protocol['timing_scope'] == TIMING_SCOPE, 'Runtime/contract timing scope differs')
    output = confined_output(output)
    output.mkdir(parents=True, exist_ok=False)
    core.write_new_json(output/'execution_started.json', dict(schema=SCHEMA, status='IN_PROGRESS_NOT_ACCEPTED',
        protocol_sha256=core.file_hash(protocol_path), started_monotonic=started,
        parent_initial_validation_seconds=time.monotonic()-started, spec=protocol['spec'], resource_caps=CAPS,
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
        core.write_new_json(output/'parent_failure.json', dict(status=PARTIAL,
            error_type=type(error).__name__, error=str(error), cleanup_verified=receipt.get('cleanup_verified'),
            optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(not (args.execute and args.worker), 'Choose one execution mode')
    if args.execute or args.worker:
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


def publish_json(path, value, monitor):
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')
    publish_budgeted(path, payload, monitor)


class Batch4TorchBackend(cold.Batch4TorchBackend):
    """Use the frozen E171 loader with local own-history batch4 conditions."""
    def prepare(self, wi, prefix):
        require(type(wi) is int and 0 <= wi < 16, 'Admitted batch4 window index')
        require((wi == 0) == (prefix is None), 'Only first window lacks own generated history')
        if prefix is not None:
            require(isinstance(prefix, np.ndarray) and prefix.shape == (4, 20, 192)
                    and prefix.dtype == np.float32 and np.isfinite(prefix).all(),
                    'Finite float32 batch4 own-history prefix')
        torch = self.torch
        context = torch.zeros(SHAPE, dtype=torch.float32, device=self.device)
        mask = torch.zeros(SHAPE, dtype=torch.bool, device=self.device)
        if prefix is not None:
            context[:, :20] = torch.from_numpy(prefix).to(self.device)
            mask[:, :20] = True
        condition = dict(gt=context, outpainting_mask=mask)
        kwargs = dict(audio_emb=self.mel[:, wi],
            length=torch.full((4,), 34, dtype=torch.long, device=self.device),
            person_id=torch.nn.functional.one_hot(self.speaker[:, wi].long().reshape(-1),
                num_classes=self.opt.speaker_dim).float(),
            add_cond=dict(pretrain_aud_feat=self.hubert[:, wi]), y=condition, pe_type=self.opt.PE)
        return dict(condition=condition, kwargs=kwargs)

    def sample(self, steps, prepared):
        require(type(steps) is int and steps in STEPS, 'Only fixed RK4/50 or RK4/25 is admitted')
        self.diffusion.sample_steps = steps
        with self.torch.no_grad():
            return self.diffusion.sample_with_inpaint(self.model, SHAPE,
                model_kwargs=prepared['kwargs'], inpaint_dict=prepared['condition'],
                progress=False, device=self.device)


class Batch4Journal(cold.Batch4Journal):
    """Local full-chain schema and dimensions; exclusive encoded-byte writes."""
    def json(self, name, value):
        value = {**value, 'schema': JOURNAL_SCHEMA, 'fixture_only': self.fixture_only}
        return self.publish(name, (json.dumps(value, sort_keys=True, indent=2,
                             allow_nan=False)+'\n').encode('utf-8'))

    def begin_window(self, metadata):
        number = self.window_count + 1
        require(number <= 66, 'Only 66 admitted batch4 windows')
        self.json('window_%04d_started.json' % number, dict(status='WINDOW_STARTED_NOT_COMPLETE',
            window_number=number, actual_field_calls_before=self.monitor.field_calls, **metadata))
        return number

    def complete_window(self, number, array, metadata, seconds, calls):
        require(type(number) is int and number == self.window_count + 1 <= 66,
                'Consecutive completed window numbers')
        require(array.shape == SHAPE and array.dtype == np.float32 and np.isfinite(array).all(),
                'Durable batch4 output dimensions')
        buffer = io.BytesIO(); np.savez(buffer, output=array)
        output = self.publish('window_%04d_output.npz' % number, buffer.getvalue())
        record = self.json('window_%04d_complete.json' % number, dict(
            status='WINDOW_COMPLETE_ONLY_NOT_EXPERIMENT_COMPLETE', window_number=number,
            actual_field_calls=self.monitor.field_calls, window_field_calls=calls,
            sampling_seconds=seconds, normalized_sha256=core.array_hash(array),
            output=output, resources=self.monitor.receipt(), **metadata))
        self.window_count += 1
        return record

    def complete_chain(self, row, windows):
        number = self.chain_count + 1
        require(number <= 4 and len(windows) == 16, 'Four complete batched chains')
        self.json('chain_%02d_complete.json' % number, dict(
            status='CHAIN_COMPLETE_ONLY_NOT_EXPERIMENT_COMPLETE', chain_number=number,
            actual_field_calls=self.monitor.field_calls, windows=windows, **row))
        self.chain_count += 1


def _binding(path):
    path = Path(path)
    return dict(path=path.name, sha256=core.file_hash(path), bytes=path.stat().st_size)


def _verify_member(directory, binding, expected_name, check):
    check()
    require(isinstance(binding, dict) and set(binding) == {'path', 'sha256', 'bytes'}
            and binding['path'] == expected_name and type(binding['bytes']) is int
            and 0 <= binding['bytes'] <= CAPS['raw_export_bytes'], 'Confined bounded member binding')
    path = Path(directory)/expected_name
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == binding['bytes']
            and core.file_hash(path) == binding['sha256'], 'Durable member identity changed: '+expected_name)
    check()
    return path


def _load_npz(path, shapes, check):
    import zipfile
    check()
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        require(len(entries) == len(shapes) and {e.filename for e in entries} == {k+'.npy' for k in shapes}
                and all(not e.flag_bits & 1 and e.file_size <= int(np.prod(shapes[e.filename[:-4]]))*4+16384
                        for e in entries), 'Bounded unencrypted output NPZ members')
    with np.load(path, allow_pickle=False, max_header_size=16384) as data:
        require(set(data.files) == set(shapes), 'Output NPZ member schema')
        arrays = {k: data[k] for k in shapes}
    for key, value in arrays.items():
        require(value.shape == shapes[key] and value.dtype == np.float32 and np.isfinite(value).all(),
                'Finite float32 output schema: '+key)
    check()
    return arrays


def schedule():
    rows = [(50, SEEDS[0], 0, 'warmup')]
    rows += [(50, seed, wi, 'chain') for seed in SEEDS for wi in range(16)]
    rows += [(25, SEEDS[0], 0, 'warmup')]
    rows += [(25, seed, wi, 'chain') for seed in SEEDS for wi in range(16)]
    return rows


def commit_windows(array):
    """Select 180 unique committed frames per seed/source without lookahead."""
    require(isinstance(array, np.ndarray) and array.shape == OUTPUT_SHAPE
            and array.dtype == np.float32 and np.isfinite(array).all(), 'Batch4 complete commit shape')
    return np.concatenate([array[:, :, 0, :30]]+[array[:, :, wi, 20:30] for wi in range(1, 16)], axis=2)


def inspect_milestones(output, *, fixture_only=None, decode_arrays=True, check=None):
    """Only sealed windows count; pending/unsealed forwards remain unknown."""
    check = check or (lambda: None)
    output, rows, calls = Path(output), [], 0
    paths = sorted(output.glob('window_*_complete.json'))
    require(len(paths) <= 66, 'At most 66 completed windows')
    for number, path in enumerate(paths, 1):
        require(path.name == 'window_%04d_complete.json' % number and not path.is_symlink(),
                'Consecutive regular completed window records')
        row = read_json(path)
        require(row.get('schema') == JOURNAL_SCHEMA and type(row.get('fixture_only')) is bool
                and (fixture_only is None or row['fixture_only'] is fixture_only),
                'New full-chain journal and fixture provenance')
        steps, seed_base, wi, kind = schedule()[number-1]
        calls += 4*steps
        for key, expected in (('window_number', number), ('steps', steps), ('seed_base', seed_base),
                              ('seed', seed_base+wi), ('window_index', wi),
                              ('actual_field_calls', calls), ('window_field_calls', 4*steps)):
            require(type(row.get(key)) is int and row[key] == expected, 'Durable schedule/NFE integer: '+key)
        require(row.get('status') == 'WINDOW_COMPLETE_ONLY_NOT_EXPERIMENT_COMPLETE'
                and row.get('kind') == kind and row.get('repetition') == (0 if kind == 'chain' else None)
                and (kind != 'chain' or type(row.get('repetition')) is int)
                and row.get('own_history') is (kind == 'chain')
                and row.get('commit_slice') == ([0, 30] if wi == 0 else [20, 30])
                and row.get('lookahead_discarded') == 4
                and type(row.get('sampling_seconds')) in (int, float)
                and math.isfinite(row['sampling_seconds']) and row['sampling_seconds'] > 0,
                'Durable metadata/timing/commit contract')
        array_path = _verify_member(output, row.get('output'), 'window_%04d_output.npz' % number, check)
        validate_resources(row.get('resources'), calls=calls)
        if decode_arrays:
            array = _load_npz(array_path, {'output': SHAPE}, check)['output']
            require(core.array_hash(array) == row.get('normalized_sha256'), 'Durable output raw hash changed')
        rows.append(row)
    return rows


def validate_resources(value, *, calls):
    require(isinstance(value, dict), 'Resource snapshot object')
    for key in ('actual_field_calls', 'raw_export_bytes', 'peak_cuda_allocated_bytes',
                'peak_cuda_reserved_bytes', 'peak_host_rss_bytes'):
        require(type(value.get(key)) is int and value[key] >= 0, 'Resource integer: '+key)
    require(value['actual_field_calls'] == calls and value['raw_export_bytes'] <= CAPS['raw_export_bytes']
            and value['peak_cuda_allocated_bytes'] <= CAPS['cuda_allocated_bytes']
            and value['peak_host_rss_bytes'] <= CAPS['host_rss_bytes']
            and value['peak_cuda_reserved_bytes'] >= value['peak_cuda_allocated_bytes'], 'Resource bounds')
    elapsed = value.get('inclusive_elapsed_seconds')
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 <= elapsed < CAPS['wall_seconds'],
            'Original resource wall deadline')


def worker(protocol_path, output):
    # Structural readiness precedes every worker write and every Torch import.
    admitted = validate_protocol(protocol_path, verify_files=False, require_ready=True)
    core.require_execution_ready(admitted)
    output = confined_output(output)
    require(os.environ.get('DIFFSHEG_SUPERVISOR_DIR') == str(output)
            and bool(os.environ.get('DIFFSHEG_SUPERVISOR_NONCE')), 'Owned worker nonce/scope required')
    nonce = os.environ['DIFFSHEG_SUPERVISOR_NONCE']
    started = float(os.environ['DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC'])
    seq, backend = 0, None
    def heartbeat(stage, resources, now):
        nonlocal seq
        seq += 1
        bounded_replace_telemetry(output/'heartbeat.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), seq=seq, case_id=CASE_ID, stage=stage, monotonic_seconds=now,
            cuda_allocated_bytes=resources['cuda_allocated_bytes'], cuda_reserved_bytes=resources['cuda_reserved_bytes'],
            cpu_gradient_storage_bytes=0, optimizer_updates=0), started=started,
            stop_reader=lambda: (output/'stop_requested.json').exists())
    monitor = QualityMonitor(started=started, caps=CAPS, heartbeat=heartbeat,
        stop_reader=lambda: (output/'stop_requested.json').exists())
    journal = Batch4Journal(output/'milestones', monitor, fixture_only=False)
    phase_seconds = {}
    try:
        entered = time.monotonic()
        original_sha = core.file_hash(protocol_path)
        protocol = validate_protocol(protocol_path, check=lambda: monitor.check('input_identity_hashing'), require_ready=True)
        require(protocol['timing_scope'] == TIMING_SCOPE, 'Runtime/contract timing scope differs')
        phase_seconds['initial_identity_validation'] = time.monotonic()-entered
        entered = time.monotonic()
        bank, archive = contract_module().load_bank(protocol, root=ROOT, check=lambda: monitor.check('bank_load'))
        phase_seconds['bank_load'] = time.monotonic()-entered
        entered = time.monotonic()
        backend = Batch4TorchBackend(protocol['backend_identity_protocol'], bank, monitor)
        phase_seconds['backend_initialization'] = time.monotonic()-entered
        journal.json('backend_ready.json', dict(status='BACKEND_READY_NO_SAMPLING_YET',
            actual_field_calls=0, resources=monitor.receipt(), phase_seconds=phase_seconds))
        entered = time.monotonic()
        result = run_comparison(bank, archive, backend, monitor, journal)
        phase_seconds['sampling_and_durable_observation'] = time.monotonic()-entered
        require(result['model_hash_before'] == result['model_hash_after'] == EXPECTED_ENCODER,
                'Loaded encoder identity differs')
        entered = time.monotonic()
        current = validate_protocol(protocol_path, check=lambda: monitor.check('final_identity_hashing'), require_ready=True)
        require(current == protocol and core.file_hash(protocol_path) == original_sha, 'Raw protocol changed during run')
        phase_seconds['final_identity_validation'] = time.monotonic()-entered
        entered = time.monotonic()
        buffer = io.BytesIO(); np.savez(buffer, **result['normalized_outputs'])
        publish_budgeted(output/'normalized_outputs.npz', buffer.getvalue(), monitor)
        publish_json(output/'timing.json', result['timing'], monitor)
        phase_seconds['final_exports'] = time.monotonic()-entered
        entered = time.monotonic()
        backend.assert_readonly(); backend.close(); backend = None
        monitor.check('cleanup_complete')
        phase_seconds['backend_readonly_cleanup'] = time.monotonic()-entered
        report = dict(status='WORKER_COMPLETE_REQUIRES_REVIEW', field_calls=EXPECTED_CALLS,
            completed_windows=66, completed_chains=4, state_unchanged=True, gradients_absent=True,
            optimizer_constructed=False, optimizer_updates=0, model_updates=0,
            replay_accepted=True, training_authorized=False, model_hash_before=result['model_hash_before'],
            model_hash_after=result['model_hash_after'], protocol_sha256=original_sha,
            nonce=nonce, worker_pid=os.getpid(), worker_phase_seconds=phase_seconds, resources=monitor.receipt())
        publish_json(output/'worker_report.json', report, monitor)
        publish_json(output/'resources.json', monitor.receipt(), monitor)
        monitor.check('worker_finished')
        # This reservation generates exactly one last heartbeat; publication
        # itself deliberately issues no later heartbeat than finish.seq.
        cold.publish_finish(output/'worker_finish.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), status='WORKER_COMPLETE_REQUIRES_REVIEW', case_ids=[CASE_ID],
            optimizer_updates=0, training_authorized=False, heartbeat_seq=seq+1), monitor)
    except BaseException as error:
        core.write_new_json(output/'failure.json', dict(status=PARTIAL, error_type=type(error).__name__,
            error=str(error), resources=monitor.receipt(), completed_worker_phase_seconds=phase_seconds,
            optimizer_updates=0, training_authorized=False, automatic_retries=0, budget_extension=False))
        if backend is not None:
            try:
                backend.close()
            except BaseException as cleanup_error:
                core.write_new_json(output/'worker_cleanup_failure.json', dict(status=PARTIAL,
                    error_type=type(cleanup_error).__name__, error=str(cleanup_error)))
        raise


if __name__ == '__main__':
    main()


