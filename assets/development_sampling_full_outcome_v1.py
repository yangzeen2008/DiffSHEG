"""Independent CPU validation of a full-job final outcome.

Import and structural validation perform no file, native, model or array I/O.
Explicit file rechecks use original inode custody and hash raw bytes only.
Candidate dictionaries and CPU native fixtures never issue GPU authority or
permission to decode a real reference.  The actual issuing path is absent.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from assets import development_sampling_qpc_contract_v1 as qpc

SCHEMA = 'development_sampling_full_final_outcome_v1'
NATIVE_SCHEMA = 'development_sampling_full_native_capture_v1'
SNAPSHOT_SCHEMA = 'development_sampling_full_original_file_snapshot_v1'
CLOSURE_SCHEMA = 'development_sampling_full_source_closure_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
PARENT_SEAL_RESERVATION_BYTES = 256 << 10
MODE_COUNTS = dict(reference=dict(calls=6600, windows=33, chains=2),
                   timing=dict(calls=8500, windows=51, chains=3))
EXPECTED_ACTUAL_STATE_SHA256 = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
REAL_REFERENCE_AUTHORITY_IMPLEMENTED = False
MANDATORY_FULL_SOURCES = (
    'assets/development_sampling_full_backend_v1.py',
    'assets/development_sampling_full_outcome_v1.py',
    'assets/development_sampling_full_supervisor_v1.py',
    'assets/development_sampling_full_cpu_worker_v1.py',
    'assets/development_sampling_job_admission_v2.py',
    'assets/development_sampling_job_support_v1.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_sampling_runtime_v1.py',
    'assets/run_development_sampling_job_v1.py',
    'utils/rollout_process_supervisor.py',
    'models/flow_matching.py', 'models/transformer.py')


class FullOutcomeError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise FullOutcomeError(message)


def keys(value, fields, label):
    require(type(value) is dict and set(value) == set(fields), 'Closed ' + label + ' fields required')


def integer(value, low=0, high=qpc.MAX_TICK):
    require(type(value) is int and low <= value <= high, 'Exact bounded outcome integer required')
    return value


def digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value), 'Lowercase SHA256 required')
    return value


def relative(value):
    require(type(value) is str and value and ':' not in value and '\\' not in value
            and not value.startswith('/') and all(x not in ('', '.', '..') for x in value.split('/')),
            'Canonical confined relative file path required')
    return value


def validate_binding(value):
    keys(value, ('path', 'bytes', 'sha256'), 'raw file binding')
    relative(value['path']); integer(value['bytes'], 0, CAPS['raw_export_bytes']); digest(value['sha256'])
    require(value['bytes'] > 0 or value['sha256'] == hashlib.sha256(b'').hexdigest(), 'Empty raw log/file requires the exact empty digest')
    return value


def _bindings(rows):
    require(type(rows) is list and 0 < len(rows) <= 1024, 'Nonempty bounded file closure required')
    for row in rows:
        validate_binding(row)
    paths = [row['path'] for row in rows]
    require(paths == sorted(set(paths)), 'Sorted unique complete binding paths required')
    return rows


def _identity(value, *, child=False):
    fields = ('pid', 'create_time', 'exe', 'ppid', 'first_observed_sample', 'ownership') if child else ('pid', 'create_time', 'exe', 'ppid')
    keys(value, fields, 'original process identity')
    integer(value['pid'], 1, (1 << 31)-1); integer(value['ppid'], 1, (1 << 31)-1)
    require(type(value['create_time']) is float and math.isfinite(value['create_time'])
            and value['create_time'] > 0, 'Exact finite original process birth required')
    require(type(value['exe']) is str and value['exe'] and Path(value['exe']).is_absolute(), 'Observed absolute original executable required')
    return value


def _native_fact(value, descriptor):
    require(type(value) is dict and set(value) in ({'status', 'calls'}, {'status', 'calls', 'loader'}),
            'Closed critical raw native fact required')
    require(value['status'] == 'NATIVE_SAMPLE_VALIDATED' and value.get('loader', 'LOADED') == 'LOADED', 'Successful native QPC validation required')
    calls = value['calls']
    names = ('identity_before', 'frequency_before', 'counter_before_validation',
             'frequency_after', 'identity_after', 'counter_after_validation')
    require(type(calls) is list and len(calls) == 6, 'Six exact native API returns required')
    for row, name in zip(calls, names):
        keys(row, ('api', 'status', 'value'), 'native API return')
        require(row['api'] == name and row['status'] == 'RETURNED', 'Ordered native calls must all return')
    for i in (0, 4):
        require(type(calls[i]['value']) in (tuple, list) and list(calls[i]['value']) == [descriptor['host_id'], descriptor['boot_id']], 'Original native host/boot join required')
    for i in (1, 3):
        integer(calls[i]['value'], 1)
        require(calls[i]['value'] == descriptor['frequency_hz'], 'Native frequency changed')
    integer(calls[2]['value']); integer(calls[5]['value'], calls[2]['value'])
    return calls[5]['value']


def validate_native_capture(capture, *, require_success=False):
    """Validate native fixture facts; a successful structure remains nonauthority."""
    require(type(require_success) is bool and type(capture) is dict, 'Explicit native review mode')
    require(capture.get('schema') == NATIVE_SCHEMA and type(capture.get('fixture_only')) is bool
            and type(capture.get('cpu_only')) is bool, 'Distinct full native capture provenance required')
    # This preparation accepts CPU native fixtures exclusively. Actual candidates
    # need a concrete source-bound issuing path that this module does not provide.
    require(capture['fixture_only'] is True and capture['cpu_only'] is True, 'Only explicit CPU native fixtures are reviewable here')
    for field in ('actual_gpu_launches', 'model_calls', 'cuda_calls'):
        integer(capture.get(field), 0, 0)
    for field in ('actual_full_reference_runs', 'actual_full_timing_runs'):
        integer(capture.get(field), 0, 0)
    for field in ('arrays_decoded', 'actual_authority', 'gpu_evidence_admitted', 'sampling_dispatched', 'training_authorized'):
        require(capture.get(field) is False, 'CPU native fixture cannot claim actual or scientific authority: ' + field)
    integer(capture.get('launch_count'), 1, 1)
    integer(capture.get('automatic_retries'), 0, 0)
    require(capture.get('budget_extension') is False, 'No task retry or original budget extension')
    sources = _bindings(capture.get('source_bindings'))
    require(capture.get('source_unchanged') is True, 'Original source recheck must return unchanged')
    source_snapshot = capture.get('original_file_snapshot')
    require(type(source_snapshot) is list and len(source_snapshot) == len(sources), 'Complete original native source custody required')
    for original, binding in zip(source_snapshot, sources):
        keys(original, ('path', 'bytes', 'sha256', 'device', 'inode', 'size', 'mtime_ns'), 'native original source snapshot')
        require({key: original[key] for key in ('path', 'bytes', 'sha256')} == binding, 'Native original source snapshot must join exact binding order')
        for key in ('device', 'inode', 'size', 'mtime_ns'): integer(original[key], 0, (1 << 127)-1)
        require(original['size'] == binding['bytes'], 'Native original source size join required')
    supervisor = capture.get('supervisor'); require(type(supervisor) is dict, 'Original native supervisor required')
    require({'primary_failure', 'secondary_failures', 'stop_reason', 'original_handle_returncode',
             'job_handle_closed', 'final_sample'} <= set(supervisor), 'Original native terminal joins cannot be omitted')
    descriptor = qpc.validate_descriptor(supervisor.get('clock_descriptor'))
    require(descriptor['wall_seconds'] == 900 and supervisor.get('resource_caps') == CAPS, 'Unchanged full 900-second/10000-call caps required')
    keys(supervisor['resource_caps'], CAPS, 'fixed native resource caps')
    for key, expected in CAPS.items(): integer(supervisor['resource_caps'][key], expected, expected)
    owner = supervisor.get('owner'); keys(owner, ('pid', 'create_time'), 'original owner')
    integer(owner['pid'], 1, (1 << 31)-1)
    require(type(owner['create_time']) is float and owner == dict(pid=descriptor['owner_pid'], create_time=descriptor['owner_create_time']), 'Original owner PID/birth must join QPC descriptor')
    require(supervisor.get('nonce') == descriptor['owner_nonce'], 'Original owner nonce join required')
    original_owner = _identity(supervisor.get('original_owner_identity'))
    require({key: original_owner[key] for key in owner} == owner, 'Original owner exe/ppid observation must join birth')
    worker = supervisor.get('worker'); keys(worker, ('pid', 'create_time'), 'original worker')
    integer(worker['pid'], 1, (1 << 31)-1)
    require(type(worker['create_time']) is float and worker['create_time'] >= owner['create_time'], 'Original worker birth must follow original owner')
    observations = supervisor.get('native_member_observations')
    require(type(observations) is list and 1 <= len(observations) <= 128
            and all(type(row) is dict for row in observations), 'Original suspended child observations required')
    first = _identity(supervisor.get('original_popen_identity'), child=True)
    require(first['ownership'] == 'OWNED_POPEN_HANDLE' and first['ppid'] == owner['pid'], 'One independent immutable original Popen birth/exe/parent observation required')
    actual = _identity(supervisor.get('original_worker_identity'), child=True)
    require({key: actual[key] for key in worker} == worker, 'Claimed actual worker must join original observed birth/exe')
    role = supervisor.get('worker_role')
    if role == 'ORIGINAL_POPEN':
        require(actual == first, 'Direct worker is exactly the original Popen identity')
    else:
        require(role == 'VENV_REDIRECTOR_CHILD' and actual['pid'] != first['pid']
                and actual['ppid'] == first['pid'] and actual['create_time'] >= first['create_time']
                and actual['ownership'] == 'WINDOWS_JOB', 'Exact observed venv launcher/worker parent and birth chain required')
    for original in (first, actual):
        require(any(all(row.get(key) == original[key] for key in ('pid', 'create_time', 'exe', 'ppid')) for row in observations), 'Original launcher and actual worker must remain in captured owned observations')
        qpc.require_domain(descriptor, original['first_observed_sample'])
    command = capture.get('command')
    require(type(command) is list and command and all(type(x) is str and x for x in command)
            and Path(command[0]).is_absolute()
            and os.path.normcase(os.path.normpath(command[0])) == os.path.normcase(os.path.normpath(first['exe'])), 'Original launch executable must join exact command, never a generic Python name')
    born = qpc.require_domain(descriptor, first['first_observed_sample'])
    operations = supervisor.get('owned_resource_operations')
    keys(operations, ('job_create', 'process_launch', 'original_birth_observation', 'attach_and_resume'), 'native ownership operations')
    for row in operations.values():
        keys(row, ('entered', 'returned'), 'native ownership operation')
        require(row['entered'] is True and row['returned'] is True, 'Original Job/launch/birth/attach-resume must return')
    require(supervisor.get('native_containment') == 'WINDOWS_JOB' and supervisor.get('platform') == 'windows', 'Native Windows Job containment required')
    require(supervisor.get('cleanup_verified') is True and supervisor.get('remaining_running') == []
            and supervisor.get('remaining_zombie') == [] and supervisor.get('cleanup_errors') == []
            and supervisor.get('clock_failure') is None and supervisor.get('native_clock_verified') is True,
            'Owned cleanup and raw clock must be verified without residuals')
    integer(supervisor.get('native_owned_members_after_cleanup'), 0, 0)
    require(supervisor.get('job_handle_closed') is True, 'Original native Job close must return')
    handle = supervisor.get('original_popen_cleanup')
    keys(handle, ('entered', 'returned', 'verified', 'errors'), 'original Popen cleanup')
    require(type(handle['entered']) is bool and type(handle['returned']) is bool
            and handle['entered'] == handle['returned'] and handle['verified'] is True and handle['errors'] == [], 'Original handle cleanup must be verified inactive')
    integer(supervisor.get('worker_returncode'), -2147483648, 2147483647)
    integer(supervisor.get('original_handle_returncode'), -2147483648, 2147483647)
    require(supervisor['worker_returncode'] == supervisor['original_handle_returncode'], 'Original handle and observed exit must agree')
    require(supervisor.get('worker_returncode_scope') == 'ORIGINAL_POPEN_HANDLE; actual worker exit separately observed by birth and Job empty'
            and 'original_worker_returncode' in supervisor and supervisor['original_worker_returncode'] is None,
            'A venv original launcher handle cannot invent the actual child worker exit code')
    timing = qpc.timing_values(descriptor, supervisor.get('execution_stop_sample'), supervisor.get('cleanup_descriptor'), supervisor.get('cleanup_end_sample'))
    for key, value in timing.items():
        integer(supervisor.get(key)); require(supervisor[key] == value, 'Exact raw duration join required')
    final = qpc.require_domain(descriptor, supervisor.get('final_sample'))
    require(born <= supervisor['execution_stop_sample']['tick'] <= supervisor['cleanup_end_sample']['tick'] <= final < descriptor['owner_deadline_tick'], 'Original native endpoints must remain inside original 900-second interval')
    rows = supervisor.get('native_clock_receipts')
    require(type(rows) is list and 1 <= len(rows) <= 256, 'Bounded critical native ledger required')
    ticks = [_native_fact(row, descriptor) for row in rows]
    require(ticks[0] == descriptor['owner_start_tick'] and all(a <= b for a, b in zip(ticks, ticks[1:])), 'Native ledger starts at original owner and never regresses')
    require(all(tick in ticks for tick in (born, supervisor['execution_stop_sample']['tick'], supervisor['cleanup_end_sample']['tick'], final)), 'Birth/stop/cleanup/final need original native facts')
    integer(supervisor.get('observed_worker_tree_peak_rss_bytes'), 0, CAPS['host_rss_bytes'])
    integer(supervisor.get('aggregate_encoded_bytes'), 1, CAPS['raw_export_bytes'])
    integer(supervisor.get('automatic_retries'), 0, 0)
    require(supervisor.get('budget_extension') is False, 'No supervisor retry/extension')
    require(type(supervisor.get('completed')) is bool and type(supervisor.get('secondary_failures')) is list, 'Explicit completion and secondary failures required')
    if require_success:
        require(supervisor['completed'] is True and supervisor.get('stop_reason') is None
                and supervisor['worker_returncode'] == 0 and supervisor.get('primary_failure') is None
                and supervisor['secondary_failures'] == [] and capture.get('supervision_error') is None,
                'STOP or primary/cleanup failure cannot become successful full outcome')
    else:
        require(supervisor['completed'] is False or supervisor.get('stop_reason') is None
                and supervisor.get('primary_failure') is None and supervisor['secondary_failures'] == [], 'Successful native fixture cannot hide STOP/failure')
    return dict(status='CPU_NATIVE_STRUCTURE_REVIEWED', native_structure_valid=True,
                publication_authority_verified=False, actual_authority=False,
                real_reference_admitted=False, arrays_decoded=False, execution_ready=False,
                optimizer_updates=0, training_authorized=False, timing=timing)


def _plain(path, root):
    path = root / relative(path)
    for ancestor in (root, *path.parents):
        info = ancestor.lstat()
        require(stat.S_ISDIR(info.st_mode) and not ancestor.is_symlink()
                and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain file ancestors required')
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and not path.is_symlink()
            and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain original regular file required')
    return path, info


def _signature(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size, mtime_ns=info.st_mtime_ns)


def _read_bound(root, bound):
    validate_binding(bound); path, before = _plain(bound['path'], root)
    require(before.st_size == bound['bytes'], 'Original file size differs')
    h = hashlib.sha256(); total = 0
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        while True:
            block = stream.read(min(1 << 20, bound['bytes'] + 1 - total))
            if not block:
                break
            h.update(block); total += len(block)
            require(total <= bound['bytes'], 'Bounded original read exceeded binding')
    after = path.lstat()
    require(_signature(before) == _signature(opened) == _signature(after)
            and total == bound['bytes'] and h.hexdigest() == bound['sha256'], 'Raw bytes or original file changed during stable read')
    return _signature(before)


def capture_original_files(root, bindings):
    """Explicit bounded raw-byte read; never opens NPZ as arrays."""
    root = Path(root).absolute(); _bindings(bindings)
    require(sum(row['bytes'] for row in bindings) <= 64 << 20, 'Bounded complete raw-byte closure')
    return dict(schema=SNAPSHOT_SCHEMA, entries=[dict(binding=copy.deepcopy(row), identity=_read_bound(root, row)) for row in bindings], actual_authority=False, arrays_decoded=False)


def verify_original_files(snapshot, root, expected_bindings):
    keys(snapshot, ('schema', 'entries', 'actual_authority', 'arrays_decoded'), 'original inode snapshot')
    require(snapshot['schema'] == SNAPSHOT_SCHEMA and snapshot['actual_authority'] is False and snapshot['arrays_decoded'] is False, 'Explicit nonauthority raw snapshot required')
    _bindings(expected_bindings)
    require(type(snapshot['entries']) is list and len(snapshot['entries']) == len(expected_bindings), 'Complete original inode closure required')
    root = Path(root).absolute()
    for entry, bound in zip(snapshot['entries'], expected_bindings):
        keys(entry, ('binding', 'identity'), 'original file custody')
        require(entry['binding'] == bound, 'Snapshot must join exact externally supplied complete bindings')
        keys(entry['identity'], ('device', 'inode', 'size', 'mtime_ns'), 'original physical file identity')
        for number in entry['identity'].values():
            integer(number, 0, (1 << 127)-1)
        require(_read_bound(root, bound) == entry['identity'], 'Original inode/mtime custody changed, even if bytes match')
    return dict(original_file_bindings_verified=True, actual_authority=False, arrays_decoded=False)


def validate_source_closure(closure, *, expected_sources):
    keys(closure, ('binding', 'manifest'), 'complete source closure')
    validate_binding(closure['binding'])
    value = closure['manifest']
    keys(value, ('schema', 'fixture_only', 'source_bindings', 'actual_authority'), 'source manifest')
    require(value['schema'] == CLOSURE_SCHEMA and value['fixture_only'] is True and value['actual_authority'] is False, 'CPU complete source manifest required')
    _bindings(value['source_bindings']); _bindings(expected_sources)
    require(value['source_bindings'] == expected_sources, 'Complete source cluster must join externally fixed manifest; no subset')
    require(set(MANDATORY_FULL_SOURCES) <= {row['path'] for row in expected_sources}, 'Full scheduler/model/admission/native dependency closure required')
    return value


def _join_window(row, mode, number, previous_calls):
    keys(row, ('number', 'started', 'complete', 'output', 'started_metadata', 'complete_metadata'), 'durable window join')
    integer(row['number'], number, number)
    for key, suffix in (('started', 'started.json'), ('complete', 'complete.json'), ('output', 'output.npz')):
        validate_binding(row[key]); require(row[key]['path'] == 'window_%04d_%s' % (number, suffix), 'Original consecutive window publication name required')
    started = row['started_metadata']; complete = row['complete_metadata']
    require(type(started) is dict and type(complete) is dict, 'Original durable JSON metadata required')
    require(started.get('status') == 'WINDOW_STARTED_NOT_COMPLETE'
            and complete.get('status') == 'WINDOW_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW', 'Started-only/partial output cannot be complete')
    for document in (started, complete):
        require(document.get('schema') == 'development_sampling_job_support_v1'
                and document.get('fixture_only') is True and document.get('mode') == mode,
                'Same CPU journal schema/mode/provenance required')
        integer(document.get('window_number'), number, number)
    metadata = ('steps', 'window_index', 'seed', 'seed_base', 'kind', 'repetition', 'timed',
                'own_generated_history', 'prefix_present', 'prefix_raw_sha256', 'commit_slice', 'lookahead_discarded')
    require(all(key in started and key in complete and started[key] == complete[key] for key in metadata), 'Immutable original window metadata must join start and completion')
    steps = integer(started['steps'], 25, 50); require(steps in (25, 50), 'Exact RK4 50/25 solver only')
    index = integer(started['window_index'], 0, 15)
    seedbase = integer(started['seed_base']); require(seedbase in (144123, 244123), 'Fixed paired seed base required')
    integer(started['seed'], seedbase+index, seedbase+index)
    require(type(started['kind']) is str and type(started['timed']) is bool
            and type(started['own_generated_history']) is bool
            and started['own_generated_history'] == (started['kind'] != 'warmup' and not started['kind'].endswith('warmup'))
            and type(started['prefix_present']) is bool and started['prefix_present'] == (index != 0)
            and started['commit_slice'] == ([0, 30] if index == 0 else [20, 30]), 'Cold-first/self-history/commit slices must join')
    integer(started['lookahead_discarded'], 4, 4)
    require(started['prefix_raw_sha256'] is None if index == 0 else digest(started['prefix_raw_sha256']), 'Cold prefix absent; later prefix raw digest required')
    integer(started.get('entered_field_calls_before'), previous_calls, previous_calls)
    integer(started.get('actual_field_calls_before'), 0, 0)
    integer(started.get('simulated_field_calls_before'), previous_calls, previous_calls)
    calls = 4 * steps
    integer(complete.get('window_field_calls'), calls, calls)
    integer(complete.get('entered_field_calls'), previous_calls + calls, previous_calls + calls)
    require(complete.get('started') == row['started'] and complete.get('output') == row['output'], 'Complete metadata must bind original start and output')
    digest(complete.get('normalized_sha256'))
    seconds = complete.get('sampling_seconds')
    require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0, 'Positive finite sampling observation required')
    return previous_calls + calls, steps, index


def validate_full_outcome(value, *, expected_sources):
    """Review candidate full CPU joins, with no actual reference issuing path."""
    keys(value, ('schema', 'status', 'fixture_only', 'cpu_only', 'mode', 'job_plan', 'native_capture',
                 'source_closure', 'model_state_contract', 'worker_terminal', 'journal',
                 'window_joins', 'chain_joins', 'postpublication_seal', 'encoded_export',
                 'primary_failure', 'secondary_failures', 'automatic_task_retries', 'budget_extension'), 'full outcome')
    require(value['schema'] == SCHEMA and value['status'] == 'CPU_FULL_OUTCOME_CANDIDATE'
            and value['fixture_only'] is True and value['cpu_only'] is True, 'Explicit CPU full outcome only')
    mode = value['mode']; require(type(mode) is str and mode in MODE_COUNTS, 'Closed single-job mode')
    expected = MODE_COUNTS[mode]
    plan = value['job_plan']; keys(plan, ('seed', 'repetition', 'measured_order'), 'fixed single job plan')
    if mode == 'reference':
        require(all(item is None for item in plan.values()), 'Reference has the fixed two-seed schedule only')
        schedule = [(50, 0, 144123, 'reference_warmup', None, False)]
        schedule += [(50, i, seed, 'reference', None, False) for seed in (144123, 244123) for i in range(16)]
    else:
        integer(plan['seed']); require(plan['seed'] in (144123, 244123), 'One prescribed timing seed')
        integer(plan['repetition'], 0, 3)
        require(type(plan['measured_order']) is list and plan['measured_order'] in ([50, 25], [25, 50])
                and all(type(x) is int for x in plan['measured_order']), 'Exact prescribed balanced solver order')
        schedule = [(50, 0, plan['seed'], 'identity_gate_warmup', None, False)]
        schedule += [(50, i, plan['seed'], 'identity_gate', None, False) for i in range(16)]
        for steps in plan['measured_order']:
            schedule.append((steps, 0, plan['seed'], 'measured_warmup', None, False))
            schedule += [(steps, i, plan['seed'], 'measured', plan['repetition'], True) for i in range(16)]
    validate_native_capture(value['native_capture'], require_success=True)
    validate_source_closure(value['source_closure'], expected_sources=expected_sources)
    require(value['native_capture'].get('source_bindings') == expected_sources
            and value['native_capture'].get('source_unchanged') is True, 'Native capture and full outcome must join the same exact unchanged source closure')
    require(value['primary_failure'] is None and value['secondary_failures'] == []
            and value['budget_extension'] is False, 'Original primary and cleanup failures cannot be cleared for PASS')
    integer(value['automatic_task_retries'], 0, 0)
    model = value['model_state_contract']
    keys(model, ('before_sha256', 'after_sha256', 'expected_sha256', 'complete_state_dict',
                 'includes_persistent_bn_buffers', 'optimizer_updates', 'eval', 'no_grad',
                 'requires_grad', 'postprocess', 'gt_used'), 'full model state contract')
    for key in ('before_sha256', 'after_sha256', 'expected_sha256'):
        digest(model[key])
    require(model['before_sha256'] == model['after_sha256'] == model['expected_sha256'], 'Complete model parameter/buffer hash must remain unchanged')
    require(model['complete_state_dict'] is True and model['includes_persistent_bn_buffers'] is True
            and model['eval'] is True and model['no_grad'] is True and model['requires_grad'] is False
            and model['postprocess'] is False and model['gt_used'] is False, 'Pure eval/no-grad complete-state/BN-buffer contract required')
    integer(model['optimizer_updates'], 0, 0)
    terminal = value['worker_terminal']
    keys(terminal, ('fixture_only', 'mode', 'entered_field_calls', 'completed_windows', 'completed_chains',
                    'owner_nonce', 'owner_pid', 'owner_create_time', 'clock_descriptor',
                    'state_unchanged', 'backend_cleanup_finished', 'primary_failure', 'secondary_failures'), 'worker terminal')
    require(terminal['fixture_only'] is True and terminal['mode'] == mode and terminal['state_unchanged'] is True
            and terminal['backend_cleanup_finished'] is True and terminal['primary_failure'] is None
            and terminal['secondary_failures'] == [], 'Complete worker terminal must preserve errors and original provenance')
    descriptor = value['native_capture']['supervisor']['clock_descriptor']
    require(terminal['clock_descriptor'] == descriptor and terminal['owner_nonce'] == descriptor['owner_nonce']
            and type(terminal['owner_pid']) is int and terminal['owner_pid'] == descriptor['owner_pid']
            and type(terminal['owner_create_time']) is float and terminal['owner_create_time'] == descriptor['owner_create_time'], 'Worker terminal must join original owner nonce/birth/clock')
    for field, expected_name in (('entered_field_calls', 'calls'), ('completed_windows', 'windows'), ('completed_chains', 'chains')):
        integer(terminal[field], expected[expected_name], expected[expected_name])
    journal = value['journal']; require(type(journal) is dict, 'Durable journal required')
    require(journal.get('schema') == 'development_sampling_job_support_v1' and journal.get('fixture_only') is True
            and journal.get('active_unknown_window') is None and journal.get('original_qpc_descriptor') == descriptor,
            'Unknown partial window cannot be represented as complete')
    require(journal.get('actual_ready') is False and journal.get('scientific_completion') is False
            and journal.get('parent_cleanup_verified') is False, 'Worker journal cannot claim actual admission or parent cleanup authority')
    integer(journal.get('completed_windows'), expected['windows'], expected['windows'])
    integer(journal.get('completed_chains'), expected['chains'], expected['chains'])
    windows = value['window_joins']; require(type(windows) is list and len(windows) == expected['windows'], 'All started/complete/output window joins required')
    calls = 0; order = []
    for number, row in enumerate(windows, 1):
        calls, steps, index = _join_window(row, mode, number, calls); order.append((steps, index))
        document = row['started_metadata']
        require((steps, index, document['seed_base'], document['kind'], document['repetition'], document['timed'])
                == schedule[number-1], 'Seed/kind/repetition/timing must join exact fixed window schedule')
    require(calls == expected['calls'], 'Joined window calls differ from worker total')
    if mode == 'reference':
        require(order == [(50, 0)] + [(50, i) for _ in range(2) for i in range(16)], 'Exact two-seed 50-step reference schedule required')
    else:
        prefix = [(50, 0)] + [(50, i) for i in range(16)]
        suffix = [[(steps, 0)] + [(steps, i) for i in range(16)] for steps in (50, 25)]
        require(order == prefix + suffix[0] + suffix[1] or order == prefix + suffix[1] + suffix[0], 'Full 50 gate must precede every 25 call including warmup')
    require(journal.get('completed_window_bindings') == [row['complete'] for row in windows], 'Original completed window binding order must join journal')
    chains = value['chain_joins']; require(type(chains) is list and len(chains) == expected['chains'], 'All durable sixteen-window chain joins required')
    starts = [2, 18] if mode == 'reference' else [2, 19, 36]
    for number, (chain, start) in enumerate(zip(chains, starts), 1):
        keys(chain, ('binding', 'metadata'), 'complete chain join'); validate_binding(chain['binding'])
        require(chain['binding']['path'] == 'chain_%02d_complete.json' % number, 'Original chain publication name required')
        meta = chain['metadata']; require(type(meta) is dict and meta.get('status') == 'CHAIN_COMPLETE_DURABLE_REQUIRES_PARENT_REVIEW'
                and meta.get('schema') == 'development_sampling_job_support_v1' and meta.get('fixture_only') is True, 'Original complete chain provenance/status required')
        integer(meta.get('chain_number'), number, number)
        require(meta.get('windows') == [row['complete'] for row in windows[start-1:start+15]], 'Chain must join its original sixteen windows exactly once')
        original = windows[start-1]['complete_metadata']
        for key in ('steps', 'kind', 'repetition', 'timed'):
            require(meta.get(key) == original[key] and type(meta.get(key)) is type(original[key]), 'Chain plan metadata must join original windows')
        integer(meta.get('seed'), original['seed_base'], original['seed_base'])
        integer(meta.get('entered_field_calls'), windows[start+14]['complete_metadata']['entered_field_calls'], windows[start+14]['complete_metadata']['entered_field_calls'])
        require(meta.get('window_field_calls') == [4*original['steps']]*16
                and type(meta.get('window_field_calls')) is list and all(type(x) is int for x in meta['window_field_calls']), 'Chain RK4 counts must join sixteen original windows')
    require(journal.get('completed_chain_bindings') == [row['binding'] for row in chains], 'Original chain binding order must join journal')
    exported = value['encoded_export']
    keys(exported, ('journal_file_bytes', 'other_supervisor_file_bytes', 'durable_file_bytes',
                    'reserved_parent_seal_bytes', 'actual_parent_seal_bytes', 'total_reserved_bytes'), 'complete encoded export')
    integer(exported['journal_file_bytes'], 1, CAPS['raw_export_bytes'])
    integer(exported['other_supervisor_file_bytes'], 1, CAPS['raw_export_bytes'])
    integer(exported['durable_file_bytes'], 1, CAPS['raw_export_bytes'])
    integer(exported['reserved_parent_seal_bytes'], PARENT_SEAL_RESERVATION_BYTES, PARENT_SEAL_RESERVATION_BYTES)
    integer(exported['actual_parent_seal_bytes'], 1, PARENT_SEAL_RESERVATION_BYTES)
    integer(exported['total_reserved_bytes'], 1, CAPS['raw_export_bytes'])
    require(exported['durable_file_bytes'] == exported['journal_file_bytes'] + exported['other_supervisor_file_bytes']
            and exported['total_reserved_bytes'] == exported['durable_file_bytes'] + PARENT_SEAL_RESERVATION_BYTES
            and journal.get('raw_export_bytes') == exported['journal_file_bytes'] + PARENT_SEAL_RESERVATION_BYTES
            and value['native_capture']['supervisor']['aggregate_encoded_bytes'] == exported['durable_file_bytes'] + exported['actual_parent_seal_bytes']
            and journal.get('parent_seal_reservation_bytes') == PARENT_SEAL_RESERVATION_BYTES, 'Every encoded byte plus original parent seal reservation must join')
    publications = journal.get('publications'); require(type(publications) is list and publications, 'All durable exclusive publications required')
    names = []
    for publication in publications:
        require(type(publication) is dict and publication.get('accepted') is True
                and publication.get('status') == 'DURABLE_REQUIRES_PARENT_REVIEW'
                and publication.get('secondary_cleanup_failures', []) == [], 'Partial/close-failed publication cannot be accepted')
        validate_binding(publication.get('binding')); names.append(publication['name'])
        require(publication['name'] == publication['binding']['path'], 'Exclusive original basename must join binding')
        integer(publication.get('encoded_bytes'), publication['binding']['bytes'], publication['binding']['bytes'])
        keys(publication.get('original_file_identity'), ('device', 'inode'), 'original export inode')
        for number in publication['original_file_identity'].values(): integer(number, 0, (1 << 127)-1)
    require(len(names) == len(set(names)) and journal.get('paths') == {row['name']: row['binding'] for row in publications}, 'Complete unique exclusive publication map required')
    require(sum(row['encoded_bytes'] for row in publications) == exported['journal_file_bytes'], 'Encoded export must count every journal publication once')
    required = [row[key] for row in windows for key in ('started', 'complete', 'output')] + [row['binding'] for row in chains]
    require(all(journal['paths'].get(row['path']) == row for row in required), 'Every window/chain publication must be in original export map')
    seal = value['postpublication_seal']
    keys(seal, ('schema', 'fixture_only', 'capture_binding', 'capture_original_identity', 'original_qpc_descriptor', 'final_sample', 'native_receipt', 'publication_complete', 'automatic_task_retries', 'budget_extension'), 'independent postpublication seal')
    require(seal['schema'] == 'development_sampling_full_postpublication_seal_v1'
            and seal['fixture_only'] is True and seal['publication_complete'] is True
            and seal['original_qpc_descriptor'] == descriptor and seal['budget_extension'] is False, 'Original separate completed postpublication seal required')
    validate_binding(seal['capture_binding'])
    keys(seal['capture_original_identity'], ('device', 'inode'), 'sealed capture original identity')
    for number in seal['capture_original_identity'].values(): integer(number, 0, (1 << 127)-1)
    integer(seal['automatic_task_retries'], 0, 0)
    final = qpc.require_domain(descriptor, seal['final_sample'])
    require(value['native_capture']['supervisor']['final_sample']['tick'] <= final < descriptor['owner_deadline_tick']
            and _native_fact(seal['native_receipt'], descriptor) == final, 'Separate postpublication fact must remain inside original 900-second owner')
    return dict(status='CPU_FULL_OUTCOME_STRUCTURE_REVIEWED', mode=mode, entered_field_calls=calls,
                completed_windows=len(windows), completed_chains=len(chains),
                structural_joins_valid=True, original_file_bindings_verified=False,
                actual_authority=False, real_reference_admitted=False, arrays_decoded=False,
                execution_ready=False, scientific_completion=False, optimizer_updates=0,
                training_authorized=False)


def require_real_reference_authority(value):
    raise FullOutcomeError('Concrete source-bound full reference authority is not implemented; candidate JSON and CPU/native fixtures cannot admit array decode or GPU execution')


def _strict_json_file(root, bound):
    require(bound['path'].endswith('.json') and bound['bytes'] <= 1 << 20, 'Bounded JSON metadata only; arrays are never decoded')
    original = _read_bound(root, bound)
    path, before = _plain(bound['path'], root)
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno()); raw = stream.read(bound['bytes'] + 1)
    after = path.lstat()
    require(original == _signature(before) == _signature(opened) == _signature(after)
            and len(raw) == bound['bytes'] and hashlib.sha256(raw).hexdigest() == bound['sha256'], 'Original JSON changed after raw-byte binding')
    def pairs(rows):
        result = {}
        for key, item in rows:
            require(key not in result, 'Duplicate durable JSON key')
            result[key] = item
        return result
    def constant(item):
        raise FullOutcomeError('Nonfinite durable JSON: ' + item)
    try:
        return json.loads(raw.decode('utf8'), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise FullOutcomeError('Valid bounded durable JSON required') from error


def verify_full_outcome_files(value, *, root, expected_sources, snapshot,
                              journal_directory, postpublication_seal_binding):
    """Join every raw original file and JSON fact, without granting real authority.

    The caller supplies a previously captured snapshot and the exact frozen
    source set. This CPU operation does not establish that those facts came
    from an admitted GPU execution; that concrete issuing path remains closed.
    """
    review = validate_full_outcome(value, expected_sources=expected_sources)
    root = Path(root).absolute(); relative(journal_directory)
    validate_binding(postpublication_seal_binding)
    closure = value['source_closure']; seal = value['postpublication_seal']
    capture_binding = seal['capture_binding']
    def prefixed(binding):
        return {**binding, 'path': journal_directory + '/' + binding['path']}
    bindings = [*expected_sources, closure['binding'], capture_binding, postpublication_seal_binding,
                *[prefixed(row['binding']) for row in value['journal']['publications']]]
    native_logs = value['native_capture'].get('raw_log_bindings', [])
    require(type(native_logs) is list, 'Explicit supervisor raw log bindings required')
    for row in native_logs: validate_binding(row)
    bindings += native_logs
    bindings.sort(key=lambda row: row['path']); _bindings(bindings)
    verify_original_files(snapshot, root, bindings)
    require(_strict_json_file(root, closure['binding']) == closure['manifest'], 'Complete source manifest JSON does not match bound file')
    require(_strict_json_file(root, capture_binding) == value['native_capture'], 'Native capture JSON does not match bound original publication')
    require(_strict_json_file(root, postpublication_seal_binding) == seal, 'Separate postpublication seal differs from bound JSON')
    require(value['encoded_export']['other_supervisor_file_bytes'] == capture_binding['bytes'] + sum(row['bytes'] for row in native_logs)
            and value['encoded_export']['actual_parent_seal_bytes'] == postpublication_seal_binding['bytes'], 'Final export must count original supervisor/capture/log/seal encoded bytes exactly')
    identities = {entry['binding']['path']: entry['identity'] for entry in snapshot['entries']}
    for original in value['native_capture']['original_file_snapshot']:
        require({key: original[key] for key in ('device', 'inode', 'size', 'mtime_ns')}
                == identities[original['path']], 'Final file custody must retain original native source inode snapshot')
    require({key: identities[capture_binding['path']][key] for key in ('device', 'inode')}
            == seal['capture_original_identity'], 'Postpublication seal must join original capture inode')
    for publication in value['journal']['publications']:
        physical = identities[prefixed(publication['binding'])['path']]
        require({key: physical[key] for key in ('device', 'inode')} == publication['original_file_identity'], 'Journal export must retain original exclusive-created inode')
    for row in value['window_joins']:
        for key in ('started', 'complete'):
            require(_strict_json_file(root, prefixed(row[key])) == row[key + '_metadata'], 'Durable window JSON differs from independently joined facts')
    for row in value['chain_joins']:
        require(_strict_json_file(root, prefixed(row['binding'])) == row['metadata'], 'Durable chain JSON differs from independently joined facts')
    verify_original_files(snapshot, root, bindings)
    return {**review, 'status': 'CPU_FULL_OUTCOME_FILES_REVIEWED',
            'original_file_bindings_verified': True, 'actual_authority': False,
            'real_reference_admitted': False, 'arrays_decoded': False}


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', actual_authority=False,
                real_reference_admitted=False, execution_ready=False, arrays_decoded=False,
                native_calls=0, process_launches=0, model_calls=0, optimizer_updates=0,
                training_authorized=False)


if __name__ == '__main__':
    print(json.dumps(describe(), sort_keys=True))
