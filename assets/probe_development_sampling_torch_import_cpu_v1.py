"""E205: one bounded Windows debug observation of a default CPU Torch import.

This is a separate diagnostic, never a model/research admission capability.
No previous native attempt is retried and no existing runtime is modified.
"""
from pathlib import Path
import hashlib
import json
import os
import stat
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e205_torch_import_cpu_20261012'
OLD = ROOT / 'logs/e204_guard_fastpath_model_init_20261012'
SOURCES = [
    'assets/development_sampling_windows_debug_import_v1.py',
    'assets/development_sampling_torch_import_cpu_worker_v1.py',
    'assets/probe_development_sampling_torch_import_cpu_v1.py',
    'tests/regression/development_sampling_torch_import_cpu_v1_checks.py',
]
CAPS = dict(wall_seconds=60, cleanup_seconds=2, tree_rss_bytes=1 << 30,
    kernel_job_commit_bytes=1 << 30, parent_rss_observed_limit_bytes=1 << 30,
    sampled_parent_plus_targets_rss_bytes=1 << 30,
    raw_export_bytes=8 << 20, debug_events=10000, normal_debug_events=9000,
    processes=16, worker_export_bytes=256 << 10)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(',', ':'))


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def binding(path):
    path = Path(path).absolute()
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Plain diagnostic path ancestry')
    before = identity(path.stat())
    require(stat.S_ISREG(path.stat().st_mode), 'Regular diagnostic file')
    digest = hashlib.sha256(); count = 0
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Same raw file handle')
        while True:
            raw = stream.read(1 << 20)
            if not raw:
                break
            digest.update(raw); count += len(raw)
        require(identity(os.fstat(stream.fileno())) == before, 'Stable raw file handle')
    require(identity(path.stat()) == before and count == before['size'], 'Stable raw path')
    try:
        name = path.relative_to(ROOT).as_posix()
    except ValueError:
        name = str(path)
    return dict(path=name, bytes=count, sha256=digest.hexdigest())


def capture(path):
    path = Path(path).absolute()
    before = identity(path.stat()); result = binding(path)
    require(identity(path.stat()) == before, 'Stable captured source identity')
    return dict(binding=result, identity=before)


def recheck(rows):
    for row in rows:
        path = Path(row['binding']['path'])
        if not path.is_absolute():
            path = ROOT / path
        require(capture(path) == row, 'Exact diagnostic material raw and identity')


def export_size():
    return sum(path.stat().st_size for path in OUT.rglob('*') if path.is_file())


def publish(name, value):
    require(Path(name).name == name, 'Fixed output basename')
    raw = (canonical(value) + '\n').encode('ascii')
    require(len(raw) <= 4 << 20 and export_size() + len(raw) <= CAPS['raw_export_bytes'],
        'Bounded diagnostic export')
    with (OUT/name).open('xb') as stream:
        require(stream.write(raw) == len(raw), 'Complete exclusive evidence write')
        stream.flush(); os.fsync(stream.fileno())
    return binding(OUT/name)


def load(name):
    path = OUT / name
    require(path.stat().st_size <= 4 << 20, 'Bounded saved metadata')
    return json.loads(path.read_text(encoding='utf8'))


def prepare():
    require(os.name == 'nt' and sys.version_info[:3] == (3, 9, 13), 'Original local Windows Python 3.9.13')
    require(binding(OLD/'final_receipt_v1.json') == dict(
        path='logs/e204_guard_fastpath_model_init_20261012/final_receipt_v1.json', bytes=35199,
        sha256='31eb2694bf49dd3722e420d7783e2071403326733a079f7c357668eb3b7e3a8a'),
        'Original E204 final raw identity')
    require(binding(OLD/'protocol_v1.json') == dict(
        path='logs/e204_guard_fastpath_model_init_20261012/protocol_v1.json', bytes=39839,
        sha256='51ba6428bc848ddf2a8947023c9d5113aefe10b5e067b7aec76c4473c0b6b38b'),
        'Original E204 frozen protocol raw')
    original_final = json.loads((OLD/'final_receipt_v1.json').read_text(encoding='utf8'))
    for row in original_final['artifact_bindings']:
        require(binding(ROOT/row['path']) == row, 'Original E204 artifact raw SHA remains unchanged')
    previous = json.loads((OLD/'protocol_v1.json').read_text(encoding='utf8'))
    require(original_final['source_snapshot'] == previous['sources'], 'Same original source closure metadata')
    recheck(previous['sources'])
    for row in previous['runtime_snapshot']['files']:
        path = Path(row['binding']['path'])
        if not path.is_absolute():
            path = ROOT/path
        captured = capture(path)
        require(captured['binding'] == row['binding'] and all(captured['identity'][key] == row[key]
            for key in ('device', 'inode', 'size', 'mtime_ns')), 'Original E204 eight-file runtime custody')
    original_actual = json.loads((OLD/'actual_outcome_v1.json').read_text(encoding='utf8'))
    require(original_actual['status'] == 'FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT'
        and original_final['actual_attempt_succeeded'] is False
        and original_final['native_outcome_binding'] == binding(OLD/'actual_outcome_v1.json'),
        'Previous actual FAIL and exact original final association preserved')
    record_path = 'paper-workbench/records/2026-10-12-guard-fastpath-model-init.md'
    original_record = [row for row in original_final['documentation_bindings'] if row['path'] == record_path]
    require(len(original_record)==1 and binding(ROOT/record_path)==original_record[0], 'Original R046 raw preserved')
    base = Path(previous['runtime_snapshot']['profile']['base_executable'])
    core = [base, base.parent/'python39.dll', ROOT/'.venv/pyvenv.cfg',
        ROOT/'.venv/Lib/site-packages/torch/__init__.py',
        ROOT/'.venv/Lib/site-packages/torch/_utils_internal.py',
        base.parent/'Lib/platform.py', base.parent/'Lib/subprocess.py']
    protected = [capture(path) for path in sorted(OLD.rglob('*')) if path.is_file()]
    protected.append(capture(ROOT/'paper-workbench/records/2026-10-12-guard-fastpath-model-init.md'))
    formal = capture(ROOT/'article/thesis_draft.md')
    require(formal['binding']['bytes'] == 88504 and formal['binding']['sha256'] ==
        '35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a', 'Preserved formal body')
    value = dict(schema='e205_torch_import_cpu_protocol_v1', caps=CAPS,
        sources=[capture(ROOT/path) for path in SOURCES], core_runtime=[capture(path) for path in core],
        protected_e204=protected, formal_body=formal, base_executable=str(base),
        original_e204_final_binding=binding(OLD/'final_receipt_v1.json'),
        original_e204_custody=dict(artifacts=len(original_final['artifact_bindings']),
            sources=len(previous['sources']), runtime_files=8, r046_raw=True,
            all_6909_historical_files_rehashed=False),
        worker_flags=['-I', '-S', '-B', '-X', 'utf8'],
        planned_creation_flags=1 | 4 | 8 | 0x400,
        cpu_only_environment=dict(CUDA_VISIBLE_DEVICES=''),
        dependency_scope='Seven declared core files only; not a complete stdlib, third-party or native DLL closure.',
        action='One default import torch; no platform prewarming or Torch/private-cache/Popen patching.',
        observation='DEBUG_PROCESS pauses targets and changes scheduling; reproduces this run only, not E204 causal identity.',
        deadline_scope='COOPERATIVE_PARENT_DEADLINE_WITH_BOUNDED_WAIT; a single synchronous native call is not asynchronously preempted.',
        host_rss_scope='Sequential sampled parent plus target tree RSS <=1GiB; not an atomic snapshot or hard kernel RSS bound.',
        commandline_scope='Current Windows internal NT class60 raw command line, not per-application parsed argv.',
        no_explicit_cuda_model_tensor_data_calls=True, third_party_native_gpu_api_activity='UNOBSERVED',
        source_or_existing_runtime_modified=False, automatic_retries=0, optimizer_updates=0,
        research_admission=False, scientific_completion=False, quality='NOT_EVALUATED', training_admission='NO_GO')
    OUT.mkdir(parents=True, exist_ok=False)
    return dict(status='PREPARED_CPU_IMPORT_DIAGNOSTIC_ONLY', protocol_binding=publish('protocol_v1.json', value))


def check_protocol():
    protocol = load('protocol_v1.json')
    require(protocol['schema'] == 'e205_torch_import_cpu_protocol_v1' and protocol['caps'] == CAPS,
        'Exact CPU diagnostic protocol')
    require([row['binding']['path'] for row in protocol['sources']] == SOURCES, 'Exactly four frozen sources')
    recheck(protocol['sources']); recheck(protocol['core_runtime']); recheck(protocol['protected_e204'])
    recheck([protocol['formal_body']])
    return protocol


def verify_terminal(launch, cleanup, receipt, worker, nonce, seen_job_pids):
    """Pure association of this diagnostic's original native process facts."""
    require(type(launch) is dict and type(cleanup) is dict and type(receipt) is dict
        and type(worker) is dict, 'Complete saved native and worker facts')
    require(receipt['errors']==[] and cleanup['errors']==[] and receipt['closed'] is True
        and receipt['pending_event'] is None and cleanup['job_empty'] is True
        and cleanup['all_owned_handles_closed'] is True and cleanup['deadline_observed'] is True,
        'Original native errors, pending event, Job and owned physical handles')
    require(receipt['launch']==launch and launch['creation_flags']==(1|4|8|0x400),
        'Same original detached debug launch and flags')
    pid = launch['root_pid']; birth = launch['native_create_time_100ns']
    require(worker['worker_pid']==pid and worker['nonce']==nonce, 'Worker terminal belongs to original native PID')
    creates = receipt['process_creations']; exits = receipt['process_exits']
    require(0 < len(creates) == len(exits) <= CAPS['processes'], 'Complete bounded CREATE/EXIT pairs')
    create_keys = [(row['pid'],row['native_create_time_100ns']) for row in creates]
    exit_keys = [(row['pid'],row['native_create_time_100ns']) for row in exits]
    require(len(create_keys)==len(set(create_keys)) and sorted(create_keys)==sorted(exit_keys),
        'Original PID/native birth CREATE to EXIT correspondence')
    require(set(seen_job_pids) <= {row['pid'] for row in creates},
        'Every sampled owned Job PID has a complete captured debug identity')
    for row in creates:
        require(row['status']=='COMPLETE_NATIVE_CREATE_SNAPSHOT' and row['in_original_job'] is True
            and row['commandline_observation']['status']=='OBSERVED_CURRENT_INTERNAL_COMMANDLINE',
            'Complete native image, raw command line, birth and original Job create snapshot')
    for row in exits:
        require(row['status']=='COMPLETE_NATIVE_EXIT_SNAPSHOT' and row['exit_code']==row['native_exit_code']==0,
            'Original observed native process exits successfully')
    roots = [row for row in creates if row['pid']==pid and row['native_create_time_100ns']==birth]
    require(len(roots)==1 and os.path.normcase(roots[0]['executable'])==os.path.normcase(launch['command'][0]),
        'Original root launch birth and executable image')
    terminal = cleanup['pi_process_exit']
    require(terminal['pid']==pid and terminal['native_create_time_100ns']==birth and terminal['exit_code']==0,
        'Same original PI native birth, signaled terminal and exit zero')
    require(len(receipt['owned_query_close_receipts'])==len(creates)
        and receipt['rss_owned_close_attempts']==receipt['rss_owned_closes_verified'],
        'Original query duplicates and RSS handles physically closed')
    require(0 < receipt['event_count']==len(receipt['events'])<=CAPS['debug_events']
        and all(row['continue_attempts']==1 and row['continued'] is True for row in receipt['events']),
        'Every captured debug event continued exactly once')
    return dict(original_root_pid=pid, original_native_birth=birth, complete_process_pairs=len(creates),
        all_sampled_job_pids_captured=True, all_observed_process_exit_codes_zero=True,
        complete_native_debug_and_owned_cleanup=True, metadata_association_only=True)


def run():
    protocol = check_protocol()
    original_protocol_binding = binding(OUT/'protocol_v1.json')
    peer = load('source_peer_review_v1.json')
    controls = load('control_receipt_v1.json')
    require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and peer['driver_binding'] == binding(ROOT/SOURCES[2]), 'Independent current source review')
    require(controls['status'] == 'PASS' and controls['tests'] == 3 and controls['failures'] == 0
        and controls['errors'] == 0 and controls['skipped'] == 0
        and controls['protocol_binding'] == binding(OUT/'protocol_v1.json'), 'Three fresh native-free safety checks')
    require(os.name == 'nt' and sys.version_info[:3] == (3, 9, 13), 'Exact diagnostic host')
    nonce = str(uuid.uuid4())
    publish('attempt_consumed_v1.json', dict(cpu_import_attempts=1, nonce=nonce,
        protocol_binding=binding(OUT/'protocol_v1.json'), source_peer_binding=binding(OUT/'source_peer_review_v1.json'),
        control_receipt_binding=binding(OUT/'control_receipt_v1.json'), automatic_retries=0))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import development_sampling_windows_debug_import_v1 as native
    first = time.perf_counter_ns(); deadline = first + 60 * 1000000000
    runtime = None; launch = cleanup = None; errors = []; saved_events = []
    peak = parent_peak = combined_peak = 0; polls = 0; worker = None
    partial_rss = []; member_sets = []; seen_job_pids = set(); complete_rss_samples = 0
    exception_native_receipt = None
    def remember(stage, error):
        nonlocal exception_native_receipt
        fact = dict(stage=stage, type=type(error).__name__, message=str(error)[:2048], is_primary=not errors)
        for name in ('debug_event_receipt', 'debug_rss_receipt', 'debug_handle_close_receipt'):
            if hasattr(error, name):
                fact[name] = getattr(error, name)
        if hasattr(error, 'debug_runtime_receipt'):
            exception_native_receipt = getattr(error, 'debug_runtime_receipt')
        errors.append(fact)
    stream = None
    try:
        runtime = native.DebugRuntime()
        env = {key:value for key,value in os.environ.items() if not key.upper().startswith('PYTHON')
            and key.upper() not in ('__PYVENV_LAUNCHER__', 'VIRTUAL_ENV')}
        env['CUDA_VISIBLE_DEVICES'] = ''
        command = [protocol['base_executable'], *protocol['worker_flags'], str(ROOT/SOURCES[1]),
            '--import-once', '--out', str(OUT), '--nonce', nonce]
        launch = runtime.launch(command, str(ROOT), env)
        stream = (OUT/'debug_events_v1.ndjson').open('xb')
        while True:
            require(time.perf_counter_ns() < deadline, 'CPU import diagnostic 60 second deadline')
            require(export_size() < CAPS['raw_export_bytes'] - (2 << 20), 'Reserved terminal export space')
            event = runtime.next_event(10)
            if event is not None:
                try:
                    require(len(saved_events) < CAPS['normal_debug_events'], 'Normal event bound')
                    raw = (canonical(event)+'\n').encode('ascii')
                    require(len(raw) <= 128 << 10 and stream.tell()+len(raw) <= 2 << 20, 'Bounded event stream')
                    require(stream.write(raw)==len(raw), 'Complete debug event export')
                    if event.get('code') in (3, 5):
                        stream.flush(); os.fsync(stream.fileno())
                    saved_events.append(event)
                finally:
                    runtime.continue_event()
            observation = runtime.rss()
            polls += 1
            members = sorted(observation['member_ids']); seen_job_pids.update(members)
            if not member_sets or member_sets[-1]['member_ids'] != members:
                require(len(member_sets)<128, 'Bounded changed Job member sets')
                member_sets.append(dict(perf_counter_ns=time.perf_counter_ns(),member_ids=members))
            if observation.get('total_rss_complete', True):
                complete_rss_samples += 1
            else:
                require(len(partial_rss)<128, 'Bounded exit-race RSS metadata')
                partial_rss.append(observation)
            peak = max(peak, observation['total_rss_bytes'])
            parent_peak = max(parent_peak, observation['parent_rss_bytes'])
            combined_peak = max(combined_peak, observation['total_rss_bytes'] + observation['parent_rss_bytes'])
            require(peak <= CAPS['tree_rss_bytes'] and parent_peak <= CAPS['parent_rss_observed_limit_bytes']
                and combined_peak <= CAPS['sampled_parent_plus_targets_rss_bytes'],
                'Observed CPU target tree and parent RSS limit')
            if runtime.complete():
                break
        if stream is not None:
            stream.flush(); os.fsync(stream.fileno())
        worker = load('worker_done_v1.json')
        require(worker['nonce']==nonce and worker['status']=='PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED',
            'Original completed CPU worker import')
        require(worker['import_attempts']==1 and worker['import_call_returned'] is True
            and worker['platform_cache_before']['uname_cache_state']=='COLD'
            and worker['primary_failure'] is None and worker['secondary_failures']==[],
            'One returned cold default import without worker failure')
        current_log = binding(OUT/'torch_import_events_v1.ndjson')
        require(worker['log']['binding']['bytes']==current_log['bytes']
            and worker['log']['binding']['sha256']==current_log['sha256']
            and worker['log']['binding']['path']==str(OUT/'torch_import_events_v1.ndjson')
            and worker['log']['identity']==identity((OUT/'torch_import_events_v1.ndjson').stat()),
            'Original independently joined audit log raw and identity')
    except BaseException as error:
        remember('cpu_import_execution', error)
    finally:
        if stream is not None:
            try:
                stream.flush(); os.fsync(stream.fileno()); stream.close()
            except BaseException as error:
                remember('debug_export_close', error)
        if runtime is not None:
            try:
                cleanup = runtime.cleanup()
            except BaseException as error:
                remember('cpu_owned_cleanup', error)
    terminal = time.perf_counter_ns()
    receipt = exception_native_receipt
    if runtime is not None:
        try:
            receipt = runtime.receipt()
        except BaseException as error:
            remember('debug_runtime_terminal_receipt', error)
    if cleanup is None or not cleanup.get('job_empty') or not cleanup.get('all_owned_handles_closed'):
        remember('cleanup_terminal', ValueError('Complete owned Job/PI/duplicate closure was not observed'))
    completion = None
    try:
        completion = verify_terminal(launch, cleanup, receipt, worker, nonce, seen_job_pids)
    except BaseException as error:
        remember('native_worker_terminal_association', error)
    preservation = dict(sources=None, core_runtime=None, protected_e204=None, formal_body=None)
    try:
        for key, rows in [('sources', protocol['sources']), ('core_runtime', protocol['core_runtime']),
                ('protected_e204', protocol['protected_e204']), ('formal_body', [protocol['formal_body']])]:
            recheck(rows); preservation[key] = True
    except BaseException as error:
        remember('terminal_raw_preservation', error)
    value = dict(status='PASS_CPU_TORCH_IMPORT_AND_OBSERVED_PROCESS_LIFECYCLE' if not errors else
        'FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC', elapsed_seconds=(terminal-first)/1e9,
        nonce=nonce, launch=launch, cleanup=cleanup, debug_runtime_receipt=receipt,
        events_observed=len(saved_events), polls=polls, peak_target_tree_rss_bytes=peak,
        peak_parent_rss_bytes=parent_peak, peak_sampled_parent_plus_targets_rss_bytes=combined_peak,
        worker_observations=worker, errors=errors,
        native_worker_completion_association=completion,
        sampled_job_member_sets=member_sets, sampled_job_pids=sorted(seen_job_pids),
        complete_rss_samples=complete_rss_samples, exit_race_partial_rss_observations=partial_rss,
        hard_rss_upper_bound_proven=False,
        protocol_binding=original_protocol_binding, terminal_raw_preservation=preservation,
        cpu_diagnostic_entry_consumed=1,
        previous_e204_actual_failure_unchanged=preservation['protected_e204'], e204_member_identity_or_cause_proven=False,
        debug_observation_changes_scheduling=True, raw_commandline_not_parsed_argv=True,
        third_party_native_gpu_api_activity='UNOBSERVED', explicit_model_calls=0,
        optimizer_updates=0, automatic_retries=0, existing_runtime_modified=False,
        scientific_completion=False, quality='NOT_EVALUATED', training_admission='NO_GO')
    try:
        saved = publish('actual_outcome_v1.json', value)
    except BaseException as error:
        remember('actual_outcome_publication', error)
        value['status'] = 'FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC'
        try:
            saved = publish('actual_outcome_publication_failure_v1.json', value)
        except BaseException as secondary:
            remember('failure_evidence_publication', secondary)
            print(canonical(value), file=sys.stderr, flush=True)
            saved = None
    return dict(status=value['status'], elapsed_seconds=value['elapsed_seconds'], errors=errors,
        actual_outcome_binding=saved)


def main():
    args = sys.argv[1:]
    if args in ([], ['--describe']):
        print(canonical(dict(status='DESCRIBE_ONLY', caps=CAPS, cpu_import_attempts=0, model_calls=0)))
        return 0
    actions = {'--prepare': prepare, '--run': run}
    if len(args)!=1 or args[0] not in actions:
        return 2
    result = actions[args[0]]()
    print(canonical(result))
    return 2 if result['status'].startswith('FAIL') else 0


if __name__ == '__main__':
    raise SystemExit(main())
