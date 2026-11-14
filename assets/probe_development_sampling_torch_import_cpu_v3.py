"""E206: one bounded Windows debug observation of a default CPU Torch import.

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
OUT = ROOT / 'logs/e206_torch_import_cpu_v2_20261012'
OLD = ROOT / 'logs/e205_torch_import_cpu_20261012'
SOURCES = [
    'assets/development_sampling_windows_debug_import_v2.py',
    'assets/development_sampling_torch_import_cpu_worker_v2.py',
    'assets/probe_development_sampling_torch_import_cpu_v3.py',
    'tests/regression/development_sampling_torch_import_cpu_v2_checks.py',
    'assets/probe_development_sampling_torch_import_cpu_v2.py',
]
CAPS = dict(wall_seconds=60, cleanup_seconds=2, tree_rss_bytes=1 << 30,
    kernel_job_commit_bytes=1 << 30, parent_rss_observed_limit_bytes=1 << 30,
    sampled_parent_plus_targets_rss_bytes=1 << 30,
    raw_export_bytes=8 << 20, debug_events=10000, normal_debug_events=9000,
    processes=16, worker_export_bytes=256 << 10)
CONTROL_TESTS = 7
FAILED_CONTROLS = ROOT / 'logs/e206_torch_import_cpu_20261012'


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
    require(os.name == 'nt' and sys.version_info[:3] == (3, 9, 13), 'Original Windows Python 3.9.13')
    require(binding(OLD/'final_receipt_v1.json') == dict(
        path='logs/e205_torch_import_cpu_20261012/final_receipt_v1.json', bytes=29538,
        sha256='148cd496338708af2efb20bc6cc2759b739c6815c894dfda34280ee3d13239f0'),
        'Original E205 failed final raw')
    previous = json.loads((OLD/'protocol_v1.json').read_text(encoding='utf8'))
    old_final = json.loads((OLD/'final_receipt_v1.json').read_text(encoding='utf8'))
    require(binding(OLD/'protocol_v1.json') == old_final['protocol_binding'], 'Original E205 protocol raw')
    recheck(old_final['artifact_snapshots'])
    recheck(previous['sources']); recheck(previous['core_runtime']); recheck(previous['protected_e204'])
    recheck([previous['formal_body']])
    require(old_final['actual_attempt_succeeded'] is False
        and old_final['actual_outcome_status']=='FAIL_CPU_TORCH_IMPORT_DIAGNOSTIC',
        'Original E205 actual FAIL remains')
    protected_paths = [path for path in sorted(OLD.rglob('*')) if path.is_file()]
    protected_paths += [ROOT/row['binding']['path'] for row in previous['sources']]
    protected_paths += [ROOT/row['binding']['path'] for row in previous['protected_e204']]
    protected_paths += [ROOT/'paper-workbench/records/2026-10-12-torch-import-cpu-processes.md']
    protected_paths += [path for path in sorted(FAILED_CONTROLS.rglob('*')) if path.is_file()]
    unique = list(dict.fromkeys(protected_paths))
    original_record = [row for row in old_final['documentation_snapshots']
        if row['binding']['path']=='paper-workbench/records/2026-10-12-torch-import-cpu-processes.md']
    require(len(original_record)==1, 'Original R047 doc snapshot')
    recheck(original_record)
    formal = capture(ROOT/'article/thesis_draft.md')
    require(formal==previous['formal_body'], 'Formal body original raw and identity')
    original_controls = verify_saved_controls()
    value = dict(schema='e206_torch_import_cpu_protocol_v2', caps=CAPS,
        failed_wrapper_controls=original_controls,
        sources=[capture(ROOT/path) for path in SOURCES],
        core_runtime=previous['core_runtime'],
        protected_e204=[capture(path) for path in unique], formal_body=formal,
        base_executable=previous['base_executable'],
        original_e205_final_binding=binding(OLD/'final_receipt_v1.json'),
        original_e205_custody=dict(artifact_files=len(old_final['artifact_snapshots'])+1,
            source_files=4, core_files=7, prior_e204_files=len(previous['protected_e204']),
            original_r047_raw=True, all_6909_historical_files_rehashed=False),
        worker_flags=['-I','-S','-B','-X','utf8'], planned_creation_flags=1037,
        cpu_only_environment=dict(CUDA_VISIBLE_DEVICES=''),
        worker_emergency_heap_bytes=4<<20,
        worker_metadata_budget=dict(total=256<<10, events=224<<10, failure_journal=16<<10, terminal=16<<10),
        dependency_scope='Seven declared core files, not a complete package/native DLL/stdlib closure.',
        action='One new default import, unchanged 1GiB Job commit and RSS caps; no prewarming.',
        observation='DEBUG_PROCESS and fsync audit change scheduling; does not repair E204 or E205.',
        deadline_scope='COOPERATIVE_PARENT_60_SECONDS_PLUS_SHARED_2_SECOND_CLEANUP',
        host_rss_scope='Sequential sampled parent+tree, not atomic or hard RSS proof.',
        job_commit_observation='Documented class9 configured limit and native peak; current commit unknown.',
        commandline_scope='Current internal NT60 raw string, not application argv.',
        failure_semantics='Failed import plus valid lifecycle is still overall FAIL; small fallback cannot PASS.',
        source_or_existing_runtime_modified=False, automatic_retries=0, optimizer_updates=0,
        research_admission=False, scientific_completion=False, quality='NOT_EVALUATED', training_admission='NO_GO')
    OUT.mkdir(parents=True,exist_ok=False)
    return dict(status='PREPARED_NEW_CPU_IMPORT_FAILURE_DIAGNOSTIC',
        protocol_binding=publish('protocol_v1.json',value))


def check_protocol():
    protocol = load('protocol_v1.json')
    require(protocol['schema'] == 'e206_torch_import_cpu_protocol_v2' and protocol['caps'] == CAPS,
        'Exact CPU diagnostic protocol')
    require([row['binding']['path'] for row in protocol['sources']] == SOURCES, 'Exactly five frozen sources')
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
    import_passed = worker.get('status')=='PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED'
    require(import_passed or worker.get('status','').startswith('FAIL_CPU_'), 'Explicit saved import outcome')
    expected_root_exit = 0 if import_passed else 2
    for row in exits:
        expected = expected_root_exit if row['pid']==pid else 0
        require(row['status']=='COMPLETE_NATIVE_EXIT_SNAPSHOT' and row['exit_code']==row['native_exit_code']==expected,
            'Original observed native process exit matches saved worker outcome')
    roots = [row for row in creates if row['pid']==pid and row['native_create_time_100ns']==birth]
    require(len(roots)==1 and os.path.normcase(roots[0]['executable'])==os.path.normcase(launch['command'][0]),
        'Original root launch birth and executable image')
    terminal = cleanup['pi_process_exit']
    require(terminal['pid']==pid and terminal['native_create_time_100ns']==birth
        and terminal['exit_code']==expected_root_exit and terminal.get('signaled') is True
        and terminal.get('status')=='COMPLETE_PID_BIRTH_EXIT_AND_SIGNALED',
        'Same original PI native birth, signaled terminal and expected exit')
    require(len(receipt['owned_query_close_receipts'])==len(creates)
        and receipt['rss_owned_close_attempts']==receipt['rss_owned_closes_verified'],
        'Original query duplicates and RSS handles physically closed')
    require(0 < receipt['event_count']==len(receipt['events'])<=CAPS['debug_events']
        and all(row['continue_attempts']==1 and row['continued'] is True for row in receipt['events']),
        'Every captured debug event continued exactly once')
    return dict(original_root_pid=pid, original_native_birth=birth, complete_process_pairs=len(creates),
        all_sampled_job_pids_captured=True, expected_root_exit_code=expected_root_exit,
        all_observed_process_exits_match_saved_outcome=True, import_passed=import_passed,
        complete_native_debug_and_owned_cleanup=True, metadata_association_only=True)


def verify_worker_saved(worker, nonce, pid):
    require(type(worker) is dict and worker.get('nonce')==nonce and worker.get('worker_pid')==pid,
        'Worker outcome belongs to original native PID and nonce')
    require(worker.get('schema')=='development_sampling_torch_import_cpu_worker_v2',
        'New worker source schema, never an old terminal')
    status = worker.get('status','')
    require(status=='PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED' or status.startswith('FAIL_CPU_'),
        'Worker records explicit success or failure, never unknown PASS')
    require(worker.get('import_attempts')==1, 'Exactly one attempted default import')
    if status=='PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED':
        require(worker['import_call_returned'] is True and worker['primary_failure'] is None
            and worker['secondary_failures']==[] and worker['platform_cache_before']['uname_cache_state']=='COLD',
            'Complete cold successful import facts')
    else:
        require(worker.get('primary_failure') is not None or worker.get('minimal_failure_terminal') is True,
            'Failure retains original error or declares lost details')
    log = worker.get('log')
    saved_binding = log.get('binding') if type(log) is dict else worker.get('event_log_binding')
    saved_identity = log.get('identity') if type(log) is dict else worker.get('event_log_identity')
    audit_joined = type(saved_binding) is dict
    if audit_joined:
        current = capture(OUT/'torch_import_events_v1.ndjson')
        require(saved_binding['bytes']==current['binding']['bytes']
            and saved_binding['sha256']==current['binding']['sha256']
            and saved_binding['path']==str(OUT/'torch_import_events_v1.ndjson')
            and saved_identity==current['identity'], 'Original independently joined worker audit raw')
    else:
        require(status.startswith('FAIL_CPU_'), 'Absent audit binding cannot support success')
    pieces = []
    for name in ['torch_import_events_v1.ndjson','worker_failure_journal_v1.ndjson','worker_done_v1.json']:
        path = OUT/name
        if path.exists():
            pieces.append(capture(path))
    require(sum(row['binding']['bytes'] for row in pieces)<=CAPS['worker_export_bytes'],
        'Original aggregate worker export including failure journal')
    event_path = OUT/'torch_import_events_v1.ndjson'
    events = []
    if event_path.is_file():
        require(event_path.stat().st_size<=224<<10, 'Bounded worker audit stream')
        events = [json.loads(raw) for raw in event_path.read_text(encoding='ascii').splitlines()]
        require(events and all(row.get('schema')=='development_sampling_torch_import_cpu_worker_v2'
            and row.get('nonce')==nonce and row.get('worker_pid')==pid for row in events),
            'Every saved audit event belongs to original new worker')
    else:
        require(status.startswith('FAIL_CPU_'), 'Absent audit cannot support success')
    journal_path = OUT/'worker_failure_journal_v1.ndjson'
    require(journal_path.is_file() and journal_path.stat().st_size<=16<<10,
        'Bounded preopened failure journal exists')
    rows = [json.loads(raw) for raw in journal_path.read_text(encoding='ascii').splitlines()]
    require(rows and all(row.get('schema')=='development_sampling_torch_import_cpu_worker_v2'
        and row.get('nonce')==nonce and row.get('worker_pid')==pid for row in rows),
        'Every saved failure-journal row belongs to original worker')
    return dict(worker_status=status, import_passed=status=='PASS_CPU_DEFAULT_TORCH_IMPORT_RETURNED',
        original_nonce_and_pid_joined=True, audit_raw_joined=audit_joined, audit_event_rows=len(events),
        failure_journal_rows=len(rows), independently_captured_worker_files=pieces)


def verify_saved_controls():
    """Read original raw tests once; never execute or erase the failed wrapper."""
    original = json.loads((FAILED_CONTROLS/'control_receipt_v1.json').read_text(encoding='utf8'))
    original_protocol = json.loads((FAILED_CONTROLS/'protocol_v1.json').read_text(encoding='utf8'))
    require(binding(FAILED_CONTROLS/'control_receipt_v1.json')==dict(
        path='logs/e206_torch_import_cpu_20261012/control_receipt_v1.json',bytes=2129,
        sha256='09930df0564984d78fbcb279d20831f11be00aa7c4d92ab397dfaddd663ed5c2'),
        'Original failed wrapper receipt raw')
    require(original['status']=='FAIL' and original['returncode']==0
        and original['tests']==7 and original['passed']==0,
        'Original failed regex summary and successful unittest process')
    recheck(original_protocol['sources'])
    require(original['source_bindings']==original_protocol['sources']
        and original['protocol_binding']==binding(FAILED_CONTROLS/'protocol_v1.json'),
        'Original control sources and protocol association')
    marker=json.loads((FAILED_CONTROLS/'controls_consumed_v1.json').read_text(encoding='utf8'))
    require(marker['tests']==7 and marker['one_fresh_control_process'] is True
        and marker['protocol_binding']==original['protocol_binding'] and marker['automatic_retries']==0
        and marker['real_torch_imports']==0 and marker['real_win32_target_launches']==0,
        'Original one-process control marker with zero real framework/native targets')
    for row in original['output_bindings']:
        require(binding(ROOT/row['path'])==row, 'Original stdout and stderr raw unchanged')
    path = FAILED_CONTROLS/'controls_stderr_v1.txt'
    require(path.stat().st_size<64<<10, 'Bounded original test output')
    raw = path.read_bytes()
    lines = raw.decode('utf8').splitlines()
    names = [
        'test_commit_query_keeps_peak_separate_from_unknown_current',
        'test_failed_worker_and_physical_cleanup_cannot_be_import_pass',
        'test_import_memory_error_persists_done_and_bounded_traceback',
        'test_initial_describe_and_layout_have_no_native_entry',
        'test_pi_timeout_then_signal_uses_same_remaining_horizon',
        'test_pi_wait_failure_retains_original_call_before_raise',
        'test_receipt_encoding_oom_preserves_import_first_failure']
    expected = [name+' (tests.regression.development_sampling_torch_import_cpu_v2_checks.TorchImportCPUFailureChecks) ... ok'
        for name in names]
    actual = [line for line in lines if line.startswith('test_')]
    require(actual==expected and lines[-1]=='OK' and 'Ran 7 tests in 0.077s' in lines
        and b'\r\n' in raw, 'Seven exact successful test lines and original CRLF')
    return dict(original_wrapper_status='FAIL', original_unittest_process_returncode=0,
        original_regex_passed_count=0, saved_valid_test_methods=7,
        reexecuted_test_methods=0, original_stderr_had_crlf=True,
        original_control_receipt_binding=binding(FAILED_CONTROLS/'control_receipt_v1.json'),
        original_protocol_binding=binding(FAILED_CONTROLS/'protocol_v1.json'),
        original_source_snapshots=original_protocol['sources'],
        original_output_bindings=original['output_bindings'],
        original_control_marker_binding=binding(FAILED_CONTROLS/'controls_consumed_v1.json'),
        exact_test_headers=expected, raw_verification_only=True)


def verify_controls():
    protocol=check_protocol()
    verified=verify_saved_controls()
    require(verified==protocol['failed_wrapper_controls'], 'Same frozen original control raw proof')
    value=dict(status='PASS',tests=7,failures=0,errors=0,skipped=0,
        returncode=0,protocol_binding=binding(OUT/'protocol_v1.json'),
        source_bindings=protocol['sources'],original_controls=verified,
        fresh_test_methods_in_this_namespace=0,reexecuted_test_methods=0,
        real_torch_imports=0,actual_native_target_launches=0,
        scope='Offline original seven successful methods; the original wrapper FAIL stays FAIL.')
    return dict(status='VERIFIED_ORIGINAL_SEVEN_CONTROLS_WITH_WRAPPER_FAIL_PRESERVED',
        control_receipt_binding=publish('control_receipt_v1.json',value))


def run():
    protocol = check_protocol()
    original_protocol_binding = binding(OUT/'protocol_v1.json')
    peer = load('source_peer_review_v1.json')
    controls = load('control_receipt_v1.json')
    require(peer['status'] == 'PASS' and peer['blocking_findings'] == []
        and peer['protocol_binding'] == binding(OUT/'protocol_v1.json')
        and peer['driver_binding'] == binding(ROOT/SOURCES[2]), 'Independent current source review')
    require(controls['status'] == 'PASS' and controls['tests'] == CONTROL_TESTS and controls['failures'] == 0
        and controls['errors'] == 0 and controls['skipped'] == 0
        and controls['protocol_binding'] == binding(OUT/'protocol_v1.json'), 'Seven saved valid native-free controls with original wrapper FAIL preserved')
    require(os.name == 'nt' and sys.version_info[:3] == (3, 9, 13), 'Exact diagnostic host')
    nonce = str(uuid.uuid4())
    publish('attempt_consumed_v1.json', dict(cpu_import_attempts=1, nonce=nonce,
        protocol_binding=binding(OUT/'protocol_v1.json'), source_peer_binding=binding(OUT/'source_peer_review_v1.json'),
        control_receipt_binding=binding(OUT/'control_receipt_v1.json'), automatic_retries=0))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from assets import development_sampling_windows_debug_import_v2 as native
    first = time.perf_counter_ns(); deadline = first + 60 * 1000000000
    runtime = None; launch = cleanup = None; errors = []; saved_events = []
    peak = parent_peak = combined_peak = 0; polls = 0; worker = None
    partial_rss = []; member_sets = []; seen_job_pids = set(); complete_rss_samples = 0
    commit_samples = []; worker_association = None
    exception_native_receipt = None
    def remember(stage, error):
        nonlocal exception_native_receipt
        fact = dict(stage=stage, type=type(error).__name__, message=str(error)[:2048], is_primary=not errors)
        for name in ('debug_event_receipt', 'debug_rss_receipt', 'debug_handle_close_receipt', 'debug_job_commit_receipt'):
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
        def note_commit(stage):
            require(len(commit_samples)<1024, 'Bounded periodic native Job commit ledger')
            commit_samples.append(dict(stage=stage, observation=runtime.commit()))
        note_commit('POST_LAUNCH')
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
            if polls % 16 == 0:
                note_commit('PERIODIC')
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
        note_commit('POST_DEBUG_EXIT')
        if stream is not None:
            stream.flush(); os.fsync(stream.fileno())
        worker = load('worker_done_v1.json')
        worker_association = verify_worker_saved(worker, nonce, launch['root_pid'])
        if not worker_association['import_passed']:
            primary = worker.get('primary_failure') or dict(type='UNOBSERVED',message='Minimal failed terminal')
            errors.append(dict(stage='worker_default_import_or_terminal', type=primary.get('type','UNOBSERVED'),
                message=primary.get('message',''), is_primary=not errors, worker_primary_failure=primary,
                worker_secondary_failures=worker.get('secondary_failures','UNOBSERVED'),
                worker_status=worker['status']))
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
        worker_observations=worker, worker_saved_association=worker_association, errors=errors,
        native_worker_completion_association=completion,
        job_commit_samples=commit_samples, current_job_commit_bytes=None,
        current_commit_scope='UNOBSERVED_BY_DOCUMENTED_CLASS9',
        kernel_commit_limit_caused_memory_error_proven=False,
        sampled_job_member_sets=member_sets, sampled_job_pids=sorted(seen_job_pids),
        complete_rss_samples=complete_rss_samples, exit_race_partial_rss_observations=partial_rss,
        hard_rss_upper_bound_proven=False,
        protocol_binding=original_protocol_binding, terminal_raw_preservation=preservation,
        cpu_diagnostic_entry_consumed=1,
        previous_e205_actual_failure_unchanged=preservation['protected_e204'], e204_member_identity_or_cause_proven=False,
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
    actions = {'--prepare': prepare, '--verify-controls': verify_controls, '--run': run}
    if len(args)!=1 or args[0] not in actions:
        return 2
    result = actions[args[0]]()
    print(canonical(result))
    return 2 if result['status'].startswith('FAIL') else 0


if __name__ == '__main__':
    raise SystemExit(main())


