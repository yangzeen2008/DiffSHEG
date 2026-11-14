"""One E198 actual native owned-STOP diagnostic; no model permission."""
from pathlib import Path
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
import types
import uuid

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e198_native_owned_stop_20261011'
BOOTSTRAP = 'assets/development_sampling_live_native_stop_bootstrap_v1.py'
WORKER = 'assets/development_sampling_live_native_stop_worker_v1.py'
STOP_PATH = 'logs/e198_native_owned_stop_20261011/STOP.json'


def _metadata_require(condition, message):
    if not condition:
        raise ValueError(message)


def _sample_metadata(sample):
    _metadata_require(type(sample) is dict and set(sample) ==
        {'backend', 'host_id', 'boot_id', 'frequency_hz', 'tick'}
        and sample['backend'] == 'WINDOWS_QPC_RAW_V1'
        and type(sample['host_id']) is str and bool(sample['host_id'])
        and type(sample['boot_id']) is str and bool(sample['boot_id'])
        and type(sample['frequency_hz']) is int and sample['frequency_hz'] > 0
        and type(sample['tick']) is int and sample['tick'] >= 0,
        'Exact original QPC sample metadata')
    return sample


def cooperative_deadline(pre_stop_sample, original_diag_deadline):
    """Pure fixed deadline arithmetic; never a native clock or renewed grant."""
    sample = _sample_metadata(pre_stop_sample)
    _metadata_require(type(original_diag_deadline) is int
        and sample['tick'] < original_diag_deadline, 'Original diagnostic deadline remains valid')
    return min(original_diag_deadline, sample['tick'] + 5 * sample['frequency_hz'])


def validate_stop_completion(worker_receipt):
    """Pure saved-fact checks; a dictionary cannot register native authority."""
    _metadata_require(type(worker_receipt) is dict
        and worker_receipt.get('status') == 'PASS_NATIVE_OWNED_STOP_DIAGNOSTIC_WORKER'
        and worker_receipt.get('execution_outcome') == 'STOPPED_BY_OWNED_REQUEST'
        and worker_receipt.get('scientific_completion') is False
        and worker_receipt.get('stop_phase') == 'STOP_OBSERVED'
        and type(worker_receipt.get('errors')) is list and worker_receipt['errors'] == [],
        'Only the completed expected STOP diagnostic has no unexpected errors')
    observed = worker_receipt.get('observed_stop')
    blocked = worker_receipt.get('blocked_action')
    monitor = worker_receipt.get('monitor')
    session = worker_receipt.get('session')
    query = worker_receipt.get('query_close')
    stop = worker_receipt.get('stop_observation')
    _metadata_require(type(observed) is dict and observed.get('reason') == 'OWNED_STOP'
        and observed.get('same_monitor_primary_failure') is True
        and type(observed.get('failure')) is dict
        and observed['failure'].get('type') == 'ResourceStop'
        and observed['failure'].get('message') == 'OWNED_STOP', 'Saved original expected ResourceStop')
    _metadata_require(type(blocked) is dict and set(blocked) ==
        {'attempts', 'callback_entries', 'same_primary_failure'}
        and type(blocked['attempts']) is int and blocked['attempts'] == 1
        and type(blocked['callback_entries']) is int and blocked['callback_entries'] == 0
        and blocked['same_primary_failure'] is True, 'Exactly one blocked action with the same original cause')
    _metadata_require(type(monitor) is dict and monitor.get('fixture_only') is False
        and monitor.get('primary_failure') == {'type':'ResourceStop', 'message':'OWNED_STOP'}
        and type(monitor.get('entered_field_calls')) is int and monitor['entered_field_calls'] == 0
        and type(worker_receipt.get('before_forward_calls')) is int and worker_receipt['before_forward_calls'] == 0
        and monitor.get('secondary_failures') == []
        and monitor.get('last_stop_observation') is True, 'Actual Monitor preserves STOP before any model entry')
    _metadata_require(type(session) is dict and session.get('role') == 'WORKER'
        and session.get('consumed') is True and session.get('closed') is True
        and session.get('close_attempted') is True and session.get('stop_observed') is True
        and session.get('failure') is None
        and session.get('stop_observation') == stop,
        'Original worker session is stopped and its QUERY cleanup attempted once')
    _metadata_require(type(query) is dict and query.get('role') == 'WORKER'
        and query.get('closed') is True and query.get('close_handle_checked') is True
        and query.get('close_attempted') is True
        and query.get('before_query_checked') is True
        and query.get('duplicate_handle_closed') is True and query.get('invalid_handle_observed') is True
        and type(query.get('flags_before')) is int and query['flags_before'] == 0
        and type(query.get('invalid_handle_error')) is int and query['invalid_handle_error'] == 6
        and query.get('secondary_failures') == [] and session.get('close_receipt') == query,
        'Saved original non-inheritable QUERY physically closed with error 6 afterward')
    _metadata_require(type(stop) is dict and stop.get('role') == 'WORKER'
        and stop.get('path') == STOP_PATH, 'The fixed original STOP observation')
    binding, identity = stop.get('binding'), stop.get('identity')
    _metadata_require(type(binding) is dict and set(binding) == {'path','bytes','sha256'}
        and binding['path'] == STOP_PATH and type(binding['bytes']) is int and binding['bytes'] > 0
        and type(binding['sha256']) is str and re.fullmatch('[0-9a-f]{64}', binding['sha256']) is not None
        and type(identity) is dict and set(identity) == {'dev','inode','size','mtime_ns','ctime_ns'}
        and all(type(value) is int and value >= 0 for value in identity.values())
        and identity['inode'] > 0 and identity['size'] == binding['bytes'], 'Exact STOP raw binding and original inode')
    context = session.get('context')
    _metadata_require(type(context) is dict and type(context.get('owner')) is dict
        and type(context.get('descriptor')) is dict and worker_receipt.get('descriptor') == context['descriptor'],
        'Original saved owner descriptor join')
    _metadata_require(type(query.get('original_handle')) is int and query['original_handle'] > 0
        and type(context.get('duplicate_job_handle')) is int
        and query['original_handle'] == context['duplicate_job_handle'],
        'The physically closed QUERY is the original duplicated handle in this native context')
    owner, descriptor = context['owner'], context['descriptor']
    expected = dict(schema='development_sampling_live_native_stop_v4',
        owner_nonce=descriptor['owner_nonce'], owner_pid=owner['pid'],
        owner_native_create_time_100ns=owner['native_create_time_100ns'], stop=True)
    metadata = stop.get('validated_metadata')
    _metadata_require(type(metadata) is dict and set(metadata) == set(expected)
        and all(type(metadata[key]) is type(value) and metadata[key] == value
            for key, value in expected.items()), 'Exact same native owner STOP payload')
    before, after = _sample_metadata(stop.get('before_sample')), _sample_metadata(stop.get('observed_sample'))
    _metadata_require(all(before[key] == after[key] == descriptor[key]
        for key in ('backend','host_id','boot_id','frequency_hz'))
        and descriptor['owner_start_tick'] <= before['tick'] <= after['tick'] < descriptor['owner_deadline_tick'],
        'Original STOP-read QPC samples share the nonrenewed owner domain')
    _metadata_require(all(type(worker_receipt.get(key)) is int and worker_receipt[key] == 0
        for key in ('actual_gpu_launches','model_calls','optimizer_updates'))
        and worker_receipt.get('scientific_arrays_decoded') is False
        and worker_receipt.get('cuda_observed') is False, 'No scientific or device execution')
    return dict(status='EXPECTED_OWNED_STOP_METADATA_VERIFIED', expected_stop_verified=True,
                actual_authority=False, scientific_completion=False)


def bootstrap():
    # Initial bytes are bounded before the source bootstrap can execute.
    def read(path, maximum):
        for member in (path, *path.parents):
            info = member.lstat()
            if member.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Plain bootstrap input')
        def identity(info):
            return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= maximum:
            raise ValueError('Bounded bootstrap input')
        with path.open('rb') as stream:
            if identity(os.fstat(stream.fileno())) != identity(before):
                raise ValueError('Bootstrap original open inode')
            raw = stream.read(before.st_size+1)
            if identity(os.fstat(stream.fileno())) != identity(before):
                raise ValueError('Bootstrap original handle changed')
        if identity(path.lstat()) != identity(before) or len(raw) != before.st_size:
            raise ValueError('Bootstrap original path changed')
        return raw, identity(before)
    raw, unused = read(OUT / 'protocol_v1.json', 2 << 20)
    def pairs(rows):
        value = {}
        for key, item in rows:
            if key in value:
                raise ValueError('Duplicate bootstrap key')
            value[key] = item
        return value
    protocol = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda text: (_ for _ in ()).throw(ValueError('Nonfinite bootstrap metadata')))
    json.dumps(protocol, allow_nan=False)
    selected = [row for row in protocol['sources'] if row['binding']['path'] == BOOTSTRAP]
    if len(selected) != 1:
        raise ValueError('One bound bootstrap source')
    raw, original = read(ROOT / BOOTSTRAP, 1 << 20)
    row = selected[0]
    if original != row['identity'] or len(raw) != row['binding']['bytes'] or hashlib.sha256(raw).hexdigest() != row['binding']['sha256']:
        raise ValueError('Bound raw bootstrap source')
    module = types.ModuleType('_e198_raw_stop_bootstrap_v1')
    module.__file__ = str(ROOT / BOOTSTRAP)
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    return module.load()


def run():
    support, protocol, finder = bootstrap()
    require = support.require
    require(os.environ.get('E198_NATIVE_RESOURCE_ONLY') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Closed native-resource-only environment')
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_native_custody_v3 as native
    from assets import development_sampling_popen_close_v1 as closer
    from assets import development_sampling_live_native_session_v4 as sessions
    clock_module = qpc.clock_module()
    clock = clock_module.NativeQPC()
    first = clock.sample()
    deadline = first['tick'] + protocol['diagnostic_caps']['wall_seconds']*first['frequency_hz']
    descriptor = process = job = close_binding = token = cleanup = observer = None
    stop_publication = ready_capture = worker_capture = completion_review = worker_exit_observed_sample = None
    last_tick = first['tick']
    critical = [dict(stage='owner_start', sample=first, receipt=clock.last_receipt)]
    errors, error_objects = [], []
    peak_rss = 0
    worker_done = None
    publication_attempts, handshake_publications = set(), []
    def remember(stage, error):
        if not any(error is item for item in error_objects):
            error_objects.append(error); errors.append(support.failure(stage, error))
    def sample(stage=None):
        nonlocal last_tick
        value = clock.sample()
        if descriptor is not None:
            qpc.require_domain(descriptor, value)
        require(value['tick'] >= last_tick, 'Original parent QPC nonregression')
        last_tick = value['tick']
        if stage is not None:
            require(len(critical) < 64, 'Bounded original clock traces')
            critical.append(dict(stage=stage, sample=value, receipt=clock.last_receipt))
        return value
    def check():
        nonlocal peak_rss
        value = sample()
        require(value['tick'] < deadline and (descriptor is None
            or value['tick'] < descriptor['owner_deadline_tick']), 'Original resource-only owner wall limit')
        if job is not None:
            members = job.members()
            require(set(members) <= ({process.pid} if process is not None else set()), 'Only original direct worker in Job')
            rss = sum(row['rss_bytes'] for row in members.values())
            peak_rss = max(peak_rss, rss)
            require(rss <= protocol['diagnostic_caps']['host_rss_bytes'], 'Resource-only Job RSS limit')
        require(support.export_bytes(OUT) + support.SEAL_RESERVE <= support.CAPS['raw_export_bytes'], 'Original recursive export cap')
        # The original consumed facade checks the fixed typed STOP only while
        # its worker is live; exit and physical cleanup never reopen admission.
        if observer is not None and process is not None and process.poll() is None \
                and not (stop_publication is not None and stop_publication.get('accepted') is True):
            try:
                (OUT / sessions.STOP_NAME).lstat()
            except FileNotFoundError:
                pass
            else:
                require(not observer.stop_requested(), 'Unexpected STOP before original owner publication')
        return value

    def capture_metadata(path):
        before = support.identity(support.plain(path))
        require(0 < before['size'] <= sessions.MAX_METADATA_BYTES, 'Bounded original handshake metadata')
        with path.open('rb') as stream:
            require(support.identity(os.fstat(stream.fileno())) == before, 'Original handshake read handle')
            raw = stream.read(before['size'] + 1)
            require(support.identity(os.fstat(stream.fileno())) == before, 'Original handshake read handle unchanged')
        require(support.identity(support.plain(path)) == before and len(raw) == before['size'], 'Original handshake path unchanged')
        return dict(value=sessions.strict_json(raw),
            binding=dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
            identity={('dev' if key == 'device' else key): value for key, value in before.items()})

    def publish_fixed(name, value):
        nonlocal stop_publication
        pending_names = {'parent_entry_consumed.json':'parent_entry_consumed.pending.json',
            'request_v1.json':'request.pending.json', 'STOP.json':'STOP.pending.json'}
        require(type(name) is str and name in pending_names and name not in publication_attempts,
            'One publication at an exact original parent handshake basename')
        publication_attempts.add(name)
        require(os.name == 'nt', 'Windows non-replacing same-directory rename only')
        support.plain(OUT, directory=True)
        final, pending = OUT/name, OUT/pending_names[name]
        try: final.lstat()
        except FileNotFoundError: pass
        else: raise ValueError('Original final handshake file already exists')
        raw = (support.canonical(value) + '\n').encode('utf8')
        require(0 < len(raw) <= sessions.MAX_METADATA_BYTES
            and support.export_bytes(OUT) + len(raw) + support.SEAL_RESERVE <= support.CAPS['raw_export_bytes'],
            'Original bounded handshake publication')
        facts = dict(final_path=final.relative_to(ROOT).as_posix(), pending_path=pending.relative_to(ROOT).as_posix(),
            accepted=False, publication_method='EXCLUSIVE_PENDING_FSYNC_WINDOWS_NONREPLACING_RENAME',
            publication_attempts=1, automatic_retries=0, directory_fsync_observed=False,
            payload=value, pending_fd_before_identity=None, pending_fd_after_identity=None,
            pending_source_capture=None, final_capture=None, before_sample=None, fsync_sample=None, after_sample=None)
        if name == sessions.STOP_NAME:
            stop_publication = facts
            facts['before_sample'] = sample('owned_stop_publish_before')
            facts['cooperative_deadline_tick'] = cooperative_deadline(facts['before_sample'],
                min(deadline, descriptor['owner_deadline_tick']))
        else: handshake_publications.append(facts)
        with pending.open('xb', buffering=0) as stream:
            original_fd = os.fstat(stream.fileno()); facts['pending_fd_before_identity'] = support.identity(original_fd)
            written = stream.write(raw)
            require(written == len(raw), 'Complete one original pending write')
            stream.flush(); os.fsync(stream.fileno())
            current_fd = os.fstat(stream.fileno())
            require((current_fd.st_dev, current_fd.st_ino) == (original_fd.st_dev, original_fd.st_ino), 'Same original pending fd after fsync')
            facts['pending_fd_after_identity'] = support.identity(current_fd)
            if name == sessions.STOP_NAME: facts['fsync_sample'] = sample('owned_stop_payload_fsynced')
        before_rename = capture_metadata(pending); facts['pending_source_capture'] = before_rename
        require((before_rename['identity']['dev'], before_rename['identity']['inode'], before_rename['identity']['size']) ==
            (facts['pending_fd_after_identity']['device'], facts['pending_fd_after_identity']['inode'],
             facts['pending_fd_after_identity']['size'])
            and before_rename['value'] == value and before_rename['binding']['bytes'] == len(raw)
            and before_rename['binding']['sha256'] == hashlib.sha256(raw).hexdigest(), 'Original pending payload bytes')
        os.rename(pending, final)  # Windows fails if final exists; never os.replace.
        if name == sessions.STOP_NAME: facts['after_sample'] = sample('owned_stop_final_renamed')
        final_capture = capture_metadata(final); facts['final_capture'] = final_capture
        require((final_capture['identity']['dev'], final_capture['identity']['inode']) ==
            (before_rename['identity']['dev'], before_rename['identity']['inode'])
            and final_capture['binding']['bytes'] == before_rename['binding']['bytes']
            and final_capture['binding']['sha256'] == before_rename['binding']['sha256']
            and final_capture['value'] == value, 'Same original pending inode and raw bytes at the final path')
        facts['accepted'] = True
        return facts
    try:
        support.recheck_sources(protocol['sources'], check=check)
        profile = runtime.validate_isolated_worker(protocol['runtime_profile'])
        require(runtime.recheck_runtime(protocol['runtime_snapshot']), 'Original eight runtime files')
        psutil, runtime_receipt = runtime.load_psutil(profile, protocol['runtime_snapshot'])
        parent = psutil.Process(os.getpid())
        require(parent.cmdline() == [profile['base_executable'], '-I', '-S', '-B', str(Path(__file__).absolute()), '--native-resource-parent'],
                'Exact direct resource parent argv')
        descriptor = clock_module.make_descriptor(first, owner_nonce=uuid.uuid4().hex,
            owner_pid=os.getpid(), owner_create_time=float(parent.create_time()), wall_seconds=900)
        job = native.create_native_job(descriptor)
        command = [profile['base_executable'], '-I', '-S', '-B', str(ROOT / WORKER), '--native-resource-worker']
        env = {key:os.environ[key] for key in ('SYSTEMROOT','WINDIR','TEMP','TMP') if key in os.environ}
        env.update(E198_NATIVE_RESOURCE_ONLY='1', CUDA_VISIBLE_DEVICES='')
        with (OUT/'worker_stdout_v1.txt').open('xb', buffering=0) as stdout, (OUT/'worker_stderr_v1.txt').open('xb', buffering=0) as stderr:
            check()
            process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, shell=False, creationflags=profile['worker_creation_flags'])
            job.duplicate_to(process)
            close_binding = native.original_worker_close_binding(job, process)
            # A source-bound worker waits for the envelope under its own bounded
            # startup sublimit; the original parent owner never restarts.
            job.attach_and_resume(process)
            sample('original_worker_resumed')
            snapshot = [dict(binding=row['binding'], identity={('dev' if key=='device' else key):value
                for key,value in row['identity'].items()}) for row in protocol['sources']]
            token = sessions.issue_parent_session(job, process, descriptor, command=command,
                source_manifest=[row['binding'] for row in protocol['sources']], source_snapshot=snapshot,
                runtime_profile=profile, runtime_snapshot=protocol['runtime_snapshot'], namespace=sessions.NAMESPACE)
            observer = sessions.consume_session(token)
            parent_entry = sessions.receipt_session(token)['entry_receipt']
            publish_fixed('parent_entry_consumed.json', parent_entry)
            publish_fixed('request_v1.json', sessions.worker_envelope(token))
            sample('parent_entry_and_envelope_published')
            while True:
                check()
                require(process.poll() is None, 'Original worker exited before readiness')
                try: (OUT/'worker_ready_v1.json').lstat()
                except FileNotFoundError:
                    time.sleep(.01)
                    continue
                ready_capture = capture_metadata(OUT/'worker_ready_v1.json')
                context = sessions.receipt_session(token)['context']
                expected_ready = dict(schema=sessions.READY_SCHEMA, descriptor=descriptor,
                    owner=context['owner'], worker=context['worker'], ready=True)
                require(ready_capture['value'] == expected_ready
                    and type(ready_capture['value']['ready']) is bool, 'Exact actual worker readiness and original native context')
                break
            check()
            payload = sessions.owned_stop_metadata(token)
            publish_fixed(sessions.STOP_NAME, payload)
            while process.poll() is None:
                current = check()
                require(current['tick'] < stop_publication['cooperative_deadline_tick'],
                    'Original fixed five-second STOP response window exhausted')
                time.sleep(.01)
            check()
            worker_exit_observed_sample = sample('original_worker_stopped_by_owner_request')
            require(worker_exit_observed_sample['tick'] < stop_publication['cooperative_deadline_tick'],
                'Original worker exit observed within the publication-before five-second window')
            require(process.returncode == 0, 'Original STOP diagnostic worker failed: ' + str(process.returncode))
        worker_capture = capture_metadata(OUT/'worker_done_v1.json')
        worker_done = worker_capture['value']
        completion_review = validate_stop_completion(worker_done)
        observed = worker_done['stop_observation']; final = stop_publication['final_capture']
        require(worker_done['descriptor'] == descriptor
            and worker_done['session']['context'] == sessions.receipt_session(token)['context']
            and worker_done['ready_publication']['accepted'] is True
            and worker_done['ready_publication']['final_capture'] == ready_capture
            and observed['binding'] == final['binding']
            and observed['identity'] == final['identity'] and observed['validated_metadata'] == payload
            and stop_publication['before_sample']['tick'] <= observed['observed_sample']['tick']
            and observed['observed_sample']['tick'] < stop_publication['cooperative_deadline_tick'],
            'Original published STOP inode/raw/QPC join to the actual worker Monitor observation')
        support.recheck_sources(protocol['sources'], check=check)
        require(runtime.recheck_runtime(protocol['runtime_snapshot']), 'Original runtime after worker')
        sample('execution_stopped')
    except BaseException as error:
        remember('parent_execution', error)
    finally:
        if job is not None:
            try:
                def close_original(original):
                    if close_binding is not None:
                        require(native.original_worker_close_binding(job, original) == close_binding,
                                'Original held Popen/Handle objects before physical close')
                    return closer.close_original_popen_handle(original)
                cleanup = support.cleanup_original(process, job, close_original, remember)
            except BaseException as error:
                remember('parent_cleanup', error)
        if token is not None:
            try:
                sessions.close_session(token)
            except BaseException as error:
                remember('parent_session_close', error)
    if (cleanup is None or not cleanup['job_empty'] or cleanup['failure_facts'] or cleanup['ledger_failure_facts']
            or type(cleanup['job_close']) is not dict or cleanup['job_close'].get('closed') is not True
            or cleanup['job_close'].get('close_handle_checked') is not True
            or type(cleanup['popen_close']) is not dict
            or cleanup['popen_close'].get('physical_handle_closed') is not True
            or cleanup['popen_close'].get('primary_failure') is not None
            or cleanup['popen_close'].get('secondary_failures') != []):
        if not errors:
            remember('parent_cleanup_terminal', RuntimeError('Original STOP cleanup incomplete'))
    end = None
    try:
        end = sample('original_cleanup_finished')
    except BaseException as error:
        remember('parent_final_clock', error)
    receipt = dict(schema='e198_native_owned_stop_parent_v1',
        status='FAIL_NATIVE_OWNED_STOP_DIAGNOSTIC_PARENT', descriptor=descriptor,
        errors=errors, worker_completion=worker_done, cleanup=cleanup,
        stop_publication=stop_publication, worker_ready_capture=ready_capture,
        worker_exit_observed_sample=worker_exit_observed_sample,
        worker_done_capture=worker_capture, completion_review=completion_review,
        handshake_publications=handshake_publications,
        original_clock_traces=critical, final_clock_sample=end,
        elapsed_seconds=None, original_job_peak_rss_bytes=peak_rss,
        original_caps=support.CAPS, diagnostic_caps=protocol['diagnostic_caps'],
        native_resource_observation_only=True, gpu_capability_issued=False, actual_gpu_launches=0,
        model_calls=0, scientific_arrays_decoded=False, optimizer_updates=0, automatic_retries=0,
        cuda_observed=False, quality='NOT_EVALUATED', training_admission='NO_GO',
        execution_outcome='STOPPED_BY_OWNED_REQUEST' if completion_review is not None else 'DIAGNOSTIC_FAILED',
        scientific_completion=False)
    try:
        receipt.update(source_bindings=protocol['sources'], bound_project_modules=sorted(finder.owned_modules),
            session=None if token is None else sessions.receipt_session(token),
            elapsed_seconds=None if end is None else (end['tick']-first['tick'])/first['frequency_hz'])
    except BaseException as error:
        remember('parent_final_receipt', error)
    receipt['status'] = ('PASS_NATIVE_OWNED_STOP_DIAGNOSTIC_PARENT' if not errors
                         else 'FAIL_NATIVE_OWNED_STOP_DIAGNOSTIC_PARENT')
    try:
        support.publish(OUT/'parent_receipt_v1.json', receipt)
    except BaseException as error:
        remember('parent_receipt_publication', error)
        receipt['status'] = 'FAIL_NATIVE_OWNED_STOP_DIAGNOSTIC_PARENT'
        # This is a different failure artifact, never a retry/overwrite of a
        # partially written original receipt and never another execution.
        try:
            support.publish(OUT/'parent_receipt_publication_failure_v1.json', receipt)
        except BaseException as error:
            remember('parent_failure_evidence_publication', error)
            try:
                print(support.canonical(receipt), file=sys.stderr, flush=True)
            except BaseException as error:
                remember('parent_failure_evidence_stderr', error)
    return 0 if not errors else 2


if __name__ == '__main__':
    if sys.argv[1:] == ['--native-resource-parent']:
        raise SystemExit(run())
    if sys.argv[1:] not in ([], ['--describe']):
        raise SystemExit(2)
    print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_STOP_PARENT', execution_ready=False,
        actual_gpu_launches=0, model_calls=0, native_launches=0)))
