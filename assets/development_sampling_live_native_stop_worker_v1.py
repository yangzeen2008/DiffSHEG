"""One E198 actual Monitor owned-STOP diagnostic; no model or GPU work."""
from pathlib import Path
import hashlib
import json
import os
import stat
import sys
import time
import types

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e198_native_owned_stop_20261011'
BOOTSTRAP = 'assets/development_sampling_live_native_stop_bootstrap_v1.py'


def bootstrap():
    # Keep this initial routine identical to the parent raw bootstrap.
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


def compact_metadata(session_receipt, monitor_receipt):
    """Resource facts only; complete source/entry receipts stay in worker_done.

    This pure projection never registers or validates a capability. The actual
    worker calls it only after canonical Monitor checks. Saved JSON inputs in
    CPU controls are metadata examples, never execution authority.
    """
    context = session_receipt['context']
    return dict(status='ACTUAL_NATIVE_RESOURCES_ONLY', descriptor=context['descriptor'],
        owner=context['owner'],worker=context['worker'],
        session_schema=session_receipt['schema'],session_role=session_receipt['role'],
        session_consumed=session_receipt['consumed'],
        last_native_clock_sample=session_receipt['last_native_clock_sample'],
        last_job_tree_rss_bytes=session_receipt['last_job_tree_rss_bytes'],
        peak_job_tree_rss_bytes=session_receipt['peak_job_tree_rss_bytes'],
        stop_observed=session_receipt['stop_observed'],
        monitor_schema=monitor_receipt['schema'],fixture_only=monitor_receipt['fixture_only'],
        last_raw_sample=monitor_receipt['last_raw_sample'],
        successful_resource_checks=monitor_receipt['successful_resource_checks'],
        successful_guard_event_sha256=monitor_receipt['successful_guard_event_sha256'],
        observed_job_tree_rss_peak_bytes=monitor_receipt['observed_job_tree_rss_peak_bytes'],
        source_file_count=len(context['source_bindings']),
        runtime_file_count=len(context['runtime_snapshot']['files']),
        model_calls=0,cuda_observed=False)


def run():
    support, protocol, finder = bootstrap()
    require = support.require
    require(os.environ.get('E198_NATIVE_RESOURCE_ONLY') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Closed native resource-only worker environment')
    from assets import development_sampling_qpc_contract_v1 as qpc
    clock = qpc.clock_module().NativeQPC()
    first = clock.sample()
    startup_deadline = first['tick'] + 15*first['frequency_hz']
    while not all((OUT/name).exists() for name in ('request_v1.json','parent_entry_consumed.json')):
        value = clock.sample()
        require(all(value[key] == first[key] for key in ('backend','host_id','boot_id','frequency_hz'))
            and first['tick'] <= value['tick'] < startup_deadline, 'Bounded original worker startup')
        time.sleep(.01)
    support.publish(OUT/'worker_attempt_consumed_v1.json', dict(attempt=1, retries=0, native_resource_only=True))
    envelope = support.read_json(OUT/'request_v1.json')
    from assets import development_sampling_live_native_session_v4 as sessions
    from assets import development_sampling_live_monitor_v7 as live
    from assets import development_sampling_live_journal_v4 as journals
    token = monitor = journal = query_close = ready_publication = observed_stop = None
    ready_attempted = False
    blocked_action = dict(attempts=0, callback_entries=0, same_primary_failure=False)
    failures, original_errors = [], []
    def remember(stage, error):
        nonlocal query_close
        if not any(error is item for item in original_errors):
            original_errors.append(error)
            fact = support.failure(stage, error)
            for name in ('native_query_close_receipt','native_query_close_failure'):
                if hasattr(error, name):
                    fact[name] = getattr(error, name)
                    if name == 'native_query_close_receipt':
                        query_close = getattr(error, name)
            failures.append(fact)

    def publish_ready(value):
        nonlocal ready_publication, ready_attempted
        require(not ready_attempted and os.name == 'nt', 'One Windows atomic worker readiness publication')
        ready_attempted = True
        pending, final = OUT/'worker_ready.pending.json', OUT/'worker_ready_v1.json'
        support.plain(OUT, directory=True)
        try: final.lstat()
        except FileNotFoundError: pass
        else: raise ValueError('Original worker ready file already exists')
        raw = (support.canonical(value) + '\n').encode('utf8')
        require(len(raw) <= sessions.MAX_METADATA_BYTES
            and support.export_bytes(OUT) + len(raw) + support.SEAL_RESERVE <= support.CAPS['raw_export_bytes'],
            'Original readiness publication size bound')
        ready_publication = dict(accepted=False, publication_attempts=1, automatic_retries=0,
            publication_method='EXCLUSIVE_PENDING_FSYNC_WINDOWS_NONREPLACING_RENAME',
            pending_path=pending.relative_to(ROOT).as_posix(), final_path=final.relative_to(ROOT).as_posix(),
            pending_fd_before_identity=None, pending_fd_after_identity=None,
            pending_source_capture=None, final_capture=None, directory_fsync_observed=False)
        with pending.open('xb', buffering=0) as stream:
            before = os.fstat(stream.fileno()); ready_publication['pending_fd_before_identity'] = support.identity(before)
            require(stream.write(raw) == len(raw), 'Complete original ready pending write')
            stream.flush(); os.fsync(stream.fileno())
            after = os.fstat(stream.fileno()); ready_publication['pending_fd_after_identity'] = support.identity(after)
            require((before.st_dev, before.st_ino) == (after.st_dev, after.st_ino), 'Original ready fd remains the same')
        pending_identity = support.identity(support.plain(pending))
        require((pending_identity['device'], pending_identity['inode'], pending_identity['size']) ==
            (after.st_dev, after.st_ino, len(raw)), 'Original ready pending path inode and fd size')
        with pending.open('rb') as stream:
            require(support.identity(os.fstat(stream.fileno())) == pending_identity, 'Original ready pending read handle')
            pending_raw = stream.read(len(raw) + 1)
            require(support.identity(os.fstat(stream.fileno())) == pending_identity, 'Original ready pending read unchanged')
        require(pending_raw == raw and support.identity(support.plain(pending)) == pending_identity,
            'Original ready pending stable raw bytes')
        ready_publication['pending_source_capture'] = dict(value=sessions.strict_json(pending_raw),
            binding=dict(path=pending.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(pending_raw).hexdigest()),
            identity={('dev' if key == 'device' else key): value for key, value in pending_identity.items()})
        os.rename(pending, final)  # Windows non-replacing rename, never replace.
        identity = support.identity(support.plain(final))
        with final.open('rb') as stream:
            require(support.identity(os.fstat(stream.fileno())) == identity, 'Original final ready read handle')
            observed_raw = stream.read(len(raw) + 1)
            require(support.identity(os.fstat(stream.fileno())) == identity, 'Original final ready handle unchanged')
        require(observed_raw == raw and support.identity(support.plain(final)) == identity
            and (identity['device'], identity['inode']) == (after.st_dev, after.st_ino),
            'Same original ready pending inode and final raw bytes')
        ready_publication['final_capture'] = dict(value=sessions.strict_json(observed_raw),
            binding=dict(path=final.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
            identity={('dev' if key == 'device' else key): value for key, value in identity.items()})
        ready_publication['accepted'] = True
    try:
        token = sessions.issue_worker_session(envelope)
        monitor = live.build_live_monitor(token)  # The constructor consumes the entry exactly once.
        observer = sessions.require_session(token)
        require(sessions.require_session(token) is observer, 'Idempotent check returns same original observer')
        require(monitor.fixture_only is False and monitor.field_calls == 0, 'Actual native Monitor without any forward')
        journal = journals.build_live_journal(monitor)
        monitor.check('original_resource_observation')
        journal.json('native_observation.json', compact_metadata(sessions.receipt_session(token), monitor.receipt()))
        monitor.check('metadata_publication_accepted')
        require(not any(name in sys.modules for name in ('models','datasets','utils','torch','numpy')),
            'No model/framework/utility namespace initialized')
        context = sessions.receipt_session(token)['context']
        publish_ready(dict(schema=sessions.READY_SCHEMA, descriptor=context['descriptor'],
            owner=context['owner'], worker=context['worker'], ready=True))
        wait_deadline = min(first['tick'] + protocol['diagnostic_caps']['wall_seconds'] * first['frequency_hz'],
            context['descriptor']['owner_deadline_tick'])
        wait_last_tick = first['tick']
        while True:
            current = clock.sample()
            qpc.require_domain(context['descriptor'], current)
            require(wait_last_tick <= current['tick'] < wait_deadline, 'Original worker STOP wait limit is not renewed')
            wait_last_tick = current['tick']
            try:
                monitor.check('await_original_owned_stop')
            except BaseException as error:
                if type(error) is not live.ResourceStop or error.reason != 'OWNED_STOP':
                    raise
                observed_stop = dict(reason=error.reason, original_error_object_id=id(error),
                    failure=support.failure('worker_monitor_owned_stop', error),
                    same_monitor_primary_failure=monitor.primary_failure is error,
                    original_guard_receipt=getattr(error, 'owned_clock_receipt', None))
                blocked_action['attempts'] = 1
                def sentinel():
                    blocked_action['callback_entries'] += 1
                    raise RuntimeError('STOP sentinel callback must not enter')
                try:
                    monitor.action('blocked_after_original_owned_stop', sentinel)
                except BaseException as blocked_error:
                    blocked_action['same_primary_failure'] = blocked_error is error
                    if blocked_error is not error:
                        raise
                else:
                    raise RuntimeError('STOP action unexpectedly returned')
                require(blocked_action['callback_entries'] == 0 and blocked_action['same_primary_failure']
                    and monitor.primary_failure is error, 'Original STOP is sticky and prevents action entry')
                break
            time.sleep(.01)
    except BaseException as error:
        remember('worker_execution', error)
    finally:
        if token is not None:
            try:
                query_close = sessions.close_session(token)
            except BaseException as error:
                remember('original_query_close', error)
    receipt = dict(schema='e198_native_owned_stop_worker_v1',
        status='FAIL_NATIVE_OWNED_STOP_DIAGNOSTIC_WORKER',
        descriptor=None, session=None, monitor=None, journal=None,
        query_close=query_close, errors=failures, bound_project_modules=[],
        ready_publication=ready_publication, observed_stop=observed_stop, blocked_action=blocked_action,
        stop_observation=None, before_forward_calls=None,
        stop_phase='STOP_OBSERVED' if observed_stop is not None else 'NOT_OBSERVED',
        execution_outcome='STOPPED_BY_OWNED_REQUEST' if observed_stop is not None else 'DIAGNOSTIC_FAILED',
        scientific_completion=False,
        actual_gpu_launches=0, model_calls=0, optimizer_updates=0, scientific_arrays_decoded=False,
        cuda_observed=False, native_resource_observation_only=True, training_admission='NO_GO')
    try:
        receipt.update(descriptor=envelope['descriptor'], bound_project_modules=sorted(finder.owned_modules))
    except BaseException as error:
        remember('worker_final_receipt', error)
    # Gather each final component independently. A failing Monitor/Journal
    # receipt must not discard original session or partial query-close facts.
    for name, value in (('session', token), ('monitor', monitor), ('journal', journal)):
        if value is not None:
            try:
                receipt[name] = sessions.receipt_session(value) if name == 'session' else value.receipt()
                if name == 'session': receipt['stop_observation'] = receipt[name]['stop_observation']
                if name == 'monitor': receipt['before_forward_calls'] = value.before_forward_calls
            except BaseException as error:
                remember('worker_final_' + name + '_receipt', error)
    receipt['query_close'] = query_close
    try:
        require(observed_stop is not None and observed_stop['same_monitor_primary_failure'] is True
            and blocked_action == dict(attempts=1, callback_entries=0, same_primary_failure=True)
            and ready_publication is not None and ready_publication['accepted'] is True
            and type(receipt['stop_observation']) is dict and receipt['session']['stop_observed'] is True
            and receipt['session']['failure'] is None
            and receipt['monitor']['primary_failure'] == dict(type='ResourceStop', message='OWNED_STOP')
            and receipt['monitor']['secondary_failures'] == [] and receipt['before_forward_calls'] == 0
            and query_close is not None and query_close['closed'] is True
            and query_close['close_handle_checked'] is True and query_close['invalid_handle_error'] == 6
            and not query_close['secondary_failures'], 'Only original observed STOP with complete QUERY cleanup is accepted')
    except BaseException as error:
        remember('worker_stop_terminal', error)
    receipt['status'] = ('PASS_NATIVE_OWNED_STOP_DIAGNOSTIC_WORKER' if not failures
                         else 'FAIL_NATIVE_OWNED_STOP_DIAGNOSTIC_WORKER')
    try:
        support.publish(OUT/'worker_done_v1.json', receipt)
    except BaseException as error:
        remember('worker_receipt_publication', error)
        receipt['status'] = 'FAIL_NATIVE_OWNED_STOP_DIAGNOSTIC_WORKER'
        receipt['query_close'] = query_close
        # Preserve the failed original publication without resuming execution
        # or overwriting the original/partial worker completion file.
        try:
            support.publish(OUT/'worker_receipt_publication_failure_v1.json', receipt)
        except BaseException as error:
            remember('worker_failure_evidence_publication', error)
            try:
                print(support.canonical(receipt), file=sys.stderr, flush=True)
            except BaseException as error:
                remember('worker_failure_evidence_stderr', error)
    return 0 if not failures else 2


if __name__ == '__main__':
    if sys.argv[1:] == ['--native-resource-worker']:
        raise SystemExit(run())
    if sys.argv[1:] not in ([], ['--describe']):
        raise SystemExit(2)
    print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_STOP_WORKER', execution_ready=False,
        native_calls=0, actual_gpu_launches=0, model_calls=0)))
