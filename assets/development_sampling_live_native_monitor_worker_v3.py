"""One real E197 native-resource observer; no model, arrays or GPU work."""
from pathlib import Path
import hashlib
import json
import os
import stat
import sys
import time
import types

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e197_actual_native_monitor_20261011_v3'
BOOTSTRAP = 'assets/development_sampling_live_native_monitor_bootstrap_v3.py'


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
    module = types.ModuleType('_e197_raw_bootstrap_v3')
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
    require(os.environ.get('E197_NATIVE_RESOURCE_ONLY') == '1'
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
    from assets import development_sampling_live_native_session_v3 as sessions
    from assets import development_sampling_live_monitor_v6 as live
    from assets import development_sampling_live_journal_v3 as journals
    token = monitor = journal = query_close = None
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
    except BaseException as error:
        remember('worker_execution', error)
    finally:
        if token is not None:
            try:
                query_close = sessions.close_session(token)
            except BaseException as error:
                remember('original_query_close', error)
    receipt = dict(schema='e197_actual_native_resource_worker_v3',
        status='FAIL_ORIGINAL_NATIVE_RESOURCE_WORKER',
        descriptor=None, session=None, monitor=None, journal=None,
        query_close=query_close, errors=failures, bound_project_modules=[],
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
            except BaseException as error:
                remember('worker_final_' + name + '_receipt', error)
    receipt['query_close'] = query_close
    receipt['status'] = ('PASS_ACTUAL_NATIVE_RESOURCE_MONITOR_WORKER' if not failures
                         else 'FAIL_ORIGINAL_NATIVE_RESOURCE_WORKER')
    try:
        support.publish(OUT/'worker_done_v1.json', receipt)
    except BaseException as error:
        remember('worker_receipt_publication', error)
        receipt['status'] = 'FAIL_ORIGINAL_NATIVE_RESOURCE_WORKER'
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
    print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_RESOURCE_WORKER', execution_ready=False,
        native_calls=0, actual_gpu_launches=0, model_calls=0)))
