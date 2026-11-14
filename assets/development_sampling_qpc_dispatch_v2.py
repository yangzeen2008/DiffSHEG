"""Fresh administrative raw-QPC guard; import/default never dispatch anything.

The production protocol is CPU-reviewed here. No native execution is enabled
by a passed synthetic control. An explicit caller supplies a fresh directory
and a frozen source set. A producer's own proof admission remains independent.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from assets import development_sampling_qpc_contract_v1 as qpc

ROOT = Path(__file__).resolve().parents[1]
SCOPE_ROOT = ROOT / 'logs/e182_production_qpc_integration_20261011'
HELPERS_BINDING = dict(path='assets/development_condition_bank_supervisor_v1.py', bytes=19143,
    sha256='159ce480c01e8dac2b5512a71be6111638591f16e081e3354b1d17db9af3fbb4')
JOB_BINDING = dict(path='utils/rollout_process_supervisor.py', bytes=34068,
    sha256='3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a')
OWNED_BINDING = {'path': 'assets/probe_development_sampling_owned_stop_v6.py', 'bytes': 65876, 'sha256': '88f6960b8c940977f5f71f4af1cfb50743aaf4ae3113b3db53d126353b51c83f'}  # Set once with the complete unconsumed production cluster.
MAX_CLOCK_RECEIPTS = 256
MAX_ITERATIONS_PER_SECOND = 1000
CAPS = {'metadata': dict(wall_seconds=65, rss_bytes=1 << 30, export_bytes=1 << 20),
    'cold200': dict(wall_seconds=900, rss_bytes=8 << 30, export_bytes=32 << 20)}


def describe():
    return dict(schema='development_sampling_qpc_administrative_guard_v1',
        status='CPU_INTEGRATION_ONLY_EXPLICIT_EXECUTOR_PENDING', execution_ready=False,
        native_execution_authorized=False, production_attempts=0, model_calls=0, optimizer_updates=0,
        training_authorized=False, automatic_retries=0, budget_extension=False)


def _exclusive(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode('utf8')
    with path.open('xb') as stream: stream.write(raw); stream.flush(); os.fsync(stream.fileno())


def _export_bytes(output):
    total = 0
    for path in output.rglob('*'):
        info = path.lstat()
        qpc.require(not path.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Administrative export reparse rejected')
        if path.is_file(): total += info.st_size
    return total


def guarded_command(command, output_dir, *, phase='metadata', source_bindings=(),
        sample_reader=None, clock_module=None, helpers=None, owned=None, job_factory=None,
        process_factory=subprocess.Popen, sleep=time.sleep, fixture_only=False):
    """One immutable outer interval and fixed cleanup; no phases are auto-retried.

    Injected process/clock/helper implementations are fixture-only. Real source
    loads begin after the first native sample, excluding only clock bootstrap.
    Producer proof success never follows merely from this outer guard's PASS.
    """
    qpc.require(type(fixture_only) is bool and phase in CAPS, 'Closed administrative phase')
    qpc.require(type(command) in (list, tuple) and command
        and all(type(item) is str and item and '\0' not in item for item in command), 'Explicit argv required')
    qpc.require(fixture_only or all(value is None for value in (sample_reader, clock_module, helpers, owned, job_factory))
        and process_factory is subprocess.Popen and sleep is time.sleep, 'Injected execution remains fixture-only')
    caps = dict(CAPS[phase]); output = Path(output_dir).absolute()
    qpc.require(fixture_only or output.is_relative_to(SCOPE_ROOT), 'Fresh administrative namespace required')
    qpc.require(all(part not in ('.', '..') for part in output.parts), 'Normalized administrative output path')
    for ancestor in (output.parent, *output.parent.parents):
        info = ancestor.lstat()
        qpc.require(ancestor.is_dir() and not ancestor.is_symlink()
            and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain administrative output ancestors')
    qpc.require(not output.exists() and output.parent.is_dir(), 'Consumed namespace cannot run again')
    output.mkdir(exist_ok=False)
    _exclusive(output/'dispatch_consumed.json', dict(schema='development_sampling_qpc_admin_consumed_v1',
        command=list(command), resource_caps=caps, fixture_only=fixture_only,
        maximum_launches=1, automatic_retries=0, budget_extension=False))
    module = native_clock = descriptor = guard = process = job = None
    ledger = {}; facts = []; failures = []; stop_sample = None; last_sample = None
    peak = 0; completed = False; returned = None; reason = None; cleanup = None
    owner = None; username = None; clock_failed = False; successful_hot_samples = 0
    last_poll_fact = None; poll_count = 0

    def sample(*, critical=False):
        nonlocal last_sample, clock_failed, successful_hot_samples
        keep = critical or not facts
        row = dict(status='ENTERED')
        if keep: facts.append(row)
        try:
            qpc.require(len(facts) <= MAX_CLOCK_RECEIPTS, 'Fixed critical administrative evidence ceiling')
            value = sample_reader()
            row.update(status='RETURNED', sample=value,
                native_receipt=None if native_clock is None else native_clock.last_receipt)
            qpc.validate_sample(value)
            if descriptor is not None: qpc.require_domain(descriptor, value)
            if last_sample is not None: qpc.require(value['tick'] >= last_sample['tick'], 'Raw clock regressed')
            last_sample = dict(value); row['status'] = 'VALIDATED'
            if not keep: successful_hot_samples += 1
            return value
        except BaseException as error:
            if not keep: facts.append(row)
            clock_failed = True
            row.update(status='FAILED_OR_INTERRUPTED', failure_type=type(error).__name__,
                native_receipt=getattr(error, 'owned_clock_native_receipt', None))
            raise

    def critical_sample(): return sample(critical=True)

    def stop_reader():
        path = output/'stop_requested.json'
        if not path.exists(): return False
        qpc.require(owned is not None, 'Owned STOP observer must be source-bound before reading a marker')
        return owned.read_owned_stop(path, descriptor)

    def record(operation, error):
        failures.append(dict(operation=operation, failure_type=type(error).__name__, message=repr(error),
            raw_clock_facts=getattr(error, 'owned_clock_receipt', None)))

    def hot_check():
        now = sample()
        qpc.require(now['tick'] < descriptor['owner_deadline_tick'], 'Original outer raw deadline exhausted')
        stopped = stop_reader()
        qpc.require(type(stopped) is bool and not stopped, 'Direct typed administrative STOP')
        after = sample()
        qpc.require(after['tick'] < descriptor['owner_deadline_tick'], 'Original outer deadline after STOP')
        return after

    try:
        module = clock_module if clock_module is not None else qpc.clock_module(root=ROOT)
        if sample_reader is None:
            native_clock = module.NativeQPC(); sample_reader = native_clock.sample
        initial = sample()  # Original start before helper/source loads and launch.
        if helpers is None: helpers = qpc.load_bound_module(HELPERS_BINDING, root=ROOT)
        own_process = helpers.psutil.Process(os.getpid())
        owner = helpers._identity(own_process); username = own_process.username()
        descriptor = module.make_descriptor(initial, owner_nonce=uuid.uuid4().hex,
            owner_pid=owner['pid'], owner_create_time=float(owner['create_time']), wall_seconds=caps['wall_seconds'])
        guard = module.Guard(descriptor, sample_reader=sample, owned_stop_reader=stop_reader)
        guard.check('administrative_dependencies_before')
        if owned is None:
            qpc.require(OWNED_BINDING is not None, 'Frozen owned supervisor binding required')
            owned = guard.guarded_action('owned_source_load', lambda: qpc.load_bound_module(OWNED_BINDING, root=ROOT))
        if job_factory is None:
            native = guard.guarded_action('native_job_source_load', lambda: qpc.load_bound_module(JOB_BINDING, root=ROOT))
            job_factory = native._WindowsJob
        for binding in source_bindings:
            # Source custody is checked without importing producer/model code.
            guard.guarded_action('frozen_source_verify', lambda item=binding: _verify_source(item))
        executable = guard.guarded_action('observed_interpreter_executable', own_process.exe)
        qpc.require(os.path.normcase(os.path.abspath(command[0])) == os.path.normcase(os.path.abspath(executable)),
            'Actual interpreter executable required, no launcher identity guess')
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path),
            PYTHONIOENCODING='utf-8', DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON=json.dumps(descriptor, sort_keys=True),
            DIFFSHEG_OWNER_NONCE=descriptor['owner_nonce'], DIFFSHEG_OWNER_PID=str(owner['pid']),
            DIFFSHEG_OWNER_CREATE_TIME=repr(float(owner['create_time'])), DIFFSHEG_OWNER_OUTPUT_DIR=str(output),
            DIFFSHEG_OWNER_START_EPOCH=repr(time.time()), DIFFSHEG_OWNER_WORKER_START_EPOCH=repr(time.time()),
            DIFFSHEG_OWNER_CAPS_JSON=json.dumps(caps, sort_keys=True),
            DIFFSHEG_OWNER_WALL_SECONDS=str(caps['wall_seconds']))
        environment.pop('DIFFSHEG_OWNER_STARTED_MONOTONIC', None)
        with (output/'stdout.log').open('xb') as stdout, (output/'stderr.log').open('xb') as stderr:
            guard.check('administrative_job_create_before')
            job = job_factory()  # Retain the handle before a post-work check can cancel.
            guard.check('administrative_job_create_returned')
            guard.check('administrative_launch_before')
            process = process_factory(list(command), cwd=ROOT, shell=False, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, env=environment, creationflags=0x08000000 | 0x00000004)
            guard.check('administrative_launch_returned')
            guard.guarded_action('original_suspended_birth',
                lambda: owned._capture_original_popen(process, ledger, helpers, critical_sample, descriptor))
            guard.guarded_action('attach_and_resume', lambda: job.attach_and_resume(process))
            for _ in range(caps['wall_seconds'] * MAX_ITERATIONS_PER_SECOND):
                poll_count += 1
                last_poll_fact = dict(status='NOT_ENTERED', index=poll_count)
                last_poll_fact['before_sample'] = hot_check(); last_poll_fact['status'] = 'ENTERED'
                code = process.poll()
                live, zombies, rss, count = owned.collect_native_members_qpc(job, ledger, username, helpers, critical_sample, descriptor)
                peak = max(peak, rss); encoded = _export_bytes(output)
                last_poll_fact.update(status='RETURNED', returncode=code, rss_bytes=rss,
                    native_member_count=count, encoded_bytes=encoded)
                last_poll_fact['after_sample'] = hot_check()
                qpc.require(rss <= caps['rss_bytes'] and encoded <= caps['export_bytes'], 'Original outer resource cap')
                if code is not None:
                    returned = code; completed = code == 0 and not live and not zombies and count == 0
                    reason = None if completed else 'ADMINISTRATIVE_NONZERO_OR_DESCENDANTS'
                    stop_sample = critical_sample(); break
                hot_check(); last_poll_fact['wait_state'] = 'ENTERED'
                remaining = descriptor['owner_deadline_tick']-last_sample['tick']
                sleep(min(.01, remaining/descriptor['frequency_hz']))
                last_poll_fact['wait_state'] = 'RETURNED'; hot_check()
                last_poll_fact['status'] = 'COMPLETED'
            else: reason = 'ADMINISTRATIVE_ITERATION_LIMIT'; stop_sample = critical_sample()
    except BaseException as error:
        completed = False; reason = reason or 'ADMINISTRATIVE_EXCEPTION'; record('execute', error)
        # A failed sample cannot become a guessed stop tick or a renewed budget.
        if descriptor is not None and not clock_failed:
            try: stop_sample = critical_sample()
            except BaseException as clock_error: record('actual_stop_sample', clock_error)
    finally:
        if owned is not None and helpers is not None and descriptor is not None:
            try:
                cleanup = owned.cleanup_qpc(process, job, ledger, username, helpers,
                    descriptor=descriptor, stop_sample=stop_sample, sample_reader=critical_sample, sleep=sleep)
            except BaseException as error: record('cleanup_helper', error)
        if cleanup is None and (job is not None or process is not None):
            # Dependency failure after a birth never suppresses handle containment.
            if process is not None:
                try: process.kill()
                except BaseException as error: record('emergency_original_handle', error)
            if job is not None:
                try: job.hard_stop()
                except BaseException as error: record('emergency_native_stop', error)
                finally:
                    try: job.close()
                    except BaseException as error: record('emergency_native_close', error)
    if cleanup is None or not cleanup.get('cleanup_verified'): completed = False
    result = dict(schema='development_sampling_qpc_admin_capture_v1',
        status='PASS_ADMINISTRATIVE_GUARD_ONLY' if completed and not failures else 'FAIL_ADMINISTRATIVE_GUARD',
        fixture_only=fixture_only, descriptor=descriptor, execution_stop_sample=stop_sample,
        owned_member_observations=list(ledger.values()), observed_process_returncode=returned,
        observed_tree_peak_rss_bytes=peak, resource_caps=caps, clock_receipts=facts,
        successful_hot_samples_not_exported=successful_hot_samples,
        hot_poll_count=poll_count, last_hot_poll_fact=last_poll_fact,
        clock_failure=clock_failed, cleanup=cleanup, errors=failures, stop_reason=reason,
        native_execution_admitted=False, gpu_evidence_admitted=False, training_authorized=False,
        terminal_postpublication_seal_required=True,
        status_scope='EXECUTION_CLEANUP_CAPTURE_REQUIRES_POSTPUBLICATION_SEAL',
        automatic_retries=0, budget_extension=False)
    _exclusive(output/'dispatch_receipt.json', result)
    # The write above must finish inside the original outer execution interval.
    # The following seal's own write is explicitly excluded from its observation.
    post = None
    if descriptor is not None and not clock_failed:
        try:
            post = critical_sample()
            qpc.require(post['tick'] < descriptor['owner_deadline_tick'], 'Original outer postpublication deadline')
            qpc.require(_export_bytes(output) <= caps['export_bytes'], 'Original outer aggregate export cap')
        except BaseException as error: record('postpublication', error); result['status'] = 'FAIL_ADMINISTRATIVE_GUARD'
    else: result['status'] = 'FAIL_ADMINISTRATIVE_GUARD'
    _exclusive(output/'dispatch_postpublication_seal.json', dict(status=result['status'],
        descriptor=descriptor, observed_sample=post, errors=failures,
        final_seal_write_excluded=True, automatic_retries=0, budget_extension=False))
    return result


def _verify_source(binding):
    import hashlib
    qpc.keys(binding, ('path', 'bytes', 'sha256'))
    qpc.require(type(binding['path']) is str and binding['path'] and '\\' not in binding['path']
        and not binding['path'].startswith('/') and ':' not in binding['path']
        and all(part not in ('', '.', '..') for part in binding['path'].split('/')), 'Fixed relative source path')
    qpc.integer(binding['bytes'], 1, 1 << 20)
    path = ROOT / binding['path']; before = path.lstat()
    for ancestor in (path.parent, *path.parent.parents):
        info = ancestor.lstat()
        qpc.require(ancestor.is_dir() and not ancestor.is_symlink()
            and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain frozen source ancestors')
    qpc.require(path.is_relative_to(ROOT) and not path.is_symlink()
        and not getattr(before, 'st_file_attributes', 0) & 0x400 and before.st_size == binding['bytes'],
        'Bound source custody')
    with path.open('rb') as stream: raw = stream.read(binding['bytes']+1)
    after = path.lstat()
    qpc.require(len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
        'Frozen source differs')
    qpc.require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
        (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns), 'Frozen source changed while read')
    return True


if __name__ == '__main__': print(json.dumps(describe(), sort_keys=True))
