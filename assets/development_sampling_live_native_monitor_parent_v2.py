"""One E197 actual resource Monitor/Journal worker; never GPU/model permission."""
from pathlib import Path
import hashlib
import json
import os
import stat
import subprocess
import sys
import time
import types
import uuid

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e197_actual_native_monitor_20261011_v2'
BOOTSTRAP = 'assets/development_sampling_live_native_monitor_bootstrap_v2.py'
WORKER = 'assets/development_sampling_live_native_monitor_worker_v2.py'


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
    module = types.ModuleType('_e197_raw_bootstrap_v2')
    module.__file__ = str(ROOT / BOOTSTRAP)
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    return module.load()


def run():
    support, protocol, finder = bootstrap()
    require = support.require
    require(os.environ.get('E197_NATIVE_RESOURCE_ONLY') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Closed native-resource-only environment')
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_native_custody_v3 as native
    from assets import development_sampling_popen_close_v1 as closer
    from assets import development_sampling_live_native_session_v2 as sessions
    clock_module = qpc.clock_module()
    clock = clock_module.NativeQPC()
    first = clock.sample()
    deadline = first['tick'] + protocol['diagnostic_caps']['wall_seconds']*first['frequency_hz']
    descriptor = process = job = close_binding = token = cleanup = observer = None
    last_tick = first['tick']
    critical = [dict(stage='owner_start', sample=first, receipt=clock.last_receipt)]
    errors, error_objects = [], []
    peak_rss = 0
    worker_done = None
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
        if observer is not None and process is not None and process.poll() is None:
            try:
                (OUT / sessions.STOP_NAME).lstat()
            except FileNotFoundError:
                pass
            else:
                require(not observer.stop_requested(), 'Original native resource owner received typed STOP')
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
        env.update(E197_NATIVE_RESOURCE_ONLY='1', CUDA_VISIBLE_DEVICES='')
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
            support.publish(OUT/'parent_entry_consumed.json', parent_entry)
            support.publish(OUT/'request_v1.json', sessions.worker_envelope(token))
            sample('parent_entry_and_envelope_published')
            while process.poll() is None:
                check(); time.sleep(.01)
            require(process.returncode == 0, 'Original resource worker failed: ' + str(process.returncode))
            check()
        worker_done = support.read_json(OUT/'worker_done_v1.json')
        require(worker_done['status'] == 'PASS_ACTUAL_NATIVE_RESOURCE_MONITOR_WORKER'
            and worker_done['descriptor'] == descriptor and worker_done['query_close']['closed'] is True
            and worker_done['monitor']['fixture_only'] is False
            and worker_done['actual_gpu_launches'] == worker_done['model_calls'] == 0,
            'Original worker facts and checked query close')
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
    end = None
    try:
        end = sample('original_cleanup_finished')
    except BaseException as error:
        remember('parent_final_clock', error)
    receipt = dict(schema='e197_actual_native_resource_parent_v2',
        status='FAIL_ORIGINAL_NATIVE_RESOURCE_ATTEMPT', descriptor=descriptor,
        errors=errors, worker_completion=worker_done, cleanup=cleanup,
        original_clock_traces=critical, final_clock_sample=end,
        elapsed_seconds=None, original_job_peak_rss_bytes=peak_rss,
        original_caps=support.CAPS, diagnostic_caps=protocol['diagnostic_caps'],
        native_resource_observation_only=True, gpu_capability_issued=False, actual_gpu_launches=0,
        model_calls=0, scientific_arrays_decoded=False, optimizer_updates=0, automatic_retries=0,
        cuda_observed=False, quality='NOT_EVALUATED', training_admission='NO_GO')
    try:
        receipt.update(source_bindings=protocol['sources'], bound_project_modules=sorted(finder.owned_modules),
            session=None if token is None else sessions.receipt_session(token),
            elapsed_seconds=None if end is None else (end['tick']-first['tick'])/first['frequency_hz'])
    except BaseException as error:
        remember('parent_final_receipt', error)
    receipt['status'] = ('PASS_ACTUAL_NATIVE_RESOURCE_MONITOR_PARENT' if not errors
                         else 'FAIL_ORIGINAL_NATIVE_RESOURCE_ATTEMPT')
    try:
        support.publish(OUT/'parent_receipt_v1.json', receipt)
    except BaseException as error:
        remember('parent_receipt_publication', error)
        receipt['status'] = 'FAIL_ORIGINAL_NATIVE_RESOURCE_ATTEMPT'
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
    print(json.dumps(dict(status='DESCRIBE_ONLY_NATIVE_RESOURCE_PARENT', execution_ready=False,
        actual_gpu_launches=0, model_calls=0, native_launches=0)))
