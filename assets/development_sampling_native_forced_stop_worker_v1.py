"""One bounded E199 original native forced-STOP diagnostic; no scientific authority."""
from pathlib import Path
import copy
import hashlib
import json
import os
import stat
import sys
import time
import types

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e199_native_forced_stop_20261011'
BOOTSTRAP = 'assets/development_sampling_native_forced_stop_bootstrap_v1.py'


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
    module = types.ModuleType('_e199_raw_forced_stop_bootstrap_v1')
    module.__file__ = str(ROOT / BOOTSTRAP)
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    return (module, *module.load())


def run():
    boot,support,protocol,finder=bootstrap()
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_native_custody_v3 as native
    require=support.require;clock=qpc.clock_module().NativeQPC();first=clock.sample()
    startup_deadline=first['tick']+15*first['frequency_hz'];last=first['tick']
    api=None;query=None;query_verified=False;observer_handle=None;context=None;errors=[];failure_cleanup=[]
    def check():
        nonlocal last
        value=clock.sample()
        require(all(value[k]==first[k] for k in ('backend','host_id','boot_id','frequency_hz'))
            and last<=value['tick'],'Original worker QPC domain and nonregression')
        last=value['tick']
        if context is None:
            require(value['tick']<startup_deadline,'Original bounded request startup')
        else:
            qpc.require_domain(context['descriptor'],value)
            require(value['tick']<min(first['tick']+60*first['frequency_hz'],context['descriptor']['owner_deadline_tick']),
                    'Original worker diagnostic and owner deadline')
        require(support.export_bytes(OUT)+support.SEAL_RESERVE<=support.CAPS['raw_export_bytes'],'Original aggregate namespace cap')
        return value
    try:
        while True:
            check()
            try:(OUT/'request_v1.json').lstat()
            except FileNotFoundError:time.sleep(.01);continue
            break
        support.publish(OUT/'worker_attempt_consumed_v1.json',dict(attempt=1,retries=0,native_resource_only=True))
        request_capture=boot.capture_metadata('request_v1.json');context=request_capture['value']
        boot.validate_context(context,protocol)
        require(context['worker']['pid']==os.getpid() and context['worker']['parent_pid']==os.getppid(),
                'Original current direct worker identity')
        support.recheck_sources(protocol['sources'],check=check)
        profile=runtime.validate_isolated_worker(protocol['runtime_profile'])
        require(runtime.recheck_runtime(protocol['runtime_snapshot']),'Original complete runtime custody')
        psutil,runtime_receipt=runtime.load_psutil(profile,protocol['runtime_snapshot'])
        api=native._windows();c,w,k=api;query=context['query_handle']
        current=k.GetCurrentProcess()
        members=native._member_ids(api,query)
        native._in_job(api,int(current),query)
        require(members==[os.getpid()],'Original single worker Job QUERY membership')
        query_verified=True  # Only this verified original candidate owns cleanup on a preparation failure.
        flags=w.DWORD();c.set_last_error(0)
        returned=k.GetHandleInformation(w.HANDLE(query),c.byref(flags));last_error=int(c.get_last_error())
        require(returned and int(flags.value)==0,'Original QUERY is non-inheritable')
        query_observation=dict(handle=query,flags=int(flags.value),non_inheritable=True,
            member_ids=members,in_job=True,access_source='PARENT_ORIGINAL_DUPLICATE_HANDLE_QUERY_4',
            independently_queried_access_rights=False,
            api_call=dict(api='GetHandleInformation',arguments=dict(handle=query),status='RETURNED',
                return_value=int(returned),last_error=last_error,flags=int(flags.value)))
        owner,unused,rss=native._observe_process(psutil,api,context['owner']['pid'])
        worker,argv,rss=native._observe_process(psutil,api,os.getpid())
        require(owner==context['owner'] and worker==context['worker'] and argv==context['command']
            and rss<=512<<20,'Current original owner/worker native births, images and command')
        c.set_last_error(0)
        observer_handle=native._checked(k.OpenProcess(0x1000,False,os.getpid()),c)
        process_observation=boot.observe_active(api,int(observer_handle),query,worker,None)
        native._checked(k.CloseHandle(w.HANDLE(observer_handle)),c);observer_handle=None
        support.recheck_sources(protocol['sources'],check=check)
        require(runtime.recheck_runtime(protocol['runtime_snapshot']),'Original runtime unchanged before declared block')
        require(not any(name in sys.modules for name in ('models','datasets','utils','torch','numpy')),
                'No model, framework or inference namespace loaded')
        ready_sample=check()
        ready=dict(schema=boot.READY_SCHEMA,context=context,ready=True,worker_behavior='IGNORE_STOP_AFTER_READY',
            noncooperative_behavior_declared=True,blocking_call_entry_observed=False,
            original_query_observation=query_observation,process_observation=process_observation,
            ready_sample=ready_sample,request_capture=request_capture,
            current_source_snapshot=protocol['sources'],runtime_load_receipt=runtime_receipt,
            actual_gpu_launches=0,model_calls=0,optimizer_updates=0,scientific_arrays_decoded=False,
            scientific_completion=False,worker_query_finally='UNOBSERVED',worker_query_close='UNOBSERVED')
        boot.publish_atomic('worker_ready_v1.json',ready)
        # Intentional stdlib noncooperation. No STOP read, Monitor, Session,
        # callback or scientific operation follows readiness. A real Job kill
        # interrupts this process, so no child finally/worker_done is invented.
        time.sleep(60)
        raise RuntimeError('Noncooperative worker survived the expected original Job kill')
    except BaseException as error:
        errors.append(support.failure('worker_preparation_or_unexpected_return',error))
        if hasattr(error,'original_active_observation'):
            errors[-1]['original_active_observation']=error.original_active_observation
        if api is not None:
            c,w,k=api
            for label,handle in [('temporary_process_observer',observer_handle),
                                 ('verified_job_query',query if query_verified else None)]:
                if handle is not None:
                    try:native._checked(k.CloseHandle(w.HANDLE(handle)),c)
                    except BaseException as cleanup_error:
                        failure_cleanup.append(support.failure(label,cleanup_error))
        support.publish(OUT/'worker_preparation_failure_v1.json',dict(status='FAIL_NATIVE_FORCED_STOP_WORKER_PREPARATION',
            errors=errors,cleanup_failures=failure_cleanup,context=context,scientific_completion=False,
            actual_gpu_launches=0,model_calls=0,optimizer_updates=0,scientific_arrays_decoded=False))
        return 2


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO',native_calls=0,process_launches=0,model_calls=0,
        actual_authority=False,gpu_capability_issued=False,scientific_completion=False)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--native-forced-stop-worker']:raise SystemExit(run())
    if args not in ([],['--describe']):raise SystemExit(2)
    print(json.dumps(describe(),sort_keys=True))
