"""One bounded E199 original native forced-STOP diagnostic; no scientific authority."""
from pathlib import Path
import copy
import hashlib
import json
import math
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


class OwnedStopTimeout(RuntimeError):
    pass


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hex(value, length):
    return type(value) is str and len(value)==length and all(c in '0123456789abcdef' for c in value)


def _sample(value):
    _require(type(value) is dict and set(value)=={'backend','host_id','boot_id','frequency_hz','tick'}
        and value['backend']=='WINDOWS_QPC_RAW_V1'
        and all(type(value[k]) is str and value[k] for k in ('host_id','boot_id'))
        and type(value['frequency_hz']) is int and value['frequency_hz']>0
        and type(value['tick']) is int and value['tick']>=0,'Exact original QPC sample metadata')
    return value


def cooperative_deadline(pre_stop_sample, original_diag_deadline):
    """Pure fixed arithmetic, without an IO callback or execution grant."""
    value=_sample(pre_stop_sample)
    _require(type(original_diag_deadline) is int and original_diag_deadline>value['tick'],
             'Original diagnostic deadline remains active')
    return min(original_diag_deadline,value['tick']+5*value['frequency_hz'])


def _active(value, binding, job_handle):
    _require(type(value) is dict and value.get('active') is True
        and type(value.get('exit_code')) is int and value['exit_code']==259
        and value.get('pid')==binding['pid'] and type(value['pid']) is int
        and value.get('native_create_time_100ns')==binding['native_create_time_100ns']
        and type(value['native_create_time_100ns']) is int
        and value.get('in_job') is True and value.get('member_ids')==[binding['pid']]
        and value.get('original_binding')==binding,'Original ACTIVE, birth and single-member Job evidence')
    calls=value.get('calls')
    expected=['GetHandleInformation','GetHandleInformation','GetProcessId','GetProcessTimes',
              'GetExitCodeProcess','IsProcessInJob','QueryInformationJobObject','GetExitCodeProcess']
    _require(type(calls) is list and len(calls)==8 and [r.get('api') for r in calls]==expected
        and all(r.get('status')=='RETURNED' and type(r.get('return_value')) is int and r['return_value']>0
                and type(r.get('last_error')) is int and r['last_error']==0 for r in calls),
        'Complete original prekill API observations')
    _require(calls[0]['arguments']==dict(handle=binding['handle_value'])
        and calls[1]['arguments']==dict(handle=job_handle)
        and all(type(calls[i]['values']['flags']) is int and calls[i]['values']['flags']==0 for i in (0,1))
        and all(calls[i]['arguments']==dict(handle=binding['handle_value']) for i in (2,3,4,7))
        and calls[2]['return_value']==binding['pid']
        and calls[3]['values']['native_create_time_100ns']==binding['native_create_time_100ns']
        and calls[4]['values']['exit_code']==calls[7]['values']['exit_code']==259
        and calls[5]['arguments']==dict(process_handle=binding['handle_value'],job_handle=job_handle)
        and calls[5]['values']['in_job'] is True
        and calls[6]['arguments']==dict(job_handle=job_handle,information_class=3)
        and calls[6]['values']['assigned']==calls[6]['values']['count']==1,
        'Raw original process and Job argument/value joins')


def validate_forced_stop_completion(receipt):
    """Pure saved-fact classifier. Dictionaries never become native authority."""
    _require(type(receipt) is dict and receipt.get('status')=='PASS_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT'
        and receipt.get('execution_outcome')=='FORCIBLY_STOPPED_AFTER_OWNED_STOP_TIMEOUT'
        and receipt.get('scientific_completion') is False and receipt.get('errors')==[],
        'Only the complete expected forced-stop diagnostic')
    _require(receipt.get('primary_timeout')==dict(type='OwnedStopTimeout',message='OWNED_STOP_TIMEOUT')
        and receipt.get('worker_done')=='UNOBSERVED' and receipt.get('worker_query_finally')=='UNOBSERVED'
        and receipt.get('worker_query_close')=='UNOBSERVED'
        and type(receipt.get('fallback_process_kill_attempts')) is int
        and receipt['fallback_process_kill_attempts']==0,'Expected timeout, no invented child cleanup or fallback kill')
    failure=receipt.get('expected_failure')
    _require(type(failure) is dict and failure.get('stage')=='owned_stop_timeout'
        and failure.get('type')=='OwnedStopTimeout' and failure.get('message')=='OWNED_STOP_TIMEOUT'
        and failure.get('same_primary_timeout') is True
        and type(failure.get('original_error_object_id')) is int and failure['original_error_object_id']>0
        and failure['original_error_object_id']==receipt.get('primary_timeout_object_id'),
        'Original actually raised timeout retained separately from unexpected errors')
    d=receipt.get('descriptor');binding=receipt.get('original_close_binding');context=receipt.get('context')
    _require(type(d) is dict and d.get('wall_seconds')==900 and type(d['wall_seconds']) is int
        and type(binding) is dict and set(binding)=={'schema','pid','native_create_time_100ns',
            'popen_object_id','handle_object_id','handle_value'}
        and binding['schema']=='development_sampling_original_worker_close_binding_v3'
        and all(type(binding[k]) is int and binding[k]>0 for k in binding if k!='schema')
        and type(context) is dict and context.get('descriptor')==d
        and context.get('worker',{}).get('pid')==binding['pid']
        and context['worker'].get('native_create_time_100ns')==binding['native_create_time_100ns']
        and context.get('source_bindings')==receipt.get('source_bindings'),
        'Original complete held-object binding and source-bound context')
    _require(type(d.get('owner_start_tick')) is int and d['owner_start_tick']>=0
        and type(d.get('frequency_hz')) is int and d['frequency_hz']>0
        and type(d.get('owner_deadline_tick')) is int and d['owner_deadline_tick']==d['owner_start_tick']+900*d['frequency_hz']
        and type(d.get('owner_pid')) is int and d['owner_pid']>0 and _hex(d.get('owner_nonce'),32)
        and context.get('owner',{}).get('pid')==d['owner_pid']
        and context['worker'].get('parent_pid')==d['owner_pid']
        and context['owner'].get('native_create_time_100ns') is not None
        and type(context['owner']['native_create_time_100ns']) is int and context['owner']['native_create_time_100ns']>0,
        'Original owner lifetime and current native parent metadata')
    publication=receipt.get('stop_publication');ready=receipt.get('worker_ready_capture')
    _require(type(publication) is dict and publication.get('accepted') is True
        and type(publication.get('publication_attempts')) is int and publication['publication_attempts']==1
        and type(publication.get('automatic_retries')) is int and publication['automatic_retries']==0
        and publication.get('directory_fsync_observed') is False
        and type(ready) is dict and type(ready.get('value')) is dict
        and ready['value'].get('context')==context and ready['value'].get('ready') is True
        and ready['value'].get('worker_behavior')=='IGNORE_STOP_AFTER_READY'
        and ready['value'].get('noncooperative_behavior_declared') is True
        and ready['value'].get('blocking_call_entry_observed') is False,
        'One original STOP following exact preblock readiness')
    ready_sample=_sample(ready['value'].get('ready_sample'))
    ready_process=ready['value'].get('process_observation');ready_query=ready['value'].get('original_query_observation')
    _require(type(ready_process) is dict and ready_process.get('active') is True
        and type(ready_process.get('exit_code')) is int and ready_process['exit_code']==259
        and ready_process.get('pid')==binding['pid']
        and ready_process.get('native_create_time_100ns')==binding['native_create_time_100ns']
        and ready_process.get('in_job') is True and ready_process.get('member_ids')==[binding['pid']]
        and type(ready_query) is dict and type(ready_query.get('handle')) is int
        and ready_query['handle']==context.get('query_handle') and ready_query['handle']>0
        and type(ready_query.get('flags')) is int and ready_query['flags']==0
        and ready_query.get('non_inheritable') is True and ready_query.get('in_job') is True
        and ready_query.get('member_ids')==[binding['pid']], 'Actual original preblock QUERY and native worker facts')
    final=publication.get('final_capture');payload=publication.get('payload')
    expected=dict(schema='e199_native_forced_stop_request_v1',owner_nonce=d['owner_nonce'],
        owner_pid=d['owner_pid'],owner_native_create_time_100ns=context['owner']['native_create_time_100ns'],stop=True)
    _require(type(final) is dict and final.get('value')==payload==expected
        and all(type(payload[k]) is type(v) for k,v in expected.items())
        and final['binding']['path']=='logs/e199_native_forced_stop_20261011/STOP.json'
        and type(final['binding']['bytes']) is int and final['binding']['bytes']>0
        and _hex(final['binding']['sha256'],64)
        and final['identity']['size']==final['binding']['bytes']
        and all(type(final['identity'][k]) is int and final['identity'][k]>=0
            for k in ('device','inode','size','mtime_ns','ctime_ns')) and final['identity']['inode']>0,
        'Original accepted typed STOP raw binding and inode')
    pre=_sample(publication.get('before_sample'));after=_sample(publication.get('after_sample'))
    _require(all(ready_sample[k]==d[k] for k in ('backend','host_id','boot_id','frequency_hz'))
        and d['owner_start_tick']<=ready_sample['tick']<=pre['tick'], 'Readiness precedes STOP on the original QPC domain')
    timeout=receipt.get('timeout_observation');term=receipt.get('termination_observation')
    _require(type(timeout) is dict and timeout.get('reason')=='OWNED_STOP_TIMEOUT'
        and type(term) is dict and type(term.get('attempts')) is int and term['attempts']==1
        and term.get('original_worker_binding')==binding
        and type(term.get('original_job_handle')) is int and term['original_job_handle']>0
        and term.get('errors')==[],'Original live timeout and unique checked termination')
    observed=_sample(timeout.get('sample'));before=_sample(term.get('before_sample'));end=_sample(term.get('after_sample'))
    original_deadline=receipt.get('original_diagnostic_deadline_tick')
    _require(type(original_deadline) is int and original_deadline<=d['owner_deadline_tick'], 'Original diagnostic deadline')
    _require(original_deadline==min(d['owner_start_tick']+60*d['frequency_hz'],d['owner_deadline_tick']),
             'Original sixty-second diagnostic cannot be extended')
    deadline=cooperative_deadline(pre,original_deadline)
    for sample in (pre,after,observed,before,end):
        _require(all(sample[k]==d[k] for k in ('backend','host_id','boot_id','frequency_hz')),
                 'Original shared nonrenewed QPC domain')
    _require(publication.get('cooperative_deadline_tick')==deadline
        and pre['tick']<=after['tick']<=observed['tick']<=before['tick']<=end['tick']<original_deadline
        and observed['tick']>=deadline,'Original publication-before five seconds and live kill before owner expiry')
    _active(timeout.get('process_observation'),binding,term['original_job_handle'])
    _active(term.get('prekill_observation'),binding,term['original_job_handle'])
    api=term.get('api_call')
    _require(type(api) is dict and api.get('api')=='TerminateJobObject'
        and api.get('arguments')==dict(job_handle=term['original_job_handle'],exit_code=2)
        and api.get('status')=='RETURNED' and type(api.get('return_value')) is int and api['return_value']!=0
        and type(api.get('last_error')) is int and api['last_error']==0,'Original TerminateJobObject checked return and exit code')
    post=receipt.get('postkill_exit_observation')
    _require(type(post) is dict and post.get('original_worker_binding')==binding
        and post.get('wait_completed') is True and type(post.get('popen_returncode')) is int
        and post['popen_returncode']==2 and post.get('job_member_ids')==[]
        and type(post.get('api_call')) is dict and post['api_call'].get('api')=='GetExitCodeProcess'
        and post['api_call'].get('arguments')==dict(handle=binding['handle_value'])
        and post['api_call'].get('status')=='RETURNED' and type(post['api_call'].get('return_value')) is int
        and post['api_call']['return_value']!=0 and type(post['api_call'].get('last_error')) is int and post['api_call']['last_error']==0
        and type(post['api_call'].get('exit_code')) is int and post['api_call']['exit_code']==2,
        'Original held-native exit two, wait completion and empty Job after forced stop')
    cleanup=receipt.get('cleanup')
    _require(type(cleanup) is dict and cleanup.get('job_empty') is True
        and cleanup.get('failure_facts')==cleanup.get('ledger_failure_facts')==[]
        and type(cleanup.get('cleanup_wait_horizon_seconds')) is int and cleanup['cleanup_wait_horizon_seconds']==2
        and type(cleanup.get('cleanup_wait_start')) is float and type(cleanup.get('cleanup_wait_deadline')) is float
        and math.isfinite(cleanup['cleanup_wait_start']) and math.isfinite(cleanup['cleanup_wait_deadline'])
        and cleanup['cleanup_wait_deadline']==cleanup['cleanup_wait_start']+2
        and cleanup.get('job_close',{}).get('original_handle')==term['original_job_handle']
        and cleanup['job_close'].get('closed') is True and cleanup['job_close'].get('close_handle_checked') is True,
        'Only complete original shared-two-second cleanup and checked Job closure')
    _require(term.get('shared_cleanup_wait_start')==cleanup['cleanup_wait_start']
        and term.get('shared_cleanup_wait_deadline')==cleanup['cleanup_wait_deadline']
        and post.get('shared_cleanup_wait_deadline')==cleanup['cleanup_wait_deadline']
        and all(type(post.get(k)) is float and math.isfinite(post[k])
            for k in ('wait_start','wait_finish','wait_timeout_seconds'))
        and cleanup['cleanup_wait_start']<=post['wait_start']<=post['wait_finish']<=cleanup['cleanup_wait_deadline']
        and 0<=post['wait_timeout_seconds']<=cleanup['cleanup_wait_deadline']-post['wait_start'],
        'Native wait and Job-stop cleanup share the exact original two-second anchor')
    post_sample=_sample(post.get('sample'))
    _require(all(post_sample[k]==d[k] for k in ('backend','host_id','boot_id','frequency_hz'))
        and end['tick']<=post_sample['tick']<original_deadline,'Original postkill exit observation stays within the owner budget')
    pc=cleanup.get('popen_close');calls=pc.get('calls') if type(pc) is dict else None
    stages=['GetHandleInformation.before','GetProcessId.before','GetProcessTimes.before','WaitForSingleObject.before',
            'GetExitCodeProcess.before','CPython.Handle.Close','Handle.closed.after','GetHandleInformation.after']
    _require(type(pc) is dict and pc.get('physical_handle_closed') is True and pc.get('close_attempted') is True
        and pc.get('primary_failure') is None and pc.get('secondary_failures')==[]
        and type(calls) is list and len(calls)==8 and [r.get('stage') for r in calls]==stages
        and all(r.get('exception') is None and r.get('status')=='RETURNED' for r in calls)
        and calls[1]['return_value']==binding['pid']
        and calls[2]['values']['create_time_100ns']==binding['native_create_time_100ns']
        and type(calls[0]['values']['flags']) is int and calls[0]['values']['flags']==0
        and calls[3]['return_value']==0 and type(calls[3]['return_value']) is int
        and calls[6]['return_value'] is True
        and calls[4]['values']['exit_code']==2 and calls[-1]['return_value']==0 and calls[-1]['last_error']==6
        and pc.get('original_process')==dict(pid=binding['pid'],native_create_time_100ns=binding['native_create_time_100ns'],
            popen_object_id=binding['popen_object_id'],handle_object_id=binding['handle_object_id'],
            handle_value=binding['handle_value'],returncode=2),'Original complete Popen identity and eight-stage physical-close observations')
    _require(all(type(receipt.get(k)) is int and receipt[k]==0
        for k in ('actual_gpu_launches','model_calls','optimizer_updates'))
        and receipt.get('scientific_arrays_decoded') is False and receipt.get('cuda_observed') is False,
        'Resource-only diagnostic without scientific execution')
    return dict(status='EXPECTED_FORCED_STOP_METADATA_VERIFIED',native_forced_stop_verified=True,
                actual_authority=False,scientific_completion=False)


class _ForcedJob:
    """Private original-Job cleanup facade; no caller reader or API injection."""
    def __init__(self, job, process, binding, expected, descriptor, clock, boot, cleanup_start, cleanup_deadline):
        from assets import development_sampling_native_custody_v3 as native
        self.native=native; self.job=job; self.process=process; self.binding=binding
        self.expected=expected;self.descriptor=descriptor;self.clock=clock;self.boot=boot
        self.cleanup_deadline=cleanup_deadline;self.postkill=None
        record=native._job(job)
        self.record=record;self.job_handle=int(record['native'].handle)
        self.observation=dict(schema='e199_original_job_forced_termination_v1',attempts=0,
            original_job_handle=self.job_handle,original_worker_binding=copy.deepcopy(binding),
            before_sample=None,after_sample=None,prekill_observation=None,api_call=None,errors=[],
            shared_cleanup_wait_start=cleanup_start,shared_cleanup_wait_deadline=cleanup_deadline)

    def members(self):
        return self.job.members()

    def close(self):
        return self.job.close()

    def hard_stop(self):
        from assets import development_sampling_qpc_contract_v1 as qpc
        self.native.require(self.observation['attempts']==0,'One original TerminateJobObject attempt')
        self.observation['attempts']=1
        c,w,k=self.record['api'];failures=[]
        def attempt(stage, operation):
            try:return operation()
            except BaseException as error:
                failures.append(error)
                self.observation['errors'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
                if hasattr(error,'original_active_observation'):
                    self.observation['prekill_observation']=error.original_active_observation
                return None
        def original():
            self.native.require(self.native.original_worker_close_binding(self.job,self.process)==self.binding
                and self.native._job(self.job) is self.record
                and int(self.record['native'].handle)==self.job_handle,'Same original live registered Job and held Popen')
        original()  # A foreign or closed original object is never a termination target.
        def sampled():
            value=self.clock.sample();qpc.require_domain(self.descriptor,value);return value
        self.observation['before_sample']=attempt('terminate_before_clock',sampled)
        self.observation['prekill_observation']=attempt('original_live_before_terminate',lambda:
            self.boot.observe_active(self.record['api'],self.binding['handle_value'],self.job_handle,self.expected,self.binding))
        # Observation failures must not skip cleanup of this independently held original Job.
        call=dict(api='TerminateJobObject',arguments=dict(job_handle=self.job_handle,exit_code=2),
                  status='ENTERED',return_value=None,last_error=None)
        self.observation['api_call']=call
        def terminate():
            c.set_last_error(0)
            returned=self.record['native'].kernel.TerminateJobObject(w.HANDLE(self.job_handle),2)
            call.update(status='RETURNED',return_value=int(returned),last_error=int(c.get_last_error()))
            self.native._checked(returned,c)
        attempt('original_checked_TerminateJobObject',terminate)
        self.observation['after_sample']=attempt('terminate_after_clock',sampled)
        def exited():
            wait_start=time.monotonic()
            remaining=max(0.,self.cleanup_deadline-time.monotonic())
            code=self.process.wait(timeout=remaining)
            wait_finish=time.monotonic()
            observed=w.DWORD();c.set_last_error(0)
            returned=k.GetExitCodeProcess(w.HANDLE(self.binding['handle_value']),c.byref(observed))
            facts=dict(original_worker_binding=copy.deepcopy(self.binding),wait_completed=True,
                popen_returncode=int(code),job_member_ids=None,
                sample=None,wait_start=wait_start,wait_finish=wait_finish,wait_timeout_seconds=remaining,
                shared_cleanup_wait_deadline=self.cleanup_deadline,
                api_call=dict(api='GetExitCodeProcess',arguments=dict(handle=self.binding['handle_value']),
                    status='RETURNED',return_value=int(returned),last_error=int(c.get_last_error()),exit_code=int(observed.value)))
            self.postkill=facts
            self.native._checked(returned,c)
            self.native.require(code==int(observed.value)==2,'Original native exit code matches Job termination code')
            while True:
                ids=sorted(self.job.members());facts['job_member_ids']=ids
                if not ids:break
                remaining=self.cleanup_deadline-time.monotonic()
                self.native.require(remaining>0,'Original shared cleanup deadline exhausted')
                time.sleep(min(.01,remaining))
            facts['sample']=sampled()
            return facts
        attempt('original_wait_and_native_exit',exited)
        if failures:
            failures[0].termination_observation=copy.deepcopy(self.observation)
            raise failures[0]
        return copy.deepcopy(self.observation)


def _cleanup_original(process, job, binding, context, descriptor, clock, boot, closer, ledger):
    """One shared two-second wait anchor; cleanup never renews execution."""
    start=time.monotonic();deadline=start+2
    facts=dict(stop_attempted=False,wait_attempted=False,job_empty=False,popen_close=None,job_close=None,
        cleanup_wait_horizon_seconds=2,cleanup_wait_start=start,cleanup_wait_deadline=deadline,
        cleanup_wait_clock='monotonic_wait_only_never_execution_authority',failure_facts=[],ledger_failure_facts=[])
    facade=None;fallback=0
    def attempt(stage,operation):
        try:return operation()
        except BaseException as error:
            facts['failure_facts'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
            try:ledger(stage,error)
            except BaseException as secondary:
                facts['ledger_failure_facts'].append(dict(type=type(secondary).__name__,message=str(secondary)))
            if stage=='popen_physical_close':facts['popen_close']=getattr(error,'popen_close_observation',None)
            return None
    if job is not None:
        if process is not None and binding is not None and context is not None:
            facade=attempt('original_terminate_facade',lambda:
                _ForcedJob(job,process,binding,context['worker'],descriptor,clock,boot,start,deadline))
            if facade is not None:
                facts['stop_attempted']=True;attempt('job_hard_stop',facade.hard_stop)
        else:
            # Preparation failed before a complete observation context. Cleanup
            # still contains the owned process; such an attempt can never PASS.
            facts['stop_attempted']=True;attempt('unattested_preparation_job_stop',job.hard_stop)
    if process is not None:
        code=attempt('original_popen_poll',process.poll)
        if code is None:
            fallback+=1
            error=RuntimeError('Unplanned original Popen.kill fallback entered')
            attempt('unexpected_process_kill_fallback',lambda:(_ for _ in ()).throw(error))
            attempt('original_popen_kill',process.kill)
        facts['wait_attempted']=True
        attempt('original_popen_wait',lambda:process.wait(timeout=max(0.,deadline-time.monotonic())))
        def physical_close():
            if binding is not None:
                from assets import development_sampling_native_custody_v3 as native
                native.require(native.original_worker_close_binding(job,process)==binding,'Same original held objects before close')
            return closer.close_original_popen_handle(process)
        facts['popen_close']=attempt('popen_physical_close',physical_close) or facts['popen_close']
    if job is not None:
        def empty():
            while True:
                if not job.members():return True
                remaining=deadline-time.monotonic()
                _require(remaining>0,'Original shared cleanup horizon exhausted')
                time.sleep(min(.01,remaining))
        facts['job_empty']=attempt('job_empty_query',empty) is True
        facts['job_close']=attempt('original_job_checked_close',job.close)
    return facts,None if facade is None else facade.observation,None if facade is None else facade.postkill,fallback


def run():
    boot,support,protocol,finder=bootstrap()
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_native_custody_v3 as native
    from assets import development_sampling_popen_close_v1 as closer
    import subprocess
    import uuid
    require=support.require;clock_module=qpc.clock_module();clock=clock_module.NativeQPC();first=clock.sample()
    original_deadline=first['tick']+60*first['frequency_hz'];last=first['tick'];critical=[];errors=[];error_objects=[]
    descriptor=job=process=binding=context=ready=stop_publication=timeout_observation=primary_timeout=expected_failure=None
    cleanup=termination=postkill=None;fallback=0;peak=0
    def remember(stage,error):
        if not any(error is prior for prior in error_objects):
            error_objects.append(error);fact=support.failure(stage,error)
            for name in ('termination_observation','atomic_publication_observation','original_active_observation'):
                if hasattr(error,name):fact[name]=getattr(error,name)
            errors.append(fact)
    def sample(stage=None):
        nonlocal last
        value=clock.sample();require(value['tick']>=last,'Original QPC nonregression');last=value['tick']
        if descriptor is not None:qpc.require_domain(descriptor,value)
        if stage is not None:
            require(len(critical)<64,'Bounded original clock observations')
            critical.append(dict(stage=stage,sample=value,receipt=clock.last_receipt))
        return value
    def check():
        nonlocal peak
        value=sample();require(value['tick']<original_deadline and (descriptor is None or value['tick']<descriptor['owner_deadline_tick']),
            'Original sixty-second diagnostic and owner lifetimes')
        if job is not None:
            members=job.members();require(set(members)<=({process.pid} if process is not None else set()),'Only original worker in Job')
            rss=sum(row['rss_bytes'] for row in members.values());peak=max(peak,rss)
            require(rss<=512<<20,'Original observed diagnostic tree RSS limit')
        require(support.export_bytes(OUT)+support.SEAL_RESERVE<=support.CAPS['raw_export_bytes'],'Original aggregate namespace cap')
        return value
    try:
        sample('original_owner_start')
        support.recheck_sources(protocol['sources'],check=check)
        profile=runtime.validate_isolated_worker(protocol['runtime_profile'])
        require(runtime.recheck_runtime(protocol['runtime_snapshot']),'Original eight-file runtime snapshot')
        psutil,runtime_receipt=runtime.load_psutil(profile,protocol['runtime_snapshot'])
        require(psutil.Process(os.getpid()).cmdline()==[profile['base_executable'],'-I','-S','-B',str(ROOT/boot.PARENT),
            '--native-forced-stop-parent'],'Exact direct forced-stop parent argv')
        descriptor=clock_module.make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),
            owner_create_time=float(psutil.Process(os.getpid()).create_time()),wall_seconds=900)
        original_deadline=min(original_deadline,descriptor['owner_deadline_tick'])
        job=native.create_native_job(descriptor)
        command=[profile['base_executable'],'-I','-S','-B',str(ROOT/boot.WORKER),'--native-forced-stop-worker']
        env={k:os.environ[k] for k in ('SYSTEMROOT','WINDIR','TEMP','TMP') if k in os.environ}
        env.update(E199_NATIVE_FORCED_STOP_ONLY='1',CUDA_VISIBLE_DEVICES='')
        with (OUT/'worker_stdout_v1.txt').open('xb',buffering=0) as stdout,(OUT/'worker_stderr_v1.txt').open('xb',buffering=0) as stderr:
            check();process=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                shell=False,creationflags=profile['worker_creation_flags'])
            duplicate=job.duplicate_to(process);binding=native.original_worker_close_binding(job,process)
            job.attach_and_resume(process);sample('original_worker_resumed')
            record=native._job(job)
            owner,owner_argv,unused=native._observe_process(psutil,record['api'],os.getpid())
            worker,worker_argv,unused=native._observe_process(psutil,record['api'],process.pid,handle=binding['handle_value'])
            require(owner_argv==[profile['base_executable'],'-I','-S','-B',str(ROOT/boot.PARENT),'--native-forced-stop-parent']
                and worker_argv==command and worker['native_create_time_100ns']==binding['native_create_time_100ns'],
                'Original native images, births and direct actor argv')
            context=dict(schema=boot.CONTEXT_SCHEMA,descriptor=descriptor,owner=owner,worker=worker,command=command,
                job_name=job.name,query_handle=duplicate,source_bindings=[row['binding'] for row in protocol['sources']],
                source_snapshot=protocol['sources'],runtime_profile=profile,runtime_snapshot=protocol['runtime_snapshot'],caps=boot.CAPS)
            boot.validate_context(context,protocol)
            request_publication=boot.publish_atomic('request_v1.json',context);sample('original_request_published')
            while True:
                check();require(process.poll() is None,'Original worker exited before readiness')
                try:(OUT/'worker_ready_v1.json').lstat()
                except FileNotFoundError:time.sleep(.01);continue
                ready=boot.capture_metadata('worker_ready_v1.json');v=ready['value']
                require(v['schema']==boot.READY_SCHEMA and v['context']==context and v['ready'] is True
                    and v['worker_behavior']=='IGNORE_STOP_AFTER_READY' and v['noncooperative_behavior_declared'] is True
                    and v['blocking_call_entry_observed'] is False,'Exact original worker preblock readiness')
                query=v['original_query_observation']
                require(query['handle']==duplicate and query['flags']==0 and query['non_inheritable'] is True
                    and query['member_ids']==[process.pid] and query['in_job'] is True,'Original worker QUERY, members and current membership')
                _sample(v['ready_sample']);qpc.require_domain(descriptor,v['ready_sample'])
                require(v['process_observation']['active'] is True and v['process_observation']['pid']==process.pid
                    and v['process_observation']['native_create_time_100ns']==binding['native_create_time_100ns'],
                    'Ready original active native worker birth')
                break
            check();before=sample('original_owned_stop_publish_before')
            response_deadline=cooperative_deadline(before,original_deadline)
            payload=dict(schema=boot.STOP_SCHEMA,owner_nonce=descriptor['owner_nonce'],owner_pid=descriptor['owner_pid'],
                owner_native_create_time_100ns=owner['native_create_time_100ns'],stop=True)
            try:stop_publication=boot.publish_atomic('STOP.json',payload)
            except BaseException as error:
                stop_publication=getattr(error,'atomic_publication_observation',None);raise
            stop_publication.update(payload=payload,before_sample=before,after_sample=sample('original_owned_stop_published'),
                cooperative_deadline_tick=response_deadline)
            while True:
                require(process.poll() is None,'Noncooperative worker exited without Job forced termination')
                current=check()
                if current['tick']>=response_deadline:
                    active=boot.observe_active(record['api'],binding['handle_value'],int(job.handle),worker,binding)
                    timeout_observation=dict(reason='OWNED_STOP_TIMEOUT',sample=current,process_observation=active)
                    primary_timeout=OwnedStopTimeout('OWNED_STOP_TIMEOUT')
                    raise primary_timeout
                time.sleep(.01)
    except BaseException as error:
        if error is primary_timeout and type(error) is OwnedStopTimeout and timeout_observation is not None:
            expected_failure=support.failure('owned_stop_timeout',error)
            expected_failure.update(original_error_object_id=id(error),same_primary_timeout=True)
        else:
            remember('parent_execution',error)
    finally:
        if job is not None:
            try:cleanup,termination,postkill,fallback=_cleanup_original(process,job,binding,context,descriptor,clock,boot,closer,remember)
            except BaseException as error:remember('parent_cleanup',error)
    end=None
    try:
        end=sample('original_cleanup_finished')
        require(end['tick']<original_deadline,'Original diagnostic deadline includes checked cleanup observations')
    except BaseException as error:remember('parent_final_clock',error)
    receipt=dict(schema='e199_native_forced_stop_parent_v1',status='FAIL_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT',errors=errors,
        primary_timeout=None if primary_timeout is None else dict(type=type(primary_timeout).__name__,message=str(primary_timeout)),
        primary_timeout_object_id=None if primary_timeout is None else id(primary_timeout),expected_failure=expected_failure,
        timeout_observation=timeout_observation,termination_observation=termination,postkill_exit_observation=postkill,
        stop_publication=stop_publication,worker_ready_capture=ready,descriptor=descriptor,context=context,
        original_close_binding=binding,cleanup=cleanup,fallback_process_kill_attempts=fallback,
        worker_done='UNOBSERVED',worker_query_finally='UNOBSERVED',worker_query_close='UNOBSERVED',
        original_diagnostic_deadline_tick=original_deadline,original_clock_traces=critical,final_original_sample=end,
        elapsed_seconds=None if end is None else (end['tick']-first['tick'])/first['frequency_hz'],
        source_bindings=[row['binding'] for row in protocol['sources']],source_snapshot=protocol['sources'],
        original_caps=protocol['caps'],diagnostic_caps=protocol['diagnostic_caps'],peak_tree_rss_bytes=peak,
        execution_outcome='FORCIBLY_STOPPED_AFTER_OWNED_STOP_TIMEOUT' if primary_timeout is not None else 'DIAGNOSTIC_FAILED',
        scientific_completion=False,actual_gpu_launches=0,model_calls=0,optimizer_updates=0,scientific_arrays_decoded=False,
        cuda_observed=False,actual_authority=False,gpu_capability_issued=False,reference_authority=False,
        quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    if not errors and primary_timeout is not None:
        receipt['status']='PASS_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT'
        try:receipt['completion_review']=validate_forced_stop_completion(receipt)
        except BaseException as error:
            receipt['status']='FAIL_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT';remember('parent_terminal_classifier',error)
    try:support.publish(OUT/'parent_receipt_v1.json',receipt)
    except BaseException as error:
        remember('parent_receipt_publication',error);receipt['status']='FAIL_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT'
        support.publish(OUT/'parent_publication_failure_v1.json',receipt);raise
    return 0 if receipt['status']=='PASS_NATIVE_FORCED_STOP_DIAGNOSTIC_PARENT' else 2


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO',native_calls=0,process_launches=0,model_calls=0,
        actual_authority=False,gpu_capability_issued=False,scientific_completion=False)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--native-forced-stop-parent']:raise SystemExit(run())
    if args not in ([],['--describe']):raise SystemExit(2)
    print(json.dumps(describe(),sort_keys=True))
