"""Explicit x64 CPU import debugger. No model, GPU or admission authority.

Microsoft's public debug-event contract owns event hProcess/hThread lifetimes;
this observer separately owns CreateProcessW PI handles and query duplicates.
Image-file handles belong to the debugger and are explicitly checked closed.
NtQueryInformationProcess classes 0 and 60 are internal/changeable interfaces;
class 60 is not a stable Microsoft public contract. Unsupported/partial data is
a diagnostic failure, never a fallback, fabricated argv or capability.
"""
import copy
import os
import time

SCHEMA = 'development_sampling_windows_debug_import_v2'
MAX_PROCESSES = 16
MAX_EVENTS = 10000
MAX_NORMAL_EVENTS = 9000
MAX_CLEANUP_EVENTS = 1000
MAX_COMMANDLINE_CHARS = 32768
CLEANUP_SECONDS = 2
PI_WAIT_SLICE_MS = 20
MAX_PI_WAIT_SAMPLES = 128
JOB_COMMIT_INFORMATION_CLASS = 9
HOST_RSS_BYTES = 1 << 30
CREATION_FLAGS = 1 | 4 | 8 | 0x400
OWNED_QUERY_ACCESS = 0x0400 | 0x0010
DBG_CONTINUE = 0x00010002
DBG_EXCEPTION_NOT_HANDLED = 0x80010001
BREAKPOINT = 0x80000003
WAIT_TIMEOUT_ERRORS = (121,258)
EVENT_NAMES = {1:'EXCEPTION',2:'CREATE_THREAD',3:'CREATE_PROCESS',4:'EXIT_THREAD',
    5:'EXIT_PROCESS',6:'LOAD_DLL',7:'UNLOAD_DLL',8:'OUTPUT_DEBUG_STRING',9:'RIP'}
MICROSOFT_REFERENCES = [
    'https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-waitfordebugevent',
    'https://learn.microsoft.com/en-us/windows/win32/api/debugapi/nf-debugapi-continuedebugevent',
    'https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ns-minwinbase-debug_event',
    'https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntqueryinformationprocess',
    'https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject',
    'https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-queryinformationjobobject',
    'https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_extended_limit_information',
]


class DebugObservationError(RuntimeError):
    pass


def _require(condition,message):
    if not condition:raise DebugObservationError(message)


def _int(value,minimum=0,maximum=(1 << 32)-1):
    _require(type(value) is int and minimum<=value<=maximum,'Exact bounded integer, never bool')
    return value


def _text(value,maximum=MAX_COMMANDLINE_CHARS):
    _require(type(value) is str and value and '\x00' not in value and len(value)<=maximum,
        'Bounded nonempty Unicode text without NUL')
    return value


def _types(c):
    """Memory definitions only; fixed-width Win32 scalars and natural x64 ABI."""
    D,U,H,P,S,Q = c.c_uint32,c.c_uint16,c.c_void_p,c.c_void_p,c.c_size_t,c.c_int64
    class FILETIME(c.Structure):
        _fields_=[('low',D),('high',D)]
    class STARTUP(c.Structure):
        _fields_=[('cb',D),('reserved',P),('desktop',P),('title',P),('x',D),('y',D),
            ('xsize',D),('ysize',D),('xchars',D),('ychars',D),('fill',D),('flags',D),
            ('show',U),('reserved_bytes',U),('reserved2',P),('stdin',H),('stdout',H),('stderr',H)]
    class PI(c.Structure):
        _fields_=[('process',H),('thread',H),('pid',D),('tid',D)]
    class EXCEPTION_RECORD(c.Structure):
        _fields_=[('code',D),('flags',D),('record',P),('address',P),('parameter_count',D),
            ('information',S*15)]
    class EXCEPTION_INFO(c.Structure):
        _fields_=[('record',EXCEPTION_RECORD),('first_chance',D)]
    class CREATE_PROCESS(c.Structure):
        _fields_=[('file',H),('process',H),('thread',H),('image_base',P),('debug_offset',D),
            ('debug_size',D),('thread_local_base',P),('start_address',P),('image_name',P),('unicode',U)]
    class CREATE_THREAD(c.Structure):
        _fields_=[('thread',H),('thread_local_base',P),('start_address',P)]
    class EXIT(c.Structure):
        _fields_=[('code',D)]
    class LOAD_DLL(c.Structure):
        _fields_=[('file',H),('base',P),('debug_offset',D),('debug_size',D),('image_name',P),('unicode',U)]
    class UNLOAD_DLL(c.Structure):
        _fields_=[('base',P)]
    class DEBUG_STRING(c.Structure):
        _fields_=[('data',P),('unicode',U),('length',U)]
    class RIP(c.Structure):
        _fields_=[('error',D),('kind',D)]
    class UNION(c.Union):
        _fields_=[('exception',EXCEPTION_INFO),('create_thread',CREATE_THREAD),
            ('create_process',CREATE_PROCESS),('exit_thread',EXIT),('exit_process',EXIT),
            ('load_dll',LOAD_DLL),('unload_dll',UNLOAD_DLL),('debug_string',DEBUG_STRING),('rip',RIP)]
    class EVENT(c.Structure):
        _fields_=[('code',D),('pid',D),('tid',D),('u',UNION)]
    class BASIC(c.Structure):
        _fields_=[('exit_status',c.c_int32),('peb',P),('affinity',S),('priority',c.c_int32),
            ('pid',S),('parent_pid',S)]
    class UNICODE(c.Structure):
        _fields_=[('length',U),('maximum_length',U),('buffer',P)]
    class MEMORY(c.Structure):
        _fields_=[('cb',D),('faults',D),('peak_working_set',S),('working_set',S),
            ('peak_paged',S),('paged',S),('peak_nonpaged',S),('nonpaged',S),('pagefile',S),('peak_pagefile',S)]
    class IO(c.Structure):
        _fields_=[(name,c.c_uint64) for name in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]
    class LIMIT(c.Structure):
        _fields_=[('process_time',Q),('job_time',Q),('flags',D),('min_working_set',S),
            ('max_working_set',S),('active_process_limit',D),('affinity',S),('priority',D),('scheduling',D)]
    class EXTENDED(c.Structure):
        _fields_=[('basic',LIMIT),('io',IO),('process_memory',S),('job_memory',S),
            ('peak_process_memory',S),('peak_job_memory',S)]
    result=dict(FILETIME=FILETIME,STARTUP=STARTUP,PI=PI,EXCEPTION_RECORD=EXCEPTION_RECORD,
        EXCEPTION_INFO=EXCEPTION_INFO,CREATE_PROCESS=CREATE_PROCESS,UNION=UNION,EVENT=EVENT,
        BASIC=BASIC,UNICODE=UNICODE,MEMORY=MEMORY,EXTENDED=EXTENDED)
    expected={'STARTUP':104,'PI':24,'EXCEPTION_RECORD':152,'EXCEPTION_INFO':160,
        'CREATE_PROCESS':72,'UNION':160,'EVENT':176,'BASIC':48,'UNICODE':16,'MEMORY':72,'EXTENDED':144}
    _require(c.sizeof(P)==8 and all(c.sizeof(result[name])==size for name,size in expected.items())
        and EVENT.u.offset==16 and EXCEPTION_RECORD.information.offset==32,
        'Exact natural x64 DEBUG_EVENT and associated Win32 layouts')
    return result


def describe_layout():
    """Pure ctypes memory layout, without DLL loading, handles, events or Jobs."""
    import ctypes as c
    definitions=_types(c)
    result=dict(schema=SCHEMA,pointer_bits=c.sizeof(c.c_void_p)*8,
        sizes={name:c.sizeof(value) for name,value in definitions.items()},
        debug_event_union_offset=definitions['EVENT'].u.offset,
        exception_information_offset=definitions['EXCEPTION_RECORD'].information.offset,
        native_dlls_loaded=False,actual_authority=False)
    result.update({'DEBUG_EVENT':c.sizeof(definitions['EVENT']),
        'DEBUG_EVENT.u.offset':definitions['EVENT'].u.offset,'DEBUG_EVENT_UNION':c.sizeof(definitions['UNION']),
        'CREATE_PROCESS_DEBUG_INFO':c.sizeof(definitions['CREATE_PROCESS']),
        'EXCEPTION_RECORD':c.sizeof(definitions['EXCEPTION_RECORD'])})
    return result


def describe():
    return dict(schema=SCHEMA,default_file_reads=0,default_native_calls=0,default_process_launches=0,
        actual_authority=False,scientific_completion=False,model_calls=0,gpu_calls=0,
        explicit_windows_x64_only=True,maximum_processes=MAX_PROCESSES,maximum_events=MAX_EVENTS,
        maximum_normal_events=MAX_NORMAL_EVENTS,maximum_cleanup_events=MAX_CLEANUP_EVENTS,
        commandline_cap_chars=MAX_COMMANDLINE_CHARS,cleanup_seconds=CLEANUP_SECONDS,
        host_rss_bytes=HOST_RSS_BYTES,internal_commandline_api_unstable=True,
        pi_wait_slice_ms=PI_WAIT_SLICE_MS,maximum_pi_wait_samples=MAX_PI_WAIT_SAMPLES,
        job_commit_information_class=JOB_COMMIT_INFORMATION_CLASS,
        current_job_commit_measured_by_class9=False,
        silent_fallback=False,microsoft_references=list(MICROSOFT_REFERENCES))


class DebugRuntime:
    """One explicitly launched debug tree, on its original calling thread."""
    def __init__(self):
        _require(os.name=='nt','Explicit Windows x64 debugger only')
        import ctypes as c
        _require(c.sizeof(c.c_wchar)==2,'Windows UTF-16 WCHAR ABI')
        self.c=c;self.types=_types(c)
        self.k=c.WinDLL('kernel32.dll',use_last_error=True)
        self.n=c.WinDLL('ntdll.dll',use_last_error=True)
        self.p=c.WinDLL('psapi.dll',use_last_error=True)
        D,H,V=c.c_uint32,c.c_void_p,c.c_void_p;B=c.c_int32
        signatures={
            'GetCurrentThreadId':([],D),'GetCurrentProcess':([],H),
            'CreateJobObjectW':([V,c.c_wchar_p],H),
            'SetInformationJobObject':([H,c.c_int32,V,D],B),
            'AssignProcessToJobObject':([H,H],B),
            'CreateProcessW':([c.c_wchar_p,c.c_wchar_p,V,V,B,D,V,c.c_wchar_p,
                c.POINTER(self.types['STARTUP']),c.POINTER(self.types['PI'])],B),
            'ResumeThread':([H],D),'WaitForDebugEvent':([c.POINTER(self.types['EVENT']),D],B),
            'ContinueDebugEvent':([D,D,D],B),'QueryPerformanceCounter':([c.POINTER(c.c_int64)],B),
            'QueryPerformanceFrequency':([c.POINTER(c.c_int64)],B),
            'GetProcessId':([H],D),'GetProcessTimes':([H,V,V,V,V],B),
            'GetExitCodeProcess':([H,c.POINTER(D)],B),
            'QueryFullProcessImageNameW':([H,D,c.c_wchar_p,c.POINTER(D)],B),
            'IsProcessInJob':([H,H,c.POINTER(B)],B),
            'DuplicateHandle':([H,H,H,c.POINTER(H),D,B,D],B),
            'OpenProcess':([D,B,D],H),'QueryInformationJobObject':([H,c.c_int32,V,D,V],B),
            'TerminateJobObject':([H,D],B),'GetHandleInformation':([H,c.POINTER(D)],B),
            'TerminateProcess':([H,D],B),
            'CloseHandle':([H],B),'WaitForSingleObject':([H,D],D),
        }
        for name,(args,result) in signatures.items():
            function=getattr(self.k,name);function.argtypes=args;function.restype=result
        self.n.NtQueryInformationProcess.argtypes=[H,c.c_int32,V,D,c.POINTER(D)]
        self.n.NtQueryInformationProcess.restype=c.c_int32
        self.p.GetProcessMemoryInfo.argtypes=[H,V,D];self.p.GetProcessMemoryInfo.restype=B
        self.owner_thread=int(self.k.GetCurrentThreadId());self.owner_pid=os.getpid()
        self.job=None;self.pi=None;self.launch_attempted=False;self.closed=False;self.cleanup_started=False
        self.pending=None;self.pending_record=None;self.event_count=0;self.wait_timeouts=0
        self.create_events=[];self.exit_events=[];self.events=[];self.live={};self.breakpoints=set()
        self.file_close_receipts=[];self.duplicate_close_receipts=[];self.owned_close_receipts=[]
        self.rss_observations=0;self.rss_owned_close_attempts=0;self.rss_owned_closes_verified=0
        self.errors=[];self.error_objects=[];self.primary=None;self.termination=None;self.launch_observation=None;self.cleanup_observation=None
        self.last_rss_observation=None
        self.last_job_commit_observation=None;self.job_commit_observation_attempts=0
        self.job_commit_query_attempts=0;self.job_commit_failure=None
        self.pi_exit_failure=None
        self.frequency=None;self.last_qpc=None;self.peak_rss=0;self.load_dll_count=0
        setup=[]
        try:
            frequency=c.c_int64();self._checked(self.k.QueryPerformanceFrequency,[c.byref(frequency)],'QueryPerformanceFrequency',{},setup)
            _require(frequency.value>0,'Positive original QPC frequency');self.frequency=int(frequency.value)
            self.job=int(self._checked(self.k.CreateJobObjectW,[None,None],'CreateJobObjectW',{},setup))
            limits=self.types['EXTENDED']();limits.basic.flags=0x2000 | 0x200
            limits.job_memory=HOST_RSS_BYTES
            self._checked(self.k.SetInformationJobObject,[c.c_void_p(self.job),9,c.byref(limits),c.sizeof(limits)],
                'SetInformationJobObject',dict(handle=self.job,information_class=9,limit_flags=0x2200,
                    job_commit_bytes=HOST_RSS_BYTES,commit_is_not_rss=True),setup)
            self.setup_calls=setup
        except BaseException as error:
            self.setup_calls=setup;self._remember('setup',error)
            if self.job is not None:
                try:self.owned_close_receipts.append(self._close_handle(self.job,'SETUP_JOB'))
                except BaseException as secondary:self._remember('setup_job_close',secondary)
            error.debug_runtime_receipt=self.receipt();raise

    def _thread(self):
        _require(self.owner_pid==os.getpid() and self.owner_thread==int(self.k.GetCurrentThreadId()),
            'Original debugger process and launch thread only')

    def _call(self,function,args,name,arguments,ledger):
        self.c.set_last_error(0)
        try:
            returned=function(*args);error=int(self.c.get_last_error())
        except BaseException as failure:
            ledger.append(dict(api=name,arguments=arguments,status='RAISED',failure_type=type(failure).__name__))
            raise
        ledger.append(dict(api=name,arguments=arguments,status='RETURNED',
            return_value=int(returned or 0),last_error=error))
        return returned,error

    def _checked(self,function,args,name,arguments,ledger):
        returned,error=self._call(function,args,name,arguments,ledger)
        if not returned:raise self.c.WinError(error)
        return returned

    def _remember(self,stage,error):
        if any(error is original for original in self.error_objects):return
        self.error_objects.append(error)
        if self.primary is None:self.primary=error
        fact=dict(stage=stage,type=type(error).__name__,message=str(error)[:1024],
            error_object_id=id(error),is_primary=error is self.primary)
        for name in ('debug_handle_close_receipt','debug_rss_receipt',
                'debug_job_commit_receipt','debug_pi_exit_receipt'):
            if hasattr(error,name):fact[name]=copy.deepcopy(getattr(error,name))
        self.errors.append(fact)

    def _stamp(self):
        value=self.c.c_int64();calls=[]
        self._checked(self.k.QueryPerformanceCounter,[self.c.byref(value)],'QueryPerformanceCounter',{},calls)
        tick=int(value.value)
        _require(tick>0 and (self.last_qpc is None or tick>=self.last_qpc),'Original event QPC nonregression')
        self.last_qpc=tick
        return dict(qpc_tick=tick,qpc_frequency_hz=self.frequency,perf_counter_ns=time.perf_counter_ns())

    def _birth_exit(self,handle,pid,calls):
        c=self.c;H=c.c_void_p
        actual=int(self._checked(self.k.GetProcessId,[H(handle)],'GetProcessId',dict(handle=handle),calls))
        _require(actual==pid,'Original held process PID')
        birth,end,kernel,user=(self.types['FILETIME']() for _ in range(4))
        self._checked(self.k.GetProcessTimes,[H(handle),c.byref(birth),c.byref(end),c.byref(kernel),c.byref(user)],
            'GetProcessTimes',dict(handle=handle),calls)
        stamp=(int(birth.high)<<32)|int(birth.low);_require(stamp>0,'Original held native process birth')
        code=c.c_uint32()
        self._checked(self.k.GetExitCodeProcess,[H(handle),c.byref(code)],'GetExitCodeProcess',dict(handle=handle),calls)
        calls[-1]['values']=dict(pid=actual,native_create_time_100ns=stamp,exit_code=int(code.value))
        return stamp,int(code.value)

    def _basic(self,handle,pid,calls):
        c=self.c;value=self.types['BASIC']();length=c.c_uint32()
        status,_=self._call(self.n.NtQueryInformationProcess,[c.c_void_p(handle),0,c.byref(value),c.sizeof(value),c.byref(length)],
            'NtQueryInformationProcess',dict(handle=handle,information_class=0,buffer_bytes=c.sizeof(value)),calls)
        facts=dict(ntstatus=int(status),return_length=int(length.value),buffer_bytes=c.sizeof(value),
            unique_process_id=int(value.pid),parent_pid=int(value.parent_pid),exit_status=int(value.exit_status),internal_api=True)
        calls[-1]['values']=copy.deepcopy(facts)
        _require(status==0 and length.value==48 and int(value.pid)==pid and 0<=int(value.parent_pid)<1<<32
            and value.exit_status==259,'Complete same-PID active internal basic information, no fallback')
        return facts

    def _commandline(self,handle,calls):
        c=self.c;required=c.c_uint32()
        status,_=self._call(self.n.NtQueryInformationProcess,[c.c_void_p(handle),60,None,0,c.byref(required)],
            'NtQueryInformationProcess',dict(handle=handle,information_class=60,buffer_bytes=0),calls)
        calls[-1]['values']=dict(ntstatus=int(status),return_length=int(required.value),internal_unstable_class=60)
        _require(status in (-1073741820,-1073741789) and 16<=required.value<=16+2*MAX_COMMANDLINE_CHARS,
            'Bounded internal command-line length query; unsupported is failure')
        buffer=c.create_string_buffer(required.value);returned=c.c_uint32()
        status,_=self._call(self.n.NtQueryInformationProcess,[c.c_void_p(handle),60,buffer,c.sizeof(buffer),c.byref(returned)],
            'NtQueryInformationProcess',dict(handle=handle,information_class=60,buffer_bytes=c.sizeof(buffer)),calls)
        facts=dict(ntstatus=int(status),return_length=int(returned.value),buffer_bytes=c.sizeof(buffer),
            internal_unstable_class=60,silent_fallback=False)
        calls[-1]['values']=facts
        _require(status==0 and 16<=returned.value<=c.sizeof(buffer),'Complete internal command-line buffer')
        value=self.types['UNICODE'].from_buffer(buffer);base=c.addressof(buffer);pointer=int(value.buffer or 0)
        size=int(value.length);maximum=int(value.maximum_length)
        facts.update(length_bytes=size,maximum_length_bytes=maximum,buffer_offset=pointer-base)
        _require(size%2==0 and 0<size<=maximum<=2*MAX_COMMANDLINE_CHARS and base+16<=pointer
            and pointer+maximum<=base+returned.value,'UTF-16 data stays wholly within the original local return buffer')
        raw=c.string_at(pointer,size);text=raw.decode('utf-16-le','strict')
        _require(len(text)<=MAX_COMMANDLINE_CHARS and '\x00' not in text,'Bounded complete decoded command line')
        facts.update(commandline=text,raw_utf16_hex=raw.hex(),status='OBSERVED_CURRENT_INTERNAL_COMMANDLINE')
        return facts

    def _rss_handle(self,handle,calls):
        c=self.c;value=self.types['MEMORY']();value.cb=c.sizeof(value)
        self._checked(self.p.GetProcessMemoryInfo,[c.c_void_p(handle),c.byref(value),c.sizeof(value)],
            'GetProcessMemoryInfo',dict(handle=handle,buffer_bytes=c.sizeof(value)),calls)
        calls[-1]['values']=dict(working_set_bytes=int(value.working_set),peak_working_set_bytes=int(value.peak_working_set))
        return int(value.working_set)

    def _snapshot(self,handle,pid,facts):
        c=self.c;calls=facts['calls']
        birth,code=self._birth_exit(handle,pid,calls);facts.update(native_create_time_100ns=birth,exit_code=code)
        _require(code==259,'Original created process still active while held at its debug event')
        image=c.create_unicode_buffer(MAX_COMMANDLINE_CHARS);size=c.c_uint32(MAX_COMMANDLINE_CHARS)
        self._checked(self.k.QueryFullProcessImageNameW,[c.c_void_p(handle),0,image,c.byref(size)],
            'QueryFullProcessImageNameW',dict(handle=handle,buffer_characters=MAX_COMMANDLINE_CHARS),calls)
        _require(0<size.value<MAX_COMMANDLINE_CHARS,'Complete original native process image')
        facts['executable']=image.value
        belongs=c.c_int32()
        self._checked(self.k.IsProcessInJob,[c.c_void_p(handle),c.c_void_p(self.job),c.byref(belongs)],
            'IsProcessInJob',dict(process_handle=handle,job_handle=self.job),calls)
        facts['in_original_job']=bool(belongs.value);_require(bool(belongs.value),'Original debug process remains in the owned Job')
        facts['basic_information']=self._basic(handle,pid,calls)
        facts['parent_pid']=facts['basic_information']['parent_pid']
        facts['rss_bytes']=self._rss_handle(handle,calls)
        facts['commandline_observation']=self._commandline(handle,calls)
        facts['commandline']=facts['commandline_observation']['commandline']
        last_birth,last_code=self._birth_exit(handle,pid,calls)
        _require(last_birth==birth and last_code==259,'Original birth/activity through the complete debug snapshot')
        facts.update(terminal_native_create_time_100ns=last_birth,terminal_exit_code=last_code,status='COMPLETE_NATIVE_CREATE_SNAPSHOT')

    def _close_handle(self,handle,role):
        c=self.c;calls=[];facts=dict(role=role,original_handle=handle,calls=calls,
            before_handle_checked=False,close_attempted=False,closed=False,after_invalid_handle=False)
        primary=None
        try:
            flags=c.c_uint32();self._checked(self.k.GetHandleInformation,[c.c_void_p(handle),c.byref(flags)],
                'GetHandleInformation.before',dict(handle=handle),calls)
            calls[-1]['values']=dict(flags=int(flags.value))
            facts['before_handle_checked']=True
        except BaseException as error:primary=error
        try:
            facts['close_attempted']=True
            self._checked(self.k.CloseHandle,[c.c_void_p(handle)],'CloseHandle',dict(handle=handle),calls)
            facts['closed']=True
        except BaseException as error:
            if primary is None:primary=error
            else:facts['secondary_close_failure']=dict(type=type(error).__name__,message=str(error)[:1024])
        try:
            flags=c.c_uint32();returned,error=self._call(self.k.GetHandleInformation,[c.c_void_p(handle),c.byref(flags)],
                'GetHandleInformation.after',dict(handle=handle),calls)
            _require(not returned and error==6,'Original explicitly closed handle is invalid with error six')
            facts['after_invalid_handle']=True
        except BaseException as error:
            if primary is None:primary=error
            else:facts['secondary_invalid_failure']=dict(type=type(error).__name__,message=str(error)[:1024])
        if primary is not None:
            facts['primary_failure']=dict(type=type(primary).__name__,message=str(primary)[:1024])
            primary.debug_handle_close_receipt=facts;raise primary
        return facts

    def launch(self,command,cwd,env):
        self._thread();_require(not self.launch_attempted and not self.closed,'One explicit debug launch')
        _require(type(command) is list and 0<len(command)<=64,'Explicit bounded command list')
        for text in command:_text(text)
        _text(cwd);_require(os.path.isabs(cwd) and os.path.isabs(command[0]),'Absolute original application and working directory')
        _require(type(env) is dict and 0<len(env)<=128,'Explicit Unicode environment dictionary')
        folded=set()
        for key,value in env.items():
            _text(key,128);_require('=' not in key,'Plain environment key')
            _require(type(value) is str and '\x00' not in value and len(value)<=MAX_COMMANDLINE_CHARS,'Bounded environment value')
            _require(key.upper() not in folded,'No case-insensitive environment aliases');folded.add(key.upper())
        _require(env.get('CUDA_VISIBLE_DEVICES')=='','CPU import diagnostic hides CUDA devices')
        import subprocess
        text=subprocess.list2cmdline(command);_require(len(text)<MAX_COMMANDLINE_CHARS,'Bounded complete CreateProcessW command line')
        environment='\x00'.join(key+'='+env[key] for key in sorted(env,key=str.upper))+'\x00\x00'
        _require(len(environment)<=1<<20,'Bounded explicit environment block')
        self.launch_attempted=True;c=self.c;pi=self.types['PI']();startup=self.types['STARTUP']();startup.cb=c.sizeof(startup)
        facts=dict(command=list(command),cwd=cwd,creation_flags=CREATION_FLAGS,debug_process=True,
            initially_suspended=True,detached_process=True,unicode_environment=True,environment_values_recorded=False,
            inherited_handles=False,calls=[],root_pid=None,root_tid=None,process_handle=None,thread_handle=None,
            job_assigned=False,resume_previous_suspend_count=None)
        self.launch_observation=facts
        try:
            command_buffer=c.create_unicode_buffer(text);environment_buffer=c.create_unicode_buffer(environment)
            self._checked(self.k.CreateProcessW,[command[0],command_buffer,None,None,False,CREATION_FLAGS,
                c.cast(environment_buffer,c.c_void_p),cwd,c.byref(startup),c.byref(pi)],'CreateProcessW',
                dict(application=command[0],commandline=text,cwd=cwd,creation_flags=CREATION_FLAGS,inherit_handles=False),facts['calls'])
            self.pi=pi;facts.update(root_pid=int(pi.pid),root_tid=int(pi.tid),process_handle=int(pi.process),thread_handle=int(pi.thread))
            self._checked(self.k.AssignProcessToJobObject,[c.c_void_p(self.job),c.c_void_p(pi.process)],
                'AssignProcessToJobObject',dict(job_handle=self.job,process_handle=int(pi.process)),facts['calls'])
            facts['job_assigned']=True
            birth,code=self._birth_exit(int(pi.process),int(pi.pid),facts['calls'])
            _require(code==259,'Original suspended root is active');facts['native_create_time_100ns']=birth
            returned,error=self._call(self.k.ResumeThread,[c.c_void_p(pi.thread)],'ResumeThread',dict(handle=int(pi.thread)),facts['calls'])
            facts['resume_previous_suspend_count']=int(returned)
            _require(returned==1,'Original thread resumes from exactly one CREATE_SUSPENDED count')
            facts['timing']=self._stamp()
            return copy.deepcopy(facts)
        except BaseException as error:
            self._remember('launch',error);error.debug_runtime_receipt=self.receipt();raise

    def next_event(self,timeout_ms=10):
        self._thread();_int(timeout_ms,0,10)
        _require(self.launch_attempted and not self.closed and self.pending is None,'One event must be continued before the next wait')
        limit=MAX_EVENTS if self.cleanup_started else MAX_NORMAL_EVENTS
        _require(self.event_count<limit,'Bounded debug event budget with a reserved cleanup drain')
        raw=self.types['EVENT']();calls=[]
        returned,error=self._call(self.k.WaitForDebugEvent,[self.c.byref(raw),timeout_ms],
            'WaitForDebugEvent',dict(timeout_ms=timeout_ms),calls)
        if not returned:
            if error in WAIT_TIMEOUT_ERRORS:self.wait_timeouts+=1;return None
            failure=self.c.WinError(error);self._remember('wait_debug_event',failure);raise failure
        self.pending=raw;self.event_count+=1
        event=dict(sequence=self.event_count,code=int(raw.code),pid=int(raw.pid),tid=int(raw.tid),
            type=EVENT_NAMES.get(int(raw.code),'UNKNOWN'),timing=None,capture_status='PENDING',
            continue_attempts=0,continued=False,continue_status=DBG_CONTINUE,observation_only=True,actual_authority=False)
        self.pending_record=event;self.events.append(event)
        if raw.code==1:
            code=int(raw.u.exception.record.code);first=int(raw.u.exception.first_chance)
            initial=code==BREAKPOINT and first==1 and event['pid'] not in self.breakpoints
            if initial:self.breakpoints.add(event['pid'])
            event['exception']=dict(code=code,first_chance=first,initial_breakpoint=initial,
                address=int(raw.u.exception.record.address or 0),parameter_count=int(raw.u.exception.record.parameter_count))
            # Select the continuation policy before any fallible snapshot/QPC
            # operation so a failed capture cannot swallow another exception.
            event['continue_status']=DBG_CONTINUE if initial else DBG_EXCEPTION_NOT_HANDLED
        try:
            event['timing']=self._stamp();_int(event['pid'],1);_int(event['tid'],1)
            _require(event['code'] in EVENT_NAMES,'Known exact DEBUG_EVENT code')
            if raw.code==3:
                creation=dict(pid=event['pid'],tid=event['tid'],sequence=self.event_count,timing=event['timing'],
                    os_debug_process_handle=int(raw.u.create_process.process or 0),
                    os_debug_thread_handle=int(raw.u.create_process.thread or 0),owned_query_handle=None,
                    owned_query_access=OWNED_QUERY_ACCESS,os_debug_handles_owned_by_library=False,
                    status='PARTIAL_NATIVE_CREATE_SNAPSHOT',calls=[])
                event['identity']=creation
                _require(len(self.create_events)<MAX_PROCESSES and event['pid'] not in self.live,'Bounded distinct live created processes')
                # A new accepted CREATE is a new original process generation.
                # EXIT/Continue removed its predecessor from live before PID
                # reuse can be accepted; breakpoint state never crosses births.
                self.breakpoints.discard(event['pid'])
                self.create_events.append(creation)
                duplicate=self.c.c_void_p();current=self.k.GetCurrentProcess()
                self._checked(self.k.DuplicateHandle,[current,raw.u.create_process.process,current,self.c.byref(duplicate),
                    OWNED_QUERY_ACCESS,False,0],'DuplicateHandle',dict(source_debug_handle=creation['os_debug_process_handle'],
                        desired_access=OWNED_QUERY_ACCESS,inherited=False,options=0),creation['calls'])
                _require(duplicate.value and duplicate.value!=creation['os_debug_process_handle'],'Separate original owned query duplicate')
                creation['owned_query_handle']=int(duplicate.value)
                self.live[event['pid']]=dict(handle=int(duplicate.value),creation=creation,exit_seen=False)
                self._snapshot(int(duplicate.value),event['pid'],creation)
                self.peak_rss=max(self.peak_rss,creation['rss_bytes'])
            elif raw.code==5:
                exited=dict(pid=event['pid'],tid=event['tid'],sequence=self.event_count,timing=event['timing'],
                    exit_code=int(raw.u.exit_process.code),native_exit_code=None,native_create_time_100ns=None,
                    owned_query_handle=None,calls=[],status='PARTIAL_NATIVE_EXIT_SNAPSHOT')
                event['exit_observation']=exited;self.exit_events.append(exited)
                _require(event['pid'] in self.live,'EXIT must join an original saved CREATE and owned query duplicate')
                live=self.live[event['pid']];live['exit_seen']=True;handle=live['handle'];exited['owned_query_handle']=handle
                birth,code=self._birth_exit(handle,event['pid'],exited['calls'])
                exited.update(native_exit_code=code,native_create_time_100ns=birth)
                expected=live['creation'].get('native_create_time_100ns')
                _require(expected is not None and birth==expected and code==exited['exit_code'],
                    'Original child birth and exit code join the saved CREATE before Continue')
                exited['status']='COMPLETE_NATIVE_EXIT_SNAPSHOT'
            elif raw.code==6:self.load_dll_count+=1
            elif raw.code==1:
                _require(event['exception']['parameter_count']<=15,'Bounded original exception information count')
            elif raw.code==9:
                event['rip']=dict(error=int(raw.u.rip.error),kind=int(raw.u.rip.kind))
                raise DebugObservationError('RIP debugging error is not a successful import')
            event['capture_status']='RETURNED'
            self._event_file_close(raw,event)
            return copy.deepcopy(event)
        except BaseException as failure:
            event['capture_status']='PARTIAL_CAPTURE_FAILURE';event['capture_failure']=dict(type=type(failure).__name__,message=str(failure)[:1024])
            self._remember('capture_debug_event',failure)
            try:self._event_file_close(raw,event)
            except BaseException as secondary:self._remember('capture_event_file_close',secondary)
            try:self.continue_event()
            except BaseException as secondary:self._remember('capture_event_continue',secondary)
            failure.debug_event_receipt=copy.deepcopy(event);failure.debug_runtime_receipt=self.receipt();raise

    def _event_file_close(self,raw,event):
        if event.get('image_file_close_attempted'):return
        handle=raw.u.create_process.file if raw.code==3 else raw.u.load_dll.file if raw.code==6 else None
        if not handle:return
        event['image_file_close_attempted']=True
        try:facts=self._close_handle(int(handle),'CREATE_IMAGE_FILE' if raw.code==3 else 'LOAD_DLL_IMAGE_FILE')
        except BaseException as error:
            facts=getattr(error,'debug_handle_close_receipt',None)
            event['image_file_close']=facts;self.file_close_receipts.append(facts);raise
        event['image_file_close']=facts;self.file_close_receipts.append(facts)

    def continue_event(self):
        self._thread();_require(self.pending is not None,'Original pending debug event only')
        event=self.pending_record;_require(event['continue_attempts']==0,'Each original debug event has one Continue attempt')
        event['continue_attempts']=1;calls=[]
        try:
            self._checked(self.k.ContinueDebugEvent,[event['pid'],event['tid'],event['continue_status']],
                'ContinueDebugEvent',dict(pid=event['pid'],tid=event['tid'],status=event['continue_status']),calls)
            event['continued']=True;event['continue_calls']=calls
            self.pending=None;self.pending_record=None
            if event['code']==5 and event['pid'] in self.live:
                live=self.live[event['pid']];handle=live['handle']
                # The event hProcess/hThread are closed by the OS contract, not
                # by this code. Only our separate original duplicate is closed.
                try:facts=self._close_handle(handle,'OWNED_QUERY_AFTER_EXIT_CONTINUE')
                except BaseException as error:
                    facts=getattr(error,'debug_handle_close_receipt',None)
                    self.duplicate_close_receipts.append(facts);live['duplicate_close_attempted']=True;raise
                self.duplicate_close_receipts.append(facts);del self.live[event['pid']]
                event['owned_query_close']=facts;event['os_debug_handle_close_source']='DOCUMENTED_EXIT_CONTINUE_CONTRACT'
            return copy.deepcopy(event)
        except BaseException as error:
            event['continue_calls']=calls;self._remember('continue_debug_event',error)
            error.debug_event_receipt=copy.deepcopy(event);error.debug_runtime_receipt=self.receipt();raise

    def _members(self):
        c=self.c;raw=c.create_string_buffer(8+c.sizeof(c.c_size_t)*64);calls=[]
        self._checked(self.k.QueryInformationJobObject,[c.c_void_p(self.job),3,raw,c.sizeof(raw),None],
            'QueryInformationJobObject',dict(handle=self.job,information_class=3,buffer_bytes=c.sizeof(raw)),calls)
        assigned,count=c.c_uint32.from_buffer(raw,0).value,c.c_uint32.from_buffer(raw,4).value
        _require(assigned==count and count<=64,'Complete bounded original Job member query')
        members=sorted(int(pid) for pid in (c.c_size_t*count).from_buffer(raw,8))
        _require(all(0<pid<1<<32 for pid in members) and len(set(members))==len(members),'Exact original member PID list')
        return members

    def members(self):
        self._thread();_require(not self.closed and self.job is not None,'Original live Job only')
        values=self._members();_require(len(values)<=MAX_PROCESSES,'Original process count bound')
        return values

    def commit(self):
        """Documented class9 limits/peaks only; current commit stays unobserved."""
        self._thread();_require(not self.closed and self.job is not None,'Original live Job only')
        if self.job_commit_failure is not None:raise self.job_commit_failure
        self.job_commit_observation_attempts+=1
        facts=dict(information_class=JOB_COMMIT_INFORMATION_CLASS,
            original_job_handle=self.job,buffer_bytes=self.c.sizeof(self.types['EXTENDED']),
            observation_attempt=self.job_commit_observation_attempts,kernel_query_attempted=False,
            current_job_commit_bytes=None,current_job_commit_status='UNOBSERVED_BY_CLASS9',
            peak_job_commit_bytes=None,peak_process_commit_bytes=None,
            kernel_limit_bytes=None,kernel_limit_flags=None,return_length=None,
            before_timing=None,after_timing=None,calls=[],status='UNOBSERVED',
            observation_only=True,actual_authority=False,limit_hit_cause_proven=False)
        self.last_job_commit_observation=facts
        try:
            facts['before_timing']=self._stamp()
            value=self.types['EXTENDED']();length=self.c.c_uint32()
            facts['kernel_query_attempted']=True;self.job_commit_query_attempts+=1
            returned,error=self._call(self.k.QueryInformationJobObject,
                [self.c.c_void_p(self.job),JOB_COMMIT_INFORMATION_CLASS,
                    self.c.byref(value),self.c.sizeof(value),self.c.byref(length)],
                'QueryInformationJobObject',dict(handle=self.job,
                    information_class=JOB_COMMIT_INFORMATION_CLASS,buffer_bytes=self.c.sizeof(value)),
                facts['calls'])
            facts['return_length']=int(length.value)
            if not returned:raise self.c.WinError(error)
            _require(length.value==self.c.sizeof(value)==144,
                'Complete documented original Job extended-limit information')
            facts.update(kernel_limit_flags=int(value.basic.flags),kernel_limit_bytes=int(value.job_memory),
                peak_job_commit_bytes=int(value.peak_job_memory),
                peak_process_commit_bytes=int(value.peak_process_memory))
            facts['calls'][-1]['values']=dict(return_length=facts['return_length'],
                kernel_limit_flags=facts['kernel_limit_flags'],kernel_limit_bytes=facts['kernel_limit_bytes'],
                peak_job_commit_bytes=facts['peak_job_commit_bytes'],
                peak_process_commit_bytes=facts['peak_process_commit_bytes'])
            _require(facts['kernel_limit_flags'] & 0x2200==0x2200
                and facts['kernel_limit_bytes']==HOST_RSS_BYTES,
                'Original kill-on-close and one-GiB Job commit limit remain installed')
            facts['after_timing']=self._stamp()
            facts['status']='COMPLETE_DOCUMENTED_PEAK_COMMIT_OBSERVATION'
            return copy.deepcopy(facts)
        except BaseException as error:
            facts['status']='PARTIAL_FAILURE'
            facts['failure']=dict(type=type(error).__name__,message=str(error)[:1024])
            self.job_commit_failure=error
            error.debug_job_commit_receipt=copy.deepcopy(facts)
            self._remember('original_job_commit_observation',error)
            raise

    def rss(self):
        self._thread();members=self.members();rows=[];total=0;parent_rss=None;primary=None;unobserved=[]
        self.rss_observations+=1
        for pid in [*members,self.owner_pid]:
            handle=None;row=dict(pid=pid,role='DEBUGGER_PARENT' if pid==self.owner_pid else 'TARGET_JOB_MEMBER',
                calls=[],rss_bytes=None,status='UNOBSERVED',owned_query_close=None);rows.append(row)
            try:
                handle=int(self._checked(self.k.OpenProcess,[OWNED_QUERY_ACCESS,False,pid],
                    'OpenProcess',dict(pid=pid,access=OWNED_QUERY_ACCESS,inherited=False),row['calls']))
                birth,code=self._birth_exit(handle,pid,row['calls']);row.update(native_create_time_100ns=birth,exit_code=code)
                if pid!=self.owner_pid:
                    belongs=self.c.c_int32()
                    self._checked(self.k.IsProcessInJob,[self.c.c_void_p(handle),self.c.c_void_p(self.job),self.c.byref(belongs)],
                        'IsProcessInJob',dict(process_handle=handle,job_handle=self.job),row['calls'])
                    _require(bool(belongs.value),'Current held RSS process is an original owned Job member')
                    saved=[creation for creation in self.create_events
                        if creation['pid']==pid and creation.get('native_create_time_100ns')==birth]
                    _require(len(saved)<=1,'One saved CREATE per original native process birth')
                    if pid in self.live:
                        _require(birth==self.live[pid]['creation'].get('native_create_time_100ns'),
                            'RSS query joins the saved original debug child birth')
                    if saved:
                        row['create_event_join']='ORIGINAL_SAVED_CREATE'
                        row['create_event_sequence']=saved[0]['sequence']
                    else:
                        # A child may enter the Job between Continue and the next
                        # CREATE event. This is a current native Job observation;
                        # it cannot replace the later mandatory CREATE/EXIT join.
                        row['create_event_join']='CREATE_EVENT_NOT_YET_OBSERVED'
                else:_require(code==259,'Original debugger parent remains active')
                row['native_state_before']='ACTIVE' if code==259 else 'EXITING'
                try:value=self._rss_handle(handle,row['calls'])
                except OSError as memory_error:
                    terminal_birth,terminal_code=self._birth_exit(handle,pid,row['calls'])
                    _require(terminal_birth==birth,'Original held RSS query birth cannot change through an exit race')
                    native_error=getattr(memory_error,'winerror',None)
                    if pid!=self.owner_pid and native_error in (5,87) and terminal_code!=259:
                        row.update(status='UNOBSERVED_EXITED',terminal_exit_code=terminal_code,
                            terminal_native_create_time_100ns=terminal_birth,rss_query_failure=dict(
                                type=type(memory_error).__name__,winerror=native_error,message=str(memory_error)[:1024]))
                        unobserved.append(pid)
                    else:raise
                else:
                    row['rss_bytes']=value
                    terminal_birth,terminal_code=self._birth_exit(handle,pid,row['calls'])
                    _require(terminal_birth==birth,'Current RSS handle remains the same original native process')
                    _require(pid!=self.owner_pid or terminal_code==259,'Debugger parent stays active through its RSS observation')
                    row.update(status='OBSERVED_ACTIVE' if terminal_code==259 else 'OBSERVED_EXITING',
                        terminal_exit_code=terminal_code,terminal_native_create_time_100ns=terminal_birth)
                    if pid==self.owner_pid:parent_rss=value
                    else:total+=value
            except BaseException as error:
                # A query may lose a short-lived Job member before OpenProcess.
                # Only native error 87 plus a fresh absent membership permits a
                # saved unknown row; no PID/birth/query success is invented.
                gone=False
                if handle is None and pid!=self.owner_pid and getattr(error,'winerror',None)==87:
                    try:
                        current_members=self._members();row['members_after_open_failure']=current_members
                        gone=pid not in current_members
                    except BaseException as membership_error:
                        self._remember('job_rss_open_failure_members',membership_error)
                        if primary is None:primary=membership_error
                if gone:
                    row.update(status='GONE_BEFORE_OPEN',native_create_time_100ns=None,
                        native_state_before='UNOBSERVED',open_failure=dict(type=type(error).__name__,
                            winerror=87,message=str(error)[:1024]))
                    unobserved.append(pid)
                else:
                    self._remember('job_rss_query',error);row['failure']=dict(type=type(error).__name__,message=str(error)[:1024])
                    if primary is None:primary=error
            finally:
                if handle is not None:
                    self.rss_owned_close_attempts+=1
                    try:
                        row['owned_query_close']=self._close_handle(handle,'RSS_TEMPORARY_QUERY')
                        self.rss_owned_closes_verified+=1
                    except BaseException as error:
                        row['owned_query_close']=getattr(error,'debug_handle_close_receipt',None)
                        self._remember('job_rss_query_close',error)
                        if primary is None:primary=error
        facts=dict(member_ids=members,processes=rows,total_rss_bytes=total if primary is None else None,
            parent_rss_bytes=parent_rss if primary is None else None,
            successful_partial_sum_bytes=total,total_rss_complete=primary is None and not unobserved,
            unobserved_exited_member_ids=unobserved,upper_bound_proven=False,atomic_snapshot=False,
            status='PARTIAL_FAILURE' if primary is not None else 'LIVE_RSS_WITH_EXIT_RACES' if unobserved
                or any(row.get('terminal_exit_code')!=259 for row in rows) else 'COMPLETE_CURRENT_MEMBER_OBSERVATIONS',
            actual_authority=False)
        self.last_rss_observation=copy.deepcopy(facts)
        if primary is not None:primary.debug_rss_receipt=facts;raise primary
        self.peak_rss=max(self.peak_rss,total)
        if total>HOST_RSS_BYTES:
            failure=DebugObservationError('Observed original Job tree RSS sum exceeds the one-GiB diagnostic bound')
            failure.debug_rss_receipt=facts;self._remember('job_rss_observed_sum',failure);raise failure
        return facts

    def complete(self):
        """Pure saved-event completion, not an import-success or native authority."""
        if self.pi is None or self.pending is not None:return False
        root=int(self.pi.pid)
        creates=[(row['pid'],row.get('native_create_time_100ns')) for row in self.create_events]
        exits=[(row['pid'],row.get('native_create_time_100ns')) for row in self.exit_events]
        return bool(creates) and root in {row['pid'] for row in self.exit_events} and sorted(creates)==sorted(exits)

    def terminate(self,exit_code=2):
        self._thread();_int(exit_code,0,(1<<32)-1)
        _require(self.job is not None and not self.closed,'Original owned Job only')
        if self.termination is not None:
            _require(self.termination.get('returned') is True,'Failed original termination cannot retry')
            return copy.deepcopy(self.termination)
        facts=dict(attempts=1,original_job_handle=self.job,exit_code=exit_code,returned=False,
            before_members=None,before_timing=None,after_timing=None,calls=[])
        self.termination=facts
        primary=None
        for key,operation in (('before_members',self._members),('before_timing',self._stamp)):
            try:facts[key]=operation()
            except BaseException as error:
                self._remember('terminate_observation_'+key,error)
                if primary is None:primary=error
        try:
            self._checked(self.k.TerminateJobObject,[self.c.c_void_p(self.job),exit_code],
                'TerminateJobObject',dict(handle=self.job,exit_code=exit_code),facts['calls'])
            facts['returned']=True
        except BaseException as error:
            self._remember('terminate_original_job',error)
            if primary is None:primary=error
        try:facts['after_timing']=self._stamp()
        except BaseException as error:
            self._remember('terminate_observation_after_timing',error)
            if primary is None:primary=error
        if primary is not None:primary.debug_runtime_receipt=self.receipt();raise primary
        return copy.deepcopy(facts)

    def _observe_pi_exit_until(self,deadline,facts):
        """Continue first, then wait only within the original cleanup horizon."""
        _require(type(deadline) in (int,float) and 0<deadline<float('inf')
            and type(facts) is dict and facts.get('shared_deadline_seconds')==deadline,
            'Exact original finite shared cleanup deadline')
        _require(self.pi is not None,'Original held PI process only')
        if getattr(self,'pi_exit_failure',None) is not None:raise self.pi_exit_failure
        observation=facts.get('pi_process_exit')
        if observation is None:
            observation=dict(pid=int(self.pi.pid),original_handle=int(self.pi.process),
                native_create_time_100ns=None,exit_code=None,signaled=False,
                wait_attempts=0,wait_timeouts=0,wait_slice_ms=PI_WAIT_SLICE_MS,
                shared_deadline_seconds=deadline,calls=[],wait_observations=[],status='UNOBSERVED')
            facts['pi_process_exit']=observation
        if observation.get('signaled') is True:return copy.deepcopy(observation)
        try:
            _require(self.pending is None,'Original pending debug event is continued before PI wait')
            while len(observation['wait_observations'])<MAX_PI_WAIT_SAMPLES:
                remaining=deadline-time.perf_counter()
                if remaining<=0:break
                row=dict(sample=len(observation['wait_observations'])+1,
                    remaining_before_seconds=remaining,before_native_create_time_100ns=None,
                    before_exit_code=None,remaining_at_wait_seconds=None,timeout_ms=None,
                    wait_return=None,wait_last_error=None,after_native_create_time_100ns=None,
                    after_exit_code=None,calls=[],status='PARTIAL')
                observation['wait_observations'].append(row)
                try:
                    birth,code=self._birth_exit(int(self.pi.process),int(self.pi.pid),row['calls'])
                    row.update(before_native_create_time_100ns=birth,before_exit_code=code)
                    observation.update(native_create_time_100ns=birth,exit_code=code)
                    _require(birth==self.launch_observation.get('native_create_time_100ns'),
                        'Original PI birth remains bound before each wait')
                    remaining=deadline-time.perf_counter();row['remaining_at_wait_seconds']=remaining
                    if remaining<=0:
                        row['status']='HORIZON_EXHAUSTED_BEFORE_WAIT';break
                    timeout=min(PI_WAIT_SLICE_MS,int(remaining*1000));row['timeout_ms']=timeout
                    observation['wait_attempts']+=1
                    waited,error=self._call(self.k.WaitForSingleObject,
                        [self.c.c_void_p(int(self.pi.process)),timeout],'WaitForSingleObject',
                        dict(handle=int(self.pi.process),timeout_ms=timeout),row['calls'])
                    row.update(wait_return=int(waited),wait_last_error=error)
                    if waited==0xffffffff:raise self.c.WinError(error)
                    _require(waited in (0,258),'Original PI wait returns object, timeout, or checked failure')
                    if waited==258:
                        row['status']='WAIT_TIMEOUT';observation['wait_timeouts']+=1
                    else:
                        birth_after,code_after=self._birth_exit(int(self.pi.process),int(self.pi.pid),row['calls'])
                        row.update(after_native_create_time_100ns=birth_after,after_exit_code=code_after)
                        _require(birth_after==birth and code_after!=259,
                            'Same original signaled PI process has terminal native exit')
                        observation.update(native_create_time_100ns=birth_after,exit_code=code_after,signaled=True)
                        row['status']='SIGNALED_WITH_TERMINAL_NATIVE_EXIT'
                finally:
                    observation['calls'].extend(row['calls'])
                if observation['signaled']:
                    _require(time.perf_counter()<=deadline,'PI terminal observation remains within shared cleanup')
                    observation['status']='COMPLETE_PID_BIRTH_EXIT_AND_SIGNALED'
                    return copy.deepcopy(observation)
                if timeout==0:break
            raise DebugObservationError('Original PI not observed signaled within remaining shared cleanup')
        except BaseException as error:
            observation['status']='PARTIAL_FAILURE'
            observation['failure']=dict(type=type(error).__name__,message=str(error)[:1024])
            self.pi_exit_failure=error
            error.debug_pi_exit_receipt=copy.deepcopy(observation)
            raise

    def cleanup(self):
        self._thread();_require(not self.cleanup_started,'One original shared two-second cleanup')
        self.cleanup_started=True;start=time.perf_counter();deadline=start+CLEANUP_SECONDS
        facts=dict(shared_start_seconds=start,shared_deadline_seconds=deadline,cleanup_seconds=CLEANUP_SECONDS,
            debug_events_drained=0,job_empty=False,final_member_ids=None,pi_process_exit=None,
            owned_query_close_receipts=[],pi_close_receipts=[],job_close=None,deadline_observed=False,
            all_owned_handles_closed=False,unassigned_root_termination=None,
            job_commit_observation=None,job_commit_query_skipped_after_failure=False)
        self.cleanup_observation=facts
        def attempt(stage,operation):
            try:return operation()
            except BaseException as error:self._remember(stage,error);return None
        def checked_close(handle,role,collection):
            try:closed=self._close_handle(handle,role)
            except BaseException as error:
                collection.append(getattr(error,'debug_handle_close_receipt',None));raise
            collection.append(closed);return closed
        if self.pi is not None and not self.launch_observation['job_assigned']:
            calls=[]
            def terminate_unassigned():
                self._checked(self.k.TerminateProcess,[self.pi.process,2],'TerminateProcess',
                    dict(handle=int(self.pi.process),exit_code=2,original_unassigned_suspended_root=True),calls)
                return dict(calls=calls,returned=True)
            facts['unassigned_root_termination']=attempt('cleanup_original_unassigned_root',terminate_unassigned)
        if self.pending is not None and self.pending_record['continue_attempts']==0:
            attempt('cleanup_initial_pending_continue',self.continue_event)
        if self.job is not None:
            initial=attempt('cleanup_initial_members',self._members)
            # Complete saved EXIT/Continue pairs can precede Job member removal.
            # Await that original terminal transition; a timeout0 is not proof
            # of failure and is not grounds to overwrite a saved native exit.
            if initial is None or (initial and not self.complete()):
                attempt('cleanup_terminate',self.terminate)
            while time.perf_counter()<deadline and self.event_count<MAX_EVENTS:
                if self.pending is not None:
                    if self.pending_record['continue_attempts']!=0:break
                    attempt('cleanup_pending_continue',self.continue_event)
                    if self.pending is not None:break
                members=attempt('cleanup_members',self._members)
                if members==[] and (self.pi is None or self.complete()):
                    facts['job_empty']=True;facts['final_member_ids']=[];break
                if self.pi is not None and self.complete():
                    terminal=attempt('cleanup_original_pi_exit',
                        lambda:self._observe_pi_exit_until(deadline,facts))
                    if terminal is None:break
                previous=self.event_count
                remaining=deadline-time.perf_counter()
                if remaining<=0:break
                timeout=min(10,int(remaining*1000))
                attempt('cleanup_debug_wait',lambda:self.next_event(timeout_ms=timeout))
                if self.pending is not None and self.pending_record['continue_attempts']==0:
                    attempt('cleanup_event_continue',self.continue_event)
                facts['debug_events_drained']+=self.event_count-previous
            final=attempt('cleanup_final_members',self._members)
            facts['final_member_ids']=final;facts['job_empty']=final==[]
            if not facts['job_empty']:self._remember('cleanup_job_empty',DebugObservationError('Original Job not observed empty within shared cleanup'))
        if self.pi is not None:
            attempt('cleanup_original_pi_exit',lambda:self._observe_pi_exit_until(deadline,facts))
        for pid,live in list(self.live.items()):
            if live.get('duplicate_close_attempted'):continue
            live['duplicate_close_attempted']=True
            def close_query(handle=live['handle']):return checked_close(handle,'CLEANUP_OWNED_QUERY',self.duplicate_close_receipts)
            closed=attempt('cleanup_owned_query',close_query)
            if closed is not None:facts['owned_query_close_receipts'].append(closed)
        if self.pi is not None:
            for role,handle in (('PI_THREAD',int(self.pi.thread)),('PI_PROCESS',int(self.pi.process))):
                closed=attempt('cleanup_'+role.lower(),lambda handle=handle,role=role:checked_close(handle,role,self.owned_close_receipts))
                if closed is not None:facts['pi_close_receipts'].append(closed)
        if self.job is not None:
            if self.job_commit_failure is None:
                facts['job_commit_observation']=attempt('cleanup_original_job_commit',self.commit)
                if facts['job_commit_observation'] is None:
                    facts['job_commit_observation']=copy.deepcopy(self.last_job_commit_observation)
            else:
                facts['job_commit_query_skipped_after_failure']=True
                facts['job_commit_observation']=copy.deepcopy(self.last_job_commit_observation)
            closed=attempt('cleanup_job_close',lambda:checked_close(self.job,'ORIGINAL_JOB',self.owned_close_receipts))
            facts['job_close']=closed
        all_close_receipts=[*self.file_close_receipts,*self.duplicate_close_receipts,*self.owned_close_receipts]
        facts['all_owned_handles_closed']=bool(self.job is not None and facts['job_close'] is not None
            and len(facts['pi_close_receipts'])==(2 if self.pi is not None else 0)
            and all(row is not None and row['before_handle_checked'] is True and row['closed'] is True
                and row['after_invalid_handle'] is True and not row.get('primary_failure') for row in all_close_receipts)
            and self.rss_owned_close_attempts==self.rss_owned_closes_verified)
        facts['finished_seconds']=time.perf_counter();facts['deadline_observed']=facts['finished_seconds']<=deadline
        if not facts['deadline_observed']:self._remember('cleanup_deadline',DebugObservationError('Shared two-second cleanup observations exceeded the original horizon'))
        if self.pending is not None:self._remember('cleanup_uncontinued_event',DebugObservationError('Original pending debug event was not continued'))
        self.closed=True;facts['errors']=copy.deepcopy(self.errors)
        return copy.deepcopy(facts)

    def receipt(self):
        return copy.deepcopy(dict(schema=SCHEMA,owner_pid=self.owner_pid,owner_thread=self.owner_thread,
            launch=self.launch_observation,setup_calls=getattr(self,'setup_calls',[]),job_handle=self.job,
            job_limit_policy=dict(kill_on_close=True,job_commit_bytes=HOST_RSS_BYTES,commit_is_not_rss=True),
            event_count=self.event_count,wait_timeouts=self.wait_timeouts,events=self.events,
            process_creations=self.create_events,process_exits=self.exit_events,load_dll_count=self.load_dll_count,
            image_file_close_receipts=self.file_close_receipts,owned_query_close_receipts=self.duplicate_close_receipts,
            other_owned_close_receipts=self.owned_close_receipts,pending_event=self.pending_record,
            termination=self.termination,cleanup=self.cleanup_observation,closed=self.closed,errors=self.errors,
            peak_observed_tree_rss_bytes=self.peak_rss,commandline_internal_api_unstable=True,
            rss_observations=self.rss_observations,rss_owned_close_attempts=self.rss_owned_close_attempts,
            rss_owned_closes_verified=self.rss_owned_closes_verified,
            last_rss_observation=self.last_rss_observation,
            last_job_commit_observation=self.last_job_commit_observation,
            job_commit_observation_attempts=self.job_commit_observation_attempts,
            job_commit_query_attempts=self.job_commit_query_attempts,
            observation_only=True,actual_authority=False,scientific_completion=False,model_calls=0,gpu_calls=0,
            microsoft_references=MICROSOFT_REFERENCES))
