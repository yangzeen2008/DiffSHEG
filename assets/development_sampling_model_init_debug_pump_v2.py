"""E209 event pump borrowing the original model-init Job and Popen.

Import/describe perform no native work. Explicit prepare/launch run on the
original parent OS thread. Native CREATE is checked while the debuggee remains
paused, before Continue. This component supplies facts, never model authority.
Cleanup retains the first failure and never closes the borrowed Job/Popen.
"""
import copy
import math
import os
import time

SCHEMA = 'development_sampling_model_init_debug_pump_v2'
DEBUG_CREATION_FLAGS = 1 | 4 | 8
MAX_EVENTS = 10000
MAX_NORMAL_EVENTS = 9000
MAX_CLEANUP_EVENTS = 1000
MAX_ROLES = 3
MAX_COMMANDLINE_CHARS = 32768
MAX_MEMBER_QUERIES = 64000
MAX_MEMBER_SAVED_SAMPLES = 64
MAX_CLEANUP_MEMBER_QUERIES = 4096
HOST_RSS_BYTES = 4 << 30
OWNED_QUERY_ACCESS = 0x410
DBG_CONTINUE = 0x10002
DBG_EXCEPTION_NOT_HANDLED = 0x80010001
BREAKPOINT = 0x80000003
WAIT_TIMEOUT_ERRORS = (121, 258)
MAX_HELD_EXIT_WAIT_CALLS = 256
MAX_HELD_EXIT_WAIT_SLICE_MS = 10
EVENT_NAMES = {1:'EXCEPTION', 2:'CREATE_THREAD', 3:'CREATE_PROCESS',
               4:'EXIT_THREAD', 5:'EXIT_PROCESS', 6:'LOAD_DLL',
               7:'UNLOAD_DLL', 8:'OUTPUT_DEBUG_STRING', 9:'RIP'}
_FACTORY = object()


class DebugPumpError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise DebugPumpError(message)


def _integer(value, minimum=0, maximum=(1 << 63)-1):
    _require(type(value) is int and minimum <= value <= maximum,
             'Exact bounded integer, never bool')
    return value


def _text(value):
    _require(type(value) is str and 0 < len(value) < MAX_COMMANDLINE_CHARS
             and '\x00' not in value, 'Complete bounded nonempty Unicode text')
    return value


def describe():
    return dict(schema=SCHEMA, default_io=0, native_calls=0, process_launches=0,
        jobs_created=0, borrowed_original_job=True, borrowed_original_popen=True,
        borrowed_job_closed=False, borrowed_popen_closed=False,
        debugger_thread='ORIGINAL_PARENT_CREATING_OS_THREAD',
        creation_flags=DEBUG_CREATION_FLAGS, original_runtime_flags_changed=False,
        original_diagnostic_seconds=240, host_rss_bytes=HOST_RSS_BYTES,
        cleanup_seconds=2, maximum_events=MAX_EVENTS,
        maximum_normal_events=MAX_NORMAL_EVENTS,
        maximum_cleanup_events=MAX_CLEANUP_EVENTS, maximum_roles=MAX_ROLES,
        maximum_member_queries=MAX_MEMBER_QUERIES,
        maximum_cleanup_member_queries=MAX_CLEANUP_MEMBER_QUERIES,
        maximum_saved_member_samples=MAX_MEMBER_SAVED_SAMPLES,
        wait_timeout_ms=0, normal_held_exit_timeout_ms=0,
        cleanup_held_exit_wait_slice_ms=MAX_HELD_EXIT_WAIT_SLICE_MS,
        maximum_held_exit_wait_calls=MAX_HELD_EXIT_WAIT_CALLS,
        held_exit_wait_horizon='ORIGINAL_STOP_PLUS_TWO_SECONDS_AND_CALLER_MONOTONIC_MINIMUM',
        failed_held_exit_attempts_retained=True, native_internal_commandline_api_unstable=True,
        silent_fallback=False, actual_authority=False, execution_authorized=False,
        model_authority=False, reference_authority=False,
        scientific_completion=False, custody_or_capability_issued=False)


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


class BorrowedModelInitDebugPump:
    """A live native observer; constructing it requires the concrete producer."""
    def __init__(self, native_job, descriptor, original_deadline_tick,
                 root_executable, root_commandline, system_directory, *, _key=None):
        _require(_key is _FACTORY and type(self) is BorrowedModelInitDebugPump,
                 'Explicit concrete prepare only, never JSON construction')
        _require(os.name == 'nt', 'Explicit Windows x64 event observer only')
        from assets import development_sampling_native_custody_v3 as native
        from assets import development_sampling_qpc_contract_v1 as qpc
        from assets import development_sampling_native_process_roles_v2 as roles
        import ctypes as c
        self.native = native; self.qpc = qpc; self.roles_module = roles
        record = native._job(native_job)
        descriptor = copy.deepcopy(qpc.validate_descriptor(descriptor))
        _integer(original_deadline_tick, descriptor['owner_start_tick'])
        _require(descriptor == record['descriptor'] and descriptor['owner_pid'] == os.getpid()
            and descriptor['wall_seconds'] == 900 and record['process'] is None
            and not record['attached'] and original_deadline_tick <= descriptor['owner_deadline_tick']
            and original_deadline_tick <= descriptor['owner_start_tick']+240*descriptor['frequency_hz'],
            'Exact registered original owner Job, unchanged inclusive initialization deadline')
        for value in (root_executable, root_commandline, system_directory): _text(value)
        _require(os.path.isabs(root_executable) and os.path.isabs(system_directory),
                 'Absolute original executable and declared System32 directory')
        _require(c.sizeof(c.c_void_p) == 8 and c.sizeof(c.c_wchar) == 2,
                 'Native Windows x64 UTF16 ABI')
        self.c = c; self.types = _types(c)
        self.k = c.WinDLL('kernel32.dll', use_last_error=True)
        self.n = c.WinDLL('ntdll.dll', use_last_error=True)
        self.p = c.WinDLL('psapi.dll', use_last_error=True)
        D,H,V,B = c.c_uint32,c.c_void_p,c.c_void_p,c.c_int32
        signatures = {
            'GetCurrentThreadId':([],D), 'GetCurrentProcess':([],H),
            'GetSystemDirectoryW':([c.c_wchar_p,D],D),
            'WaitForDebugEvent':([c.POINTER(self.types['EVENT']),D],B),
            'ContinueDebugEvent':([D,D,D],B),
            'GetProcessId':([H],D), 'GetProcessTimes':([H,V,V,V,V],B),
            'GetExitCodeProcess':([H,c.POINTER(D)],B),
            'QueryFullProcessImageNameW':([H,D,c.c_wchar_p,c.POINTER(D)],B),
            'IsProcessInJob':([H,H,c.POINTER(B)],B),
            'DuplicateHandle':([H,H,H,c.POINTER(H),D,B,D],B),
            'QueryInformationJobObject':([H,c.c_int32,V,D,V],B),
            'GetHandleInformation':([H,c.POINTER(D)],B), 'CloseHandle':([H],B),
            'WaitForSingleObject':([H,D],D), 'TerminateProcess':([H,D],B),
        }
        for name,(arguments,result) in signatures.items():
            function = getattr(self.k,name); function.argtypes=arguments; function.restype=result
        self.n.NtQueryInformationProcess.argtypes=[H,c.c_int32,V,D,c.POINTER(D)]
        self.n.NtQueryInformationProcess.restype=c.c_int32
        self.p.GetProcessMemoryInfo.argtypes=[H,V,D]; self.p.GetProcessMemoryInfo.restype=B
        self.owner_pid = os.getpid(); self.owner_thread = int(self.k.GetCurrentThreadId())
        self.native_job = native_job; self.native_job_record = record
        self.job = int(record['native'].handle); self.descriptor = descriptor
        self.original_deadline_tick = original_deadline_tick
        self.root_executable = root_executable; self.root_commandline = root_commandline
        self.system_directory = system_directory
        self.process = None; self.binding = None; self.duplicate = None; self.ledger = None
        self.launch_held_identity = None; self.launch_held_binding = None
        self.original_process_fallback_stop = None
        self.launch_attempted = False; self.root_held = False; self.root_continued = False
        self.cleanup_descriptor = None; self.cleanup_wait_deadline = None
        self.cleanup_started = False; self.job_stop = None
        self.cleanup_drained = False; self.finished = False
        self.pending = None; self.pending_record = None; self.pending_approved = False
        self.event_count = 0; self.normal_event_count = 0; self.cleanup_event_count = 0
        self.wait_timeouts = 0; self.last_tick = descriptor['owner_start_tick']
        self.events = []; self.live = {}; self.create_events = []; self.exit_events = []
        self.debug_open_process_ids = set()
        self.breakpoints = set(); self.file_close_receipts = []; self.duplicate_close_receipts = []
        self.member_observations = []; self.member_transition_observations = []
        self.member_query_count = 0; self.peak_rss = 0
        self.member_observation_count = 0; self.member_transition_observation_count = 0
        self.member_native_query_count = 0; self.member_query_saved = []; self.last_member_query = None
        self.cleanup_member_native_query_count = 0
        self.errors = []; self.error_objects = []; self.primary = None
        self.launch_observation = None; self.original_exit_observation = None
        self.original_exit_attempts = []; self.original_exit_wait_count = 0
        self.normal_completion = None; self.abandoned_query_closes = []
        self.cleanup_process_stop_observations = []
        self.clock = qpc.clock_module().NativeQPC()
        self.setup_calls = []; buffer=c.create_unicode_buffer(MAX_COMMANDLINE_CHARS)
        count=int(self._checked(self.k.GetSystemDirectoryW,[buffer,MAX_COMMANDLINE_CHARS],
            'GetSystemDirectoryW',dict(buffer_characters=MAX_COMMANDLINE_CHARS),self.setup_calls))
        _require(0 < count < MAX_COMMANDLINE_CHARS and roles._path(buffer.value)==roles._path(system_directory),
                 'Declared System32 directory independently joins current native Windows directory')
        self.system_directory=buffer.value
        self._sample(normal=True)

    def _thread(self):
        _require(type(self) is BorrowedModelInitDebugPump and self.owner_pid == os.getpid()
            and self.owner_thread == int(self.k.GetCurrentThreadId()),
            'Original creating parent OS thread only for all debug operations')

    def _borrow(self, *, physical=False):
        record=self.native._job(self.native_job)
        _require(record is self.native_job_record and record['descriptor']==self.descriptor
            and int(record['native'].handle)==self.job, 'Same registered borrowed original Job handle and descriptor')
        if self.process is not None and not physical:
            _require(self.native.original_worker_close_binding(self.native_job,self.process)==self.binding,
                     'Same original Popen object, held Handle object and native birth')
        if self.process is not None and physical:
            _require(self.launch_held_identity is not None and id(self.process)==self.launch_held_identity['popen_object_id']
                and id(self.process._handle)==self.launch_held_identity['handle_object_id']
                and int(self.process._handle)==self.launch_held_identity['handle_value']
                and self.process.pid==self.launch_held_identity['pid'],
                'Physical cleanup retains the original Popen and held Handle even after partial registry setup')
        return record

    def _sample(self, *, normal):
        self._thread(); value=self.clock.sample()
        tick=self.qpc.require_domain(self.descriptor,value)
        _require(tick >= self.last_tick, 'Original raw QPC domain cannot regress')
        self.last_tick=tick
        if normal:
            _require(not self.cleanup_started and tick < self.original_deadline_tick,
                     'Original inclusive 240-second initialization budget, no renewal')
        else:
            _require(self.cleanup_started and self.cleanup_descriptor is not None,
                     'One original cleanup horizon required')
            _require(self.cleanup_descriptor['stop_tick'] <= tick < self.cleanup_descriptor['cleanup_deadline_tick'],
                     'One shared original stop plus two-second cleanup horizon')
            _require(time.monotonic() < self.cleanup_wait_deadline,
                     'Original parent cleanup wait deadline is shared, never extended by QPC setup')
        return value

    def _stamp(self):
        sample=self._sample(normal=not self.cleanup_started)
        return dict(qpc_tick=sample['tick'], qpc_frequency_hz=sample['frequency_hz'],
                    perf_counter_ns=time.perf_counter_ns())

    def _remember(self, stage, error):
        if any(error is previous for previous in self.error_objects): return
        self.error_objects.append(error)
        if self.primary is None: self.primary=error
        fact=dict(stage=stage,type=type(error).__name__,message=str(error)[:1024],
                  is_primary=error is self.primary)
        for name in ('debug_handle_close_receipt','debug_event_receipt'):
            if hasattr(error,name): fact[name]=copy.deepcopy(getattr(error,name))
        self.errors.append(fact)

    def _normal(self):
        if self.primary is not None: raise self.primary
        try:
            self._thread()
            _require(not self.finished and not self.cleanup_started, 'Live normal observation only')
            self._sample(normal=True); self._borrow()
        except BaseException as error:
            self._remember('original_normal_budget_or_custody',error); raise

    @property
    def original_process(self):
        return self.process

    @property
    def original_binding(self):
        return copy.deepcopy(self.binding)

    @property
    def root_exit_continued(self):
        if self.binding is None: return False
        return any(event['code']==5 and event['pid']==self.binding['pid']
            and event['continued'] is True and event.get('exit_observation',{}).get('native_create_time_100ns')
            ==self.binding['native_create_time_100ns'] for event in self.events)

    @property
    def lifecycle_exit_continued(self):
        return self.root_continued and self.root_exit_continued and self.ledger is not None \
            and bool(self.ledger.processes) and not self.ledger.live and self.ledger.pending is None \
            and not self.live and not self.debug_open_process_ids and self.pending is None

    def launch_original(self, command, cwd, env, stdout, stderr):
        """Create the sole original Popen here, preserving the creating thread."""
        self._normal()
        _require(not self.launch_attempted and self.process is None, 'Single original Popen launch attempt')
        self.launch_attempted=True
        import subprocess
        try:
            _require(type(command) is list and 0 < len(command) <= 64, 'Closed bounded original argv')
            for item in command: _text(item)
            _text(cwd)
            _require(os.path.isabs(cwd) and command[0]==self.root_executable
                and subprocess.list2cmdline(command)==self.root_commandline,
                'Exact original executable and complete Popen native command line')
            _require(type(env) is dict and env.get('CUDA_VISIBLE_DEVICES')=='',
                     'Original CPU model-init environment keeps CUDA hidden')
            for key,value in env.items():
                _text(key); _require('=' not in key and type(value) is str and '\x00' not in value,
                                     'Plain explicit original environment')
            self.launch_observation=dict(creation_flags=DEBUG_CREATION_FLAGS, command=copy.deepcopy(command),
                cwd=cwd, original_runtime_flags_changed=False, current_launch_debug_process=True,
                creation_flags_scope='REQUESTED_CURRENT_POPEN_ARGUMENT_NOT_INDEPENDENT_EFFECTIVE_FLAGS_QUERY',
                creating_owner_pid=self.owner_pid, creating_os_thread=self.owner_thread,
                borrowed_job_handle=self.job, initially_suspended=True,
                model_authority=False, reference_authority=False)
            self.process=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                stdout=stdout,stderr=stderr,shell=False,creationflags=DEBUG_CREATION_FLAGS)
            self._thread()
            self.launch_held_identity=dict(pid=self.process.pid,popen_object_id=id(self.process),
                handle_object_id=id(self.process._handle),handle_value=int(self.process._handle))
            held_calls=[]; held_birth,held_code=self._birth_exit(self.launch_held_identity['handle_value'],
                self.process.pid,held_calls)
            self.launch_held_binding=dict(schema='development_sampling_debug_launch_held_binding_v1',
                **self.launch_held_identity,native_create_time_100ns=held_birth,
                exit_code=held_code,calls=held_calls,registered_original_binding=False)
            _require(held_code==259, 'Current original suspended Popen is alive before registry setup')
            self.duplicate=self.native_job.duplicate_to(self.process)
            self.binding=self.native.original_worker_close_binding(self.native_job,self.process)
            self.ledger=self.roles_module.NativeRoleLedger(dict(root_pid=self.process.pid,
                root_birth=self.binding['native_create_time_100ns'],root_executable=self.root_executable,
                root_parent_pid=self.owner_pid,root_commandline=self.root_commandline,
                system_directory=self.system_directory,job_handle=self.job))
            self._sample(normal=True); self.native_job.attach_and_resume(self.process)
            self._borrow(); self._sample(normal=True)
            self.launch_observation.update(original_close_binding=copy.deepcopy(self.binding),
                original_query_duplicate_handle=self.duplicate, borrowed_job_attached_and_resumed=True)
            return self.process,self.duplicate,copy.deepcopy(self.binding)
        except BaseException as error:
            self._remember('launch_original',error); error.debug_pump_receipt=self.receipt(); raise

    def _capture_native(self):
        """Nonblocking event retrieval. Failed capture remains paused until stop."""
        _require(self.pending is None, 'One pending event must be continued before another wait')
        self._sample(normal=not self.cleanup_started)
        _require(self.event_count < MAX_EVENTS
            and (self.cleanup_event_count < MAX_CLEANUP_EVENTS if self.cleanup_started
                 else self.normal_event_count < MAX_NORMAL_EVENTS),
            'Fixed event budget with a reserved cleanup drain, no retry reset')
        raw=self.types['EVENT'](); calls=[]
        returned,error=self._call(self.k.WaitForDebugEvent,[self.c.byref(raw),0],
            'WaitForDebugEvent',dict(timeout_ms=0),calls)
        if not returned:
            if error in WAIT_TIMEOUT_ERRORS: self.wait_timeouts+=1; return None
            raise self.c.WinError(error)
        self.pending=raw; self.event_count+=1
        if self.cleanup_started: self.cleanup_event_count+=1
        else: self.normal_event_count+=1
        event=dict(sequence=self.event_count,code=int(raw.code),pid=int(raw.pid),tid=int(raw.tid),
            type=EVENT_NAMES.get(int(raw.code),'UNKNOWN'),timing=None,capture_status='PENDING',
            continue_attempts=0,continued=False,continue_status=DBG_CONTINUE,
            observation_only=True,actual_authority=False)
        self.pending_record=event; self.pending_approved=False; self.events.append(event)
        if raw.code==1:
            code=int(raw.u.exception.record.code); first=int(raw.u.exception.first_chance)
            initial=code==BREAKPOINT and first==1 and event['pid'] not in self.breakpoints
            if initial: self.breakpoints.add(event['pid'])
            event['exception']=dict(code=code,first_chance=first,initial_breakpoint=initial,
                address=int(raw.u.exception.record.address or 0),parameter_count=int(raw.u.exception.record.parameter_count))
            event['continue_status']=DBG_CONTINUE if initial else DBG_EXCEPTION_NOT_HANDLED
        try:
            event['timing']=self._stamp(); _integer(event['pid'],1,(1<<32)-1); _integer(event['tid'],1,(1<<32)-1)
            _require(event['code'] in EVENT_NAMES, 'Known complete native debug-event code')
            if raw.code==3:
                self.debug_open_process_ids.add(event['pid'])
                creation=dict(pid=event['pid'],tid=event['tid'],sequence=self.event_count,timing=event['timing'],
                    os_debug_process_handle=int(raw.u.create_process.process or 0),
                    os_debug_thread_handle=int(raw.u.create_process.thread or 0),owned_query_handle=None,
                    owned_query_access=OWNED_QUERY_ACCESS,os_debug_handles_owned_by_library=False,
                    status='PARTIAL_NATIVE_CREATE_SNAPSHOT',calls=[])
                event['identity']=creation; self.create_events.append(creation)
                _require(len(self.create_events)<=MAX_ROLES and event['pid'] not in self.live,
                         'Bounded distinct current debug CREATE generations')
                self.breakpoints.discard(event['pid'])
                duplicate=self.c.c_void_p(); current=self.k.GetCurrentProcess()
                self._checked(self.k.DuplicateHandle,[current,raw.u.create_process.process,current,
                    self.c.byref(duplicate),OWNED_QUERY_ACCESS,False,0],'DuplicateHandle',
                    dict(source_debug_handle=creation['os_debug_process_handle'],desired_access=OWNED_QUERY_ACCESS,
                         inherited=False,options=0),creation['calls'])
                _require(duplicate.value and int(duplicate.value)!=creation['os_debug_process_handle'],
                         'Separate noninheritable current owned query duplicate')
                creation['owned_query_handle']=int(duplicate.value)
                self.live[event['pid']]=dict(handle=int(duplicate.value),creation=creation,exit_seen=False)
                self._snapshot(int(duplicate.value),event['pid'],creation)
            elif raw.code==5:
                exited=dict(pid=event['pid'],tid=event['tid'],sequence=self.event_count,timing=event['timing'],
                    exit_code=int(raw.u.exit_process.code),native_exit_code=None,native_create_time_100ns=None,
                    owned_query_handle=None,calls=[],status='PARTIAL_NATIVE_EXIT_SNAPSHOT')
                event['exit_observation']=exited; self.exit_events.append(exited)
                _require(event['pid'] in self.live, 'EXIT joins current original CREATE and held query')
                live=self.live[event['pid']]; live['exit_seen']=True; handle=live['handle']
                exited['owned_query_handle']=handle
                birth,code=self._birth_exit(handle,event['pid'],exited['calls'])
                exited.update(native_exit_code=code,native_create_time_100ns=birth)
                _require(birth==live['creation'].get('native_create_time_100ns') and code==exited['exit_code'],
                         'Same current held process birth and native EXIT code before Continue')
                exited['status']='COMPLETE_NATIVE_EXIT_SNAPSHOT'
            elif raw.code==1:
                _require(event['exception']['parameter_count']<=15, 'Bounded original native exception information')
            elif raw.code==9: raise DebugPumpError('Native RIP error cannot pass observation')
            event['capture_status']='RETURNED'; self._event_file_close(raw,event)
            return copy.deepcopy(event)
        except BaseException as error:
            event['capture_status']='PARTIAL_CAPTURE_FAILURE'
            event['capture_failure']=dict(type=type(error).__name__,message=str(error)[:1024])
            self._remember('native_event_capture',error)
            try: self._event_file_close(raw,event)
            except BaseException as secondary: self._remember('native_event_image_close',secondary)
            error.debug_event_receipt=copy.deepcopy(event)
            raise

    def hold_root_create(self):
        self._normal()
        _require(self.process is not None and not self.root_held and not self.root_continued
            and self.event_count==0, 'Original first ROOT CREATE hold only')
        try:
            while True:
                event=self._capture_native()
                if event is None:
                    time.sleep(.001); continue
                _require(event['code']==3 and event['pid']==self.process.pid,
                         'Current root CREATE is the first original debug event')
                self.ledger.observe_before_continue(event); self.pending_approved=True
                self.root_held=True
                return copy.deepcopy(event)
        except BaseException as error:
            self._remember('hold_root_create',error); error.debug_pump_receipt=self.receipt(); raise

    def _continue(self, *, cleanup):
        self._thread()
        _require(self.pending is not None and self.pending_record['continue_attempts']==0,
                 'One current pending native event, one Continue attempt')
        if cleanup:
            self._sample(normal=False)
            _require(self.job_stop is not None and self.job_stop['returned'] is True,
                     'Successful original Job hard stop precedes any failed-event release')
        else:
            self._normal(); _require(self.pending_approved and self.ledger.pending is not None,
                                   'Complete role validation before normal Continue')
        event=self.pending_record; event['continue_attempts']=1; calls=[]
        try:
            self._checked(self.k.ContinueDebugEvent,[event['pid'],event['tid'],event['continue_status']],
                'ContinueDebugEvent',dict(pid=event['pid'],tid=event['tid'],status=event['continue_status']),calls)
            event['continued']=True; event['continue_calls']=calls
            self.pending=None; self.pending_record=None
            if event['code']==5: self.debug_open_process_ids.discard(event['pid'])
            if event['code']==5 and event['pid'] in self.live:
                live=self.live[event['pid']]
                _require(not live.get('duplicate_close_attempted'), 'Each owned query has one physical close attempt')
                live['duplicate_close_attempted']=True
                try: close=self._close_handle(live['handle'],'OWNED_QUERY_AFTER_EXIT_CONTINUE')
                except BaseException as error:
                    self.duplicate_close_receipts.append(getattr(error,'debug_handle_close_receipt',None)); raise
                self.duplicate_close_receipts.append(close); del self.live[event['pid']]
                event['owned_query_close']=close
                event['os_debug_handle_close_source']='DOCUMENTED_EXIT_CONTINUE_CONTRACT'
            if not cleanup: self.ledger.observe_after_continue(copy.deepcopy(event))
            self.pending_approved=False
            return copy.deepcopy(event)
        except BaseException as error:
            event['continue_calls']=calls; self._remember('native_event_continue',error)
            error.debug_event_receipt=copy.deepcopy(event); raise

    def continue_root_create(self):
        self._normal()
        _require(self.root_held and not self.root_continued and self.pending is not None
            and self.pending_record['code']==3 and self.pending_record['pid']==self.process.pid,
            'One original validated ROOT CREATE remains held through request publication')
        try:
            value=self._continue(cleanup=False); self.root_continued=True; return value
        except BaseException as error:
            self._remember('continue_root_create',error); error.debug_pump_receipt=self.receipt(); raise

    def poll(self):
        self._normal()
        _require(self.root_continued, 'ROOT publication/Continue precedes normal child-event pumping')
        if self.lifecycle_exit_continued: return None
        try:
            event=self._capture_native()
            if event is None: return None
            self.ledger.observe_before_continue(event); self.pending_approved=True
            return self._continue(cleanup=False)
        except BaseException as error:
            self._remember('normal_event_gate',error); error.debug_pump_receipt=self.receipt(); raise

    def guard_members(self):
        """Drain pending creation events, then inspect a complete native census."""
        self._normal()
        _require(self.ledger is not None and (self.root_continued or self.root_held),
                 'The actual current ROOT has a complete CREATE identity')
        try:
            if self.root_continued and not self.lifecycle_exit_continued:
                while self.poll() is not None: pass
            elif not self.root_continued:
                _require(self.pending_approved and self.pending_record['pid']==self.process.pid,
                         'Only validated paused ROOT may be observed before request publication')
            while True:
                self._normal(); self.member_query_count+=1
                _require(self.member_query_count<=MAX_MEMBER_QUERIES, 'Fixed native member query cap')
                members=self._members()
                if not set(members)<=set(self.ledger.live):
                    unknown=set(members)-set(self.ledger.live)
                    exited={row['pid'] for row in self.ledger.processes if row['exit_continue_verified']}
                    if unknown<=exited:
                        # EXIT/Continue can precede final removal from the Job
                        # PID list. This is waiting for removal, never admission
                        # of an exited/reused PID or a fabricated zero-RSS row.
                        self.member_transition_observation_count+=1
                        self.member_transition_observations.append(dict(member_ids=members,
                            processes=[],original_sample=self._sample(normal=True),
                            status='COMPLETE_EXIT_CONTINUE_REQUIRES_ACTUAL_JOB_REMOVAL',actual_authority=False))
                        del self.member_transition_observations[:-MAX_MEMBER_SAVED_SAMPLES]
                        if not self.lifecycle_exit_continued:
                            while self.poll() is not None: pass
                        time.sleep(.001); continue
                    _require(self.root_continued, 'No child can be admitted before ROOT initial Continue')
                    _require(self.poll() is not None,
                             'Every unknown actual Job member requires its current paused CREATE event')
                    while self.poll() is not None: pass
                    continue
                self.ledger.require_members(members); observations=[]; rss=0; transitioning=False
                for pid in members:
                    current=self.live.get(pid)
                    _require(current is not None, 'Native census joins original current owned query duplicate')
                    calls=[]; birth,code=self._birth_exit(current['handle'],pid,calls)
                    _require(birth==current['creation']['native_create_time_100ns'],
                             'Actual member held native birth agrees with its paused CREATE')
                    observation=dict(pid=pid,native_create_time_100ns=birth,native_exit_code=code,calls=calls)
                    if code!=259:
                        transitioning=True; observations.append(observation); break
                    value=self._rss_handle(current['handle'],calls); rss+=value
                    observation['rss_bytes']=value; observations.append(observation)
                if not transitioning: break
                self.member_transition_observation_count+=1
                self.member_transition_observations.append(dict(member_ids=members,
                    processes=copy.deepcopy(observations),original_sample=self._sample(normal=True),
                    status='KNOWN_SAME_BIRTH_EXIT_REQUIRES_CURRENT_EXIT_EVENT',actual_authority=False))
                del self.member_transition_observations[:-MAX_MEMBER_SAVED_SAMPLES]
                _require(self.root_continued, 'Paused original ROOT cannot silently transition out of its CREATE hold')
                while self.poll() is not None: pass
                time.sleep(.001)
            self.peak_rss=max(self.peak_rss,rss)
            _require(rss<=HOST_RSS_BYTES, 'Original observed four-GiB Job tree RSS cap')
            sample=self._sample(normal=True)
            value=dict(member_ids=members, original_sample=sample, processes=observations, tree_rss_bytes=rss,
                       current_job_query_complete=True, native_job_query=copy.deepcopy(self.last_member_query),
                       actual_authority=False)
            self.member_observation_count+=1
            self.member_observations.append(value)
            del self.member_observations[:-MAX_MEMBER_SAVED_SAMPLES]
            if self.lifecycle_exit_continued:
                _require(members==[], 'Every terminal role must actually leave the original Job census')
                self.observe_original_exit()
            return copy.deepcopy(value)
        except BaseException as error:
            self._remember('current_native_member_gate',error); error.debug_pump_receipt=self.receipt(); raise

    def _held_exit_budget(self, *, cleanup, stage, ledger):
        """Save failed clock checks too; no new deadline is constructed here."""
        fact=dict(stage=stage,cleanup=cleanup,status='CHECK_STARTED',
            descriptor=copy.deepcopy(self.descriptor),last_tick_before=self.last_tick,
            original_deadline_tick=self.original_deadline_tick,
            cleanup_descriptor=copy.deepcopy(self.cleanup_descriptor),
            cleanup_wait_deadline=self.cleanup_wait_deadline,
            original_sample=None,monotonic_observed=None,remaining_qpc_ticks=None,
            remaining_monotonic_seconds=None,maximum_wait_timeout_ms=None,
            horizon_extended=False,actual_authority=False)
        ledger.append(fact)
        try:
            self._thread(); sample=self.clock.sample(); fact['original_sample']=copy.deepcopy(sample)
            now=time.monotonic(); fact['monotonic_observed']=now
            tick=self.qpc.require_domain(self.descriptor,sample)
            fact['qpc_domain_joined']=True; fact['tick_nonregressing']=tick>=self.last_tick
            _require(tick>=self.last_tick,'Original raw QPC domain cannot regress')
            self.last_tick=tick
            if cleanup:
                _require(self.cleanup_started and self.cleanup_descriptor is not None,
                         'One original cleanup horizon required')
                stop_tick=self.cleanup_descriptor['stop_tick']
                deadline_tick=self.cleanup_descriptor['cleanup_deadline_tick']
                fact['remaining_qpc_ticks']=deadline_tick-tick
                fact['remaining_monotonic_seconds']=self.cleanup_wait_deadline-now
                fact['inside_original_qpc_horizon']=stop_tick<=tick<deadline_tick
                fact['inside_original_monotonic_horizon']=now<self.cleanup_wait_deadline
                _require(fact['inside_original_qpc_horizon'],
                         'One shared original stop plus two-second cleanup horizon')
                _require(fact['inside_original_monotonic_horizon'],
                         'Original parent cleanup wait deadline is shared, never extended by QPC setup')
                # Floor both remaining budgets and leave a one-ms scheduling
                # margin. A late native return is still rejected by the saved
                # post-call checks; this is never a fresh two-second wait.
                qpc_ms=(fact['remaining_qpc_ticks']*1000)//self.descriptor['frequency_hz']
                monotonic_ms=math.floor(fact['remaining_monotonic_seconds']*1000)
                fact['maximum_wait_timeout_ms']=max(0,min(
                    MAX_HELD_EXIT_WAIT_SLICE_MS,qpc_ms-1,monotonic_ms-1))
            else:
                fact['remaining_qpc_ticks']=self.original_deadline_tick-tick
                fact['inside_original_qpc_horizon']=not self.cleanup_started and tick<self.original_deadline_tick
                fact['inside_original_monotonic_horizon']=None
                _require(fact['inside_original_qpc_horizon'],
                         'Original inclusive 240-second initialization budget, no renewal')
                fact['maximum_wait_timeout_ms']=0
            fact['status']='PASS_ORIGINAL_REMAINING_HORIZON'
            return fact
        except BaseException as error:
            fact['status']='FAIL_ORIGINAL_REMAINING_HORIZON'
            fact['failure']=dict(type=type(error).__name__,message=str(error)[:1024])
            raise

    def observe_original_exit(self, *, cleanup=False):
        # Retain the attempt before any identity/clock/API gate. A failed local
        # wait must remain visible in the final pump receipt.
        attempt=dict(stage='original_held_popen_exit_cleanup' if cleanup else 'original_held_popen_exit_normal',
            cleanup=cleanup,status='STARTED',original_close_binding=None,calls=[],
            budget_checks=[],wait_calls=[],signaled=False,actual_authority=False,
            first_failure_preserved=self.primary is not None)
        self.original_exit_attempts.append(attempt)
        calls=attempt['calls']; budgets=attempt['budget_checks']
        try:
            self._thread(); self._borrow(physical=cleanup)
            binding=self.binding if self.binding is not None else self.launch_held_binding if cleanup else None
            _require(binding is not None, 'Actual original held Popen binding required')
            attempt['original_close_binding']=copy.deepcopy(binding)
            self._held_exit_budget(cleanup=cleanup,stage='BEFORE_BIRTH_QUERY',ledger=budgets)
            birth,code=self._birth_exit(binding['handle_value'],binding['pid'],calls)
            attempt.update(native_create_time_100ns_before=birth,native_exit_code_before=code)
            _require(birth==binding['native_create_time_100ns'],
                     'Original Popen held same-birth native process before waiting')
            # The first call remains a zero-time poll. Only cleanup may wait
            # after that poll; normal model completion retains its strict gate.
            first=True
            while True:
                self._borrow(physical=cleanup)
                before=self._held_exit_budget(cleanup=cleanup,stage='BEFORE_WAIT',ledger=budgets)
                timeout=0 if first or not cleanup else before['maximum_wait_timeout_ms']
                _require(self.original_exit_wait_count<MAX_HELD_EXIT_WAIT_CALLS,
                         'Fixed held-process wait call cap, no retry reset')
                self.original_exit_wait_count+=1
                wait=dict(stage=attempt['stage'],sequence=self.original_exit_wait_count,
                    api='WaitForSingleObject',handle=binding['handle_value'],timeout_ms=timeout,
                    status='CALL_STARTED',return_value=None,last_error=None,exception=None,
                    before_budget=copy.deepcopy(before),after_budget=None,
                    requested_timeout_within_original_remaining_budget=timeout<=before['maximum_wait_timeout_ms'],
                    horizon_extended=False,actual_authority=False)
                attempt['wait_calls'].append(wait); api_error=None
                try:
                    returned,error=self._call(self.k.WaitForSingleObject,
                        [self.c.c_void_p(binding['handle_value']),timeout],
                        'WaitForSingleObject',dict(handle=binding['handle_value'],timeout_ms=timeout),calls)
                    wait.update(status='RETURNED',return_value=int(returned),last_error=error,
                        last_error_interpretation='EXTENDED_ERROR' if int(returned)==0xffffffff
                        else 'OBSERVED_ONLY_NOT_API_FAILURE_INFORMATION')
                    if returned==0xffffffff:
                        api_error=self.c.WinError(error)
                        wait['reported_api_failure']=dict(type=type(api_error).__name__,message=str(api_error)[:1024])
                except BaseException as failure:
                    api_error=failure; wait['status']='RAISED'
                    wait['exception']=dict(type=type(failure).__name__,message=str(failure)[:1024])
                    try: wait['last_error']=int(self.c.get_last_error())
                    except BaseException as last_error_failure:
                        wait['last_error_capture_failure']=dict(type=type(last_error_failure).__name__,
                            message=str(last_error_failure)[:1024])
                # Even an API exception receives post-call horizon facts. The
                # API exception stays primary if the clock check also fails.
                after_error=None
                try:
                    wait['after_budget']=copy.deepcopy(self._held_exit_budget(
                        cleanup=cleanup,stage='AFTER_WAIT',ledger=budgets))
                except BaseException as failure:
                    after_error=failure; wait['after_budget']=copy.deepcopy(budgets[-1])
                    wait['after_budget_failure']=dict(type=type(failure).__name__,message=str(failure)[:1024])
                if api_error is not None:
                    self._remember('original_held_popen_wait_call',api_error)
                    if after_error is not None: self._remember('original_held_popen_wait_clock',after_error)
                    raise api_error
                if after_error is not None: raise after_error
                _require(returned in (0,258), 'Original held process wait returned a supported signaled/timeout value')
                if returned==0:
                    attempt['signaled']=True
                    break
                _require(cleanup, 'Normal original held process must already be signaled with a zero-time poll')
                _require(before['maximum_wait_timeout_ms']>0,
                         'Insufficient original remaining cleanup milliseconds; never renew the wait')
                first=False
            self._borrow(physical=cleanup)
            birth,code=self._birth_exit(binding['handle_value'],binding['pid'],calls)
            attempt.update(native_create_time_100ns_after=birth,native_exit_code_after=code)
            _require(birth==binding['native_create_time_100ns'] and code!=259,
                     'Original signaled Popen retains same native birth and terminal exit code')
            final=self._held_exit_budget(cleanup=cleanup,stage='AFTER_TERMINAL_BIRTH_QUERY',ledger=budgets)
            value=dict(original_close_binding=copy.deepcopy(binding),native_create_time_100ns=birth,
                native_exit_code=code,signaled=True,wait_timeout_ms=attempt['wait_calls'][-1]['timeout_ms'],
                calls=copy.deepcopy(calls),wait_calls=copy.deepcopy(attempt['wait_calls']),
                original_sample=copy.deepcopy(final['original_sample']),actual_authority=False,
                original_wait_horizon_extended=False,cleanup=cleanup)
            attempt['status']='PASS_ORIGINAL_HELD_PROCESS_EXIT_FACTS_ONLY'
            self.original_exit_observation=value
            return copy.deepcopy(value)
        except BaseException as error:
            attempt['status']='FAIL_ORIGINAL_HELD_PROCESS_EXIT'
            attempt['failure']=dict(type=type(error).__name__,message=str(error)[:1024])
            self._remember('original_held_popen_exit',error)
            attempt['first_failure_preserved']=self.primary is not None
            error.debug_pump_receipt=self.receipt(); raise

    def require_complete(self):
        self._normal()
        try:
            _require(self.lifecycle_exit_continued,
                     'Every current original role EXIT/Continue precedes lifecycle completion')
            self.guard_members()
            _require(self.pending is None and self.root_continued and not self.live and self._members()==[],
                     'Native lifecycle complete and original Job empty, not merely Popen.poll')
            result=self.ledger.require_complete(); exit_value=self.observe_original_exit()
            root=self.ledger.processes[0]
            _require(exit_value['native_exit_code']==root['exit_code'],
                     'Original held Popen exit joins the current ROOT EXIT/Continue')
            self.normal_completion=dict(role_metadata=result,original_held_exit=exit_value,
                original_sample=self._sample(normal=True),actual_authority=False)
            return copy.deepcopy(self.normal_completion)
        except BaseException as error:
            self._remember('normal_lifecycle_completion',error); error.debug_pump_receipt=self.receipt(); raise

    def begin_cleanup(self, cleanup_descriptor, *, wait_deadline):
        """Use one caller-owned original stop plus two seconds; never renew it."""
        self._thread(); record=self._borrow(physical=True)
        _require(not self.cleanup_started and self.cleanup_descriptor is None,
                 'One original cleanup begin; repeated begin cannot renew the horizon')
        self.qpc.validate_cleanup_descriptor(cleanup_descriptor)
        _require(cleanup_descriptor['descriptor']==self.descriptor,
                 'Cleanup descriptor belongs to the exact original owner/QPC domain')
        _require(type(wait_deadline) is float and math.isfinite(wait_deadline)
            and wait_deadline <= time.monotonic()+2,
            'Caller original finite monotonic cleanup deadline, no later fresh two-second window')
        self.cleanup_wait_deadline=wait_deadline
        self.cleanup_descriptor=copy.deepcopy(cleanup_descriptor); self.cleanup_started=True
        self.job_stop=dict(attempted=True,returned=False,borrowed_original_job_handle=self.job)
        try:
            # Physical stop is attempted even if a delayed begin already used
            # the shared horizon. The elapsed horizon cannot grant a new wait.
            try: self._sample(normal=False)
            except BaseException as clock_error: self._remember('cleanup_initial_clock',clock_error)
            self.native_job.hard_stop(); self.job_stop['returned']=True
            if self.process is not None and not record['attached']:
                # A failed duplicate/attach can leave the original suspended
                # Popen outside the Job. Dispose that exact held object once.
                self._stop_original_unattached_popen()
            self.job_stop['original_sample']=self._sample(normal=False)
            return copy.deepcopy(self.job_stop)
        except BaseException as error:
            self.job_stop['failure']=dict(type=type(error).__name__,message=str(error)[:1024])
            self._remember('original_job_cleanup_hard_stop',error); raise

    def _stop_original_unattached_popen(self):
        _require(self.original_process_fallback_stop is None,
                 'One physical fallback stop of the original unattached Popen')
        self._borrow(physical=True); calls=[]
        identity=self.launch_held_identity
        value=dict(original_held_identity=copy.deepcopy(identity),calls=calls,attempted=False,
                   no_foreign_pid_target=True,registered_normal_custody=False)
        self.original_process_fallback_stop=value
        birth,code=self._birth_exit(identity['handle_value'],identity['pid'],calls)
        if self.launch_held_binding is not None:
            _require(birth==self.launch_held_binding['native_create_time_100ns'],
                     'Original unattached held Popen retains the launch native birth')
        else:
            self.launch_held_binding=dict(schema='development_sampling_debug_launch_held_binding_v1',
                **identity,native_create_time_100ns=birth,exit_code=code,calls=copy.deepcopy(calls),
                registered_original_binding=False,first_complete_query_during_physical_cleanup=True)
        value.update(native_create_time_100ns=birth,native_exit_code_before=code)
        if code==259:
            value['attempted']=True
            self._checked(self.k.TerminateProcess,[self.c.c_void_p(identity['handle_value']),2],
                'TerminateProcess',dict(handle=identity['handle_value'],exit_code=2,
                    ownership='ORIGINAL_CREATED_POPEN_HELD_HANDLE'),calls)
            value['returned']=True
        else: value['already_exited']=True

    def _stop_pending_create_for_cleanup(self):
        """Do not release a refused CREATE alive, even if it escaped the Job."""
        if self.pending is None or self.pending_record['code']!=3: return
        raw=self.pending; pid=self.pending_record['pid']; handle=int(raw.u.create_process.process or 0)
        calls=[]; value=dict(pid=pid,borrowed_debug_process_handle=handle,calls=calls,
                            original_create_sequence=self.pending_record['sequence'],attempted=False)
        self.cleanup_process_stop_observations.append(value)
        birth,code=self._birth_exit(handle,pid,calls)
        value.update(native_create_time_100ns=birth,native_exit_code_before=code)
        if code==259:
            value['attempted']=True
            self._checked(self.k.TerminateProcess,[self.c.c_void_p(handle),2],'TerminateProcess',
                dict(handle=handle,exit_code=2,ownership='CURRENT_PAUSED_CREATE_EVENT'),calls)
            value['returned']=True
        else: value['already_exited']=True

    def drain_cleanup(self):
        """Stop-release pending events and drain EXIT on the original OS thread."""
        self._thread(); self._borrow(physical=True)
        _require(self.cleanup_started and not self.cleanup_drained and self.job_stop['returned'] is True,
                 'One original successful hard-stop cleanup drain')
        try:
            while True:
                self._sample(normal=False)
                if self.process is None:
                    _require(self.pending is None and not self.live and self._members()==[],
                             'No original process was created and the borrowed Job is empty')
                    self.cleanup_drained=True
                    return dict(status='NO_ORIGINAL_DEBUG_PROCESS_CREATED',original_job_empty=True,
                        original_held_exit=None,original_sample=self._sample(normal=False),actual_authority=False,
                        first_failure_preserved=self.primary is not None,
                        original_job_closed=False,original_popen_closed=False)
                physical_root_exit_continued=self.launch_held_identity is not None and any(
                    event['code']==5 and event['pid']==self.launch_held_identity['pid'] and event['continued'] is True
                    for event in self.events)
                if self.pending is None and physical_root_exit_continued and not self.live \
                        and not self.debug_open_process_ids and self._members()==[]:
                    self.observe_original_exit(cleanup=True); self.cleanup_drained=True
                    return dict(status='ORIGINAL_DEBUG_CLEANUP_DRAINED',original_job_empty=True,
                        original_held_exit=copy.deepcopy(self.original_exit_observation),
                        original_sample=self._sample(normal=False),actual_authority=False,
                        first_failure_preserved=self.primary is not None,
                        original_job_closed=False,original_popen_closed=False)
                if self.pending is not None:
                    self._stop_pending_create_for_cleanup()
                    self._continue(cleanup=True)
                    continue
                try: event=self._capture_native()
                except BaseException as capture_error:
                    self._remember('cleanup_native_event_capture',capture_error)
                    _require(self.pending is not None, 'Capture failure with no pending event cannot be stop-released')
                    continue
                if event is not None: continue
                if not self._members() and not self.live and not self.debug_open_process_ids:
                    self.observe_original_exit(cleanup=True)
                    self.cleanup_drained=True
                    return dict(status='ORIGINAL_DEBUG_CLEANUP_DRAINED',original_job_empty=True,
                        original_held_exit=copy.deepcopy(self.original_exit_observation),
                        original_sample=self._sample(normal=False),actual_authority=False,
                        first_failure_preserved=self.primary is not None,
                        original_job_closed=False,original_popen_closed=False)
                time.sleep(.001)
        except BaseException as error:
            self._remember('original_debug_cleanup_drain',error); error.debug_pump_receipt=self.receipt(); raise

    def close_owned_queries_after_failed_drain(self):
        """Physical observer-owned close only; missing EXIT remains a failure."""
        self._thread()
        _require(self.cleanup_started, 'Cleanup-only abandoned observer handle disposal')
        for pid,current in list(self.live.items()):
            if current.get('abandoned_close_attempted') or current.get('duplicate_close_attempted'): continue
            current['abandoned_close_attempted']=True
            current['duplicate_close_attempted']=True
            try:
                value=self._close_handle(current['handle'],'OWNED_QUERY_ABANDONED_AFTER_FAILED_CLEANUP')
                self.abandoned_query_closes.append(value)
            except BaseException as error:
                self.abandoned_query_closes.append(getattr(error,'debug_handle_close_receipt',None))
                self._remember('abandoned_owned_query_close',error)
        return copy.deepcopy(self.abandoned_query_closes)

    def receipt(self):
        return dict(schema=SCHEMA,status='FAIL_ORIGINAL_NATIVE_DEBUG_PUMP' if self.primary is not None
            else 'PASS_ORIGINAL_NATIVE_EVENT_FACTS_ONLY' if self.normal_completion is not None
            else 'ORIGINAL_NATIVE_DEBUG_PUMP_PENDING',owner_pid=self.owner_pid,
            creating_os_thread=self.owner_thread,owner_thread=self.owner_thread,
            borrowed_original_job_handle=self.job,job_handle=self.job,
            descriptor=copy.deepcopy(self.descriptor),original_deadline_tick=self.original_deadline_tick,
            setup_calls=copy.deepcopy(self.setup_calls),launch_observation=copy.deepcopy(self.launch_observation),
            original_close_binding=copy.deepcopy(self.binding),root_binding=copy.deepcopy(self.binding),
            launch_held_binding=copy.deepcopy(self.launch_held_binding),
            launch_held_identity=copy.deepcopy(self.launch_held_identity),
            original_process_fallback_stop=copy.deepcopy(self.original_process_fallback_stop),
            complete=self.normal_completion is not None and self.primary is None,
            events=copy.deepcopy(self.events),
            event_count=self.event_count,normal_event_count=self.normal_event_count,
            cleanup_event_count=self.cleanup_event_count,wait_timeouts=self.wait_timeouts,
            root_create_held=self.root_held,root_create_continued=self.root_continued,
            pending_event=copy.deepcopy(self.pending_record),peak_tree_rss_bytes=self.peak_rss,
            debug_open_process_ids=sorted(self.debug_open_process_ids),
            lifecycle_exit_continued=self.lifecycle_exit_continued,
            member_observations=copy.deepcopy(self.member_observations),
            member_transition_observations=copy.deepcopy(self.member_transition_observations),
            member_observation_count=self.member_observation_count,
            member_transition_observation_count=self.member_transition_observation_count,
            member_native_query_count=self.member_native_query_count,
            member_query_saved=copy.deepcopy(self.member_query_saved),
            complete_all_member_query_ledgers_saved=False,member_saved_sample_cap=MAX_MEMBER_SAVED_SAMPLES,
            member_query_cap=MAX_MEMBER_QUERIES,
            cleanup_member_native_query_count=self.cleanup_member_native_query_count,
            cleanup_member_query_cap=MAX_CLEANUP_MEMBER_QUERIES,
            role_metadata=None if self.ledger is None else self.ledger.receipt(),
            role_receipt=None if self.ledger is None else self.ledger.receipt(),
            file_close_receipts=copy.deepcopy(self.file_close_receipts),
            duplicate_close_receipts=copy.deepcopy(self.duplicate_close_receipts),
            owned_query_close_facts=copy.deepcopy(self.duplicate_close_receipts),
            image_close_facts=copy.deepcopy(self.file_close_receipts),
            abandoned_query_closes=copy.deepcopy(self.abandoned_query_closes),
            cleanup_process_stop_observations=copy.deepcopy(self.cleanup_process_stop_observations),
            cleanup_descriptor=copy.deepcopy(self.cleanup_descriptor),job_stop=copy.deepcopy(self.job_stop),
            cleanup_wait_deadline=self.cleanup_wait_deadline,
            cleanup_drained=self.cleanup_drained,original_held_exit=copy.deepcopy(self.original_exit_observation),
            original_held_exit_attempts=copy.deepcopy(self.original_exit_attempts),
            original_held_exit_wait_count=self.original_exit_wait_count,
            original_held_exit_wait_call_cap=MAX_HELD_EXIT_WAIT_CALLS,
            original_held_exit_wait_slice_ms=MAX_HELD_EXIT_WAIT_SLICE_MS,
            normal_completion=copy.deepcopy(self.normal_completion),errors=copy.deepcopy(self.errors),
            first_failure=None if self.primary is None else dict(type=type(self.primary).__name__,message=str(self.primary)[:1024]),
            original_job_created=False,original_job_closed=False,original_popen_closed=False,
            original_owner_extended=False,original_runtime_flags_changed=False,
            actual_authority=False,execution_authorized=False,model_authority=False,
            reference_authority=False,scientific_completion=False,custody_or_capability_issued=False)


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


    def _members(self):
        c=self.c;raw=c.create_string_buffer(8+c.sizeof(c.c_size_t)*64);calls=[]
        self._checked(self.k.QueryInformationJobObject,[c.c_void_p(self.job),3,raw,c.sizeof(raw),None],
            'QueryInformationJobObject',dict(handle=self.job,information_class=3,buffer_bytes=c.sizeof(raw)),calls)
        assigned,count=c.c_uint32.from_buffer(raw,0).value,c.c_uint32.from_buffer(raw,4).value
        _require(assigned==count and count<=64,'Complete bounded original Job member query')
        members=sorted(int(pid) for pid in (c.c_size_t*count).from_buffer(raw,8))
        _require(all(0<pid<1<<32 for pid in members) and len(set(members))==len(members),'Exact original member PID list')
        self.member_native_query_count+=1
        if self.cleanup_started:
            self.cleanup_member_native_query_count+=1
            _require(self.cleanup_member_native_query_count<=MAX_CLEANUP_MEMBER_QUERIES,
                     'Independent fixed cleanup census cap under the same two-second horizon')
        else:
            _require(self.member_native_query_count<=MAX_MEMBER_QUERIES,
                     'Independent fixed normal census cap, never the event/field counter')
        calls[-1]['values']=dict(assigned_processes=int(assigned),member_count=int(count),member_ids=members)
        self.last_member_query=dict(query_number=self.member_native_query_count,
            original_job_handle=self.job,information_class=3,buffer_bytes=c.sizeof(raw),
            assigned_processes=int(assigned),member_count=int(count),member_ids=members,
            raw_buffer_hex=bytes(raw).hex(),calls=calls,complete=True,actual_authority=False)
        self.member_query_saved.append(copy.deepcopy(self.last_member_query))
        del self.member_query_saved[:-MAX_MEMBER_SAVED_SAMPLES]
        return members


def prepare(native_job, descriptor, original_deadline_tick, root_executable,
            root_commandline, system_directory):
    return BorrowedModelInitDebugPump(native_job,descriptor,original_deadline_tick,
        root_executable,root_commandline,system_directory,_key=_FACTORY)
