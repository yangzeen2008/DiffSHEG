"""Bounded E208 event role metadata validation; no authority or I/O.

Input dictionaries can only establish internally consistent metadata. External
raw/source custody belongs to the caller's separate evidence review. This does
not observe the OS, launch a process, register a capability, or admit a model.
"""
import copy
import ntpath

SCHEMA = 'development_sampling_native_process_roles_v2'
MAX_EVENTS = 10000
MAX_ROLES = 3
MAX_COMMANDLINE_CHARS = 32768
DBG_CONTINUE = 0x10002
DBG_EXCEPTION_NOT_HANDLED = 0x80010001
EVENT_NAMES = {1:'EXCEPTION', 2:'CREATE_THREAD', 3:'CREATE_PROCESS',
               4:'EXIT_THREAD', 5:'EXIT_PROCESS', 6:'LOAD_DLL',
               7:'UNLOAD_DLL', 8:'OUTPUT_DEBUG_STRING', 9:'RIP'}
PROFILE_KEYS = {'root_pid', 'root_birth', 'root_executable', 'root_parent_pid',
                'root_commandline', 'system_directory', 'job_handle'}
_COMMON = {'sequence', 'code', 'pid', 'tid', 'type', 'timing', 'capture_status',
           'continue_attempts', 'continued', 'continue_status',
           'observation_only', 'actual_authority'}
_CREATE_KEYS = {'pid', 'tid', 'sequence', 'timing', 'status', 'calls',
    'os_debug_process_handle', 'os_debug_thread_handle', 'owned_query_handle',
    'owned_query_access', 'os_debug_handles_owned_by_library',
    'native_create_time_100ns', 'exit_code', 'executable', 'in_original_job',
    'basic_information', 'parent_pid', 'rss_bytes', 'commandline_observation',
    'commandline', 'terminal_native_create_time_100ns', 'terminal_exit_code'}
_EXIT_KEYS = {'pid', 'tid', 'sequence', 'timing', 'status', 'calls',
    'exit_code', 'native_exit_code', 'native_create_time_100ns', 'owned_query_handle'}


class RoleValidationError(ValueError):
    pass


def _require(value, message):
    if not value:
        raise RoleValidationError(message)


def _integer(value, minimum=0, maximum=(1 << 64)-1):
    _require(type(value) is int and minimum <= value <= maximum,
             'Exact bounded integer, never bool')
    return value


def _pid(value):
    return _integer(value, 1, (1 << 32)-1)


def _handle(value):
    _integer(value, 1)
    _require(all(value != (1 << bits)-offset for bits in (32, 64)
                 for offset in range(1, 6)), 'No known pseudo process/thread/token handle')
    return value


def _text(value, maximum=MAX_COMMANDLINE_CHARS):
    _require(type(value) is str and 0 < len(value) <= maximum and '\x00' not in value,
             'Exact bounded nonempty text')
    return value


def _keys(value, required):
    _require(type(value) is dict and set(value) == required, 'Closed metadata fields')


def _same(left, right):
    """Typed metadata equality: True must never equal a recorded integer one."""
    if type(left) is not type(right): return False
    if type(left) is dict:
        return set(left) == set(right) and all(_same(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same(a, b) for a,b in zip(left, right))
    return left == right


def _plain(value):
    """Reject user-defined objects before deepcopy can invoke their callbacks."""
    remaining = [4096]
    def walk(item, depth):
        remaining[0] -= 1
        _require(depth <= 12 and remaining[0] >= 0, 'Bounded plain metadata tree')
        if type(item) is dict:
            for key, member in item.items():
                _require(type(key) is str and len(key) <= 160, 'Plain bounded field name')
                walk(member, depth+1)
        elif type(item) is list:
            _require(len(item) <= 128, 'Bounded metadata list')
            for member in item: walk(member, depth+1)
        elif type(item) is str:
            _require(len(item) <= MAX_COMMANDLINE_CHARS*4, 'Bounded metadata string')
        else:
            _require(type(item) in (int, bool, type(None)), 'Only plain saved metadata values')
    walk(value, 0)


def _path(value):
    _text(value)
    drive, tail = ntpath.splitdrive(value)
    _require(len(drive) == 2 and drive[0].isalpha() and drive[1] == ':'
             and tail.startswith('\\') and '/' not in value
             and all(piece not in ('.', '..') for piece in tail.split('\\')),
             'Absolute bounded Win32 image path, without relative components')
    return ntpath.normcase(ntpath.normpath(value))


def validate_profile(profile):
    _plain(profile); _keys(profile, PROFILE_KEYS)
    _pid(profile['root_pid']); _pid(profile['root_parent_pid'])
    _require(profile['root_pid'] != profile['root_parent_pid'], 'Distinct original root and owner')
    _integer(profile['root_birth'], 1, (1 << 63)-1); _handle(profile['job_handle'])
    _path(profile['root_executable']); _path(profile['system_directory'])
    _text(profile['root_commandline'])
    return copy.deepcopy(profile)


def _timing(value):
    _keys(value, {'perf_counter_ns', 'qpc_frequency_hz', 'qpc_tick'})
    _integer(value['perf_counter_ns']); _integer(value['qpc_tick'])
    _integer(value['qpc_frequency_hz'], 1)


def _call(row, name, arguments, returned, values=None, last_error=0):
    expected = {'api', 'arguments', 'status', 'return_value', 'last_error'}
    if values is not None: expected.add('values')
    _keys(row, expected)
    _integer(row['return_value'], -(1 << 31)); _integer(row['last_error'], 0, (1 << 32)-1)
    _require(row['api'] == name and _same(row['arguments'], arguments)
             and row['status'] == 'RETURNED' and row['return_value'] == returned
             and row['last_error'] == last_error, 'Original ordered same-handle API result')
    if values is not None: _require(_same(row['values'], values), 'Original complete API output join')


def _close(row, handle, role):
    _keys(row, {'role', 'original_handle', 'before_handle_checked', 'close_attempted',
                'closed', 'after_invalid_handle', 'calls'})
    _handle(row['original_handle'])
    _require(row['original_handle'] == handle and row['role'] == role
             and row['before_handle_checked'] is True and row['close_attempted'] is True
             and row['closed'] is True and row['after_invalid_handle'] is True,
             'Original owned handle has complete checked close metadata')
    _require(type(row['calls']) is list and len(row['calls']) == 3, 'Exactly three close API observations')
    _call(row['calls'][0], 'GetHandleInformation.before', {'handle':handle}, 1, {'flags':0})
    _call(row['calls'][1], 'CloseHandle', {'handle':handle}, 1)
    _call(row['calls'][2], 'GetHandleInformation.after', {'handle':handle}, 0, last_error=6)


def _command(value, text):
    _keys(value, {'ntstatus', 'return_length', 'buffer_bytes', 'internal_unstable_class',
        'silent_fallback', 'length_bytes', 'maximum_length_bytes', 'buffer_offset',
        'commandline', 'raw_utf16_hex', 'status'})
    for key in ('return_length', 'buffer_bytes', 'length_bytes', 'maximum_length_bytes', 'buffer_offset'):
        _integer(value[key])
    _integer(value['ntstatus'], -(1 << 31), (1 << 31)-1)
    _integer(value['internal_unstable_class'])
    _text(text)
    _require(value['ntstatus'] == 0 and value['internal_unstable_class'] == 60
        and value['silent_fallback'] is False and value['status'] == 'OBSERVED_CURRENT_INTERNAL_COMMANDLINE'
        and value['commandline'] == text and 16 <= value['return_length'] <= value['buffer_bytes']
        <= 16+2*MAX_COMMANDLINE_CHARS and value['buffer_offset'] >= 16
        and 0 < value['length_bytes'] <= value['maximum_length_bytes'] <= 2*MAX_COMMANDLINE_CHARS
        and value['length_bytes'] % 2 == 0 and value['maximum_length_bytes'] % 2 == 0
        and value['buffer_offset']+value['maximum_length_bytes'] <= value['return_length'],
        'Complete bounded original local UTF16 command-line buffer, no fallback')
    raw_hex = value['raw_utf16_hex']
    _require(type(raw_hex) is str and len(raw_hex) == 2*value['length_bytes']
             and all(char in '0123456789abcdef' for char in raw_hex), 'Exact original UTF16 hexadecimal bytes')
    try:
        decoded = bytes.fromhex(raw_hex).decode('utf-16-le', 'strict')
    except UnicodeError as error:
        raise RoleValidationError('Invalid original strict UTF16 command line') from error
    _require(decoded == text, 'Raw original UTF16 and command-line text agree')


def _create(event, profile):
    identity = event['identity']; _keys(identity, _CREATE_KEYS)
    pid, tid, handle = _pid(identity['pid']), _pid(identity['tid']), _handle(identity['owned_query_handle'])
    birth = _integer(identity['native_create_time_100ns'], 1, (1 << 63)-1)
    parent = _pid(identity['parent_pid'])
    _integer(identity['sequence'], 1, MAX_EVENTS); _timing(identity['timing'])
    _handle(identity['os_debug_process_handle']); _handle(identity['os_debug_thread_handle'])
    for key in ('exit_code', 'terminal_exit_code', 'owned_query_access', 'rss_bytes'):
        _integer(identity[key])
    _integer(identity['terminal_native_create_time_100ns'], 1, (1 << 63)-1)
    _path(identity['executable']); _text(identity['commandline'])
    _require(identity['pid'] == event['pid'] and identity['tid'] == event['tid']
        and identity['sequence'] == event['sequence'] and identity['timing'] == event['timing']
        and identity['status'] == 'COMPLETE_NATIVE_CREATE_SNAPSHOT'
        and identity['owned_query_access'] == 0x410 and identity['os_debug_handles_owned_by_library'] is False
        and handle not in (identity['os_debug_process_handle'], identity['os_debug_thread_handle'])
        and identity['exit_code'] == identity['terminal_exit_code'] == 259
        and identity['terminal_native_create_time_100ns'] == birth and identity['in_original_job'] is True,
        'Complete original CREATE, separate duplicate, same native birth and active state')
    basic = identity['basic_information']
    _keys(basic, {'ntstatus', 'return_length', 'buffer_bytes', 'unique_process_id',
                 'parent_pid', 'exit_status', 'internal_api'})
    for key in ('ntstatus', 'return_length', 'buffer_bytes', 'unique_process_id', 'parent_pid', 'exit_status'):
        _integer(basic[key], -(1 << 31) if key == 'ntstatus' else 0)
    _require(basic == dict(ntstatus=0, return_length=48, buffer_bytes=48,
        unique_process_id=pid, parent_pid=parent, exit_status=259, internal_api=True)
        and basic['internal_api'] is True, 'Complete x64 Nt0 PID and parent observation')
    command = identity['commandline_observation']; _command(command, identity['commandline'])
    calls = identity['calls']; _require(type(calls) is list and len(calls) == 13, 'Exactly thirteen original CREATE calls')
    _call(calls[0], 'DuplicateHandle', dict(source_debug_handle=identity['os_debug_process_handle'],
        desired_access=0x410, inherited=False, options=0), 1)
    _require(calls[0]['arguments']['inherited'] is False, 'Noninheritable original duplicate')
    native = dict(pid=pid, native_create_time_100ns=birth, exit_code=259)
    _call(calls[1], 'GetProcessId', {'handle':handle}, pid)
    _call(calls[2], 'GetProcessTimes', {'handle':handle}, 1)
    _call(calls[3], 'GetExitCodeProcess', {'handle':handle}, 1, native)
    _call(calls[4], 'QueryFullProcessImageNameW', {'handle':handle, 'buffer_characters':32768}, 1)
    _call(calls[5], 'IsProcessInJob', {'process_handle':handle, 'job_handle':profile['job_handle']}, 1)
    _call(calls[6], 'NtQueryInformationProcess', {'handle':handle, 'information_class':0, 'buffer_bytes':48}, 0, basic)
    memory = calls[7].get('values'); _keys(memory, {'peak_working_set_bytes', 'working_set_bytes'})
    _integer(memory['peak_working_set_bytes']); _integer(memory['working_set_bytes'])
    _require(memory['peak_working_set_bytes'] >= memory['working_set_bytes'] == identity['rss_bytes'], 'Original RSS metadata')
    _call(calls[7], 'GetProcessMemoryInfo', {'handle':handle, 'buffer_bytes':72}, 1, memory)
    first = calls[8].get('values'); _keys(first, {'ntstatus', 'return_length', 'internal_unstable_class'})
    _integer(first['ntstatus'], -(1 << 31), (1 << 31)-1); _integer(first['return_length'], 16, 16+2*MAX_COMMANDLINE_CHARS); _integer(first['internal_unstable_class'])
    _require(first['ntstatus'] in (-1073741820, -1073741789)
             and first['internal_unstable_class'] == 60 and first['return_length'] == command['buffer_bytes'], 'Original bounded Nt60 size query')
    _call(calls[8], 'NtQueryInformationProcess', {'handle':handle, 'information_class':60, 'buffer_bytes':0}, first['ntstatus'], first)
    _call(calls[9], 'NtQueryInformationProcess', {'handle':handle, 'information_class':60, 'buffer_bytes':command['buffer_bytes']}, 0, command)
    _call(calls[10], 'GetProcessId', {'handle':handle}, pid)
    _call(calls[11], 'GetProcessTimes', {'handle':handle}, 1)
    _call(calls[12], 'GetExitCodeProcess', {'handle':handle}, 1, native)
    return identity


class NativeRoleLedger:
    def __init__(self, profile):
        _require(type(self) is NativeRoleLedger, 'Exact metadata ledger type')
        self.profile = validate_profile(profile)
        self.processes = []; self.live = {}; self.pending = None; self.history = []
        self.last_timing = None; self.first_error = None; self.first_failure = None
        self.completed = False

    def _guard(self):
        _require(type(self) is NativeRoleLedger, 'Exact metadata ledger type')
        if self.first_error is not None: raise self.first_error

    def _failed(self, stage, error):
        if self.first_error is None:
            self.first_error = error
            self.first_failure = dict(stage=stage, type=type(error).__name__, message=str(error)[:1024],
                pending_sequence=None if self.pending is None else self.pending['sequence'])

    def observe_before_continue(self, event):
        self._guard()
        try:
            _require(not self.completed and self.pending is None and len(self.history) < MAX_EVENTS,
                     'One uncontinued event and fixed history cap')
            _plain(event); _require(type(event) is dict, 'Exact saved pre-Continue event')
            code = _integer(event.get('code'), 1, 9)
            expected = set(_COMMON)
            if code == 3: expected.add('identity')
            if code == 5: expected.add('exit_observation')
            if code == 1: expected.add('exception')
            if 'image_file_close_attempted' in event or 'image_file_close' in event:
                _require(code in (3, 6), 'Image-file close only on CREATE or LOAD_DLL')
                expected |= {'image_file_close_attempted', 'image_file_close'}
            _keys(event, expected)
            _pid(event['pid']); _pid(event['tid']); _integer(event['sequence'], 1, MAX_EVENTS)
            _integer(event['continue_attempts']); _integer(event['continue_status']); _timing(event['timing'])
            _require(event['sequence'] == len(self.history)+1 and event['type'] == EVENT_NAMES[code]
                and event['capture_status'] == 'RETURNED' and event['continue_attempts'] == 0
                and event['continued'] is False and event['observation_only'] is True
                and event['actual_authority'] is False and code != 9, 'Complete original pre-Continue metadata only')
            if self.last_timing is not None:
                _require(event['timing']['qpc_frequency_hz'] == self.last_timing['qpc_frequency_hz']
                    and event['timing']['qpc_tick'] >= self.last_timing['qpc_tick']
                    and event['timing']['perf_counter_ns'] >= self.last_timing['perf_counter_ns'], 'One original nonregressing saved clock stream')
            pid, tid = event['pid'], event['tid']
            if code == 3:
                identity = _create(event, self.profile)
                _require(pid not in self.live and len(self.processes) < MAX_ROLES, 'Distinct bounded original process generation')
                _require(all(identity['owned_query_handle'] != row['owned_query_handle']
                             for row in self.live.values()), 'Distinct original live process query duplicates')
                role = 'ROOT' if not self.processes else 'CMD_VERSION_QUERY' if len(self.processes) == 1 else 'CONHOST'
                if role == 'ROOT':
                    _require(pid == self.profile['root_pid'] and identity['native_create_time_100ns'] == self.profile['root_birth']
                        and identity['parent_pid'] == self.profile['root_parent_pid']
                        and _path(identity['executable']) == _path(self.profile['root_executable'])
                        and identity['commandline'] == self.profile['root_commandline'], 'Exact original root identity and command line')
                    parent_birth = None
                else:
                    parent_role = 'ROOT' if role == 'CMD_VERSION_QUERY' else 'CMD_VERSION_QUERY'
                    parent_rows = [row for row in self.live.values() if row['role'] == parent_role and not row['exit_pending']]
                    _require(len(parent_rows) == 1, 'New child requires its already verified live original parent')
                    parent = parent_rows[0]; parent_birth = parent['birth']
                    _require(identity['parent_pid'] == parent['pid'] and identity['native_create_time_100ns'] > parent_birth,
                             'Original child parent PID, native parent birth and birth order')
                    image = ntpath.join(self.profile['system_directory'], 'cmd.exe' if role == 'CMD_VERSION_QUERY' else 'conhost.exe')
                    _require(_path(identity['executable']) == _path(image), 'Exact System32 role image, never basename-only')
                    text = identity['commandline']; suffix = ' /c "ver"' if role == 'CMD_VERSION_QUERY' else ' 0x4'
                    _require(text.endswith(suffix), 'Exact bounded role arguments without extra commands')
                    prefix = text[:-len(suffix)]
                    if role == 'CONHOST':
                        _require(prefix.startswith('\\??\\'), 'Original native conhost command-line prefix')
                        prefix = prefix[4:]
                    _require(_path(prefix) == _path(image), 'Command-line executable joins the exact native role image')
                _require(all(identity['native_create_time_100ns'] != row['birth'] and pid != row['pid']
                             for row in self.processes), 'No PID or birth reuse across the fixed three-role history')
                row = dict(role=role, pid=pid, birth=identity['native_create_time_100ns'], parent_pid=identity['parent_pid'],
                    parent_birth=parent_birth, create_sequence=event['sequence'], exit_sequence=None,
                    create_continue_verified=False, exit_continue_verified=False, exit_pending=False,
                    owned_query_handle=identity['owned_query_handle'], exit_code=None, owned_query_close=None,
                    create_identity=copy.deepcopy(identity), threads={tid}, initial_breakpoint_seen=False)
                self.processes.append(row); self.live[pid] = row
            else:
                _require(pid in self.live and self.live[pid]['create_continue_verified']
                    and not self.live[pid]['exit_pending'], 'Event belongs to a live fully CREATE-admitted process')
                row = self.live[pid]
                if code == 2:
                    _require(tid not in row['threads'], 'Distinct new thread event in the admitted process')
                else: _require(tid in row['threads'], 'Original initial or previously CREATE_THREAD-admitted thread')
                if code == 5:
                    value = event['exit_observation']; _keys(value, _EXIT_KEYS)
                    for key in ('pid', 'tid'): _pid(value[key])
                    for key in ('sequence', 'exit_code', 'native_exit_code', 'native_create_time_100ns', 'owned_query_handle'): _integer(value[key])
                    _timing(value['timing'])
                    _require(value['pid'] == pid and value['tid'] == tid and value['sequence'] == event['sequence']
                        and value['timing'] == event['timing'] and value['status'] == 'COMPLETE_NATIVE_EXIT_SNAPSHOT'
                        and value['native_create_time_100ns'] == row['birth']
                        and value['owned_query_handle'] == row['owned_query_handle']
                        and value['exit_code'] == value['native_exit_code']
                        and value['exit_code'] in ((0, 2) if row['role'] == 'ROOT' else (0,)), 'Same original role birth/held handle and permitted terminal exit')
                    _require(type(value['calls']) is list and len(value['calls']) == 3, 'Exactly three original EXIT calls')
                    handle = row['owned_query_handle']
                    _call(value['calls'][0], 'GetProcessId', {'handle':handle}, pid)
                    _call(value['calls'][1], 'GetProcessTimes', {'handle':handle}, 1)
                    _call(value['calls'][2], 'GetExitCodeProcess', {'handle':handle}, 1,
                          dict(pid=pid, native_create_time_100ns=row['birth'], exit_code=value['exit_code']))
                    row.update(exit_pending=True, exit_sequence=event['sequence'], exit_code=value['exit_code'])
                elif code == 1:
                    value = event['exception']; _keys(value, {'code', 'first_chance', 'initial_breakpoint', 'address', 'parameter_count'})
                    _integer(value['code'], 0, (1 << 32)-1); _integer(value['first_chance'], 0, 1)
                    _integer(value['address']); _integer(value['parameter_count'], 0, 15)
                    initial = value['code'] == 0x80000003 and value['first_chance'] == 1 and not row['initial_breakpoint_seen']
                    _require(type(value['initial_breakpoint']) is bool and value['initial_breakpoint'] is initial
                        and event['continue_status'] == (DBG_CONTINUE if initial else DBG_EXCEPTION_NOT_HANDLED), 'Original first breakpoint and other-exception continuation policy')
                    if initial: row['initial_breakpoint_seen'] = True
            if code != 1: _require(event['continue_status'] == DBG_CONTINUE, 'Original ordinary event continuation status')
            if 'image_file_close' in event:
                _require(event['image_file_close_attempted'] is True, 'Original image-file close was attempted')
                image_close = event['image_file_close']
                _require(type(image_close) is dict, 'Original image-file close metadata')
                _close(image_close, _handle(image_close.get('original_handle')), 'CREATE_IMAGE_FILE' if code == 3 else 'LOAD_DLL_IMAGE_FILE')
            self.pending = copy.deepcopy(event)
            self.last_timing = copy.deepcopy(event['timing'])
            return dict(sequence=event['sequence'], accepted_before_continue=True, actual_authority=False)
        except BaseException as error:
            self._failed('observe_before_continue', error); raise

    def observe_after_continue(self, final_event):
        self._guard()
        try:
            _require(self.pending is not None, 'One original pending event must precede final Continue')
            _plain(final_event); before = self.pending; code = before['code']
            expected = set(before) | {'continue_calls'}
            if code == 5: expected |= {'owned_query_close', 'os_debug_handle_close_source'}
            _keys(final_event, expected)
            for key in before:
                if key not in ('continue_attempts', 'continued'):
                    _require(_same(final_event[key], before[key]), 'Final Continue retains exactly the original saved pre-event metadata')
            _integer(final_event['continue_attempts'])
            _require(final_event['continue_attempts'] == 1 and final_event['continued'] is True
                and type(final_event['continue_calls']) is list and len(final_event['continue_calls']) == 1,
                'One successful original Continue attempt')
            _call(final_event['continue_calls'][0], 'ContinueDebugEvent',
                dict(pid=before['pid'], tid=before['tid'], status=before['continue_status']), 1)
            row = self.live[before['pid']]
            if code == 3: row['create_continue_verified'] = True
            elif code == 2: row['threads'].add(before['tid'])
            elif code == 4: row['threads'].remove(before['tid'])
            elif code == 5:
                _require(final_event['os_debug_handle_close_source'] == 'DOCUMENTED_EXIT_CONTINUE_CONTRACT', 'OS debug handles are not library-owned closes')
                _close(final_event['owned_query_close'], row['owned_query_handle'], 'OWNED_QUERY_AFTER_EXIT_CONTINUE')
                row.update(exit_continue_verified=True, exit_pending=False,
                    owned_query_close=copy.deepcopy(final_event['owned_query_close']))
                row['threads'].clear(); del self.live[before['pid']]
            self.history.append(dict(sequence=before['sequence'], type=before['type'], pid=before['pid'], tid=before['tid'],
                process_birth=row['birth'], continue_status=before['continue_status'], continued=True))
            self.pending = None
            return dict(sequence=before['sequence'], accepted_after_continue=True, actual_authority=False)
        except BaseException as error:
            self._failed('observe_after_continue', error); raise

    def require_members(self, member_ids):
        self._guard()
        try:
            _require(type(member_ids) is list and len(member_ids) <= MAX_ROLES, 'Exact bounded current Job member metadata')
            for pid in member_ids: _pid(pid)
            _require(len(set(member_ids)) == len(member_ids) and set(member_ids) <= set(self.live),
                'Current members are a subset of this ledger current verified CREATE generations')
            return dict(member_ids=list(member_ids), metadata_members_joined=True, actual_authority=False)
        except BaseException as error:
            self._failed('require_members', error); raise

    def require_complete(self):
        self._guard()
        try:
            _require(self.pending is None and not self.live and 1 <= len(self.processes) <= MAX_ROLES
                and all(row['create_continue_verified'] and row['exit_continue_verified']
                        and row['owned_query_close'] is not None for row in self.processes),
                'All observed original optional role CREATE/EXIT/Continue pairs including ROOT, never merely an empty Job')
            self.completed = True
            return self.receipt()
        except BaseException as error:
            self._failed('require_complete', error); raise

    def receipt(self):
        _require(type(self) is NativeRoleLedger, 'Exact metadata ledger type')
        roles = [{key:copy.deepcopy(value) for key,value in row.items()
                  if key not in ('threads', 'initial_breakpoint_seen')} for row in self.processes]
        return dict(schema=SCHEMA, status='FAIL_METADATA_NATIVE_PROCESS_ROLES' if self.first_error is not None
            else 'PASS_METADATA_NATIVE_PROCESS_ROLES_ONLY' if self.completed else 'METADATA_NATIVE_PROCESS_ROLES_PENDING',
            profile=copy.deepcopy(self.profile), process_roles=roles,
            live_processes=[dict(pid=row['pid'], birth=row['birth'], role=row['role'],
                exit_pending=row['exit_pending'], thread_ids=sorted(row['threads'])) for row in self.live.values()],
            pending_event=copy.deepcopy(self.pending), event_count=len(self.history)+(self.pending is not None),
            continued_event_count=len(self.history), event_history=copy.deepcopy(self.history),
            first_failure=copy.deepcopy(self.first_failure), complete=self.completed and self.first_error is None,
            actual_authority=False, execution_authorized=False, model_authority=False,
            reference_authority=False, research_admission=False, scientific_completion=False,
            input_scope='EVENT_METADATA_ONLY_EXTERNAL_NATIVE_OR_RAW_CUSTODY_REQUIRED',
            profile_provenance_verified=False, event_origin_authenticated=False,
            image_bytes_authenticated=False, ledger_state_tamper_proof=False,
            fixture_or_saved_metadata_is_not_execution_custody=True,
            live_native_observation_performed=False, custody_or_capability_issued=False,
            root_exit_two_does_not_mean_import_pass=True)


def describe():
    return dict(schema=SCHEMA, default_io=0, native_calls=0, process_launches=0,
        jobs_created=0, framework_imports=0, actual_authority=False, execution_authorized=False,
        research_admission=False, scientific_completion=False, maximum_events=MAX_EVENTS,
        minimum_roles=1, maximum_roles=MAX_ROLES, roles=['ROOT', 'CMD_VERSION_QUERY', 'CONHOST'],
        root_only_can_complete_role_metadata=True, optional_children_never_grant_model_authority=True, profile_fields=sorted(PROFILE_KEYS), input_scope='EVENT_METADATA_ONLY_EXTERNAL_NATIVE_OR_RAW_CUSTODY_REQUIRED',
        profile_system_directory_requires_external_origin_binding=True,
        image_bytes_authenticated=False, ledger_state_tamper_proof=False,
        canonical_model_init_connected=False)
