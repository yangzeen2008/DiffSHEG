"""Ten CPU controls with synthetic kernel/query functions, no native API calls.

ctypes is used only for in-memory layouts. Original native birth/identity/check
helpers receive fake APIs. No process is launched, no real handle is opened,
and no mock receipt can register a Job, entry, model or research capability.
"""
import copy
import ctypes
from pathlib import Path
import types
import unittest
from unittest import mock

from assets import development_sampling_process_observer_v1 as observer


PID = 31415
HANDLE = 27182
BIRTH = 134000000000000001


class PrimaryStop(BaseException):
    pass


class FileTime(ctypes.Structure):
    _fields_ = [('dwLowDateTime', ctypes.c_uint32), ('dwHighDateTime', ctypes.c_uint32)]


class SyntheticC:
    def __getattr__(self, name):
        return getattr(ctypes, name)
    def get_last_error(self):
        return 6
    def WinError(self, error):
        return OSError(error, 'synthetic checked native failure')


class SyntheticKernel:
    def __init__(self):
        self.calls = []
        self.pid, self.birth, self.exit_code = PID, BIRTH, 259
        self.open_result, self.close_result, self.times_result = HANDLE, 1, 1
        self.close_error = None

    def OpenProcess(self, access, inherited, pid):
        self.calls.append(('OpenProcess', access, inherited, pid))
        return self.open_result

    def GetProcessId(self, handle):
        self.calls.append(('GetProcessId', handle.value))
        return self.pid

    def GetProcessTimes(self, handle, birth, exit_time, kernel, user):
        self.calls.append(('GetProcessTimes', handle.value))
        birth._obj.dwHighDateTime = self.birth >> 32
        birth._obj.dwLowDateTime = self.birth & ((1 << 32) - 1)
        return self.times_result

    def GetExitCodeProcess(self, handle, code):
        self.calls.append(('GetExitCodeProcess', handle.value))
        code._obj.value = self.exit_code
        return 1

    def CloseHandle(self, handle):
        self.calls.append(('CloseHandle', handle.value))
        if self.close_error is not None:
            raise self.close_error
        return self.close_result


class SyntheticProcess:
    def __init__(self, pid, *, image='C:\\synthetic\\python.exe', argv=None, rss=4096):
        self.pid, self.image, self.argv, self.rss = pid, image, ['synthetic'] if argv is None else argv, rss
        self.calls = []
    def create_time(self):
        self.calls.append('create_time');return 1234.5
    def exe(self):
        self.calls.append('exe');return self.image
    def ppid(self):
        raise AssertionError('whole-machine psutil ppid_map must never be used')
    def cmdline(self):
        self.calls.append('cmdline');return list(self.argv)
    def memory_info(self):
        self.calls.append('memory_info');return types.SimpleNamespace(rss=self.rss)


class SyntheticPsutil:
    def __init__(self):
        self.processes = []
        self.image = 'C:\\synthetic\\python.exe'
    def Process(self, pid):
        process = SyntheticProcess(pid, image=self.image)
        self.processes.append(process)
        return process


class SyntheticQuery:
    def __init__(self, kernel):
        self.kernel, self.calls = kernel, []
        self.status, self.pid, self.parent, self.exit_status = 0, PID, 222, 259
        self.length_delta, self.after, self.failure = 0, None, None
    def __call__(self, handle, information_class, output, byte_count, returned):
        self.calls.append((handle.value, information_class, byte_count))
        if self.failure is not None:
            raise self.failure
        output._obj.UniqueProcessId = self.pid
        output._obj.InheritedFromUniqueProcessId = self.parent
        output._obj.ExitStatus = self.exit_status
        returned._obj.value = byte_count + self.length_delta
        if self.after is not None:
            self.after(self.kernel)
        return self.status


class ProcessObserverChecks(unittest.TestCase):
    def fixture(self):
        kernel, psutil = SyntheticKernel(), SyntheticPsutil()
        c = SyntheticC()
        w = types.SimpleNamespace(HANDLE=ctypes.c_void_p, DWORD=ctypes.c_uint32, FILETIME=FileTime)
        structure, layout = observer._layout(ctypes)
        query = SyntheticQuery(kernel)
        fake_query_api = (ctypes, structure, query, copy.deepcopy(layout), None)
        return psutil, (c, w, kernel), query, fake_query_api

    def query_patch(self, fake_api):
        return mock.patch.object(observer, '_load_query_api', return_value=fake_api)

    def assert_closed_once(self, kernel):
        self.assertEqual([row for row in kernel.calls if row[0] == 'CloseHandle'], [('CloseHandle', HANDLE)])

    def test_success_keeps_original_observation_and_same_handle_full_receipt(self):
        psutil, api, query, fake = self.fixture()
        with self.query_patch(fake):
            result, facts = observer.observe_process_with_receipt(psutil, api, PID)
        identity, argv, rss = result
        self.assertEqual(identity, dict(pid=PID, create_time=1234.5, executable='C:\\synthetic\\python.exe',
            parent_pid=222, native_create_time_100ns=BIRTH))
        self.assertEqual((argv, rss), (['synthetic'], 4096))
        self.assertEqual(query.calls, [(HANDLE, 0, fake[3]['bytes'])])
        self.assertEqual(api[2].calls[0], ('OpenProcess', 0x1000, False, PID))
        self.assert_closed_once(api[2])
        self.assertEqual(psutil.processes[0].calls, ['create_time', 'exe', 'cmdline', 'memory_info'])
        self.assertEqual(facts['native_birth_before'], BIRTH)
        self.assertEqual(facts['native_birth_after'], BIRTH)
        self.assertEqual(facts['native_birth_after_observer'], BIRTH)
        self.assertIs(facts['actual_authority'], False)
        self.assertIs(facts['process_values_cached'], False)
        self.assertIs(facts['fallback_used'], False)

    def test_pure_result_and_layout_reject_weak_types_partial_or_foreign_values(self):
        for bits, size in ((32, 24), (64, 48)):
            value = dict(ntstatus=0, return_length=size, buffer_bytes=size,
                unique_process_id=PID, parent_pid=0, exit_status=259)
            original = copy.deepcopy(value)
            self.assertEqual(observer.validate_basic_information_result(value, expected_pid=PID, pointer_bits=bits), value)
            self.assertEqual(value, original)
            for key, invalid in (('ntstatus', True), ('ntstatus', 1), ('ntstatus', -1073741790),
                    ('return_length', size-1), ('return_length', True), ('buffer_bytes', size+8),
                    ('unique_process_id', PID+1), ('unique_process_id', True), ('parent_pid', True),
                    ('parent_pid', -1), ('parent_pid', 1<<32), ('exit_status', True), ('exit_status', 0)):
                with self.subTest(bits=bits,key=key,invalid=invalid):
                    bad=copy.deepcopy(value);bad[key]=invalid
                    with self.assertRaises(observer.ProcessObservationError):
                        observer.validate_basic_information_result(bad, expected_pid=PID, pointer_bits=bits)
        _, layout = observer._layout(ctypes)
        self.assertEqual(layout['bytes'], 48 if ctypes.sizeof(ctypes.c_void_p)==8 else 24)
        self.assertEqual(layout['ntstatus_bytes'],4)
        self.assertEqual(layout['ulong_bytes'],4)
        with self.assertRaises(observer.ProcessObservationError):
            observer.validate_basic_information_result(original,expected_pid=True,pointer_bits=64)
        with self.assertRaises(observer.ProcessObservationError):
            observer._expected_layout(True)
        with self.assertRaises(observer.ProcessObservationError):
            observer._expected_layout(128)

    def test_native_failure_partial_length_and_pid_mismatch_close_without_fallback(self):
        for mutation in ('status','short','wrongpid','inactive'):
            with self.subTest(mutation=mutation):
                psutil, api, query, fake = self.fixture()
                if mutation=='status':query.status=-1073741790
                if mutation=='short':query.length_delta=-1
                if mutation=='wrongpid':query.pid=PID+1
                if mutation=='inactive':query.exit_status=0
                with self.query_patch(fake), self.assertRaises(observer.ProcessObservationError) as caught:
                    observer.observe_process(psutil,api,PID)
                self.assert_closed_once(api[2])
                self.assertEqual(len(query.calls),1)
                self.assertEqual(len([r for r in api[2].calls if r[0]=='OpenProcess']),1)
                self.assertEqual(caught.exception.process_basic_information_receipt['status'],'PARENT_QUERY_FAILED')
                self.assertIs(caught.exception.process_basic_information_receipt['fallback_used'],False)

    def test_native_birth_pid_or_activity_drift_after_query_is_rejected(self):
        for field,value in (('birth',BIRTH+1),('pid',PID+1),('exit_code',0)):
            with self.subTest(field=field):
                psutil, api, query, fake = self.fixture()
                query.after=lambda kernel,field=field,value=value:setattr(kernel,field,value)
                with self.query_patch(fake), self.assertRaises(ValueError):
                    observer.observe_process(psutil,api,PID)
                self.assert_closed_once(api[2])
                self.assertEqual(len(query.calls),1)

    def test_repeated_observation_has_fresh_parent_image_process_and_native_checks(self):
        psutil,api,query,fake=self.fixture()
        with self.query_patch(fake):
            first=observer.observe_process(psutil,api,PID)
            query.parent=333;psutil.image='C:\\fresh\\python.exe'
            second=observer.observe_process(psutil,api,PID)
        self.assertEqual(first[0]['parent_pid'],222)
        self.assertEqual(second[0]['parent_pid'],333)
        self.assertEqual(second[0]['executable'],'C:\\fresh\\python.exe')
        self.assertIsNot(psutil.processes[0],psutil.processes[1])
        self.assertEqual(len(query.calls),2)
        self.assertEqual(len([r for r in api[2].calls if r[0]=='GetProcessTimes']),8)
        self.assertEqual(len([r for r in api[2].calls if r[0]=='GetExitCodeProcess']),8)
        self.assertEqual(len([r for r in api[2].calls if r[0]=='CloseHandle']),2)

    def test_borrowed_original_handle_is_checked_but_never_closed_or_reopened(self):
        psutil,api,query,fake=self.fixture()
        with self.query_patch(fake):
            result,facts=observer.observe_process_with_receipt(psutil,api,PID,handle=HANDLE)
        self.assertEqual(result[0]['parent_pid'],222)
        self.assertEqual(facts['original_handle'],HANDLE)
        self.assertFalse([r for r in api[2].calls if r[0] in ('OpenProcess','CloseHandle')])
        query.status=-1
        with self.query_patch(fake),self.assertRaises(observer.ProcessObservationError):
            observer.observe_process(psutil,api,PID,handle=HANDLE)
        self.assertFalse([r for r in api[2].calls if r[0] in ('OpenProcess','CloseHandle')])

    def test_primary_baseexception_survives_secondary_close_failure_without_retry(self):
        psutil,api,query,fake=self.fixture()
        primary=PrimaryStop('synthetic first stop');secondary=RuntimeError('synthetic close failure')
        query.failure=primary;api[2].close_error=secondary
        with self.query_patch(fake),self.assertRaises(PrimaryStop) as caught:
            observer.observe_process_with_receipt(psutil,api,PID)
        self.assertIs(caught.exception,primary)
        self.assert_closed_once(api[2])
        self.assertEqual(primary.native_observer_close_failure['primary_failure_type'],'PrimaryStop')
        self.assertEqual(primary.native_observer_close_failure['close_failure_type'],'RuntimeError')
        self.assertIs(primary.native_observer_close_failure['close_handle_checked'],False)
        self.assertEqual(primary.process_basic_information_receipt['status'],'PARENT_QUERY_FAILED')

    def test_checked_kernel_and_close_errors_never_return_success_metadata(self):
        for failure in ('open','birth','close'):
            with self.subTest(failure=failure):
                psutil,api,query,fake=self.fixture()
                if failure=='open':api[2].open_result=0
                if failure=='birth':api[2].times_result=0
                if failure=='close':api[2].close_result=0
                with self.query_patch(fake),self.assertRaises(OSError):
                    observer.observe_process_with_receipt(psutil,api,PID)
                if failure=='open':
                    self.assertFalse(query.calls)
                    self.assertFalse([r for r in api[2].calls if r[0]=='CloseHandle'])
                else:self.assert_closed_once(api[2])

    def test_unsupported_loader_and_terminal_exit_keep_original_owned_cleanup(self):
        psutil,api,query,fake=self.fixture()
        primary=observer.ProcessObservationError('unsupported fixed native signature')
        with mock.patch.object(observer,'_load_query_api',side_effect=primary),self.assertRaises(observer.ProcessObservationError) as caught:
            observer.observe_process(psutil,api,PID)
        self.assertIs(caught.exception,primary)
        self.assert_closed_once(api[2])
        psutil,api,query,fake=self.fixture()
        original=psutil.Process
        def process_factory(pid):
            process=original(pid)
            def memory_info():
                api[2].exit_code=0
                return types.SimpleNamespace(rss=4096)
            process.memory_info=memory_info
            return process
        psutil.Process=process_factory
        with self.query_patch(fake),self.assertRaises(ValueError):
            observer.observe_process(psutil,api,PID)
        self.assert_closed_once(api[2])

    def test_default_and_bad_inputs_reject_before_any_loader_or_process_io(self):
        psutil,api,query,fake=self.fixture()
        with mock.patch.object(observer,'_native',side_effect=AssertionError('native module accessed')) as native, \
             mock.patch.object(observer,'_load_query_api',side_effect=AssertionError('native API loader')) as loader, \
             mock.patch.object(Path,'open',side_effect=AssertionError('file read')):
            value=observer.describe()
            self.assertIs(value['actual_authority'],False)
            self.assertEqual(value['default_native_calls'],0)
            for bad in (True,False,0,-1,1<<32,1.5,'31415'):
                with self.subTest(bad=bad),self.assertRaises(observer.ProcessObservationError):
                    observer.observe_process(psutil,api,bad)
            for bad in (True,False,0,-1,1.5,'27182',
                        *((1 << bits) - offset for bits in (32,64) for offset in range(1,6))):
                with self.subTest(handle=bad),self.assertRaises(observer.ProcessObservationError):
                    observer.observe_process(psutil,api,PID,handle=bad)
            with self.assertRaises(observer.ProcessObservationError):
                observer.query_parent_pid(api,HANDLE,PID,expected_birth=True)
            self.assertEqual(psutil.processes,[])
            native.assert_not_called();loader.assert_not_called()
