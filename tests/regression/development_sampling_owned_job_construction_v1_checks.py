"""Closed fake-API controls for original and owned Job construction source.

The original helper class is extracted from bound raw/AST, never imported.
No control invokes Native, creates a process, or certifies physical release.
"""
import ast
import builtins
import copy
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import stat
import types
import unittest

ROOT = Path(__file__).absolute().parents[2]
SOURCE = 'assets/development_sampling_owned_job_construction_v1.py'
HELPER = 'utils/rollout_process_supervisor.py'
HELPER_BYTES = 34068
HELPER_SHA = '3e97665cd91d46aacd975da1d4d0cb093fcaa31f680688d4b47bcf6fcedf5a4a'
CASE_FACTS = {}


def _raw(path):
    path = ROOT / path
    before = path.lstat()
    def identity(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= 1 << 20:
        raise ValueError('Bounded plain source')
    with path.open('rb') as stream:
        if identity(os.fstat(stream.fileno())) != identity(before):
            raise ValueError('Opened source identity')
        raw = stream.read(before.st_size + 1)
        if identity(os.fstat(stream.fileno())) != identity(before):
            raise ValueError('Held source changed')
    if identity(path.lstat()) != identity(before) or len(raw) != before.st_size:
        raise ValueError('Source path changed')
    return raw


def _save(name, **facts):
    if name in CASE_FACTS:
        raise ValueError('One fact row per named fresh control')
    CASE_FACTS[name] = dict(fixture_only=True, closed_fake_api=True,
        CPU_control_only=True, synthetic_only=True,
        native_calls=0, process_launches=0, model_calls=0, gpu_calls=0,
        resource_release_certified=False, physical_resource_release_certified=False, releasecert=False,
        actual_authority=False, can_launch=False, **facts)


class _FakeFunction:
    def __init__(self, fixture, name):
        self.fixture, self.name = fixture, name

    def __call__(self, *args):
        return self.fixture.call(self.name, args)


class _Fixture:
    def __init__(self, *, create=301, configure=1, close=(1,)):
        self.create, self.configure, self.closes = create, configure, list(close)
        self.trace, self.last_error = [], 0
        self.create_error = OSError('scripted CreateJob failure')
        self.configure_error = OSError('scripted SetInformation failure')
        self.close_error = OSError('scripted checked CloseHandle failure')
        self.errors = {44:self.create_error, 55:self.configure_error, 66:self.close_error}
        self.kernel = types.SimpleNamespace(**{name:_FakeFunction(self, name) for name in (
            'CreateJobObjectW','SetInformationJobObject','QueryInformationJobObject',
            'AssignProcessToJobObject','TerminateJobObject','CloseHandle',
            'OpenProcess','GetExitCodeProcess')})
        self.psapi = types.SimpleNamespace(GetProcessMemoryInfo=_FakeFunction(self, 'GetProcessMemoryInfo'))
        self.ctypes = types.SimpleNamespace(**{name:getattr(ctypes,name) for name in (
            'Structure','c_longlong','c_size_t','c_ulonglong','c_void_p','c_int',
            'POINTER','byref','sizeof')})
        self.ctypes.wintypes = wintypes
        self.ctypes.WinDLL = self.dll
        self.ctypes.WinError = self.win_error
        self.ctypes.set_last_error = self.set_last_error
        self.ctypes.get_last_error = lambda:self.last_error

    def set_last_error(self, value):
        self.last_error = value

    def win_error(self, code):
        if code not in self.errors:
            raise AssertionError('Unexpected scripted last-error code')
        return self.errors[code]

    def dll(self, name, **kwargs):
        if kwargs != dict(use_last_error=True) or name not in ('kernel32','psapi'):
            raise AssertionError('Closed original DLL constructor arguments')
        self.trace.append(dict(api='WinDLL', name=name, use_last_error=True))
        return self.kernel if name == 'kernel32' else self.psapi

    def call(self, name, args):
        row = dict(api=name, argument_count=len(args))
        self.trace.append(row)
        if name == 'CreateJobObjectW':
            if args != (None,None):
                raise AssertionError('Original unnamed Job arguments')
            if not self.create:
                self.last_error = 44
            return self.create
        if name == 'SetInformationJobObject':
            if args[0] != self.create or args[1] != 9 or len(args) != 4:
                raise AssertionError('Original extended-limit arguments')
            limits = args[2]._obj
            if limits.BasicLimitInformation.LimitFlags != 0x2000 or args[3] != ctypes.sizeof(limits):
                raise AssertionError('Original KILL_ON_JOB_CLOSE configuration')
            row['kill_on_job_close'] = True
            if not self.configure:
                self.last_error = 55
            return self.configure
        if name == 'CloseHandle':
            value = getattr(args[0], 'value', args[0])
            if len(args) != 1 or value != self.create or not self.closes:
                raise AssertionError('Closed original-handle close script')
            result = self.closes.pop(0)
            if isinstance(result, BaseException):
                raise result
            if not result:
                self.last_error = 66
            return result
        raise AssertionError('Unexpected API call: ' + name)

    def imports(self, name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'ctypes' and level == 0:
            if fromlist and tuple(fromlist) != ('wintypes',):
                raise AssertionError('Closed original import names')
            return self.ctypes
        raise AssertionError('No other import is allowed in original helper control')

    def source_namespace(self):
        raw = _raw(HELPER)
        if len(raw) != HELPER_BYTES or hashlib.sha256(raw).hexdigest() != HELPER_SHA:
            raise ValueError('Original helper raw binding')
        tree = ast.parse(raw, filename=HELPER)
        selected = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == '_WindowsJob']
        if len(selected) != 1:
            raise ValueError('One original helper class')
        initializers = [node for node in selected[0].body if isinstance(node, ast.FunctionDef) and node.name == '__init__']
        if len(initializers) != 1:
            raise ValueError('One original initializer')
        self.initializer_ast_sha256 = hashlib.sha256(ast.dump(initializers[0], include_attributes=False).encode('utf8')).hexdigest()
        namespace = dict(__builtins__=dict(vars(builtins), __import__=self.imports))
        exec(compile(ast.Module(body=selected, type_ignores=[]), HELPER, 'exec'), namespace)
        return namespace

    def owned_namespace(self):
        original = self.source_namespace()
        raw = _raw(SOURCE)
        tree = ast.parse(raw, filename=SOURCE)
        # Execute current source definitions; skip its default-main branch.
        selected = [node for node in tree.body if not isinstance(node, ast.If)]
        namespace = dict(__name__='e227_closed_owned_job_source_control')
        exec(compile(ast.Module(body=selected, type_ignores=[]), SOURCE, 'exec'), namespace)
        namespace['_load_bound_helper'] = lambda:types.SimpleNamespace(_WindowsJob=original['_WindowsJob'])
        return namespace


class OwnedJobConstructionChecks(unittest.TestCase):
    def test_original_bound_initializer_double_failure_replaces_first_exception(self):
        f = _Fixture(configure=0, close=(0,))
        namespace = f.source_namespace()
        class OriginalChecked(namespace['_WindowsJob']):
            def close(self):
                if not self.kernel.CloseHandle(self.w.HANDLE(int(self.handle))):
                    raise self.ctypes.WinError(self.ctypes.get_last_error())
                self.handle = None
        with self.assertRaises(OSError) as caught:
            OriginalChecked()
        self.assertIs(caught.exception, f.close_error)
        self.assertIsNot(caught.exception, f.configure_error)
        _save(self._testMethodName, original_initializer_ast_sha256=f.initializer_ast_sha256,
            original_double_failure_masks_configuration_error=True, trace=f.trace)

    def test_success_keeps_original_initializer_arguments_and_checked_close(self):
        f = _Fixture()
        ns = f.owned_namespace()
        checks = []
        job = ns['create_owned_job'](check=lambda:checks.append('original_budget'))
        self.assertEqual(checks, ['original_budget','original_budget'])
        before = job.receipt()
        self.assertTrue(before['initializer_returned'])
        self.assertFalse(before['physical_handle_closed'])
        result = job.close()
        self.assertTrue(result['closed'])
        self.assertIsNone(job.handle)
        self.assertTrue(job.receipt()['physical_handle_closed'])
        with self.assertRaises(ValueError):
            job.close()
        _save(self._testMethodName, original_initializer_ast_sha256=f.initializer_ast_sha256,
            original_arguments_preserved=True, close=result, trace=f.trace)

    def test_CreateJob_failure_keeps_original_error_without_claiming_live_or_closed_handle(self):
        f = _Fixture(create=0, close=())
        ns = f.owned_namespace()
        with self.assertRaises(OSError) as caught:
            ns['create_owned_job'](check=lambda:None)
        self.assertIs(caught.exception, f.create_error)
        receipt = ns['construction_failure_receipt'](caught.exception)
        self.assertFalse(receipt['handle_created'])
        self.assertFalse(receipt['physical_handle_closed'])
        self.assertIsNone(ns['recover_failed_job'](caught.exception))
        self.assertFalse(any(row['api']=='CloseHandle' for row in f.trace))
        _save(self._testMethodName, failure_receipt=receipt, no_live_handle_recovery=True, trace=f.trace)

    def test_configuration_failure_checked_close_success_preserves_original_and_returns_no_live_recovery(self):
        f = _Fixture(configure=0, close=(1,))
        ns = f.owned_namespace()
        with self.assertRaises(OSError) as caught:
            ns['create_owned_job'](check=lambda:None)
        self.assertIs(caught.exception, f.configure_error)
        receipt = ns['construction_failure_receipt'](caught.exception)
        self.assertTrue(receipt['handle_created'])
        self.assertTrue(receipt['physical_handle_closed'])
        self.assertIsNone(receipt['constructor_close_secondary'])
        self.assertIsNone(ns['recover_failed_job'](caught.exception))
        _save(self._testMethodName, first_error_identity_preserved=True, failure_receipt=receipt, trace=f.trace)

    def test_double_failure_keeps_original_error_and_held_job_for_single_explicit_cleanup(self):
        f = _Fixture(configure=0, close=(0,1))
        ns = f.owned_namespace()
        with self.assertRaises(OSError) as caught:
            ns['create_owned_job'](check=lambda:None)
        self.assertIs(caught.exception, f.configure_error)
        receipt = ns['construction_failure_receipt'](caught.exception)
        self.assertFalse(receipt['physical_handle_closed'])
        self.assertEqual(receipt['constructor_close_secondary']['message'], str(f.close_error))
        job = ns['recover_failed_job'](caught.exception)
        self.assertEqual(job.handle, 301)
        result = job.close()
        self.assertEqual(result['phase'], 'recovery')
        self.assertTrue(result['closed'])
        with self.assertRaises(ValueError):
            ns['recover_failed_job'](caught.exception)
        with self.assertRaises(ValueError):
            job.close()
        _save(self._testMethodName, first_error_identity_preserved=True,
            constructor_failure_receipt=receipt, independent_cleanup_close=result, trace=f.trace)

    def test_post_initializer_budget_veto_keeps_allocated_job_under_original_error_identity(self):
        f = _Fixture(close=(1,))
        ns = f.owned_namespace()
        veto = RuntimeError('original caller budget veto')
        calls = []
        def check():
            calls.append(1)
            if len(calls) == 2:
                raise veto
        with self.assertRaises(RuntimeError) as caught:
            ns['create_owned_job'](check=check)
        self.assertIs(caught.exception, veto)
        receipt = ns['construction_failure_receipt'](veto)
        self.assertTrue(receipt['initializer_returned'])
        self.assertFalse(receipt['post_init_check_returned'])
        self.assertFalse(receipt['physical_handle_closed'])
        job = ns['recover_failed_job'](veto)
        self.assertTrue(job.close()['closed'])
        self.assertEqual(len(calls), 2)
        _save(self._testMethodName, first_error_identity_preserved=True,
            failed_after_initializer_receipt=receipt, caller_budget_never_retried=True, trace=f.trace)

    def test_recovery_close_false_remains_unknown_and_is_never_retried(self):
        f = _Fixture(configure=0, close=(0,0))
        ns = f.owned_namespace()
        with self.assertRaises(OSError) as caught:
            ns['create_owned_job'](check=lambda:None)
        job = ns['recover_failed_job'](caught.exception)
        with self.assertRaises(OSError) as close:
            job.close()
        self.assertIs(close.exception, f.close_error)
        self.assertEqual(job.handle, 301)
        receipt = job.receipt()
        self.assertFalse(receipt['physical_handle_closed'])
        with self.assertRaises(ValueError):
            job.close()
        _save(self._testMethodName, unknown_release_not_upgraded=True, failure_receipt=receipt, trace=f.trace)

    def test_JSON_copied_exception_and_forged_instance_cannot_recover_or_close(self):
        f = _Fixture(configure=0, close=(0,1))
        ns = f.owned_namespace()
        with self.assertRaises(OSError) as caught:
            ns['create_owned_job'](check=lambda:None)
        original = caught.exception
        receipt = ns['construction_failure_receipt'](original)
        fake = OSError(str(original))
        fake.owned_job_receipt = copy.deepcopy(receipt)
        for value in (json.loads(json.dumps(receipt)), fake, copy.copy(original)):
            with self.assertRaises(ValueError):
                ns['recover_failed_job'](value)
        job = ns['recover_failed_job'](original)
        forged = object.__new__(type(job))
        forged.__dict__.update(job.__dict__)
        with self.assertRaises(ValueError):
            forged.close()
        with self.assertRaises(ValueError):
            type(job)()
        with self.assertRaises(ValueError):
            copy.copy(job)
        with self.assertRaises(ValueError):
            copy.deepcopy(job)
        self.assertTrue(job.close()['closed'])
        _save(self._testMethodName, JSON_and_copy_not_private_custody=True, trace=f.trace)

    def test_constructor_close_python_exception_is_secondary_to_original_configuration_error(self):
        injected = RuntimeError('scripted CloseHandle Python call failure')
        f = _Fixture(configure=0, close=(injected,1))
        ns = f.owned_namespace()
        with self.assertRaises(OSError) as caught:
            ns['create_owned_job'](check=lambda:None)
        self.assertIs(caught.exception, f.configure_error)
        receipt = ns['construction_failure_receipt'](caught.exception)
        self.assertEqual(receipt['constructor_close_secondary']['message'], str(injected))
        self.assertFalse(receipt['physical_handle_closed'])
        self.assertTrue(ns['recover_failed_job'](caught.exception).close()['closed'])
        _save(self._testMethodName, first_error_identity_preserved=True, failure_receipt=receipt, trace=f.trace)

    def test_factory_repeated_entry_denies_before_original_check_or_native_constructor(self):
        f = _Fixture()
        ns = f.owned_namespace()
        job = ns['create_owned_job'](check=lambda:None)
        before = copy.deepcopy(f.trace)
        with self.assertRaises(ValueError):
            ns['create_owned_job'](check=lambda:(_ for _ in ()).throw(AssertionError('must not run')))
        self.assertEqual(f.trace, before)
        self.assertTrue(job.close()['closed'])
        _save(self._testMethodName, second_construction_before_IO_denied=True, trace=f.trace)

    def test_preallocation_budget_veto_consumes_attempt_without_recoverable_job(self):
        f = _Fixture()
        ns = f.owned_namespace()
        veto = RuntimeError('original preallocation budget veto')
        with self.assertRaises(RuntimeError) as caught:
            ns['create_owned_job'](check=lambda:(_ for _ in ()).throw(veto))
        self.assertIs(caught.exception, veto)
        self.assertEqual(f.trace, [])
        with self.assertRaises(ValueError):
            ns['recover_failed_job'](veto)
        with self.assertRaises(ValueError):
            ns['create_owned_job'](check=lambda:None)
        _save(self._testMethodName, no_allocated_handle_or_fake_close_claim=True, trace=f.trace)

    def test_default_description_and_receipts_grant_no_cleanup_budget_or_release_authority(self):
        f = _Fixture()
        ns = f.owned_namespace()
        description = ns['describe']()
        self.assertEqual(f.trace, [])
        self.assertEqual(description['native_calls'], 0)
        self.assertFalse(description['cleanup_horizon_extended'])
        self.assertFalse(description['resource_release_certified'])
        self.assertFalse(description['actual_authority'])
        job = ns['create_owned_job'](check=lambda:None)
        receipt = job.receipt()
        receipt['original_handle'] = 999
        self.assertEqual(job.receipt()['original_handle'], 301)
        self.assertFalse(job.receipt()['cleanup_budget_granted'])
        self.assertFalse(job.receipt()['resource_release_certified'])
        self.assertTrue(job.close()['closed'])
        _save(self._testMethodName, description=description,
            copied_metadata_cannot_mutate_custody=True, trace=f.trace)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(OwnedJobConstructionChecks))
    print(json.dumps(dict(schema='e227_owned_job_construction_case_facts_v1',
        case_facts=CASE_FACTS, fixture_only=True, native_calls=0,
        actual_authority=False), sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 2)
