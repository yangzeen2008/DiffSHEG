"""E231 bounded pure-data controls; no DLL, process, GPU or model execution."""
import builtins
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import types
import unittest

ROOT = Path(__file__).absolute().parents[2]
OUT = ROOT / 'logs/e231_windows_runtime_preflight_cpu_20261012'
HELPER_PATH = 'assets/development_sampling_windows_runtime_preflight_v2.py'
CONTROL_PATH = 'tests/regression/development_sampling_windows_runtime_preflight_v2_checks.py'


def require(value, message):
    if not value:
        raise ValueError(message)


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def plain(path):
    for member in (*reversed(path.parents), path):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain control input ancestry')
    require(stat.S_ISREG(info.st_mode), 'Plain control input')
    return identity(info)


def read(path, cap):
    before = plain(path)
    require(0 < before['size'] <= cap, 'Bounded control input')
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Held control input identity')
        raw = stream.read(cap + 1)
        require(identity(os.fstat(stream.fileno())) == before, 'Stable held control input')
    require(plain(path) == before and len(raw) == before['size'], 'Stable control input raw')
    return raw, before


def parse(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'No duplicate protocol key')
            result[key] = value
        return result
    return json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('No nonfinite protocol JSON')))


def load_held_helper():
    raw, unused = read(OUT / 'protocol_v1.json', 1 << 20)
    protocol = parse(raw)
    require(protocol['namespace'] == 'logs/e231_windows_runtime_preflight_cpu_20261012'
        and type(protocol['sources']) is list, 'Fixed fresh E231 control protocol')
    payloads = {}
    for path in (HELPER_PATH, CONTROL_PATH):
        rows = [row for row in protocol['sources'] if row['binding']['path'] == path]
        require(len(rows) == 1 and set(rows[0]) == {'binding', 'identity'}, 'One frozen source snapshot')
        snapshot = rows[0]; payload, current = read(ROOT / path, 1 << 20)
        require(current == snapshot['identity'] and len(payload) == snapshot['binding']['bytes']
            and hashlib.sha256(payload).hexdigest() == snapshot['binding']['sha256'], 'Current frozen control source raw')
        payloads[path] = payload
    module = types.ModuleType('_e231_verified_held_cpu_helper')
    module.__file__ = str(ROOT / HELPER_PATH)
    original_import = builtins.__import__

    def pure_import(name, *args, **kwargs):
        require(name.split('.')[0] not in ('ctypes', '_ctypes', 'torch', 'numpy', 'pynvml', 'nvidia', 'psutil'),
                'CPU controls never import native or framework modules')
        return original_import(name, *args, **kwargs)

    builtins.__import__ = pure_import
    try:
        exec(compile(payloads[HELPER_PATH], module.__file__, 'exec'), module.__dict__)
    finally:
        builtins.__import__ = original_import
    return module, protocol


helper, protocol = load_held_helper()


def process_fact():
    return dict(handle=23, api_pid=20, pid=20, parent_pid=10, basic_status=0,
        basic_returned_bytes=48, native_exit_status=259, times_api_return=1,
        native_create_time_100ns=123456, native_exit_time_100ns=0,
        image_api_return=1, image=helper.BASE_EXE, image_characters=len(helper.BASE_EXE),
        job_api_return=1, in_job_flag=1, rss_api_return=1, rss_bytes=1 << 20)


def ready_value():
    return dict(schema=helper.SCHEMA, role='worker', pid=10, parent_pid=9,
        source_snapshot={'example': 'source'}, protocol_binding={'example': 'protocol'},
        runtime_profile={'example': 'runtime'}, base_runtime_snapshots=[{'example': 'image'}],
        source_raw_current_verified=True, cpu_only=True, descendant_pid=20,
        console_launch_policy=helper.CONSOLE_POLICY)


def check_ready(value):
    return helper.validate_ready(value, role='worker', pid=10, parent_pid=9,
        source_snapshot={'example': 'source'}, protocol_binding={'example': 'protocol'},
        runtime_profile={'example': 'runtime'}, runtime_snapshots=[{'example': 'image'}])


def release_case():
    start = 1_000_000
    handles = [('descendant_query', 23), ('original_pi_thread', 24),
               ('original_pi_process', 25), ('original_job', 26)]
    cleanup = dict(started_perf_ns=start, ended_perf_ns=start + 10_000,
        absolute_deadline_perf_ns=start + 2_000_000_000, deadline_count=1,
        job_empty=True, no_per_operation_deadline_reset=True,
        process_exits=[dict(pid=pid, signaled=True, exit_code=231, observed_perf_ns=start + 2_000)
                       for pid in (10, 20)],
        closes=[dict(role=role, handle=handle, checked_closed=True, observed_perf_ns=start + 8_000)
                for role, handle in handles])
    return dict(positive=True, failures=[], cleanup=cleanup, expected_pids=[10, 20], expected_handles=handles)


class WindowsRuntimeV2ContractChecks(unittest.TestCase):
    def test_01_rejected_image_retains_actual_partial_fact(self):
        value = process_fact(); actual = r'C:\Windows\System32\unclassified-helper.exe'
        helper.capture_process_fact(value, 'image', dict(image=actual, image_characters=len(actual)))
        with self.assertRaisesRegex(ValueError, 'image'):
            helper.validate_process_fact(value, pid=20, parent_pid=10, base_executable=helper.BASE_EXE)
        self.assertEqual(value['image'], actual)
        self.assertEqual(value['validation_failure']['stage'], 'image')
        self.assertEqual(value['last_completed_stage'], 'image')
        self.assertFalse(value['validated'])

    def test_02_rejected_parent_retains_native_identity(self):
        value = process_fact()
        helper.capture_process_fact(value, 'basic', dict(parent_pid=999, basic_raw_hex='observed-fixture-bytes'))
        with self.assertRaisesRegex(ValueError, 'parent'):
            helper.validate_process_fact(value, pid=20, parent_pid=10, base_executable=helper.BASE_EXE)
        self.assertEqual(value['parent_pid'], 999)
        self.assertEqual(value['native_create_time_100ns'], 123456)
        self.assertEqual(value['basic_raw_hex'], 'observed-fixture-bytes')

    def test_03_worker_ready_rejects_wrong_role(self):
        value = ready_value(); value['role'] = 'descendant'
        with self.assertRaises(ValueError):
            check_ready(value)

    def test_04_worker_ready_rejects_boolean_or_same_pid(self):
        for invalid in (True, 10):
            value = ready_value(); value['descendant_pid'] = invalid
            with self.assertRaises(ValueError):
                check_ready(value)

    def test_05_bound_ready_precedes_descendant_candidate_role(self):
        self.assertEqual(helper.classify_job_members([10, 20], 10)[20], 'UNCLASSIFIED_JOB_MEMBER')
        declared = check_ready(ready_value())
        bound = dict(bound_raw_verified=True, declared_descendant_pid=declared)
        self.assertEqual(helper.classify_job_members([10, 20], 10, bound_worker_ready=bound)[20],
                         'DECLARED_DESCENDANT_CANDIDATE')

    def test_06_unknown_member_never_becomes_sorted_second_role(self):
        bound = dict(bound_raw_verified=True, declared_descendant_pid=20)
        roles = helper.classify_job_members([5, 10, 20], 10, bound_worker_ready=bound)
        self.assertEqual(roles[5], 'UNCLASSIFIED_JOB_MEMBER')
        self.assertEqual(roles[10], 'ORIGINAL_WORKER')
        self.assertEqual(roles[20], 'DECLARED_DESCENDANT_CANDIDATE')

    def test_07_complete_original_shared_deadline_release(self):
        self.assertTrue(helper.cleanup_release_verdict(**release_case()))

    def test_08_tail_overrun_forbids_release(self):
        case = release_case()
        case['cleanup']['ended_perf_ns'] = case['cleanup']['absolute_deadline_perf_ns'] + 1
        self.assertFalse(helper.cleanup_release_verdict(**case))

    def test_09_restarted_cleanup_deadline_forbids_release(self):
        for key, invalid in (('deadline_count', 2), ('absolute_deadline_perf_ns', 4_001_000_000)):
            case = release_case(); case['cleanup'][key] = invalid
            self.assertFalse(helper.cleanup_release_verdict(**case))

    def test_10_natural_exit_or_unknown_endpoint_forbids_release(self):
        case = release_case(); case['cleanup']['process_exits'][1]['exit_code'] = 0
        self.assertFalse(helper.cleanup_release_verdict(**case))
        case = release_case(); case['expected_pids'] = [10, 20, 99]
        self.assertFalse(helper.cleanup_release_verdict(**case))
        case = release_case(); case['positive'] = False
        self.assertFalse(helper.cleanup_release_verdict(**case))

    def test_11_missing_or_unchecked_close_forbids_release(self):
        case = release_case(); case['cleanup']['closes'].pop()
        self.assertFalse(helper.cleanup_release_verdict(**case))
        case = release_case(); case['cleanup']['closes'][0]['checked_closed'] = False
        self.assertFalse(helper.cleanup_release_verdict(**case))
        case = release_case(); case['failures'] = [{'stage': 'API_OR_LEDGER_FAILURE'}]
        self.assertFalse(helper.cleanup_release_verdict(**case))

    def test_12_explicit_console_variant_preserves_scientific_boundary(self):
        self.assertEqual(helper.describe()['console_launch_policy'], protocol['console_launch_policy'])
        self.assertEqual(helper._console_policy(protocol['console_launch_policy'])['primary_flags'], 12)
        self.assertEqual(helper.CONSOLE_POLICY['descendant_flags'], 8)
        self.assertFalse(helper.CONSOLE_POLICY['old_unknown_member_cause_inferred'])
        self.assertFalse(helper.describe()['native_activation_enabled'])
        self.assertFalse(helper.describe()['training_authorized'])
        self.assertFalse(helper.describe()['framework_dependency_closure'])
        self.assertEqual(helper.describe()['gpu_queries'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
