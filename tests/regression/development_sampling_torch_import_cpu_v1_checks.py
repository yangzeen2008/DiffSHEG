"""Three native-free safety checks for the E205 diagnostic, never an import test."""
import ast
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).absolute().parents[2]


class TorchImportCPUChecks(unittest.TestCase):
    def test_debug_event_buffer_has_full_exception_union(self):
        with mock.patch('ctypes.WinDLL', side_effect=AssertionError('Native API is forbidden here')):
            from assets import development_sampling_windows_debug_import_v1 as native
            result = native.describe_layout()
        # Incorrect union sizing lets WaitForDebugEvent overwrite caller memory.
        self.assertEqual(result['DEBUG_EVENT'], 176)
        self.assertEqual(result['DEBUG_EVENT.u.offset'], 16)
        self.assertEqual(result['DEBUG_EVENT_UNION'], 160)
        self.assertEqual(result['CREATE_PROCESS_DEBUG_INFO'], 72)
        self.assertEqual(result['EXCEPTION_RECORD'], 152)
        tree = ast.parse((ROOT/'assets/development_sampling_windows_debug_import_v1.py').read_bytes())
        create_branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Attribute)
            and node.test.left.attr == 'code' and len(node.test.comparators)==1
            and isinstance(node.test.comparators[0], ast.Constant) and node.test.comparators[0].value==3]
        self.assertTrue(any(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr=='discard' and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr=='breakpoints' for node in ast.walk(branch)) for branch in create_branches))

    def test_describe_is_native_free_and_limits_are_fixed(self):
        with mock.patch('ctypes.WinDLL', side_effect=AssertionError('Native API is forbidden here')):
            from assets import probe_development_sampling_torch_import_cpu_v1 as driver
            with mock.patch.object(driver, 'publish', side_effect=AssertionError('Describe has no file writes')):
                with mock.patch.object(driver.sys, 'argv', ['probe', '--describe']):
                    self.assertEqual(driver.main(), 0)
        self.assertEqual(driver.CAPS['wall_seconds'], 60)
        self.assertEqual(driver.CAPS['cleanup_seconds'], 2)
        self.assertEqual(driver.CAPS['processes'], 16)
        self.assertEqual(driver.CAPS['debug_events'], 10000)
        launch = dict(root_pid=5, native_create_time_100ns=100, creation_flags=1|4|8|0x400)
        cleanup = dict(errors=[], job_empty=True, all_owned_handles_closed=True, deadline_observed=True)
        receipt = dict(errors=[], closed=True, pending_event=None, launch=launch)
        with self.assertRaisesRegex(ValueError, 'original native PID'):
            driver.verify_terminal(launch, cleanup, receipt, dict(worker_pid=6, nonce='same'), 'same', set())

    def test_worker_cannot_prewarm_or_launch_models_or_log_environment(self):
        source = ROOT/'assets/development_sampling_torch_import_cpu_worker_v1.py'
        tree = ast.parse(source.read_bytes())
        torch_imports = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
            and node.func.value.id == 'importlib' and node.func.attr == 'import_module'
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value == 'torch']
        self.assertEqual(len(torch_imports), 1)
        functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        self.assertTrue(any(any(node is torch_imports[0] for node in ast.walk(fn)) for fn in functions))
        forbidden = {'system', 'uname', 'addsitepackages', 'addsitedir', 'Popen', 'load',
            'tensor', 'empty', 'zeros', 'ones', 'randn', 'is_available', 'init'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, forbidden)
        # Audit payload args[3] is the full child environment and may hold secrets.
        audit_functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'audit']
        self.assertEqual(len(audit_functions), 1)
        for node in ast.walk(audit_functions[0]):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ('args', 'payload', 'arguments'):
                if isinstance(node.slice, ast.Constant):
                    self.assertNotEqual(node.slice.value, 3)


if __name__ == '__main__':
    unittest.main()
