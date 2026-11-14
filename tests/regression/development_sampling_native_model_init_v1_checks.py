"""Fresh CPU negative controls; never manufactures an actual native entry."""
import ast
import builtins
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).absolute().parents[2]


def tree(name):
    return ast.parse((ROOT/'assets'/name).read_bytes())


class NativeModelInitChecks(unittest.TestCase):
    def test_01_default_descriptions_do_no_native_or_model_work(self):
        from assets import development_sampling_model_init_admission_v1 as admission
        from assets import development_sampling_actual_model_monitor_v1 as monitors
        from assets import development_sampling_native_gpu_target_v1 as target
        for module in (admission,monitors,target):
            value=module.describe()
            self.assertEqual(value['native_calls'],0)
            self.assertEqual(value['model_calls'],0)
        self.assertNotIn('torch',sys.modules)
        self.assertNotIn('numpy',sys.modules)

    def test_02_actual_token_constructor_refuses(self):
        from assets import development_sampling_model_init_admission_v1 as admission
        with self.assertRaises(ValueError):
            admission.ModelInitCapability()

    def test_03_raw_pass_and_legacy_permission_cannot_admit(self):
        from assets import development_sampling_model_init_admission_v1 as admission
        for value in (None,{},True,{'status':'PASS'}, {'status':'LIMITED_COLD200_PERMISSION','fixture_only':False}):
            with self.assertRaises(ValueError):
                admission.require_model_init_capability(value)

    def test_04_exact_but_unregistered_token_refuses(self):
        from assets import development_sampling_model_init_admission_v1 as admission
        token=object.__new__(admission.ModelInitCapability)
        with self.assertRaises(ValueError):
            admission.require_model_init_capability(token)
        with self.assertRaises(ValueError):
            admission.consume_model_init_entry(token)

    def test_05_actual_monitor_constructor_refuses(self):
        from assets import development_sampling_actual_model_monitor_v1 as monitors
        with self.assertRaises(ValueError):
            monitors.ActualModelMonitor()

    def test_06_exact_unregistered_monitor_cannot_bind(self):
        from assets import development_sampling_actual_model_monitor_v1 as monitors
        value=object.__new__(monitors.ActualModelMonitor)
        with self.assertRaises(ValueError):
            monitors.require_model_init_monitor(value,{})
        callbacks=[]
        operations=(value.receipt, lambda:value.check('canary'),
            lambda:value.action('canary',lambda:callbacks.append(True)),
            lambda:value.before_forward(None),lambda:value.begin_cleanup(None,None),
            lambda:value.detach_removed_hook(None,None),lambda:value.finish_cleanup(True),
            lambda:value.failure_facts(RuntimeError('canary')),lambda:value.capability,
            lambda:value.resource_reader)
        for operation in operations:
            with self.assertRaises(ValueError):
                operation()
        self.assertEqual(callbacks,[])

    def test_07_target_record_constructor_and_unregistered_refuse(self):
        from assets import development_sampling_native_gpu_target_v1 as target
        with self.assertRaises(ValueError):
            target.TargetObservation()
        token=object.__new__(target.TargetObservation)
        with self.assertRaises(ValueError):
            target.require_target_observation(token,{})

    def test_08_invalid_target_gate_precedes_native_import(self):
        from assets import development_sampling_native_gpu_target_v1 as target
        original_import=builtins.__import__
        attempts=[]
        def restricted(name,*args,**kwargs):
            if name in ('ctypes','torch','numpy','subprocess'):
                attempts.append(name)
                raise AssertionError('Unadmitted native/framework import')
            return original_import(name,*args,**kwargs)
        try:
            builtins.__import__=restricted
            with self.assertRaises(ValueError):
                target.select_device({}, {})
        finally:
            builtins.__import__=original_import
        self.assertEqual(attempts,[])

    def test_09_unregistered_live_native_entry_cannot_issue(self):
        from assets import development_sampling_model_init_admission_v1 as admission
        from assets import development_sampling_native_model_init_bootstrap_v1 as bootstrap
        with self.assertRaises((ValueError,RuntimeError)):
            admission.open_model_init_entry()
        with self.assertRaises((ValueError,RuntimeError)):
            bootstrap.require_current_worker()

    def test_10_zero_forward_hook_raises_before_model_body(self):
        node=tree('development_sampling_actual_model_monitor_v1.py')
        body=next(n for n in ast.walk(node) if isinstance(n,ast.FunctionDef) and n.name=='before_forward')
        self.assertTrue(any(isinstance(n,ast.Raise) for n in ast.walk(body)))
        self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr in ('forward','sample','backward','step') for n in ast.walk(body)))

    def test_11_nvml_cleanup_uses_original_init_return_after_guard_failure(self):
        node=tree('development_sampling_native_gpu_target_v1.py')
        function=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='select_device')
        attempt=next(n for n in function.body if isinstance(n,ast.Try) and n.finalbody)
        final=ast.dump(ast.Module(body=attempt.finalbody,type_ignores=[]))
        self.assertIn('nvmlInit_v2',final)
        self.assertIn('nvmlShutdown',final)
        self.assertIn("keyword(arg='cleanup', value=Constant(value=True))",final)
        invoke=next(n for n in function.body if isinstance(n,ast.FunctionDef) and n.name=='invoke')
        observer=next(n for n in invoke.body if isinstance(n,ast.FunctionDef) and n.name=='observe')
        self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr=='cleanup_sample' for n in ast.walk(observer)))
        self.assertTrue(any(isinstance(n,ast.Try) and n.handlers for n in ast.walk(observer)))
        self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr in ('Popen','run','reset_peak_memory_stats') for n in ast.walk(function)))

    def test_12_native_deadline_and_raw_material_protection_not_fixture_authority(self):
        from assets import development_sampling_native_model_init_bootstrap_v1 as bootstrap
        self.assertEqual(bootstrap.CAPS['wall_seconds'],900)
        self.assertEqual(bootstrap.DIAGNOSTIC_CAPS,dict(wall_seconds=240,host_rss_bytes=4<<30,field_calls=0))
        self.assertEqual(bootstrap.OUTER_WATCHDOG['wall_seconds'],270)
        from assets import development_sampling_model_init_admission_v1 as admission
        self.assertFalse(admission.describe()['full_job_authority'])
        self.assertFalse(admission.describe()['reference_authority'])


if __name__=='__main__':
    unittest.main()
