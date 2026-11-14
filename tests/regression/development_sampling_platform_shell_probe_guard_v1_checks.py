"""Finite stdlib controls for the explicitly scoped platform shell policy.

The caller executes run_checks() in its bounded Job worker before importing
Torch. This file imports no Torch and performs no explicit material IO.
The synthetic platform function's original body is never called, including
after restoration. Real platform and native version fallback are separate
owner observations and are not proved by these synthetic controls.
"""
from __future__ import annotations

import io
import json
import types
import unittest


SCHEMA = 'development_sampling_platform_shell_probe_guard_stdlib_checks_v1'
OUTPUT_CAP = 32 << 10
CASE_NAMES = (
    'test_01_saved_function_alias_preserves_defaults',
    'test_02_positional_and_saved_bound_alias_preserve_incoming',
    'test_03_explicit_keywords_repeat_phase_and_type_rejection',
    'test_04_primary_exception_restores_exact_owned_scope',
    'test_05_closure_and_signature_rejected_before_mutation',
    'test_06_nested_and_one_shot_reentry_rejected',
    'test_07_foreign_code_reports_conflict_and_restores',
    'test_08_foreign_attribute_callback_preserves_primary_exception',
)
STANDARD_FUNCTION = (
    "def _syscmd_ver(system='', release='', version='', "
    "supported_platforms=('win32', 'win16', 'dos')):\n"
    "    original_body_counter[0] += 1\n"
    "    return ('ORIGINAL_BODY_RAN', release, version)\n"
)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_EXPLICIT_IO',
        expected_cases=len(CASE_NAMES), case_names=list(CASE_NAMES),
        caller_provides_guard=True, requires_bounded_cpu_job=True,
        synthetic_platform_module=True, original_body_executions_allowed=0,
        output_cap_bytes=OUTPUT_CAP, torch_imports=0, project_model_calls=0,
        gpu_queries=0, optimizer_updates=0, subprocess_creations=0,
        real_getwindowsversion_fallback_verified=False,
        nonowner_thread_runtime_coverage=False, trace_profile_runtime_coverage=False)


def run_checks(guard_module):
    Guard = guard_module.PlatformShellProbeGuard
    GuardError = guard_module.PlatformProbeGuardError
    facts = []
    platforms = []

    def fake_platform(source=STANDARD_FUNCTION):
        module = types.ModuleType('platform')
        module.__dict__['original_body_counter'] = [0]
        exec(compile(source, '<fixed-stdlib-platform-fixture>', 'exec'), module.__dict__)
        platforms.append(module)
        return module

    def snapshot(module):
        function = module._syscmd_ver
        return dict(module=module, function=function, code=function.__code__,
            defaults=function.__defaults__, kwdefaults=function.__kwdefaults__,
            closure=function.__closure__, globals=dict(module.__dict__))

    class PlatformShellProbeGuardChecks(unittest.TestCase):
        def setUp(self):
            self.guards = []
            self.first_platform_index = len(platforms)
            self.fact = dict(test_name=self._testMethodName, status='RUNNING')
            facts.append(self.fact)

        def tearDown(self):
            receipts = [guard.receipt() for guard in self.guards]
            self.fact['guard_receipts'] = receipts
            self.fact['original_fixture_body_executions'] = sum(
                module.original_body_counter[0] for module in platforms[self.first_platform_index:])
            self.assertEqual(self.fact['original_fixture_body_executions'], 0)
            for receipt in receipts:
                self.assertNotEqual(receipt['status'], 'ACTIVE')
                self.assertEqual(receipt['calls'], len(receipt['call_events']))
                if receipt['status'] == 'CLOSED_RESTORED_FALLBACK':
                    self.assertIs(receipt['restoration_complete'], True)
                    self.assertEqual(receipt['restore_conflicts'], [])
                    self.assertEqual(receipt['restore_errors'], [])
                    self.assertEqual(receipt['original_body_calls'], 0)

        def guard(self, module):
            guard = Guard(module, phase='framework_import')
            self.guards.append(guard)
            return guard

        def restored(self, before):
            module, function = before['module'], before['function']
            self.assertIs(module._syscmd_ver, function)
            self.assertIs(function.__code__, before['code'])
            self.assertIs(function.__defaults__, before['defaults'])
            self.assertIs(function.__kwdefaults__, before['kwdefaults'])
            self.assertIs(function.__closure__, before['closure'])
            self.assertEqual(set(module.__dict__), set(before['globals']))
            for key, value in before['globals'].items():
                self.assertIs(module.__dict__[key], value)

        def event(self, guard, sequence, *, phase='framework_import',
                  system='', release='', version='', supported_platforms=('win32', 'win16', 'dos')):
            receipt = guard.receipt()
            self.assertEqual(receipt['calls'], sequence)
            self.assertEqual(receipt['call_events'][-1], dict(phase=phase, system=system,
                release=release, version=version, supported_platforms=list(supported_platforms),
                sequence=sequence))

        def test_01_saved_function_alias_preserves_defaults(self):
            module = fake_platform()
            alias = module._syscmd_ver
            before = snapshot(module)
            self.assertEqual(before['defaults'], ('', '', '', ('win32', 'win16', 'dos')))
            self.assertIsNone(before['kwdefaults'])
            self.assertIsNone(before['closure'])
            with self.guard(module) as guard:
                self.assertEqual(alias(), ('', '', ''))
                self.assertIs(alias.__defaults__, before['defaults'])
                self.event(guard, 1)
            self.restored(before)
            self.fact.update(saved_function_alias_intercepted=True,
                original_argument_binder_and_defaults_preserved=True,
                incoming_empty_values_returned=True)

        def test_02_positional_and_saved_bound_alias_preserve_incoming(self):
            module = fake_platform()
            alias = module._syscmd_ver
            bound_alias = types.MethodType(alias, 'bound-system')
            before = snapshot(module)
            with self.guard(module) as guard:
                self.assertEqual(alias('system', 'release', 'version', ('win32',)),
                                 ('system', 'release', 'version'))
                self.event(guard, 1, system='system', release='release', version='version',
                           supported_platforms=('win32',))
                self.assertEqual(bound_alias('bound-release', 'bound-version', ['win32', 'dos']),
                                 ('bound-system', 'bound-release', 'bound-version'))
                self.event(guard, 2, system='bound-system', release='bound-release',
                           version='bound-version', supported_platforms=['win32', 'dos'])
            self.restored(before)
            self.assertIs(bound_alias.__func__, before['function'])
            self.fact.update(saved_bound_alias_intercepted=True, positional_values_preserved=True,
                             tuple_and_list_supported_platforms_recorded_as_json_lists=True)

        def test_03_explicit_keywords_repeat_phase_and_type_rejection(self):
            module = fake_platform()
            alias = module._syscmd_ver
            before = snapshot(module)
            with self.guard(module) as guard:
                guard.set_phase('metadata_return')
                self.assertEqual(alias(version='C', system='A', release='B', supported_platforms=['win32']),
                                 ('A', 'B', 'C'))
                self.event(guard, 1, phase='metadata_return', system='A', release='B',
                           version='C', supported_platforms=['win32'])
                self.assertEqual(module._syscmd_ver(system='again'), ('again', '', ''))
                self.event(guard, 2, phase='metadata_return', system='again')
                self.assertEqual(alias(), ('', '', ''))
                self.event(guard, 3, phase='metadata_return')
                with self.assertRaises(GuardError):
                    alias(system=1)
                self.assertEqual(guard.receipt()['calls'], 3)
                self.assertEqual(guard.receipt()['rejected_calls'], 1)
            self.restored(before)
            self.fact.update(explicit_keyword_values_preserved=True, repeated_fallback_calls=3,
                             phase_change_recorded=True, invalid_types_rejected_before_body=True)

        def test_04_primary_exception_restores_exact_owned_scope(self):
            module = fake_platform()
            before = snapshot(module)
            alias = module._syscmd_ver
            primary = RuntimeError('fixed primary platform fixture error')
            with self.assertRaises(RuntimeError) as caught:
                with self.guard(module) as guard:
                    self.assertEqual(alias('before-error'), ('before-error', '', ''))
                    raise primary
            self.assertIs(caught.exception, primary)
            self.restored(before)
            self.fact.update(primary_exception_exact_identity_preserved=True,
                code_defaults_kwdefaults_closure_exact_identity_restored=True,
                callback_globals_and_module_attribute_exact_identity_restored=True)

        def test_05_closure_and_signature_rejected_before_mutation(self):
            sources = (
                "def factory():\n"
                "    captured = None\n"
                "    def _syscmd_ver(system='', release='', version='', "
                "supported_platforms=('win32', 'win16', 'dos')):\n"
                "        original_body_counter[0] += 1\n"
                "        return captured\n"
                "    return _syscmd_ver\n"
                "_syscmd_ver = factory()\n",
                "def _syscmd_ver(system='', release='', version='', *, "
                "supported_platforms=('win32', 'win16', 'dos')):\n"
                "    original_body_counter[0] += 1\n"
                "    return (system, release, version)\n",
            )
            rows = []
            for kind, source in zip(('closure', 'keyword_only_shape'), sources):
                module = fake_platform(source)
                before = snapshot(module)
                with self.assertRaises(GuardError):
                    with self.guard(module):
                        raise AssertionError('Invalid platform function must not enter')
                self.restored(before)
                rows.append(dict(kind=kind, invalid_entry_rejected=True,
                                 original_code_globals_attribute_unchanged=True))
            self.fact.update(invalid_function_checks=rows,
                             closure_support_explicitly_rejected=True)

        def test_06_nested_and_one_shot_reentry_rejected(self):
            outer_module = fake_platform()
            inner_module = fake_platform()
            outer_before = snapshot(outer_module)
            inner_before = snapshot(inner_module)
            outer = self.guard(outer_module)
            inner = self.guard(inner_module)
            with outer:
                self.assertEqual(outer_module._syscmd_ver('outer'), ('outer', '', ''))
                with self.assertRaises(GuardError):
                    with inner:
                        raise AssertionError('Nested platform guard must not enter')
                self.restored(inner_before)
            self.restored(outer_before)
            with self.assertRaises(GuardError):
                with outer:
                    raise AssertionError('Spent platform guard must not enter again')
            self.restored(outer_before)
            self.fact.update(nonoverlapping_guard_registration_enforced=True,
                             same_owner_guard_one_shot_enforced=True,
                             rejected_inner_and_reentry_do_not_change_functions=True)

        def test_07_foreign_code_reports_conflict_and_restores(self):
            module = fake_platform()
            before = snapshot(module)
            scratch = {}
            exec(compile("def foreign(system='', release='', version='', "
                "supported_platforms=('win32', 'win16', 'dos')):\n"
                "    return ('foreign', '', '')\n", '<fixed-foreign-code-fixture>', 'exec'), scratch)
            guard = self.guard(module)
            with self.assertRaises(GuardError):
                with guard:
                    self.assertEqual(module._syscmd_ver('before-foreign'), ('before-foreign', '', ''))
                    before['function'].__code__ = scratch['foreign'].__code__
                    before['function'].__defaults__ = ('foreign', '', '', ('win32',))
                    before['function'].__kwdefaults__ = {'foreign_keyword': 'mutation'}
            self.restored(before)
            receipt = guard.receipt()
            self.assertEqual(receipt['status'], 'CLOSED_RESTORATION_CONFLICT')
            self.assertFalse(receipt['restoration_complete'])
            self.assertTrue(receipt['restore_conflicts'])
            self.assertIn('probe_signature_identity', receipt['restore_conflicts'])
            self.assertIsNone(receipt['original_body_calls'])
            self.fact.update(foreign_code_conflict_reported=True, owned_original_state_restored=True,
                             foreign_defaults_and_kwdefaults_identity_conflict_reported=True,
                             conflicted_guard_does_not_claim_original_body_proof=True)

        def test_08_foreign_attribute_callback_preserves_primary_exception(self):
            module = fake_platform()
            before = snapshot(module)
            scratch = {}
            exec(compile(STANDARD_FUNCTION, '<fixed-foreign-attribute-fixture>', 'exec'), scratch)
            replacement = scratch['_syscmd_ver']
            primary = RuntimeError('fixed primary with foreign platform mutation')
            guard = self.guard(module)
            with self.assertRaises(RuntimeError) as caught:
                with guard:
                    self.assertEqual(module._syscmd_ver('before-foreign'), ('before-foreign', '', ''))
                    added_keys = set(module.__dict__) - set(before['globals'])
                    self.assertEqual(len(added_keys), 1)
                    module.__dict__[next(iter(added_keys))] = object()
                    module._syscmd_ver = replacement
                    raise primary
            self.assertIs(caught.exception, primary)
            self.assertTrue(primary.platform_probe_restore_facts)
            self.restored(before)
            receipt = guard.receipt()
            self.assertEqual(receipt['status'], 'CLOSED_RESTORATION_CONFLICT')
            self.assertGreaterEqual(len(receipt['restore_conflicts']), 2)
            self.assertIsNone(receipt['original_body_calls'])
            self.fact.update(primary_exception_exact_identity_preserved=True,
                foreign_attribute_and_callback_conflicts_reported=True,
                original_owned_code_globals_attribute_exact_identity_restored=True,
                conflicted_guard_does_not_claim_original_body_proof=True)

    class RecordingResult(unittest.TextTestResult):
        def addSuccess(self, test):
            test.fact['status'] = 'PASS'
            super().addSuccess(test)

        def addFailure(self, test, error):
            test.fact['status'] = 'FAIL'
            super().addFailure(test, error)

        def addError(self, test, error):
            if hasattr(test, 'fact'):
                test.fact['status'] = 'ERROR'
            super().addError(test, error)

    suite = unittest.TestLoader().loadTestsFromTestCase(PlatformShellProbeGuardChecks)
    if tuple(test._testMethodName for test in suite) != CASE_NAMES:
        raise ValueError('Exact eight named stdlib platform controls required')
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2, descriptions=False,
        resultclass=RecordingResult).run(suite)
    original_bodies = sum(module.original_body_counter[0] for module in platforms)
    successful = (result.wasSuccessful() and result.testsRun == len(CASE_NAMES)
                  and len(facts) == len(CASE_NAMES) and original_bodies == 0)
    outcome = dict(schema=SCHEMA,
        status='PASS_STDLIB_PLATFORM_SHELL_POLICY_CONTROLS' if successful
            else 'FAIL_STDLIB_PLATFORM_SHELL_POLICY_CONTROLS',
        expected_cases=len(CASE_NAMES), tests_run=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
        successful=successful, case_names=list(CASE_NAMES), controls_log=stream.getvalue(),
        case_facts=facts, original_fixture_body_executions=original_bodies,
        synthetic_platform_module=True, torch_imports=0, project_model_calls=0,
        gpu_queries=0, optimizer_updates=0, subprocess_creations=0,
        real_getwindowsversion_fallback_verified=False,
        nonowner_thread_runtime_coverage=False, trace_profile_runtime_coverage=False)
    if len(json.dumps(outcome, ensure_ascii=False, allow_nan=False).encode('utf8')) > OUTPUT_CAP:
        raise ValueError('Stdlib platform control result exceeds fixed 32 KiB cap')
    return outcome


if __name__ == '__main__':
    print(json.dumps(describe(), ensure_ascii=False, allow_nan=False))
