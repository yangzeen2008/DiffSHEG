"""Native-free controls for the E207 saved-event role classifier.

The E206 documents below are immutable metadata templates.  Their copied rows
are not native observations of this test process and cannot issue authority.
No old control, worker, Torch import, model, or native API is executed here.
"""
import ast
import builtins
import copy
import hashlib
import io
import json
import ntpath
import os
from pathlib import Path
import re
import unittest
from unittest import mock

from assets import development_sampling_native_process_roles_v1 as roles


ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / 'logs/e206_torch_import_cpu_v2_20261012'
TEMPLATE_BINDINGS = {
    'debug_events_v1.ndjson': (157871, '36088b9abc25cbc5d5ce88e58b5169719524533976fdd805294cc95cee6325ce'),
    'actual_outcome_v1.json': (343850, '9626890d2d019d1ff4e4248fda2cd361a939582dc4aae3533e233a4d44e5ee9e'),
}


def saved_templates():
    values = {}
    for name, (size, sha256) in TEMPLATE_BINDINGS.items():
        raw = (TEMPLATES / name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError('Original metadata template binding changed: ' + name)
        values[name] = raw
    before = [json.loads(line) for line in values['debug_events_v1.ndjson'].splitlines()]
    saved = json.loads(values['actual_outcome_v1.json'])
    after = saved['debug_runtime_receipt']['events']
    if len(before) != 209 or len(after) != len(before):
        raise ValueError('Original saved-event count changed')
    root = before[0]['identity']
    cmd = next(row['identity'] for row in before
               if row['type'] == 'CREATE_PROCESS' and row['pid'] != root['pid'])
    profile = dict(root_pid=root['pid'], root_birth=root['native_create_time_100ns'],
                   root_executable=root['executable'], root_parent_pid=root['parent_pid'],
                   root_commandline=root['commandline'], system_directory=ntpath.dirname(cmd['executable']),
                   job_handle=saved['debug_runtime_receipt']['job_handle'])
    return copy.deepcopy(profile), copy.deepcopy(before), copy.deepcopy(after)


def set_sequence(row, value):
    row['sequence'] = value
    for name in ('identity', 'exit_observation'):
        if name in row:
            row[name]['sequence'] = value


def set_pid(row, value):
    row['pid'] = value
    info = row['identity']
    info['pid'] = value
    info['basic_information']['unique_process_id'] = value
    for call in info['calls']:
        if call['api'] == 'GetProcessId':
            call['return_value'] = value
        if 'values' in call:
            if 'pid' in call['values']:
                call['values']['pid'] = value
            if 'unique_process_id' in call['values']:
                call['values']['unique_process_id'] = value


def set_birth(row, value):
    info = row['identity']
    info['native_create_time_100ns'] = value
    info['terminal_native_create_time_100ns'] = value
    for call in info['calls']:
        if 'native_create_time_100ns' in call.get('values', {}):
            call['values']['native_create_time_100ns'] = value


def set_parent(row, value):
    info = row['identity']
    info['parent_pid'] = value
    info['basic_information']['parent_pid'] = value
    for call in info['calls']:
        if 'parent_pid' in call.get('values', {}):
            call['values']['parent_pid'] = value


def set_commandline(row, value):
    info = row['identity']
    info['commandline'] = value
    observation = info['commandline_observation']
    encoded = value.encode('utf-16-le')
    observation.update(commandline=value, raw_utf16_hex=encoded.hex(), length_bytes=len(encoded),
                       maximum_length_bytes=len(encoded) + 2, buffer_bytes=len(encoded) + 18,
                       return_length=len(encoded) + 18)
    for call in info['calls']:
        if call['api'] == 'NtQueryInformationProcess' and call['arguments']['information_class'] == 60:
            if call['arguments']['buffer_bytes'] == 0:
                call['values']['return_length'] = observation['return_length']
            else:
                call['arguments']['buffer_bytes'] = observation['buffer_bytes']
                call['values'] = copy.deepcopy(observation)


def duplicate_create(row, *, sequence, pid):
    value = copy.deepcopy(row)
    set_sequence(value, sequence)
    set_pid(value, pid)
    set_birth(value, value['identity']['native_create_time_100ns'] + 1)
    value['tid'] += 100000
    value['identity']['tid'] = value['tid']
    # Keep the synthetic duplicate's internally joined handle declarations
    # distinct from the already accepted generation; these are not live handles.
    original = value['identity']
    replacements = {original[key]: original[key] + 4096 for key in
                    ('owned_query_handle', 'os_debug_process_handle', 'os_debug_thread_handle')}
    replacements[value['image_file_close']['original_handle']] = value['image_file_close']['original_handle'] + 4096

    def replace(item):
        if isinstance(item, dict):
            return {key: replace(child) for key, child in item.items()}
        if isinstance(item, list):
            return [replace(child) for child in item]
        return replacements.get(item, item) if type(item) is int else item

    return replace(value)


def replay_prefix(profile, before, after, last_sequence):
    ledger = roles.NativeRoleLedger(copy.deepcopy(profile))
    for pre, final in zip(before, after):
        if pre['sequence'] > last_sequence:
            break
        ledger.observe_before_continue(copy.deepcopy(pre))
        ledger.observe_after_continue(copy.deepcopy(final))
    return ledger


class NativeProcessRolesChecks(unittest.TestCase):
    def reject_at(self, profile, before, after, sequence, mutation, *, position='BEFORE'):
        ledger = replay_prefix(profile, before, after, sequence - 1)
        pre = copy.deepcopy(before[sequence - 1])
        final = copy.deepcopy(after[sequence - 1])
        if position == 'BEFORE':
            mutation(pre)
            with self.assertRaises(roles.RoleValidationError) as rejected:
                ledger.observe_before_continue(pre)
        elif position == 'AFTER':
            ledger.observe_before_continue(pre)
            mutation(final)
            with self.assertRaises(roles.RoleValidationError) as rejected:
                ledger.observe_after_continue(final)
        else:
            raise ValueError('Control position must be BEFORE or AFTER')
        self.assertEqual(ledger.receipt()['status'], 'FAIL_METADATA_NATIVE_PROCESS_ROLES')
        for action in (lambda: ledger.require_members([]), ledger.require_complete,
                       lambda: ledger.observe_before_continue(copy.deepcopy(before[0]))):
            with self.assertRaises(roles.RoleValidationError) as repeated:
                action()
            self.assertIs(repeated.exception, rejected.exception)
        return ledger, rejected.exception

    def test_complete_three_role_replay_remains_metadata_only(self):
        profile, before, after = saved_templates()
        ledger = replay_prefix(profile, before, after, len(before))
        receipt = ledger.require_complete()
        self.assertEqual(receipt['status'], 'PASS_METADATA_NATIVE_PROCESS_ROLES_ONLY')
        self.assertEqual(receipt['event_count'], 209)
        self.assertEqual(receipt['continued_event_count'], 209)
        self.assertEqual([row['role'] for row in receipt['process_roles']],
                         ['ROOT', 'CMD_VERSION_QUERY', 'CONHOST'])
        self.assertEqual([row['exit_code'] for row in receipt['process_roles']], [2, 0, 0])
        self.assertEqual(receipt['live_processes'], [])
        self.assertIsNone(receipt['pending_event'])
        for row in receipt['process_roles']:
            self.assertTrue(row['create_continue_verified'])
            self.assertTrue(row['exit_continue_verified'])
            self.assertTrue(row['owned_query_close']['after_invalid_handle'])
        for key in ('actual_authority', 'execution_authorized', 'model_authority',
                    'reference_authority', 'research_admission', 'scientific_completion'):
            self.assertIs(receipt[key], False)
        receipt['process_roles'][0]['exit_code'] = 0
        self.assertEqual(ledger.receipt()['process_roles'][0]['exit_code'], 2)
        self.assertIs(before[0]['continued'], False)
        self.assertIs(after[0]['continued'], True)

    def test_unknown_partial_and_missing_create_are_rejected(self):
        profile, before, after = saved_templates()
        cases = {
            'unknown_image': lambda row: row['identity'].__setitem__('executable', 'C:\\Windows\\System32\\powershell.exe'),
            'partial_capture': lambda row: row.__setitem__('capture_status', 'PARTIAL'),
            'missing_native_identity': lambda row: row.pop('identity'),
            'unknown_thread': lambda row: row.__setitem__('tid', 4000000),
        }
        for name, mutation in cases.items():
            with self.subTest(case=name):
                self.reject_at(profile, before, after, 88 if name != 'unknown_thread' else 2, mutation)
        for event_type in ('LOAD_DLL', 'EXIT_PROCESS'):
            with self.subTest(no_create=event_type):
                value = copy.deepcopy(next(row for row in before if row['type'] == event_type))
                set_sequence(value, 1)
                ledger = roles.NativeRoleLedger(copy.deepcopy(profile))
                with self.assertRaises(roles.RoleValidationError):
                    ledger.observe_before_continue(value)
        ledger = replay_prefix(profile, before, after, 1)
        with self.assertRaises(roles.RoleValidationError):
            ledger.require_members([profile['root_pid'], 4000000])

    def test_typed_identity_birth_and_pid_generation_are_rejected(self):
        profile, before, after = saved_templates()
        cases = {
            'boolean_pid': lambda row: set_pid(row, True),
            'boolean_birth': lambda row: set_birth(row, True),
            'boolean_parent': lambda row: set_parent(row, True),
            'born_before_parent': lambda row: set_birth(row, profile['root_birth'] - 1),
            'live_pid_generation_reuse': lambda row: set_pid(row, profile['root_pid']),
        }
        for name, mutation in cases.items():
            with self.subTest(case=name):
                self.reject_at(profile, before, after, 88, mutation)
        ledger = replay_prefix(profile, before, after, 139)
        replacement = duplicate_create(before[87], sequence=140, pid=before[87]['pid'])
        with self.assertRaises(roles.RoleValidationError):
            ledger.observe_before_continue(replacement)
        for key in ('root_pid', 'root_birth', 'root_parent_pid', 'job_handle'):
            with self.subTest(profile=key):
                value = copy.deepcopy(profile)
                value[key] = True
                with self.assertRaises(roles.RoleValidationError):
                    roles.NativeRoleLedger(value)

    def test_exact_images_and_commandline_role_grammar(self):
        profile, before, after = saved_templates()
        cmd_image = before[87]['identity']['executable']
        cmd_text = before[87]['identity']['commandline']
        console_text = before[91]['identity']['commandline']
        cases = [
            (88, 'syswow64_image', lambda row: row['identity'].__setitem__('executable', 'C:\\Windows\\SysWOW64\\cmd.exe')),
            (88, 'cmd_keep_open', lambda row: set_commandline(row, cmd_text.replace(' /c ', ' /k '))),
            (88, 'cmd_chain', lambda row: set_commandline(row, cmd_image + ' /c "ver & echo x"')),
            (92, 'console_other_flag', lambda row: set_commandline(row, console_text.replace('0x4', '0x5'))),
            (92, 'console_extra_argument', lambda row: set_commandline(row, console_text + ' extra')),
        ]
        for sequence, name, mutation in cases:
            with self.subTest(case=name):
                self.reject_at(profile, before, after, sequence, mutation)
        for sequence in (88, 92):
            with self.subTest(extra_role=sequence):
                ledger = replay_prefix(profile, before, after, sequence)
                second = duplicate_create(before[sequence - 1], sequence=sequence + 1, pid=4000000 + sequence)
                with self.assertRaises(roles.RoleValidationError):
                    ledger.observe_before_continue(second)

    def test_native_utf16_and_job_evidence_tampering(self):
        profile, before, after = saved_templates()
        cases = {
            'invalid_utf16': lambda row: row['identity']['commandline_observation'].__setitem__(
                'raw_utf16_hex', row['identity']['commandline_observation']['raw_utf16_hex'][:-4] + '00d8'),
            'nt0_length': lambda row: row['identity']['basic_information'].__setitem__('return_length', 47),
            'nt0_parent_join': lambda row: row['identity']['calls'][6]['values'].__setitem__('parent_pid', 4000000),
            'nt60_failure': lambda row: row['identity']['calls'][9].__setitem__('return_value', -1),
            'job_false': lambda row: row['identity'].__setitem__('in_original_job', False),
            'job_wrong_handle': lambda row: row['identity']['calls'][5]['arguments'].__setitem__('job_handle', profile['job_handle'] + 1),
            'inherited_duplicate': lambda row: row['identity']['calls'][0]['arguments'].__setitem__('inherited', True),
            'terminal_birth_drift': lambda row: row['identity'].__setitem__('terminal_native_create_time_100ns', profile['root_birth']),
        }
        for name, mutation in cases.items():
            with self.subTest(case=name):
                self.reject_at(profile, before, after, 88, mutation)

    def test_exit_continue_close_failures_preserve_first_failure(self):
        profile, before, after = saved_templates()
        cases = {
            'continue_failed': lambda row: row['continue_calls'][0].__setitem__('return_value', 0),
            'continue_wrong_pid': lambda row: row['continue_calls'][0]['arguments'].__setitem__('pid', 4000000),
            'continue_second_attempt': lambda row: row.__setitem__('continue_attempts', 2),
            'missing_query_close': lambda row: row.pop('owned_query_close'),
            'query_close_incomplete': lambda row: row['owned_query_close'].__setitem__('after_invalid_handle', False),
            'query_close_last_error': lambda row: row['owned_query_close']['calls'][2].__setitem__('last_error', 0),
        }
        for name, mutation in cases.items():
            with self.subTest(case=name):
                self.reject_at(profile, before, after, 139, mutation, position='AFTER')
        self.reject_at(profile, before, after, 139,
                       lambda row: row['exit_observation'].__setitem__('native_create_time_100ns', 1))

        def wrong_exit(row, code):
            row['exit_observation']['exit_code'] = code
            row['exit_observation']['native_exit_code'] = code
            row['exit_observation']['calls'][2]['values']['exit_code'] = code

        self.reject_at(profile, before, after, 209, lambda row: wrong_exit(row, 1))
        self.reject_at(profile, before, after, 139, lambda row: wrong_exit(row, 2))
        ledger = replay_prefix(profile, before, after, 138)
        ledger.observe_before_continue(copy.deepcopy(before[138]))
        with self.assertRaises(roles.RoleValidationError):
            ledger.require_complete()
        self.assertEqual(ledger.receipt()['pending_event']['sequence'], 139)

    def test_console_tail_survives_but_new_orphan_is_rejected(self):
        profile, before, after = saved_templates()
        ledger = replay_prefix(profile, before, after, 139)
        ledger.require_members([profile['root_pid'], before[91]['pid']])
        receipt = ledger.receipt()
        console = receipt['process_roles'][2]
        self.assertEqual(console['parent_pid'], before[87]['pid'])
        self.assertEqual(console['parent_birth'], before[87]['identity']['native_create_time_100ns'])
        self.assertEqual(receipt['process_roles'][1]['exit_sequence'], 139)

        # A separate synthetic order removes cmd before the first console
        # CREATE; this is not a replay claim about the observed E206 order.
        ledger = replay_prefix(profile, before, after, 91)
        exit_pre, exit_final = copy.deepcopy(before[138]), copy.deepcopy(after[138])
        set_sequence(exit_pre, 92)
        set_sequence(exit_final, 92)
        ledger.observe_before_continue(exit_pre)
        ledger.observe_after_continue(exit_final)
        orphan = copy.deepcopy(before[91])
        set_sequence(orphan, 93)
        orphan['timing'] = dict(exit_pre['timing'])
        orphan['timing']['qpc_tick'] += 1
        orphan['timing']['perf_counter_ns'] += 1
        orphan['identity']['timing'] = dict(orphan['timing'])
        with self.assertRaises(roles.RoleValidationError) as rejected:
            ledger.observe_before_continue(orphan)
        with self.assertRaises(roles.RoleValidationError) as repeated:
            ledger.require_members([])
        self.assertIs(repeated.exception, rejected.exception)

    def test_pure_surface_budgets_and_no_execution_authority(self):
        source_path = ROOT / 'assets/development_sampling_native_process_roles_v1.py'
        source = source_path.read_text(encoding='utf-8')
        parsed = ast.parse(source)
        imports = {node.names[0].name.split('.')[0] for node in ast.walk(parsed) if isinstance(node, ast.Import)}
        self.assertTrue(imports <= {'copy', 'ntpath', 're'})
        self.assertFalse(any(isinstance(node, ast.ImportFrom) and node.module and
                             node.module.split('.')[0] in {'ctypes', 'subprocess', 'torch', 'numpy', 'psutil', 'assets'}
                             for node in ast.walk(parsed)))
        original_import = builtins.__import__

        def import_without_execution(name, *args, **kwargs):
            if name.split('.')[0] in {'ctypes', '_winapi', 'subprocess', 'torch', 'numpy', 'psutil', 'assets'}:
                raise AssertionError('Execution import attempted: ' + name)
            return original_import(name, *args, **kwargs)

        canary = mock.Mock(side_effect=AssertionError('File/native action attempted'))
        namespace = {'__name__': 'e207_pure_module_probe', '__file__': str(source_path)}
        with mock.patch.object(builtins, '__import__', side_effect=import_without_execution), \
             mock.patch.object(builtins, 'open', canary), mock.patch.object(io, 'open', canary), \
             mock.patch.object(os, 'open', canary), mock.patch.object(os, 'stat', canary), \
             mock.patch.object(os, 'lstat', canary):
            exec(compile(source, str(source_path), 'exec'), namespace)
            description = namespace['describe']()
        canary.assert_not_called()
        self.assertEqual(description['maximum_events'], 10000)
        self.assertEqual(description['maximum_roles'], 3)
        self.assertIs(description['actual_authority'], False)
        self.assertIs(description['execution_authorized'], False)
        profile, before, after = saved_templates()
        ledger = replay_prefix(profile, before, after, 1)
        root_only = ledger.receipt()
        self.assertIs(root_only['actual_authority'], False)
        self.assertIs(root_only['model_authority'], False)
        self.assertIs(root_only['reference_authority'], False)
        with self.assertRaises(roles.RoleValidationError):
            ledger.require_complete()
        declaration = copy.deepcopy(profile)
        copied = roles.NativeRoleLedger(declaration)
        declaration['root_pid'] = True
        copied.observe_before_continue(copy.deepcopy(before[0]))
        copied.observe_after_continue(copy.deepcopy(after[0]))
        self.assertEqual(copied.receipt()['profile']['root_pid'], profile['root_pid'])

        class Subclass(roles.NativeRoleLedger):
            pass

        with self.assertRaises(roles.RoleValidationError):
            Subclass(profile)
        with self.assertRaises(roles.RoleValidationError):
            roles.NativeRoleLedger(dict(profile, actual_authority=True))
        metadata_callback = mock.Mock(side_effect=AssertionError('Metadata callback invoked'))

        class NonMetadata:
            def __deepcopy__(self, memo):
                return metadata_callback(memo)

        with self.assertRaises(roles.RoleValidationError):
            roles.NativeRoleLedger(dict(profile, job_handle=NonMetadata()))
        metadata_callback.assert_not_called()

        # This separate pure-module copy uses a synthetic one-event limit to
        # exercise the ceiling without constructing 10001 receipt histories.
        # The canonical constant and production file are never changed.
        ledger_ast = next(node for node in parsed.body if isinstance(node, ast.ClassDef)
                          and node.name == 'NativeRoleLedger')
        before_ast = next(node for node in ledger_ast.body if isinstance(node, ast.FunctionDef)
                          and node.name == 'observe_before_continue')
        limit = ast.parse('len(self.history) < MAX_EVENTS', mode='eval').body
        self.assertTrue(any(ast.dump(node, include_attributes=False) == ast.dump(limit, include_attributes=False)
                            for node in ast.walk(before_ast)))
        namespace['MAX_EVENTS'] = 1
        limited = namespace['NativeRoleLedger'](copy.deepcopy(profile))
        limited.observe_before_continue(copy.deepcopy(before[0]))
        limited.observe_after_continue(copy.deepcopy(after[0]))
        with self.assertRaises(namespace['RoleValidationError']):
            limited.observe_before_continue(copy.deepcopy(before[1]))
        self.assertFalse(any(hasattr(roles, name) for name in
                             ('issue_capability', 'open_model_init_entry', 'require_model_init_capability', 'launch', 'run')))


if __name__ == '__main__':
    unittest.main()
