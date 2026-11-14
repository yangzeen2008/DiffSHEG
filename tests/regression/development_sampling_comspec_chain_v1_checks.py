"""Three new CPU controls for the separately frozen E211 COMSPEC repair.

The only executable project dependency is the unchanged metadata-only role
ledger. The local stdlib shell constructor contributes exactly two checked AST
assignments executed with a fake environment. E210 native events are immutable
saved templates: pre-Continue copies and the absolute command line are explicit
replay fixtures, never observations or authority of this CPU test process.
No Popen, native API, Job, framework, GPU or model is invoked by these controls.
"""
import ast
import copy
import hashlib
import json
import ntpath
from pathlib import Path
import types
import unittest

from assets import development_sampling_native_process_roles_v2 as roles


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'logs/e211_comspec_model_init_20261012'
STDLIB_SHELL = Path(r'C:\Users\yangz\AppData\Local\Programs\Python\Python39\lib\subprocess.py')
SYSTEM_SHELL = r'C:\Windows\System32\cmd.exe'
TEMPLATE = 'logs/e210_repaired_model_init_20261012/parent_receipt_v1.json'
TEMPLATE_BYTES = 1190405
TEMPLATE_SHA256 = '6febb36e5e0ea76c9756954912591f0dd4a4987d2c149e8f57e68cf2c56c8c58'
PUMP = 'assets/development_sampling_model_init_debug_pump_v2.py'
PUMP_SHA256 = '9b719fc55703509ca4648a5ecd4b7b3dc4066664b142f2d4918beefee87dd628'
ROLES = 'assets/development_sampling_native_process_roles_v2.py'
ROLES_SHA256 = '4c21205509f604990b163ba4e7bf125258643b99eacd4b6d5be03354b60739d3'
DRIVER = 'assets/probe_development_sampling_native_model_init_v8.py'
THIS_CONTROL = 'tests/regression/development_sampling_comspec_chain_v1_checks.py'
ACTORS = (
    ('development_sampling_native_model_init_bootstrap_v7', 'development_sampling_native_model_init_bootstrap_v8'),
    ('development_sampling_native_model_init_parent_v7', 'development_sampling_native_model_init_parent_v8'),
    ('development_sampling_native_model_init_worker_v7', 'development_sampling_native_model_init_worker_v8'),
    ('development_sampling_model_init_admission_v7', 'development_sampling_model_init_admission_v8'),
    ('development_sampling_actual_model_monitor_v7', 'development_sampling_actual_model_monitor_v8'),
    ('development_sampling_native_gpu_target_v7', 'development_sampling_native_gpu_target_v8'),
    ('development_sampling_inference_source_loader_v8', 'development_sampling_inference_source_loader_v9'),
    ('development_sampling_source_bound_model_init_backend_v7', 'development_sampling_source_bound_model_init_backend_v8'),
)
MIGRATIONS = dict(ACTORS)
MIGRATIONS.update({
    'probe_development_sampling_native_model_init_v7': 'probe_development_sampling_native_model_init_v8',
    'logs/e210_repaired_model_init_20261012': 'logs/e211_comspec_model_init_20261012',
    'e210_native_model_init_protocol_v1': 'e211_native_model_init_protocol_v1',
})


def source_tree(relative):
    return ast.parse((ROOT / relative).read_bytes(), filename=relative)


def dump(node):
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def function(tree, name):
    values = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(values) != 1:
        raise AssertionError('Exactly one declared top-level function: ' + name)
    return values[0]


def assignments(tree):
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)}


def literal(node, names=None):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [literal(value, names) for value in node.elts]
        return set(values) if isinstance(node, ast.Set) else tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Name) and names is not None and node.id in names:
        return literal(names[node.id], names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        left, right = literal(node.left, names), literal(node.right, names)
        if type(left) is int and type(right) is int and 0 <= right <= 63:
            return left << right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict' and not node.args:
        if all(keyword.arg is not None for keyword in node.keywords):
            return {keyword.arg: literal(keyword.value, names) for keyword in node.keywords}
    raise AssertionError('Closed source literal required: ' + dump(node))


def migrated(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is str:
            for old, new in MIGRATIONS.items():
                node.value = node.value.replace(old, new)
        elif isinstance(node, ast.alias):
            node.name = MIGRATIONS.get(node.name, node.name)
        elif isinstance(node, ast.ImportFrom) and node.module in MIGRATIONS:
            node.module = MIGRATIONS[node.module]
    return tree


def saved_protocol():
    return json.loads((OUT / 'protocol_v1.json').read_bytes())


def shell_assignment_pair(raw):
    """Select the two actual adjacent Windows assignments, not a handwritten model."""
    tree = ast.parse(raw, filename=str(STDLIB_SHELL))
    candidates = []
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if not isinstance(body, list):
            continue
        for index, first in enumerate(body[:-1]):
            if isinstance(first, ast.Assign) and len(first.targets) == 1 and isinstance(first.targets[0], ast.Name) and first.targets[0].id == 'comspec':
                candidates.append((first, body[index + 1]))
    if len(candidates) != 1:
        raise AssertionError('Exactly the current Windows COMSPEC assignment pair')
    first, second = candidates[0]
    expected = ast.parse('comspec = os.environ.get("COMSPEC", "cmd.exe")\nargs = \'{} /c "{}"\'.format(comspec, args)').body
    if [dump(first), dump(second)] != [dump(node) for node in expected]:
        raise AssertionError('Actual local shell constructor changed')
    return ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(first), copy.deepcopy(second)], type_ignores=[]))


def construct_shell(pair, process_environment, child_environment=None):
    """Only two pure string assignments execute; FakeOS cannot call any OS API."""
    namespace = dict(os=types.SimpleNamespace(environ=dict(process_environment)), args='ver',
                     env={} if child_environment is None else dict(child_environment), __builtins__={})
    exec(compile(copy.deepcopy(pair), '<bound-stdlib-two-assignment-cpu-fixture>', 'exec'), namespace)
    return namespace['args']


def saved_event_templates():
    raw = (ROOT / TEMPLATE).read_bytes()
    if len(raw) != TEMPLATE_BYTES or hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise AssertionError('The original E210 native template changed')
    parent = json.loads(raw)
    final = parent['debug_observation']['events']
    if len(final) != 183 or [row['sequence'] for row in final] != list(range(1, 184)):
        raise AssertionError('Exactly the original 183 saved events')
    root, cmd = final[0]['identity'], final[155]['identity']
    profile = dict(root_pid=root['pid'], root_birth=root['native_create_time_100ns'],
                   root_executable=root['executable'], root_parent_pid=root['parent_pid'],
                   root_commandline=root['commandline'], system_directory=ntpath.dirname(cmd['executable']),
                   job_handle=parent['debug_observation']['job_handle'])
    # Each pre row is explicitly a replay derivation from saved post-Continue
    # metadata. It is not claimed to be an original pre-Continue raw receipt.
    before = []
    for saved in final[:156]:
        row = copy.deepcopy(saved)
        row.pop('continue_calls', None)
        row.pop('owned_query_close', None)
        row.pop('os_debug_handle_close_source', None)
        row.update(continue_attempts=0, continued=False)
        before.append(row)
    return copy.deepcopy(profile), before, copy.deepcopy(final[:156])


def prefix_ledger(profile, before, after):
    ledger = roles.NativeRoleLedger(copy.deepcopy(profile))
    for pre, final in zip(before[:155], after[:155]):
        ledger.observe_before_continue(copy.deepcopy(pre))
        ledger.observe_after_continue(copy.deepcopy(final))
    return ledger


def hypothetical_commandline(event, text):
    """Change only command text and its joined UTF16/native-size declarations."""
    value = copy.deepcopy(event)
    identity = value['identity']
    identity['commandline'] = text
    observation = identity['commandline_observation']
    raw = text.encode('utf-16-le')
    observation.update(commandline=text, raw_utf16_hex=raw.hex(), length_bytes=len(raw),
                       maximum_length_bytes=len(raw) + 2, buffer_bytes=len(raw) + 18,
                       return_length=len(raw) + 18)
    for call in identity['calls']:
        if call['api'] == 'NtQueryInformationProcess' and call['arguments']['information_class'] == 60:
            if call['arguments']['buffer_bytes'] == 0:
                call['values']['return_length'] = observation['return_length']
            else:
                call['arguments']['buffer_bytes'] = observation['buffer_bytes']
                call['values'] = copy.deepcopy(observation)
    return value


def set_parent(event, parent):
    info = event['identity']
    info['parent_pid'] = parent
    info['basic_information']['parent_pid'] = parent
    for call in info['calls']:
        if 'parent_pid' in call.get('values', {}):
            call['values']['parent_pid'] = parent


def set_birth(event, birth):
    info = event['identity']
    info['native_create_time_100ns'] = birth
    info['terminal_native_create_time_100ns'] = birth
    for call in info['calls']:
        if 'native_create_time_100ns' in call.get('values', {}):
            call['values']['native_create_time_100ns'] = birth


def recursive_source_names(seed):
    """Read static project imports without importing any selected module."""
    names = set(seed)
    pending = list(names)
    while pending:
        path = pending.pop()
        for node in ast.walk(source_tree(path)):
            dependencies = []
            if isinstance(node, ast.ImportFrom):
                if node.module == 'assets':
                    dependencies = ['assets/' + item.name + '.py' for item in node.names]
                elif (node.module or '').startswith(('assets.', 'utils.', 'models.', 'datasets.')):
                    dependencies = [node.module.replace('.', '/') + '.py']
            elif isinstance(node, ast.Import):
                dependencies = [item.name.replace('.', '/') + '.py' for item in node.names
                                if item.name.startswith(('assets.', 'utils.', 'models.', 'datasets.'))]
            for dependency in dependencies:
                if (ROOT / dependency).is_file() and dependency not in names:
                    names.add(dependency)
                    pending.append(dependency)
    return sorted(names)


class ComspecChainChecks(unittest.TestCase):
    def test_bound_local_stdlib_uses_process_comspec_before_child_env(self):
        protocol = saved_protocol()
        snapshot = protocol['stdlib_shell_source_snapshot']
        self.assertEqual(set(snapshot), {'binding', 'identity'})
        self.assertEqual(Path(snapshot['binding']['path']), STDLIB_SHELL)
        raw = STDLIB_SHELL.read_bytes()
        stat = STDLIB_SHELL.stat()
        self.assertEqual(snapshot['binding']['bytes'], len(raw))
        self.assertEqual(snapshot['binding']['sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(snapshot['identity'], dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size,
                                                   mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns))
        pair = shell_assignment_pair(raw)
        _, before, _ = saved_event_templates()
        self.assertEqual(before[155]['identity']['commandline'], 'cmd.exe /c "ver"')
        self.assertEqual(construct_shell(pair, {}), before[155]['identity']['commandline'])
        self.assertEqual(construct_shell(pair, {'COMSPEC': SYSTEM_SHELL}), SYSTEM_SHELL + ' /c "ver"')
        self.assertEqual(construct_shell(pair, {}, {'COMSPEC': SYSTEM_SHELL}), before[155]['identity']['commandline'])
        self.assertEqual(construct_shell(pair, {'COMSPEC': SYSTEM_SHELL}, {'COMSPEC': 'cmd.exe'}), SYSTEM_SHELL + ' /c "ver"')

    def test_saved_prefix_and_hypothetical_comspec_keep_strict_native_roles(self):
        self.assertEqual(hashlib.sha256((ROOT / ROLES).read_bytes()).hexdigest(), ROLES_SHA256)
        profile, before, after = saved_event_templates()
        self.assertEqual(before[155]['type'], 'CREATE_PROCESS')
        self.assertEqual(before[155]['identity']['executable'], SYSTEM_SHELL)
        rejected = prefix_ledger(profile, before, after)
        with self.assertRaises(roles.RoleValidationError) as original:
            rejected.observe_before_continue(copy.deepcopy(before[155]))
        self.assertIn('Absolute bounded Win32 image path', str(original.exception))
        self.assertEqual(rejected.receipt()['first_failure']['pending_sequence'], None)
        pair = shell_assignment_pair(STDLIB_SHELL.read_bytes())
        hypothetical_text = construct_shell(pair, {'COMSPEC': SYSTEM_SHELL})
        hypothetical = hypothetical_commandline(before[155], hypothetical_text)
        # Reversing exactly the permitted text/UTF16/size edits recovers every
        # original image, native API, PID, birth, parent, Job and close fact.
        self.assertEqual(hypothetical_commandline(hypothetical, before[155]['identity']['commandline']), before[155])
        accepted = prefix_ledger(profile, before, after)
        observation = accepted.observe_before_continue(hypothetical)
        self.assertEqual(observation, dict(sequence=156, accepted_before_continue=True, actual_authority=False))
        receipt = accepted.receipt()
        self.assertEqual([row['role'] for row in receipt['process_roles']], ['ROOT', 'CMD_VERSION_QUERY'])
        self.assertEqual(receipt['continued_event_count'], 155)
        self.assertEqual(receipt['pending_event']['sequence'], 156)
        self.assertFalse(receipt['complete'])
        for key in ('actual_authority', 'execution_authorized', 'model_authority', 'scientific_completion', 'live_native_observation_performed'):
            self.assertIs(receipt[key], False)
        cases = {
            'additional_command': lambda event: hypothetical_commandline(event, SYSTEM_SHELL + ' /c "ver & echo x"'),
            'wrong_image': lambda event: event['identity'].__setitem__('executable', r'C:\Windows\System32\powershell.exe'),
            'wrong_parent': lambda event: set_parent(event, profile['root_parent_pid']),
            'wrong_job': lambda event: event['identity']['calls'][5]['arguments'].__setitem__('job_handle', profile['job_handle'] + 1),
            'birth_not_after_parent': lambda event: set_birth(event, profile['root_birth'] - 1),
        }
        for name, mutation in cases.items():
            with self.subTest(metadata_negative=name):
                event = copy.deepcopy(hypothetical)
                changed = mutation(event)
                if changed is not None:
                    event = changed
                ledger = prefix_ledger(profile, before, after)
                with self.assertRaises(roles.RoleValidationError) as first:
                    ledger.observe_before_continue(event)
                self.assertEqual(ledger.receipt()['status'], 'FAIL_METADATA_NATIVE_PROCESS_ROLES')
                with self.assertRaises(roles.RoleValidationError) as sticky:
                    ledger.observe_before_continue(copy.deepcopy(hypothetical))
                self.assertIs(sticky.exception, first.exception)

    def test_current_chain_closes_comspec_preserves_caps_and_historical_custody(self):
        protocol = saved_protocol()
        bootstrap = source_tree('assets/' + ACTORS[0][1] + '.py')
        parent = source_tree('assets/' + ACTORS[1][1] + '.py')
        expected_gate = ast.parse("""closed_shell_environment = protocol.get('closed_shell_environment')
require(type(closed_shell_environment) is dict and set(closed_shell_environment) == {'COMSPEC'}
    and type(closed_shell_environment['COMSPEC']) is str
    and closed_shell_environment['COMSPEC'] == r'C:\Windows\System32\cmd.exe'
    and type(protocol.get('debug_system_directory')) is str
    and closed_shell_environment['COMSPEC'] == protocol['debug_system_directory']+r'\cmd.exe',
    'Closed explicit System32 shell environment joins the bound debug directory')
require(os.environ.get('COMSPEC') == closed_shell_environment['COMSPEC'],
    'Current native actor has the exact bound System32 COMSPEC')
""").body
        for old, new in ACTORS:
            expected = migrated(source_tree('assets/' + old + '.py'))
            current = source_tree('assets/' + new + '.py')
            if new == ACTORS[0][1]:
                load = function(expected, 'load')
                for node in ast.walk(load):
                    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
                        changes = {
                            dump(ast.parse("protocol['control_tests']", mode='eval').body): 36,
                            dump(ast.parse("protocol['fresh_control_tests']", mode='eval').body): 3,
                            dump(ast.parse("protocol['retained_control_tests']", mode='eval').body): 33,
                        }
                        if dump(node.left) in changes:
                            node.comparators[0] = ast.Constant(changes[dump(node.left)])
                indexes = [index for index, node in enumerate(load.body)
                           if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'protocol_binding' for target in node.targets)]
                self.assertEqual(len(indexes), 1)
                load.body[indexes[0]:indexes[0]] = copy.deepcopy(expected_gate)
            elif new == ACTORS[1][1]:
                entry = function(expected, 'run')
                declarations = [node for node in ast.walk(entry) if isinstance(node, ast.Assign)
                                and any(isinstance(target, ast.Name) and target.id == 'env' for target in node.targets)]
                self.assertEqual(len(declarations), 1)
                inserted = False
                for node in ast.walk(entry):
                    body = getattr(node, 'body', None)
                    if isinstance(body, list):
                        for index, statement in enumerate(body):
                            if dump(statement) == dump(ast.parse("env.update(E200_NATIVE_MODEL_INIT_ONLY='1',CUDA_VISIBLE_DEVICES='')").body[0]):
                                body.insert(index + 1, ast.parse("env.update(protocol['closed_shell_environment'])").body[0])
                                inserted = True
                                break
                        if inserted:
                            break
                self.assertTrue(inserted)
            self.assertEqual(dump(current), dump(expected), new)
        self.assertEqual(hashlib.sha256((ROOT / PUMP).read_bytes()).hexdigest(), PUMP_SHA256)
        self.assertEqual(hashlib.sha256((ROOT / ROLES).read_bytes()).hexdigest(), ROLES_SHA256)
        declared = assignments(bootstrap)
        self.assertEqual(literal(declared['DIAGNOSTIC_CAPS']), dict(wall_seconds=240, host_rss_bytes=4 << 30, field_calls=0))
        self.assertEqual(literal(declared['OUTER_WATCHDOG']), dict(wall_seconds=270, host_rss_bytes=4 << 30, poll_seconds=.01, cleanup_seconds=2))
        self.assertEqual(protocol['diagnostic_caps'], literal(declared['DIAGNOSTIC_CAPS']))
        self.assertEqual(protocol['model_init'], literal(declared['MODEL_INIT']))
        self.assertEqual(protocol['closed_shell_environment'], {'COMSPEC': SYSTEM_SHELL})
        self.assertEqual((protocol['control_tests'], protocol['fresh_control_tests'], protocol['retained_control_tests']), (36, 3, 33))
        self.assertEqual(protocol['execution_scope'], 'MODEL_INIT_ZERO_FORWARD')
        self.assertIs(protocol['native_execution_authorized'], True)
        self.assertIs(protocol['default_execution_changed'], False)
        self.assertEqual(protocol['training_admission'], 'NO_GO')
        self.assertEqual(protocol['full_gradient_scientific_completions'], '0/2')
        self.assertFalse((OUT / 'native_parent_attempt_consumed_v1.json').exists())
        self.assertEqual(protocol['source_closure_policy'],
                         'CURRENT_EXECUTABLE_IMPORT_CLOSURE_HISTORICAL_SOURCES_RAW_PROTECTED')
        self.assertEqual((protocol['source_count_cap'], protocol['source_input_byte_cap'],
                          protocol['preserved_previous_source_count']), (128, 16 << 20, 128))
        self.assertIs(protocol['stdlib_shell_source_is_framework_abi_closure'], False)
        driver = source_tree(DRIVER)
        driver_names = assignments(driver)
        self.assertEqual(literal(driver_names['CONTROL_TESTS']), 36)
        new = literal(driver_names['NEW'])
        minimum = literal(declared['MINIMUM_SOURCES'], declared)
        self.assertIn(THIS_CONTROL, new)
        source_names = function(driver, 'source_names')
        seeds = [node.value for node in ast.walk(source_names) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'names' for target in node.targets)]
        self.assertEqual(len(seeds), 1)
        self.assertEqual(dump(seeds[0]), dump(ast.parse('set(NEW) | boot.MINIMUM_SOURCES', mode='eval').body))
        self.assertFalse(any(isinstance(node, ast.alias) and node.name.startswith('probe_development_sampling_native_model_init_v')
                             and node.name != 'probe_development_sampling_native_model_init_v8' for node in ast.walk(driver)))
        actual = recursive_source_names(set(new) | minimum)
        self.assertEqual([row['binding']['path'] for row in protocol['sources']], actual)
        self.assertLessEqual(len(actual), 128)
        self.assertLessEqual(sum((ROOT / name).stat().st_size for name in actual), 16 << 20)
        calls = [node for node in ast.walk(function(driver, 'run')) if isinstance(node, ast.Call)]
        applied = [node for node in calls if dump(node) == dump(ast.parse("env.update(protocol['closed_shell_environment'])", mode='eval').body)]
        self.assertEqual(len(applied), 1)
        baseline = json.loads((OUT / 'preservation_baseline_v1.json').read_bytes())
        custody = {row['binding']['path']: row for row in baseline['protected_snapshots']}
        historical = json.loads((ROOT / 'logs/e210_repaired_model_init_20261012/protocol_v1.json').read_bytes())
        self.assertEqual(len(historical['sources']), 128)
        for row in historical['sources']:
            self.assertEqual(custody[row['binding']['path']], row)
        self.assertEqual(protocol['retained_control_evidence']['case_count'], 33)


if __name__ == '__main__':
    unittest.main(verbosity=2)
