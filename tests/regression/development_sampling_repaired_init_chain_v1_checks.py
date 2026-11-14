"""One static CPU control for the separately frozen E210 canonical chain.

Only Python source bytes and AST nodes are read. No project module is imported,
no selected definition is executed, and no framework, material, process, clock,
Job or native API is called. A passing source contract supplies no initialized
model, speed measurement, GPU result or scientific completion.
"""
import ast
import hashlib
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
ACTORS = (
    ('development_sampling_native_model_init_bootstrap_v6',
     'development_sampling_native_model_init_bootstrap_v7'),
    ('development_sampling_native_model_init_parent_v6',
     'development_sampling_native_model_init_parent_v7'),
    ('development_sampling_native_model_init_worker_v6',
     'development_sampling_native_model_init_worker_v7'),
    ('development_sampling_model_init_admission_v6',
     'development_sampling_model_init_admission_v7'),
    ('development_sampling_actual_model_monitor_v6',
     'development_sampling_actual_model_monitor_v7'),
    ('development_sampling_native_gpu_target_v6',
     'development_sampling_native_gpu_target_v7'),
    ('development_sampling_inference_source_loader_v7',
     'development_sampling_inference_source_loader_v8'),
    ('development_sampling_source_bound_model_init_backend_v6',
     'development_sampling_source_bound_model_init_backend_v7'),
)
MIGRATIONS = dict(ACTORS)
MIGRATIONS.update({
    'probe_development_sampling_native_model_init_v6':
        'probe_development_sampling_native_model_init_v7',
    'logs/e209_model_init_repair_20261012': 'logs/e210_repaired_model_init_20261012',
    'e209_native_model_init_protocol_v1': 'e210_native_model_init_protocol_v1',
    'Twenty saved effective controls preserve the original failed suite and raw history':
        'Saved effective controls preserve the original failed suite and raw history',
    'Twenty retained plus twelve distinct fresh controls without a repeated original case':
        'Saved retained plus distinct fresh controls without a repeated original case',
    'Current fresh twelve-case result': 'Current fresh case result',
    'Exactly twelve named current CPU controls grant no execution authority':
        'Exactly protocol-named current CPU controls grant no execution authority',
})
DRIVER = 'assets/probe_development_sampling_native_model_init_v7.py'
THIS_CONTROL = 'tests/regression/development_sampling_repaired_init_chain_v1_checks.py'
PUMP = 'assets/development_sampling_model_init_debug_pump_v2.py'
PUMP_SHA256 = '9b719fc55703509ca4648a5ecd4b7b3dc4066664b142f2d4918beefee87dd628'
PRESERVED_HELPERS = {
    PUMP,
    'assets/development_sampling_native_process_roles_v2.py',
    'assets/development_sampling_worker_singleton_barrier_v1.py',
}


def source_tree(relative):
    return ast.parse((ROOT / relative).read_bytes(), filename=relative)


def dump(node):
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def expression(text):
    return ast.parse(text, mode='eval').body


def function(tree, name):
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1:
        raise AssertionError('Exactly one top-level source function required: ' + name)
    return matches[0]


def assignment(tree, name):
    matches = [node.value for node in tree.body if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == name]
    if len(matches) != 1:
        raise AssertionError('Exactly one top-level source assignment required: ' + name)
    return matches[0]


def migrated(tree):
    """Rename only the fixed canonical bindings and four count-message labels."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is str:
            value = node.value
            for old, new in MIGRATIONS.items():
                value = value.replace(old, new)
            node.value = value
        elif isinstance(node, ast.alias):
            node.name = MIGRATIONS.get(node.name, node.name)
        elif isinstance(node, ast.ImportFrom) and node.module in MIGRATIONS:
            node.module = MIGRATIONS[node.module]
        elif isinstance(node, ast.Name):
            node.id = MIGRATIONS.get(node.id, node.id)
    return tree


def expected_bootstrap(tree):
    """Allow only the explicit 33 = 1 + 32 saved-control protocol migration."""
    tree = migrated(tree)
    load = function(tree, 'load')
    replacements = {
        "protocol['control_tests']": '33',
        "protocol['fresh_control_tests']": '1',
        "protocol['retained_control_tests']": '32',
        "checked_retained['case_count']": "protocol['retained_control_tests']",
        'len(cases)': 'fresh_count',
        'len(set(cases))': 'fresh_count',
        "controls['fresh_tests']": 'fresh_count',
        "controls['retained_tests']": 'retained_count',
        "fresh_result['tests']": 'fresh_count',
        'len(headers)': 'fresh_count',
        'len({row[0] for row in headers})': 'fresh_count',
    }
    replacements = {dump(expression(left)): expression(right) for left, right in replacements.items()}
    seen = set()
    for node in ast.walk(load):
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            key = dump(node.left)
            if key in replacements:
                if len(node.comparators) != 1 or not isinstance(node.comparators[0], ast.Constant):
                    raise AssertionError('Original fixed saved-control comparison required')
                node.comparators[0] = replacements[key]
                seen.add(key)
    if seen != set(replacements):
        raise AssertionError('Every and only declared original control comparison must be migrated')
    indexes = [index for index, node in enumerate(load.body) if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == 'cases']
    if len(indexes) != 1:
        raise AssertionError('Exactly one original protocol case list assignment required')
    declaration = ast.parse("fresh_count, retained_count = protocol['fresh_control_tests'], protocol['retained_control_tests']").body[0]
    load.body.insert(indexes[0] + 1, declaration)
    return tree


def safe_value(node, names=None):
    """Read a closed literal expression; never compile or evaluate source."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [safe_value(item, names) for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else set(values) if isinstance(node, ast.Set) else values
    if isinstance(node, ast.Name) and names is not None and node.id in names:
        return safe_value(names[node.id])
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        left, right = safe_value(node.left, names), safe_value(node.right, names)
        if type(left) is int and type(right) is int and 0 <= right <= 63:
            return left << right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict' and not node.args:
        if all(keyword.arg is not None for keyword in node.keywords):
            return {keyword.arg: safe_value(keyword.value, names) for keyword in node.keywords}
    raise AssertionError('Closed literal AST expression required: ' + dump(node))


def keywords(call):
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != 'dict':
        raise AssertionError('Explicit dict declaration required')
    result = {keyword.arg: keyword.value for keyword in call.keywords}
    if None in result or len(result) != len(call.keywords):
        raise AssertionError('Unique explicit declaration keys required')
    return result


def has_expression(tree, text):
    expected = dump(expression(text))
    return any(isinstance(node, ast.expr) and dump(node) == expected for node in ast.walk(tree))


class RepairedInitChainChecks(unittest.TestCase):
    def test_new_canonical_chain_preserves_repairs_and_original_limits(self):
        current_actors = {}
        for old, new in ACTORS:
            previous = source_tree('assets/' + old + '.py')
            current = source_tree('assets/' + new + '.py')
            expected = expected_bootstrap(previous) if old.endswith('bootstrap_v6') else migrated(previous)
            self.assertEqual(dump(current), dump(expected), 'Only the fixed canonical/count migration: ' + new)
            current_actors[new] = current
            for node in ast.walk(current):
                if isinstance(node, ast.alias):
                    self.assertNotIn(node.name, dict(ACTORS), 'Active imports must use the fresh canonical actor')
                if isinstance(node, ast.Constant) and type(node.value) is str:
                    self.assertFalse(any(old_name in node.value for old_name, unused in ACTORS),
                                     'Active strings must use the fresh canonical actor')

        boot = current_actors['development_sampling_native_model_init_bootstrap_v7']
        self.assertEqual(safe_value(assignment(boot, 'DIAGNOSTIC_CAPS')),
                         dict(wall_seconds=240, host_rss_bytes=4 << 30, field_calls=0))
        self.assertEqual(safe_value(assignment(boot, 'OUTER_WATCHDOG')),
                         dict(wall_seconds=270, host_rss_bytes=4 << 30, poll_seconds=.01, cleanup_seconds=2))
        self.assertEqual(safe_value(assignment(boot, 'MODEL_INIT')),
                         dict(stage_initial='TARGET_QUERY_ONLY', stage_model='MODEL_INIT_ONLY', field_calls=0,
                              expires_from_original_owner_start_seconds=240, full_job_authority=False,
                              reference_authority=False, scientific_journal_authority=False))
        self.assertEqual(safe_value(assignment(boot, 'CAPS')),
                         dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
                              host_rss_bytes=8 << 30, raw_export_bytes=32 << 20))
        boot_load = function(boot, 'load')
        self.assertTrue(has_expression(boot_load, "protocol.get('native_execution_authorized') is True"))
        self.assertTrue(has_expression(boot_load, "protocol.get('execution_scope') == 'MODEL_INIT_ZERO_FORWARD'"))

        backend = current_actors['development_sampling_source_bound_model_init_backend_v7']
        build = function(backend, 'build_model_init_backend')
        raw_checks = [node for node in ast.walk(build) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Attribute) and node.func.attr == 'verify_model_material']
        self.assertEqual(len(raw_checks), 1)
        check = [keyword.value for keyword in raw_checks[0].keywords if keyword.arg == 'check']
        self.assertEqual(len(check), 1)
        self.assertEqual(dump(check[0]), dump(expression("lambda: native.check('model_init_material:before')")))
        self.assertTrue(has_expression(build, 'admission.native_entry(capability)'))
        actions = [node for node in ast.walk(build) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Attribute) and node.func.attr == 'action' and node.args
                   and isinstance(node.args[0], ast.Constant)
                   and node.args[0].value == 'verify_original_model_material_raw']
        self.assertEqual(len(actions), 1, 'The original full monitor action still surrounds the raw check')
        self.assertTrue(any(node is raw_checks[0] for node in ast.walk(actions[0])))

        pump_raw = (ROOT / PUMP).read_bytes()
        self.assertEqual(hashlib.sha256(pump_raw).hexdigest(), PUMP_SHA256,
                         'The complete saved E209 held-exit wait repair must be reused unchanged')
        pump = ast.parse(pump_raw, filename=PUMP)
        self.assertEqual(safe_value(assignment(pump, 'MAX_HELD_EXIT_WAIT_CALLS')), 256)
        self.assertEqual(safe_value(assignment(pump, 'MAX_HELD_EXIT_WAIT_SLICE_MS')), 10)
        self.assertEqual(safe_value(assignment(pump, 'HOST_RSS_BYTES')), 4 << 30)
        describes = [node.value for node in function(pump, 'describe').body if isinstance(node, ast.Return)]
        self.assertEqual(len(describes), 1)
        pump_contract = keywords(describes[0])
        for name, value in dict(original_diagnostic_seconds=240, cleanup_seconds=2,
                                normal_held_exit_timeout_ms=0,
                                held_exit_wait_horizon='ORIGINAL_STOP_PLUS_TWO_SECONDS_AND_CALLER_MONOTONIC_MINIMUM',
                                failed_held_exit_attempts_retained=True, actual_authority=False).items():
            self.assertEqual(safe_value(pump_contract[name]), value)

        driver = source_tree(DRIVER)
        self.assertEqual(dump(assignment(driver, 'OUT')), dump(expression("ROOT / 'logs/e210_repaired_model_init_20261012'")))
        self.assertEqual(safe_value(assignment(driver, 'CONTROL_TESTS')), 33)
        self.assertEqual(safe_value(assignment(driver, 'TEST_MODULES')),
                         ['tests.regression.development_sampling_repaired_init_chain_v1_checks'])
        self.assertEqual(dump(assignment(driver, 'TEST_CLASSES')),
                         dump(expression("dict(zip(TEST_MODULES, ('RepairedInitChainChecks',)))")))
        self.assertEqual(dump(assignment(driver, 'TEST_COUNTS')), dump(expression('dict(zip(TEST_MODULES, (1,)))')))
        self.assertEqual(set(safe_value(assignment(driver, 'NEW'))),
                         {'assets/' + new + '.py' for unused, new in ACTORS} | PRESERVED_HELPERS | {DRIVER, THIS_CONTROL})
        protocol_calls = [node for node in ast.walk(function(driver, 'prepare')) if isinstance(node, ast.Call)
                          and isinstance(node.func, ast.Name) and node.func.id == 'dict'
                          and any(keyword.arg == 'schema' and isinstance(keyword.value, ast.Constant)
                                  and keyword.value.value == 'e210_native_model_init_protocol_v1'
                                  for keyword in node.keywords)]
        self.assertEqual(len(protocol_calls), 1)
        protocol = keywords(protocol_calls[0])
        names = {'CONTROL_TESTS': assignment(driver, 'CONTROL_TESTS')}
        for name, value in dict(control_tests=33, fresh_control_tests=1, retained_control_tests=32,
                                execution_scope='MODEL_INIT_ZERO_FORWARD', native_execution_authorized=True,
                                prior_native_repeated=False, default_execution_changed=False,
                                training_admission='NO_GO', full_gradient_scientific_completions='0/2').items():
            self.assertEqual(safe_value(protocol[name], names), value, 'Closed E210 field: ' + name)
        self.assertEqual(safe_value(protocol['diagnostic_caps']),
                         dict(wall_seconds=240, host_rss_bytes=4 << 30, field_calls=0))
        self.assertEqual(safe_value(protocol['outer_watchdog']),
                         dict(wall_seconds=270, host_rss_bytes=4 << 30, poll_seconds=.01, cleanup_seconds=2))
        source_names = function(driver, 'source_names')
        self.assertTrue(has_expression(source_names, "len(prior['sources']) == 118"))
        self.assertTrue(has_expression(source_names, 'len(names) <= 128'))
        run = function(driver, 'run')
        self.assertTrue(has_expression(run, "protocol.get('native_execution_authorized') is True"))
        self.assertTrue(has_expression(run, "protocol.get('execution_scope') == 'MODEL_INIT_ZERO_FORWARD'"))
        retained = function(driver, 'check_retained_controls')
        self.assertTrue(has_expression(retained, "protocol['native_execution_authorized'] is False"))
        self.assertTrue(has_expression(retained, "protocol['control_tests'] == 32"))
        self.assertTrue(has_expression(retained, "protocol['fresh_control_tests'] == 12"))
        self.assertTrue(has_expression(retained, "protocol['retained_control_tests'] == 20"))
        self.assertTrue(has_expression(retained, "control['original_suite_status'] == 'FAIL'"))
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                             and isinstance(node.func.value, ast.Name) and node.func.value.id == 'subprocess'
                             for node in ast.walk(retained)), 'Saved 32 controls are read without another test process')
        for node in ast.walk(driver):
            if isinstance(node, ast.ImportFrom) and node.module == 'assets':
                self.assertFalse(any(alias.name in dict(ACTORS) for alias in node.names),
                                 'Fresh driver must not import an old active actor')
