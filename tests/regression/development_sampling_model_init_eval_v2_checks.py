"""One E200 append-only CPU correction for the bound eval callback contract.

Only raw Python source and AST are read. No capability, fixture, native entry,
framework, model, checkpoint or scientific array is constructed or executed.
The original nineteen successful controls and failed twentieth are preserved.
"""
import ast
import copy
from pathlib import Path
import unittest

ROOT = Path(__file__).absolute().parents[2]
COLD = 'assets/probe_development_sampling_source_cost_v7.py'
BACKEND = 'assets/development_sampling_source_bound_model_init_backend_v2.py'


def parsed(path):
    return ast.parse((ROOT / path).read_bytes(), filename=path)


def klass(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)


def function(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def dump(node):
    return ast.dump(node, include_attributes=False)


def body(source):
    return ast.parse(source).body


class ModelInitEvalCorrectionChecks(unittest.TestCase):
    def test_original_bound_eval_and_readonly_encoder_are_inherited_with_observed_facts(self):
        # Preserve the entire failed initializer-equivalence case; the sole
        # eval correction below follows its exact original action callback.
        original = function(klass(parsed('assets/development_sampling_source_bound_cold_backend_v1.py'),
                                  'SourceBoundColdBackend'), 'initialize')
        expected = copy.deepcopy(original)
        prefix = body("""
from assets import development_sampling_model_init_admission_v2 as admission
capability = getattr(self, 'capability', None)
verified_permission = admission.require_model_init_capability(capability, stage='TARGET_QUERY_ONLY')
require(type(capability) is admission.ModelInitCapability and type(verified_permission) is dict,
        'Canonical registered target-query-only capability required before initialization')
require(type(self) is SourceBoundModelInitBackend and self in _CORES,
        'Original registered model-init core required')
record = _CORES[self]
require(record['capability'] is capability and verified_permission is record['permission']
        and verified_permission is getattr(self, 'permission', None) and permission is verified_permission,
        'Initializer must retain the original registered permission object')
require(not record['initialize_attempted'], 'One original initializer attempt; no retry')
record['initialize_attempted'] = True
require(Path(root).absolute() == ROOT, 'Actual initializer requires the canonical current workspace root')
require(type(monitor) is owned._InitializationMonitor and monitor.core is self,
        'Initializer requires the original owned resource-detaching monitor proxy')
actual_monitor = _registered_monitor(monitor, capability, core=self)
""")
        target = body("""
from assets import development_sampling_native_gpu_target_v2 as target
expected = permission['identity']
require('torch' not in sys.modules, 'Fresh CUDA runtime before physical UUID selection')
monitor.check('physical_target_query_before')
chosen = monitor.action('physical_target_query', lambda: target.select_device(capability, actual_monitor))
monitor.check('physical_target_query_returned')
require(chosen['uuid'] == expected['gpu_uuid'] and chosen['name'] == expected['gpu_name'],
    'Current NVIDIA physical UUID/name differs from reviewed target')
""")
        upgrade = body("""
require(host == expected['host_id'] and boot == expected['boot_id'],
    'Current original native host/boot differs from initialization entry')
verified_permission = monitor.action('verify_current_target',
    lambda: admission.verify_current_target(capability, torch, chosen, software, flags))
require(verified_permission is permission
    and admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY') is permission,
    'Target verification must retain the original registered permission object')
expected = permission['identity']
""")
        expected.body = ([original.body[0]] + prefix + original.body[7:9]
            + ast.parse('from assets import development_sampling_inference_source_loader_v3 as source_loader').body
            + original.body[10:18] + target + original.body[30:57] + upgrade + original.body[57:])
        current_initializer = function(klass(parsed(BACKEND), 'SourceBoundModelInitBackend'), 'initialize')
        self.assertEqual(len(original.body), 87)
        self.assertEqual(len(current_initializer.body), 92)
        self.assertEqual(dump(expected), dump(current_initializer))
        cold = klass(parsed(COLD), 'TorchColdBackend')
        encoder = function(cold, 'initialize_encoder_state')
        expected_encoder = ast.parse("""
def initialize_encoder_state(self, state):
    monitor=self.monitor; torch=self.torch
    require(type(state) is dict and 'encoder' in state,'Current checkpoint encoder dictionary')
    hashed=monitor.action('checkpoint_encoder_hash',lambda:nested_tensor_hash(state['encoder'],torch,
        check=lambda:monitor.guard.check('checkpoint_tensor_hash_entry')))
    require(hashed==ENCODER,'Current checkpoint complete encoder hash differs')
    monitor.action('model_load_state_dict',lambda:self.model.load_state_dict(state['encoder'],strict=True))
    monitor.action('model_requires_grad_disabled',lambda:self.model.requires_grad_(False))
    monitor.action('model_eval',self.model.eval)
    monitor.action('model_cuda_transfer',lambda:self.model.to(self.device))
    require(self.state_hash()==ENCODER,'Current loaded complete model hash differs')
""").body[0]
        self.assertEqual(len(encoder.body), 10)
        self.assertEqual(dump(encoder), dump(expected_encoder))
        eval_action = encoder.body[7].value
        self.assertEqual(dump(eval_action), dump(ast.parse(
            "monitor.action('model_eval', self.model.eval)").body[0].value))
        self.assertIsInstance(eval_action.args[1], ast.Attribute)
        readonly = function(cold, 'assert_readonly')
        expected_readonly = ast.parse("""
def assert_readonly(self):
    require(not self.model.training and not any(module.training for module in self.model.modules())
        and not any(p.requires_grad or p.grad is not None for p in self.model.parameters())
        and not self.torch.is_grad_enabled()
        and not any(name == 'trainers' or name.startswith('trainers.') for name in sys.modules),
        'Eval/all-module/gradient/trainer zero-update contract')
""").body[0]
        self.assertEqual(dump(readonly), dump(expected_readonly))
        current = parsed(BACKEND)
        core = klass(current, 'SourceBoundModelInitBackend')
        self.assertEqual([dump(base) for base in core.bases],
                         [dump(ast.parse('frozen.TorchColdBackend').body[0].value)])
        overridden = {node.name for node in core.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({'initialize_encoder_state', 'assert_readonly', 'state_hash'}.isdisjoint(overridden))
        frozen_import = next(node for node in current.body if isinstance(node, ast.ImportFrom)
            and node.module == 'assets' and any(alias.asname == 'frozen' for alias in node.names))
        self.assertEqual([(alias.name, alias.asname) for alias in frozen_import.names],
                         [('probe_development_sampling_source_cost_v7', 'frozen')])
        facts = function(current, '_initialization_facts')
        self.assertEqual(dump(facts.body[0]), dump(ast.parse('encoder_sha256 = core.state_hash()').body[0]))
        self.assertEqual(dump(facts.body[1]), dump(ast.parse(
            "require(encoder_sha256 == frozen.ENCODER, 'Actual loaded encoder hash remains the original E9 encoder')").body[0]))
        self.assertEqual(dump(facts.body[2]), dump(ast.parse(
            "monitor.action('terminal_assert_readonly', core.assert_readonly)").body[0]))
        parameters = function(facts, 'parameter_facts')
        expected_parameters = ast.parse("""
def parameter_facts():
    parameters = list(core.model.parameters())
    require(parameters and all(parameter.requires_grad is False and parameter.grad is None for parameter in parameters),
        'Actual model parameters remain readonly without gradients')
    require(all(module.training is False for module in core.model.modules()), 'Actual model modules remain eval')
    return dict(parameter_tensors=len(parameters), parameter_elements=sum(parameter.numel() for parameter in parameters),
        parameter_dtypes=sorted({str(parameter.dtype) for parameter in parameters}),
        parameter_devices=sorted({str(parameter.device) for parameter in parameters}),
        all_parameters_requires_grad_false=True, all_parameter_grad_none=True, all_modules_eval=True)
""").body[0]
        self.assertEqual(dump(parameters), dump(expected_parameters))
        self.assertEqual(dump(facts.body[4]), dump(ast.parse(
            "parameters = monitor.action('terminal_parameter_metadata', parameter_facts)").body[0]))
        observed = {keyword.arg: keyword.value for keyword in facts.body[-1].value.keywords}
        self.assertEqual(dump(observed['torch_grad_enabled']), dump(ast.parse(
            "monitor.action('terminal_grad_state', core.torch.is_grad_enabled)").body[0].value))
        self.assertEqual(dump(observed['encoder_state_hash_observed']), dump(ast.Name(id='encoder_sha256', ctx=ast.Load())))
        self.assertEqual(dump(observed['parameters']), dump(ast.Name(id='parameters', ctx=ast.Load())))
        self.assertEqual(dump(observed['original_model_hook_registered']), dump(ast.parse(
            'monitor.hook_model is core.model and monitor.hook_handle is core.hook').body[0].value))
        initializer = function(core, 'initialize')
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'action' and node.args and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == 'torch_grad_disabled'
            and dump(node.args[1]) == dump(ast.parse('lambda: torch.set_grad_enabled(False)').body[0].value)
            for node in ast.walk(initializer)))
        handle = klass(current, 'ModelInitHandle')
        receipt = function(handle, 'receipt')
        returned = {keyword.arg: keyword.value for keyword in receipt.body[-1].value.keywords}
        self.assertEqual(dump(returned['monitor']), dump(ast.parse("record['monitor'].receipt()").body[0].value))
        for field in ('sampling_authorized', 'full_job_authority', 'reference_authority',
                      'scientific_journal_authority', 'scientific_completion', 'training_authorized'):
            self.assertIs(returned[field].value, False)
        self.assertEqual(returned['optimizer_updates'].value, 0)
        schema = next(node for node in current.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'SCHEMA' for target in node.targets))
        self.assertEqual(schema.value.value, 'development_sampling_source_bound_model_init_backend_v2')
        deny = function(current, '_deny_sampling')
        self.assertEqual(len(deny.body), 1)
        self.assertIsInstance(deny.body[0], ast.Raise)
        for name in ('prepare', 'seed', 'sample', 'to_numpy'):
            refusal = function(handle, name)
            self.assertEqual(dump(refusal.body[0]), dump(ast.parse('return _deny_sampling()').body[0]))
            self.assertEqual(len(refusal.body), 1)


if __name__ == '__main__':
    unittest.main()
