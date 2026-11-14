"""Held backend algorithms exercised with explicit finite CPU dependency facades.

No Torch import, project model import, material filesystem IO or native API is
performed by importing this file or calling describe(). The owner provides
Torch, canonical guard/loader modules and already verified held backend bytes.
Only the backend's actual AST definitions execute; its dependency imports and
permission/resource interfaces are explicitly synthetic. These controls grant
no candidate-factory authority and are not a GPU or project-model experiment.
"""
from __future__ import annotations

import ast
import builtins
from collections import OrderedDict, UserDict
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import types
import unittest
import weakref


SCHEMA = 'development_sampling_guarded_backend_wiring_cpu_checks_v2'
BACKEND_PATH = 'assets/development_sampling_source_bound_model_init_backend_v18.py'
OUTPUT_CAP = 96 << 10
CASE_NAMES = (
    'test_01_actual_backend_success_scope_through_handle_close',
    'test_02_source_import_caught_forward_stays_failure',
    'test_03_constructor_caught_direct_alias_stays_failure',
    'test_04_constructor_module_call_denial_propagates',
    'test_05_state_pre_hook_caught_forward_stays_failure',
    'test_06_state_post_hook_forward_denial_propagates',
    'test_07_terminal_caught_forward_stays_failure',
    'test_08_cleanup_caught_forward_stays_failure_and_restores',
    'test_09_constructor_primary_cleanup_logging_secondaries_preserved',
    'test_10_handle_cleanup_primary_logging_secondary_preserved',
    'test_11_real_leaf_loader_pre_post_checks_and_sticky_failure',
    'test_12_admission_precedes_factory_and_rejects_unregistered_input',
    'test_13_definition_policy_accepts_reviewed_methods_rejects_calls',
    'test_14_cpu_state_hash_accepts_ordered_mapping_and_rejects_invalid',
)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_EXPLICIT_IO',
        expected_cases=len(CASE_NAMES), case_names=list(CASE_NAMES), output_cap_bytes=OUTPUT_CAP,
        held_backend_definitions=True, synthetic_dependency_facades=True,
        actual_torch_cpu_tiny_modules=True, actual_gpu_calls=0, actual_device_constructors=0,
        real_checkpoint_file_reads=0, actual_candidate_factory_calls=0,
        project_model_calls=0, optimizer_updates=0, training_authorized=False)


def run_checks(torch, guard_module, loader_module, backend_held_bytes, backend_source_binding):
    if type(backend_held_bytes) is not bytes or not 0 < len(backend_held_bytes) <= 1 << 20:
        raise ValueError('Finite already held backend bytes required')
    binding = backend_source_binding
    if (type(binding) is not dict or set(binding) != {'path', 'bytes', 'sha256'}
            or binding['path'] != BACKEND_PATH or type(binding['bytes']) is not int
            or binding['bytes'] != len(backend_held_bytes)
            or binding['sha256'] != hashlib.sha256(backend_held_bytes).hexdigest()):
        raise ValueError('The current held backend must join its explicit binding')
    tree = ast.parse(backend_held_bytes, filename=BACKEND_PATH)
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name not in ('describe', 'main')]
    definitions = {node.name: node for node in selected}
    required_names = {'_require_forward_guard', '_guarded_action', '_finish_forward_guard',
        '_registered_monitor', '_initialization_facts', '_handle_record',
        'SourceBoundModelInitBackend', 'ModelInitHandle', 'build_model_init_backend'}
    if not required_names <= set(definitions):
        raise ValueError('The complete current backend guard algorithms are required')
    held_code = compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
                        BACKEND_PATH, 'exec', dont_inherit=True)
    root = Path(__file__).absolute().parents[2]
    tiny = torch.zeros((1, 2), device='cpu')
    if tiny.device.type != 'cpu':
        raise ValueError('The caller Torch tiny fixture must be on CPU')
    facts, environments = [], []

    def need(condition, message):
        if not condition:
            raise ValueError(message)

    def tensor_hash(state):
        need(type(state) in (dict, OrderedDict) and state, 'Finite CPU tensor state required')
        rows = []
        for key, value in sorted(state.items()):
            need(type(key) is str and isinstance(value, torch.Tensor)
                and value.device.type == 'cpu', 'Tiny CPU-only state hash')
            need(bool(torch.isfinite(value).all().item()), 'Finite tiny CPU tensor values required')
            rows.append([key, list(value.shape), str(value.dtype), value.detach().reshape(-1).tolist()])
        return hashlib.sha256(json.dumps(rows, allow_nan=False).encode('utf8')).hexdigest()

    class ArrayMetadata:
        def __init__(self, shape, dtype, values=None):
            self.shape, self.dtype, self.values = tuple(shape), dtype, values

        def __getitem__(self, index):
            if len(index) == 3:
                return ArrayMetadata((4,), self.dtype, [0, 1, 2, 3])
            return ArrayMetadata((self.shape[0], *self.shape[2:]), self.dtype, self.values)

        def copy(self):
            return ArrayMetadata(self.shape, self.dtype, self.values)

    class TensorMetadata:
        def __init__(self, array):
            self.shape, self.dtype, self.device = array.shape, array.dtype, 'cpu'

        def to(self, device):
            need(device == 'cpu', 'Synthetic bank tensor never leaves CPU metadata')
            return self

    class Environment:
        def __init__(self, mode='success'):
            self.mode = mode
            self.core = self.model = self.platform_scope = None
            self.events, self.denials, self.secondary_facts = [], [], []
            self.cleanup_calls = self.fake_device_calls = self.fake_target_calls = 0
            self.constructor_calls = self.original_forward_bodies = self.fake_framework_imports = 0
            self.primary = RuntimeError('fixed primary ' + mode)
            self.cleanup_primary = RuntimeError('fixed cleanup primary ' + mode)
            self.logging_secondary = RuntimeError('fixed logging secondary ' + mode)
            self.stage = 'TARGET_QUERY_ONLY'
            self.function_snapshots = [(torch.nn.Module.__call__, torch.nn.Module.__call__.__code__),
                                       (torch.nn.Linear.forward, torch.nn.Linear.forward.__code__)]
            self.state = {'dense.weight': torch.zeros((1, 2), device='cpu'),
                          'dense.bias': torch.zeros(1, device='cpu')}
            self.fixture_hash = tensor_hash(self.state)
            self.config = dict(net_dim_pose=2, audio_dim=2, audio_latent_dim=2, style_dim=1,
                n_poses=1, num_layers=1, latent_dim=2, no_clip=True, no_eff=True, PE='fixture')
            self.permission = dict(material=dict(fixture_only=True, model_source_hashes={},
                config={'path': 'synthetic-config.json'}, checkpoint={'path': 'synthetic-checkpoint.pt'}),
                identity=dict(gpu_uuid='FIXTURE_UUID', gpu_name='FIXTURE_CPU_FACADE', device_index=0,
                    host_id='fixture-host', boot_id='fixture-boot'))
            env = self

            class Capability:
                pass

            self.capability = Capability()

            def admitted(capability, *, stage):
                need(type(capability) is Capability and capability is env.capability
                    and stage == env.stage, 'Unregistered input rejected by explicit fixture admission facade')
                return env.permission

            def verify_target(capability, framework, chosen, software, flags):
                need(capability is env.capability, 'Same explicit fixture capability')
                env.permission['identity'].update(software=software, deterministic_flags=flags)
                env.stage = 'MODEL_INIT_ONLY'
                return env.permission

            self.admission = types.SimpleNamespace(ModelInitCapability=Capability,
                require_model_init_capability=admitted, verify_current_target=verify_target,
                native_entry=lambda cap: types.SimpleNamespace(check=lambda label: env.record(label)),
                recheck_model_material=lambda cap: env.record('fake_material_recheck'))

            class ActualMonitor:
                def __init__(self):
                    self.descriptor = dict(host_id='fixture-host', boot_id='fixture-boot')
                    self.guard = types.SimpleNamespace(check=self.check)
                    self.hook_model = self.hook_handle = self.resource_reader = None

                def action(self, label, operation, *, phase_scope=None):
                    env.record(label)
                    if label == 'model_state_dict_snapshot' and phase_scope == 'terminal_model' and env.mode == 'terminal_swallow':
                        env.forward_attempt(env.model.forward, (tiny,), swallow=True)
                    result = operation()
                    if label == 'register_forward_pre_hook':
                        self.hook_model, self.hook_handle = env.model, result
                    return result

                def check(self, label):
                    if label in ('encoder_constructed', 'independent_backend_loaded', 'model_init_terminal_original_owner'):
                        env.record(label)

                def tensor_hash_check(self, label):
                    return self.check(label)

                def phase(self, label, *, stage):
                    env.record(label + ':' + stage)
                    if label == 'backend_cleanup' and env.mode == 'construct_primary' and stage == 'BEFORE':
                        raise env.logging_secondary
                    if label == 'backend_cleanup' and env.mode == 'cleanup_primary' and stage == 'AFTER':
                        raise env.logging_secondary

                def failure_facts(self, error):
                    env.secondary_facts.append(dict(type=type(error).__name__, message=str(error)))

                def before_forward(self, module, inputs):
                    raise AssertionError('The Python forward guard must deny before this hook')

                def receipt(self):
                    return dict(fixture_only=True, actual_authority=False, recorded_events=len(env.events))

            self.monitor = ActualMonitor()
            self.monitors = types.SimpleNamespace(ActualModelMonitor=ActualMonitor,
                require_model_init_monitor=lambda monitor, cap: monitor if
                    type(monitor) is ActualMonitor and cap is env.capability else
                    (_ for _ in ()).throw(ValueError('Fixture registered monitor required')))

            class InitializationMonitor:
                def __init__(self, core, monitor):
                    self.core, self.monitor = core, monitor

                def __getattr__(self, name):
                    return getattr(self.monitor, name)

            class CleanupOwner:
                def receipt(self):
                    return dict(fixture_only=True, physical_reclamation_verified=False,
                                cleanup_calls=env.cleanup_calls)

            class FullBackend:
                def __init__(self, core, permission, bank, monitor, *, root):
                    self.core = env.core = core
                    self.cleanup_owner = CleanupOwner()
                    core.initialize(permission, bank, InitializationMonitor(core, monitor), root=root)

                def close(self):
                    env.cleanup_calls += 1
                    env.record('owned_cleanup_call')
                    if env.mode == 'cleanup_swallow':
                        env.forward_attempt(env.model.forward, (tiny,), swallow=True)
                    if env.mode in ('construct_primary', 'cleanup_primary'):
                        raise env.cleanup_primary
                    if getattr(env.core, 'hook', None) is not None:
                        env.core.hook.remove()
                    env.core.closed = True
                    return self.cleanup_owner.receipt()

            def failed_cleanup(backend, core, monitor, bank, failure):
                backend.close()

            self.owned = types.SimpleNamespace(_InitializationMonitor=InitializationMonitor,
                _FullTorchBackend=FullBackend, _cleanup_failed_initialization=failed_cleanup)

            class ColdBackend:
                def assert_readonly(self):
                    need(all(not value.requires_grad and value.grad is None for value in self.model.parameters()),
                         'Actual tiny CPU parameter readonly check')
                    need(all(not module.training for module in self.model.modules()),
                         'Actual tiny CPU module eval check')

            def nested_hash(state, framework, *, check):
                check()
                return tensor_hash(state)

            class MaterialPath:
                def __init__(self, path):
                    self.path = path

                def read_text(self, **kwargs):
                    need(self.path == 'synthetic-config.json' and kwargs == {'encoding': 'utf8'},
                         'Finite synthetic config text only')
                    return json.dumps(env.config)

                def __str__(self):
                    return self.path

            self.frozen = types.SimpleNamespace(ROOT=root, CAPS={'cuda_allocated_bytes': 1 << 20},
                ENCODER=self.fixture_hash, TorchColdBackend=ColdBackend,
                nested_tensor_hash=nested_hash, require=need, same=lambda left, right: left == right,
                verify_model_material=lambda material, *, root, check: check(),
                observe_cuda_resources=lambda framework, device, rss: {'fixture_only': True},
                confined=lambda path, current_root: MaterialPath(path))

            class ProbeModel(torch.nn.Module):
                def forward(self, value):
                    env.original_forward_bodies += 1
                    return value

            self.probe = ProbeModel()
            self.saved_probe_forward = ProbeModel.forward

            class SourceSession:
                def import_admitted(self, capability, *, forward_guard):
                    need(capability is env.capability and forward_guard is env.core.forward_guard,
                         'The real backend passes its owned forward guard to source import')
                    env.record('source_session_guard_argument')
                    if env.mode == 'source_swallow':
                        env.forward_attempt(env.saved_probe_forward, (env.probe, tiny), swallow=True)

                    class TinyModel(torch.nn.Module):
                        def __init__(self, **kwargs):
                            super().__init__()
                            env.constructor_calls += 1
                            env.model = self
                            self.dense = torch.nn.Linear(2, 1, device='cpu')
                            if env.mode == 'construct_alias_swallow':
                                env.forward_attempt(type(self).forward, (self, tiny), swallow=True)
                            if env.mode == 'construct_call':
                                env.forward_attempt(self, (tiny,), swallow=False)
                            if env.mode == 'construct_primary':
                                raise env.primary
                            if env.mode == 'pre_hook_swallow':
                                def pre(module, state, prefix, metadata, strict, missing, unexpected, errors):
                                    env.forward_attempt(module.forward, (tiny,), swallow=True)
                                self._register_load_state_dict_pre_hook(pre, with_module=True)
                            if env.mode == 'post_hook':
                                def post(module, incompatible):
                                    env.forward_attempt(module.forward, (tiny,), swallow=False)
                                self.register_load_state_dict_post_hook(post)

                        def forward(self, value):
                            env.original_forward_bodies += 1
                            return value

                        original_forward_code = forward.__code__

                    class Diffusion:
                        def __init__(self, opt):
                            self.solver, self.sample_steps = 'rk4', 50
                            self.transition_blend = self.rotation_speed_limit_deg = self.rotation_smoothing_strength = 0

                        def set_axis_angle_stats(self, mean, std, dimensions):
                            need(dimensions == 141, 'Synthetic stats metadata dimension')

                    return TinyModel, Diffusion

                def receipt(self):
                    return dict(fixture_only=True, actual_authority=False, raw_project_leaves_executed=False)

            self.source_loader = types.SimpleNamespace(capture_sources=lambda *args, **kwargs: SourceSession(),
                require_forward_guard=loader_module.require_forward_guard)
            self.target = types.SimpleNamespace(select_device=self.select_device)
            self.np = types.SimpleNamespace(ndarray=ArrayMetadata, float32='float32', int32='int32',
                isfinite=lambda array: types.SimpleNamespace(all=lambda: True),
                arange=lambda count, dtype: ArrayMetadata((count,), dtype, list(range(count))),
                array_equal=lambda left, right: left.values == right.values)
            self.bank = {key: ArrayMetadata(shape, dtype) for key, shape, dtype in (
                ('mel', (4, 16, 34, 128), 'float32'), ('hubert', (4, 16, 34, 1024), 'float32'),
                ('speaker', (4, 16, 1), 'int32'), ('aa_mean', (141,), 'float32'), ('aa_std', (141,), 'float32'))}
            cudnn = types.SimpleNamespace(benchmark=False, deterministic=False, allow_tf32=False,
                                         version=lambda: 0)
            self.framework = types.SimpleNamespace(nn=torch.nn, __version__='fixture-cpu', float32=torch.float32,
                version=types.SimpleNamespace(cuda='fixture-no-cuda'), compile=torch.compile,
                jit=types.SimpleNamespace(script=torch.jit.script, trace=torch.jit.trace, trace_module=torch.jit.trace_module),
                device=self.fake_device, cuda=types.SimpleNamespace(is_available=lambda: True,
                    device_count=lambda: 1, set_device=lambda device: None, get_device_name=lambda index: 'FIXTURE_CPU_FACADE',
                    get_device_properties=lambda device: types.SimpleNamespace(total_memory=1 << 20),
                    set_per_process_memory_fraction=lambda fraction, device: None),
                backends=types.SimpleNamespace(cudnn=cudnn, cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))),
                use_deterministic_algorithms=lambda flag: None, set_default_dtype=lambda dtype: None,
                set_num_threads=lambda count: None, set_grad_enabled=lambda flag: None,
                are_deterministic_algorithms_enabled=lambda: True, is_grad_enabled=lambda: False,
                from_numpy=lambda array: TensorMetadata(array), load=self.fake_load)

            class PlatformScopeFacade:
                def __init__(self, module, *, phase):
                    self.calls, self.closed = 0, False
                    env.platform_scope = self

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.closed = True
                    return False

                def receipt(self):
                    return dict(fixture_only=True, status='CLOSED_RESTORED_FALLBACK' if self.closed else 'ACTIVE',
                        calls=self.calls, restoration_complete=self.closed, restore_conflicts=[], restore_errors=[])

            self.probes = types.SimpleNamespace(PlatformShellProbeGuard=PlatformScopeFacade)
            self.assets = types.ModuleType('assets')
            modules = dict(development_sampling_model_init_admission_v17=self.admission,
                development_sampling_actual_model_monitor_v17=self.monitors,
                development_sampling_inference_source_loader_v19=self.source_loader,
                development_sampling_native_gpu_target_v17=self.target,
                development_sampling_preconstruction_forward_guard_v1=guard_module,
                development_sampling_platform_shell_probe_guard_v1=self.probes)
            for name, module in modules.items():
                setattr(self.assets, name, module)

            def scoped_import(name, globals=None, locals=None, fromlist=(), level=0):
                need(name == 'assets' and level == 0 and all(member in modules for member in fromlist),
                     'Extracted backend imports only explicit fixture dependency facades')
                return env.assets

            self.namespace = dict(__name__='e234_held_backend_cpu_facades',
                __builtins__=dict(vars(builtins), __import__=scoped_import),
                copy=copy, importlib=types.SimpleNamespace(import_module=self.import_module), json=json,
                os=types.SimpleNamespace(environ={}, getpid=lambda: 234), Path=Path,
                sys=types.SimpleNamespace(modules={}, version_info=sys.version_info),
                SimpleNamespace=types.SimpleNamespace, weakref=weakref, frozen=self.frozen, owned=self.owned,
                ROOT=root, CAPS=self.frozen.CAPS, require=need, same=self.frozen.same,
                confined=self.frozen.confined, observe_cuda_resources=self.frozen.observe_cuda_resources,
                SCHEMA='fixture_actual_backend_algorithm', _FACTORY=object(),
                _CORES=weakref.WeakKeyDictionary(), _CORE_ATTEMPTS=weakref.WeakKeyDictionary(),
                _HANDLES=weakref.WeakKeyDictionary())
            exec(held_code, self.namespace)
            environments.append(self)

        def select_device(self, capability, monitor):
            self.fake_target_calls += 1
            return dict(uuid='FIXTURE_UUID', name='FIXTURE_CPU_FACADE', driver='fixture-driver')

        def fake_device(self, kind, index):
            self.fake_device_calls += 1
            need(kind == 'cuda' and index == 0, 'Expected source request routed to explicit CPU facade')
            return 'cpu'

        def fake_load(self, path, **kwargs):
            need(path == 'synthetic-checkpoint.pt', 'Declared synthetic checkpoint facade path')
            need(kwargs == dict(map_location='cpu', mmap=True, weights_only=True), 'Actual backend checkpoint policy arguments')
            return {'encoder': {key: value.clone() for key, value in self.state.items()}}

        def import_module(self, name):
            if name == 'numpy':
                return self.np
            if name == 'platform':
                return types.ModuleType('fixture_platform')
            if name == 'torch':
                need(self.platform_scope is not None and not self.platform_scope.closed,
                     'Actual backend framework import remains inside its platform-scope wrapper')
                self.platform_scope.calls += 1
                self.fake_framework_imports += 1
                self.namespace['sys'].modules['torch'] = self.framework
                return self.framework
            if name == 'psutil':
                return types.SimpleNamespace(Process=lambda pid: types.SimpleNamespace(
                    memory_info=lambda: types.SimpleNamespace(rss=0)))
            raise ValueError('Unexpected backend dependency import: ' + name)

        def record(self, label):
            guard = None if self.core is None else getattr(self.core, 'forward_guard', None)
            self.events.append([label, 'NONE' if guard is None else guard.receipt()['status'],
                                None if guard is None else guard.phase,
                                None if guard is None else guard.attempts])
            need(len(self.events) <= 256, 'Finite fixture monitor event census')

        def forward_attempt(self, operation, args, *, swallow):
            try:
                operation(*args)
            except guard_module.ForwardDenied as error:
                self.denials.append(dict(phase=error.phase, entry=error.entry, attempt=error.attempt))
                if not swallow:
                    raise
            else:
                raise AssertionError('Actual Python forward entry must be denied in the backend scope')

        def build(self):
            return self.namespace['build_model_init_backend'](self.capability, self.bank, self.monitor, root=root)

        def restored(self, check):
            check.assertIsNone(guard_module._ACTIVE)
            for function, original in self.function_snapshots:
                check.assertIs(function.__code__, original)
            if self.model is not None:
                check.assertIs(type(self.model).forward.__code__, type(self.model).original_forward_code)
            if self.core is not None and self.core.forward_guard_finish_attempts:
                check.assertEqual(self.core.forward_guard_finish_attempts, 1)
                check.assertIs(self.core.forward_guard_receipt['restoration_complete'], True)
                check.assertEqual(self.core.forward_guard_receipt['restore_conflicts'], [])
            check.assertEqual(self.original_forward_bodies, 0)

        def receipt(self):
            return dict(mode=self.mode, events=self.events, denied_events=self.denials,
                cleanup_calls=self.cleanup_calls, tiny_cpu_constructor_calls=self.constructor_calls,
                original_fixture_forward_bodies=self.original_forward_bodies,
                fake_device_requests=self.fake_device_calls, fake_target_requests=self.fake_target_calls,
                fake_framework_imports=self.fake_framework_imports,
                framework_registration_uses_isolated_facade_sys_modules=True,
                tiny_cpu_state_hash=self.fixture_hash,
                forward_guard=None if self.core is None else self.core.forward_guard_receipt,
                forward_guard_finish_attempts=0 if self.core is None else self.core.forward_guard_finish_attempts,
                secondary_monitor_facts=self.secondary_facts, synthetic_facades=True,
                actual_candidate_factory_calls=0, actual_gpu_calls=0, actual_device_constructors=0,
                checkpoint_file_reads=0, raw_project_inference_leaves_executed=False)

    class GuardedBackendWiringChecks(unittest.TestCase):
        def setUp(self):
            self.envs = []
            self.fact = dict(test_name=self._testMethodName, status='RUNNING')
            facts.append(self.fact)

        def tearDown(self):
            self.fact['environment_receipts'] = [env.receipt() for env in self.envs]
            self.assertIsNone(guard_module._ACTIVE)
            for env in self.envs:
                env.restored(self)

        def environment(self, mode='success'):
            env = Environment(mode)
            self.envs.append(env)
            return env

        def denied_build(self, mode, *, propagates=False):
            env = self.environment(mode)
            expected = guard_module.ForwardDenied if propagates else ValueError
            with self.assertRaises(expected) as caught:
                env.build()
            self.assertTrue(env.denials)
            self.assertEqual(env.cleanup_calls, 1)
            self.assertEqual(env.core.forward_guard_finish_attempts, 1)
            self.assertIs(env.core.forward_guard_receipt['restoration_complete'], True)
            self.assertGreater(env.core.forward_guard_receipt['attempts'], 0)
            self.fact.update(denial_stayed_failure=True, failure_type=type(caught.exception).__name__,
                             owned_cleanup_once=True, finally_forward_code_restored=True)
            return env

        def test_01_actual_backend_success_scope_through_handle_close(self):
            env = self.environment()
            handle = env.build()
            core = env.core
            self.assertEqual(core.forward_guard.receipt()['status'], 'ACTIVE')
            self.assertEqual(core.forward_guard.attempts, 0)
            before = handle.receipt()
            self.assertEqual(before['initialization']['encoder_state_hash_observed'], env.fixture_hash)
            self.assertEqual(before['initialization']['parameters']['parameter_devices'], ['cpu'])
            result = handle.close()
            self.assertEqual(result['cleanup_calls'], 1)
            self.assertEqual(env.cleanup_calls, 1)
            self.assertEqual(handle.receipt()['close_attempts'], 1)
            self.assertEqual(core.forward_guard_receipt['attempts'], 0)
            for label in ('source_session_guard_argument', 'encoder_construct', 'model_load_state_dict',
                          'terminal_parameter_metadata', 'owned_cleanup_call'):
                rows = [row for row in env.events if row[0] == label]
                self.assertTrue(rows, label)
                self.assertTrue(all(row[1] == 'ACTIVE' for row in rows), label)
            with self.assertRaises(ValueError):
                handle.close()
            self.assertEqual(env.cleanup_calls, 1)
            self.fact.update(actual_held_initialize_encoder_state_builder_terminal_handle_algorithms=True,
                protected_scope_extends_through_owned_close=True, all_tiny_cpu_parameters_readonly_eval=True,
                real_fixture_hash_loaded_and_terminal_matched=True, close_is_once_only=True,
                production_receipt_fields_are_fixture_scope_only=True)

        def test_02_source_import_caught_forward_stays_failure(self):
            env = self.denied_build('source_swallow')
            self.assertEqual(env.denials[0]['phase'], 'source_import')
            self.assertEqual(env.constructor_calls, 0)

        def test_03_constructor_caught_direct_alias_stays_failure(self):
            env = self.denied_build('construct_alias_swallow')
            self.assertEqual(env.denials[0]['phase'], 'model_construct')
            self.assertEqual(env.constructor_calls, 1)

        def test_04_constructor_module_call_denial_propagates(self):
            env = self.denied_build('construct_call', propagates=True)
            self.assertEqual(env.denials[0]['phase'], 'model_construct')

        def test_05_state_pre_hook_caught_forward_stays_failure(self):
            env = self.denied_build('pre_hook_swallow')
            self.assertEqual(env.denials[0]['phase'], 'model_load_state_dict')

        def test_06_state_post_hook_forward_denial_propagates(self):
            env = self.denied_build('post_hook', propagates=True)
            self.assertEqual(env.denials[0]['phase'], 'model_load_state_dict')

        def test_07_terminal_caught_forward_stays_failure(self):
            env = self.denied_build('terminal_swallow')
            self.assertEqual(env.denials[0]['phase'], 'model_state_dict_snapshot')

        def test_08_cleanup_caught_forward_stays_failure_and_restores(self):
            env = self.environment('cleanup_swallow')
            handle = env.build()
            with self.assertRaises(ValueError):
                handle.close()
            self.assertEqual(env.cleanup_calls, 1)
            self.assertEqual(len(env.denials), 1)
            self.assertIs(env.core.forward_guard_receipt['restoration_complete'], True)
            self.assertEqual(env.core.forward_guard_receipt['attempts'], 1)
            self.fact.update(cleanup_caught_denial_cannot_be_success=True, owned_cleanup_once=True,
                             finally_restores_before_handle_release=True)

        def test_09_constructor_primary_cleanup_logging_secondaries_preserved(self):
            env = self.environment('construct_primary')
            with self.assertRaises(RuntimeError) as caught:
                env.build()
            self.assertIs(caught.exception, env.primary)
            self.assertEqual(env.cleanup_calls, 1)
            self.assertIs(env.core.forward_guard_receipt['restoration_complete'], True)
            observed_messages = {row['message'] for row in env.secondary_facts}
            self.assertIn(str(env.cleanup_primary), observed_messages)
            self.assertIn(str(env.logging_secondary), observed_messages)
            self.fact.update(primary_error_exact_identity_preserved=True,
                             cleanup_and_logging_secondary_facts_retained=True,
                             cleanup_once_and_guard_finally_restored=True)

        def test_10_handle_cleanup_primary_logging_secondary_preserved(self):
            env = self.environment('cleanup_primary')
            handle = env.build()
            with self.assertRaises(RuntimeError) as caught:
                handle.close()
            self.assertIs(caught.exception, env.cleanup_primary)
            self.assertEqual(env.cleanup_calls, 1)
            self.assertIs(env.core.forward_guard_receipt['restoration_complete'], True)
            self.assertIn(str(env.logging_secondary), {row['message'] for row in env.secondary_facts})
            self.fact.update(cleanup_primary_error_exact_identity_preserved=True,
                             after_phase_logging_secondary_retained=True,
                             cleanup_once_and_guard_finally_restored=True)

        def test_11_real_leaf_loader_pre_post_checks_and_sticky_failure(self):
            module_namespace_before = dict(sys.modules)
            original_recheck = loader_module._recheck
            rechecks = []
            probe = self.environment().probe
            def recheck(record, relative):
                rechecks.append(relative)
                self.assertEqual(hashlib.sha256(record['raws'][relative]).hexdigest(), record['hashes'][relative])

            def record_for(raw, guard):
                raws = {path: (raw if path == 'models/transformer.py' else b'pass\n')
                        for path in loader_module.MODEL_SOURCE_NAMES}
                return dict(root=root, fixture_only=False, forward_guard=guard,
                    hashes={path: hashlib.sha256(value).hexdigest() for path, value in raws.items()}, raws=raws,
                    identities={path: dict(device=0, inode=0, size=len(value), mtime_ns=0, ctime_ns=0)
                                for path, value in raws.items()}, check=lambda: None,
                    import_attempted=True, finder=None, imported=[], module_facts=[], packages_created=[],
                    leaf_spent=set(), failure=None, definition_policy_facts=[], status='CONTROL_ONLY_NO_AUTHORITY')

            try:
                loader_module._recheck = recheck
                before_record = record_for(b'pass\n', None)
                with self.assertRaises(loader_module.SourceLoaderError):
                    loader_module._LeafLoader(before_record, 'models.transformer').exec_module(types.ModuleType('isolated_pre'))
                self.assertFalse(before_record['module_facts'][0]['raw_compiled'])
                self.assertIsNotNone(before_record['failure'])
                with guard_module.ForwardGuard(torch.nn.Module, phase='source_import') as missing_extra_guard:
                    missing_record = record_for(b'pass\n', missing_extra_guard)
                    with self.assertRaises(loader_module.SourceLoaderError):
                        loader_module._LeafLoader(missing_record, 'models.transformer').exec_module(types.ModuleType('isolated_missing_api'))
                    self.assertFalse(missing_record['module_facts'][0]['raw_compiled'])
                extras = ((torch.compile, 'torch.compile'), (torch.jit.script, 'torch.jit.script'),
                          (torch.jit.trace, 'torch.jit.trace'), (torch.jit.trace_module, 'torch.jit.trace_module'))
                with guard_module.ForwardGuard(torch.nn.Module, phase='source_import', blocked_functions=extras) as guard:
                    success_record = record_for(b'pass\n', guard)
                    loader_module._LeafLoader(success_record, 'models.transformer').exec_module(types.ModuleType('isolated_success'))
                    self.assertEqual(success_record['imported'], ['models.transformer'])
                    self.assertTrue(success_record['module_facts'][0]['postcheck_passed'])
                    self.assertEqual(guard.attempts, 0)
                    class HookParent:
                        def __init_subclass__(cls):
                            try:
                                probe.forward(tiny)
                            except guard_module.ForwardDenied:
                                pass
                            else:
                                raise AssertionError('A parent hook forward must still be denied')
                            super().__init_subclass__()

                    post_record = record_for(b'class LeafChild(HookParent):\n    pass\n', guard)
                    fresh = types.ModuleType('isolated_post')
                    fresh.HookParent = HookParent
                    with self.assertRaises(loader_module.SourceLoaderError):
                        loader_module._LeafLoader(post_record, 'models.transformer').exec_module(fresh)
                    self.assertTrue(post_record['module_facts'][0]['raw_compiled'])
                    self.assertFalse(post_record['module_facts'][0]['postcheck_passed'])
                    self.assertEqual(guard.attempts, 1)
                    self.assertIsNotNone(post_record['failure'])
                    count = len(post_record['module_facts'])
                    with self.assertRaises(loader_module.SourceLoaderError):
                        loader_module._LeafLoader(post_record, 'models.flow_matching').exec_module(types.ModuleType('isolated_sticky'))
                    self.assertEqual(len(post_record['module_facts']), count)
                self.fact.update(loader_guard_receipt=guard.receipt(),
                    pre_guard_missing_rejected_before_compile=True,
                    missing_compile_script_trace_functions_rejected_before_compile=True,
                    zero_attempt_guarded_leaf_completed_pre_and_post_checks=True,
                    caught_forward_rejected_after_real_leaf_exec=True, next_leaf_sticky_rejected=True,
                    typed_recheck_mock_calls=len(rechecks), loader_post_fact=post_record['module_facts'][0])
            finally:
                loader_module._recheck = original_recheck
            self.assertIs(loader_module._recheck, original_recheck)
            self.assertEqual(set(sys.modules), set(module_namespace_before))
            for name, module in module_namespace_before.items():
                self.assertIs(sys.modules[name], module)
            self.fact.update(loader_recheck_exact_identity_restored=True,
                             isolated_modules_not_installed_in_sys_modules=True,
                             actual_project_factory_or_importer_called=False)

        def test_12_admission_precedes_factory_and_rejects_unregistered_input(self):
            builder = definitions['build_model_init_backend']
            admission_lines = [node.lineno for node in ast.walk(builder) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == 'require_model_init_capability']
            core_lines = [node.lineno for node in ast.walk(builder) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == 'SourceBoundModelInitBackend']
            self.assertTrue(admission_lines and core_lines)
            self.assertLess(min(admission_lines), min(core_lines))
            env = self.environment()
            with self.assertRaisesRegex(ValueError, 'Unregistered input rejected'):
                env.namespace['build_model_init_backend'](object(), env.bank, env.monitor, root=root)
            self.assertEqual(env.constructor_calls, 0)
            self.assertEqual(env.fake_target_calls, 0)
            self.assertEqual(env.cleanup_calls, 0)
            self.assertEqual(len(env.namespace['_CORES']), 0)
            self.fact.update(actual_backend_admission_call_precedes_core_constructor=True,
                explicit_fixture_unregistered_input_rejected=True, actual_admission_issuer_executed=False,
                actual_candidate_factory_calls=0, core_constructed=False)

        def test_13_definition_policy_accepts_reviewed_methods_rejects_calls(self):
            positive = b'import torch\nclass Accepted(torch.nn.Module):\n    @torch.no_grad()\n    def helper(self, value):\n        return value\n    def forward(self, value):\n        return value\n'
            good = loader_module._definition_policy(positive, '<held-positive-definition-policy>')
            self.assertEqual(good['status'], 'PASS_REVIEWED_DEFINITION_POLICY')
            self.assertEqual(len(good['allowed_definition_calls']), 1)
            examples = dict(class_body=b'class Bad:\n    value = side_effect()\n',
                argument_default=b'def bad(value=side_effect()):\n    return value\n',
                decorated_forward=b'class Bad:\n    @decorator\n    def forward(self, value):\n        return value\n',
                vararg_annotation=b'def bad(*args: side_effect()):\n    pass\n',
                kwarg_annotation=b'def bad(**kwargs: side_effect()):\n    pass\n',
                metaclass_keyword=b'class Bad(metaclass=side_effect()):\n    pass\n',
                attribute_assignment_target=b'class Bad:\n    external.value = 1\n',
                subscript_assignment_target=b'class Bad:\n    external[0] = 1\n')
            for name, raw in examples.items():
                with self.assertRaises(loader_module.SourceLoaderError):
                    loader_module._definition_policy(raw, '<held-negative-'+name+'>')
            self.fact.update(positive_policy=good, rejected_definition_kinds=sorted(examples),
                             generated_definitions_executed=False,
                             actual_nine_project_leaves_executed=False)

        def test_14_cpu_state_hash_accepts_ordered_mapping_and_rejects_invalid(self):
            plain = {'dense.weight': torch.zeros((1, 2), device='cpu'),
                     'dense.bias': torch.zeros(1, device='cpu')}
            ordered = OrderedDict(reversed(list(plain.items())))
            ordered._metadata = OrderedDict([('', {'version': 1})])
            plain_hash = tensor_hash(plain)
            self.assertEqual(tensor_hash(ordered), plain_hash)
            linear = torch.nn.Linear(2, 1, device='cpu')
            actual_state = linear.state_dict()
            self.assertIs(type(actual_state), OrderedDict)
            self.assertEqual(tensor_hash(actual_state), tensor_hash(dict(actual_state)))
            invalid_containers = (dict(), OrderedDict(), None, [], [('dense.bias', plain['dense.bias'])],
                                  UserDict(plain))
            for value in invalid_containers:
                with self.assertRaisesRegex(ValueError, 'Finite CPU tensor state required'):
                    tensor_hash(value)
            with self.assertRaisesRegex(ValueError, 'Tiny CPU-only state hash'):
                tensor_hash({'dense.bias': object()})
            with self.assertRaisesRegex(ValueError, 'Tiny CPU-only state hash'):
                tensor_hash({1: plain['dense.bias']})
            meta = torch.empty(1, device='meta')
            self.assertEqual(meta.device.type, 'meta')
            with self.assertRaisesRegex(ValueError, 'Tiny CPU-only state hash'):
                tensor_hash({'dense.bias': meta})
            for invalid_number in (float('nan'), float('inf'), -float('inf')):
                with self.assertRaisesRegex(ValueError, 'Finite tiny CPU tensor values required'):
                    tensor_hash({'dense.bias': torch.tensor([invalid_number], device='cpu')})
            self.fact.update(exact_dict_and_ordered_dict_same_tensor_hash=True,
                actual_torch_linear_state_dict_is_ordered_dict=True,
                actual_state_dict_and_plain_dict_same_tensor_hash=True,
                synthetic_ordered_metadata_ignored_like_production_hash=True,
                invalid_container_cases=len(invalid_containers), non_tensor_and_non_string_key_rejected=True,
                non_cpu_negative_uses_meta_tensor_no_gpu=True, non_cpu_tensor_rejected_before_finite_read=True,
                nonfinite_cpu_cases=3, generic_mapping_facades_rejected=True,
                original_thirteen_cases_retained=True)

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

    suite = unittest.TestLoader().loadTestsFromTestCase(GuardedBackendWiringChecks)
    if tuple(test._testMethodName for test in suite) != CASE_NAMES:
        raise ValueError('Exact fourteen fresh backend wiring checks required')
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2, descriptions=False,
        resultclass=RecordingResult).run(suite)
    original_bodies = sum(env.original_forward_bodies for env in environments)
    successful = result.wasSuccessful() and result.testsRun == len(CASE_NAMES) and original_bodies == 0
    outcome = dict(schema=SCHEMA,
        status='PASS_HELD_BACKEND_GUARD_WIRING_CPU_CONTROLS' if successful
            else 'FAIL_HELD_BACKEND_GUARD_WIRING_CPU_CONTROLS',
        backend_source_binding=dict(binding), extracted_definition_names=sorted(definitions),
        expected_cases=len(CASE_NAMES), tests_run=result.testsRun, failures=len(result.failures),
        errors=len(result.errors), skipped=len(result.skipped), successful=successful,
        case_names=list(CASE_NAMES), controls_log=stream.getvalue(), case_facts=facts,
        guarded_forward_bodies_observed=original_bodies, synthetic_dependency_facades=True,
        fake_admission_is_not_candidate_factory_authorization=True,
        backend_algorithms_are_held_actual_source=True, real_project_backend_imported=False,
        actual_candidate_factory_calls=0, real_checkpoint_file_reads=0,
        actual_gpu_calls=0, actual_device_constructors=0, project_model_calls=0,
        optimizer_updates=0, training_authorized=False,
        synthetic_target_metadata_is_not_device_readiness=True,
        actual_material_or_native_dependency_closure_verified=False)
    if len(json.dumps(outcome, ensure_ascii=False, allow_nan=False).encode('utf8')) > OUTPUT_CAP:
        raise ValueError('Fresh backend wiring result exceeds fixed 96 KiB cap')
    return outcome


if __name__ == '__main__':
    print(json.dumps(describe(), ensure_ascii=False, allow_nan=False))
