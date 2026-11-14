"""Bounded real Torch 2.1 CPU fixtures for the preconstruction Python guard.

Importing this file performs no explicit material filesystem IO and does not
import Torch. describe() performs no IO. The owner must provide an admitted Torch module and
guard module, and must execute run_checks() in its bounded CPU Job worker.
These tiny fixtures never import the project model or read checkpoint files.
"""
from __future__ import annotations

import io
import json
import threading
import unittest


SCHEMA = 'development_sampling_preconstruction_forward_guard_cpu_checks_v1'
OUTPUT_CAP = 64 << 10
CASE_NAMES = (
    'test_01_existing_module_call_during_source_import',
    'test_02_default_keyword_closure_saved_aliases',
    'test_03_saved_linear_forward_function_alias',
    'test_04_saved_module_call_bound_alias',
    'test_05_future_constructor_self_call',
    'test_06_future_constructor_child_call',
    'test_07_future_constructor_unbound_child_forward',
    'test_08_constructor_swallows_then_second_alias_denied',
    'test_09_load_state_dict_pre_hook_forward_paths',
    'test_10_load_state_dict_post_hook_forward_paths',
    'test_11_cpu_linear_init_and_memory_state_load_allowed',
    'test_12_exception_restores_code_globals_descriptors_future_class',
    'test_13_new_python_thread_saved_start_alias_denied',
    'test_14_saved_compile_and_script_function_aliases_denied',
    'test_15_parent_classmethod_hook_order_binding_and_restore',
    'test_16_mid_entry_failure_rolls_back_prior_patches',
    'test_17_shared_global_sentry_local_and_freevar_collisions_rejected',
)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO',
        expected_cases=len(CASE_NAMES), case_names=list(CASE_NAMES),
        caller_provides_torch=True, caller_provides_guard=True,
        execution_requires_bounded_cpu_job=True, output_cap_bytes=OUTPUT_CAP,
        framework='torch_2_1', fixture_device='cpu',
        project_model_imports=0, project_model_calls=0, optimizer_updates=0,
        checkpoint_file_reads=0, gpu_queries=0, training_authorized=False,
        ordinary_python_forward_paths_only=True,
        native_or_cpp_forward_coverage=False,
        adversarial_monkeypatch_or_custom_metaclass_coverage=False,
        forward_in_class_body_before_registration_coverage=False)


def run_checks(torch, guard_module):
    version = str(torch.__version__)
    if not version.startswith('2.1.'):
        raise ValueError('These fixed CPU fixtures require Torch 2.1.x')
    Module = torch.nn.Module
    ForwardGuard = guard_module.ForwardGuard
    ForwardDenied = guard_module.ForwardDenied
    tiny = torch.zeros((1, 2), device='cpu')
    if tiny.device.type != 'cpu':
        raise ValueError('The fixed tiny fixture must be on CPU')
    counters = dict(active_guards=0, guarded_forward_bodies=0,
                    outside_forward_bodies=0, thread_target_bodies=0,
                    python_threads_started=0)
    case_facts = []
    missing = object()

    def mark_forward_body():
        key = 'guarded_forward_bodies' if counters['active_guards'] else 'outside_forward_bodies'
        counters[key] += 1

    class PlainFixture(Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('value', torch.zeros(1, device='cpu'))

        def forward(self, value):
            mark_forward_body()
            return value

    token = object()

    class DefaultsFixture(Module):
        def forward(self, value=None, scale=2, *, offset=3):
            owner_class = __class__
            captured_token = token
            mark_forward_body()
            if owner_class is not DefaultsFixture or captured_token is not token:
                raise AssertionError('Fixed fixture closure changed')
            return tiny if value is None else value

    plain_forward_alias = PlainFixture.forward
    linear_forward_alias = torch.nn.Linear.forward
    compile_alias = torch.compile
    script_alias = torch.jit.script
    thread_start_alias = threading.Thread.start

    def function_snapshot(function):
        return dict(function=function, code=function.__code__,
            defaults=function.__defaults__, kwdefaults=function.__kwdefaults__,
            closure=function.__closure__)

    def global_snapshot(functions):
        result = []
        seen = set()
        for function in functions:
            namespace = function.__globals__
            if id(namespace) not in seen:
                seen.add(id(namespace))
                result.append((namespace, dict(namespace)))
        return result

    class GuardScope:
        def __init__(self, guard):
            self.guard = guard

        def __enter__(self):
            current = self.guard.__enter__()
            if current is not self.guard:
                raise AssertionError('The guard context must return its owner')
            counters['active_guards'] += 1
            return current

        def __exit__(self, kind, value, traceback):
            try:
                return self.guard.__exit__(kind, value, traceback)
            finally:
                counters['active_guards'] -= 1

    class PreconstructionForwardGuardCPUChecks(unittest.TestCase):
        def setUp(self):
            self.guards = []
            self.before_guarded = counters['guarded_forward_bodies']
            self.before_outside = counters['outside_forward_bodies']
            self.fact = dict(test_name=self._testMethodName, status='RUNNING',
                             guarded_forward_bodies=0, fixture_outside_forward_bodies=0)
            case_facts.append(self.fact)

        def tearDown(self):
            self.fact['guarded_forward_bodies'] = counters['guarded_forward_bodies'] - self.before_guarded
            self.fact['fixture_outside_forward_bodies'] = counters['outside_forward_bodies'] - self.before_outside
            self.fact['guard_receipts'] = [guard.receipt() for guard in self.guards]
            self.assertEqual(self.fact['guarded_forward_bodies'], 0)
            self.assertEqual(counters['active_guards'], 0)
            for receipt in self.fact['guard_receipts']:
                self.assertIs(receipt['restoration_complete'], True)
                self.assertEqual(receipt['restore_conflicts'], [])
                self.assertIn(receipt['status'], (
                    'CLOSED_RESTORED_ZERO_ATTEMPTS', 'CLOSED_RESTORED_DENIED_ATTEMPTS'))
                self.assertEqual(receipt['attempts'], len(receipt['denial_events']))

        def protected(self, phase='source_import', blocked_functions=()):
            guard = ForwardGuard(Module, phase=phase, blocked_functions=blocked_functions)
            self.guards.append(guard)
            return GuardScope(guard)

        def denied(self, guard, phase, callback):
            before = guard.receipt()['attempts']
            with self.assertRaises(ForwardDenied) as caught:
                callback()
            error = caught.exception
            self.assertEqual(error.phase, phase)
            self.assertIs(type(error.entry), str)
            self.assertTrue(error.entry)
            self.assertIs(type(error.attempt), int)
            self.assertEqual(error.attempt, before + 1)
            receipt = guard.receipt()
            event = dict(phase=error.phase, entry=error.entry, attempt=error.attempt)
            self.assertEqual(receipt['attempts'], before + 1)
            self.assertEqual(receipt['denial_events'][-1], event)
            return event

        def restored_function(self, snapshot):
            function = snapshot['function']
            self.assertIs(function.__code__, snapshot['code'])
            self.assertIs(function.__defaults__, snapshot['defaults'])
            self.assertIs(function.__kwdefaults__, snapshot['kwdefaults'])
            self.assertIs(function.__closure__, snapshot['closure'])

        def restored_globals(self, snapshots):
            for namespace, before in snapshots:
                self.assertEqual(set(namespace), set(before))
                for key, value in before.items():
                    self.assertIs(namespace[key], value)

        def test_01_existing_module_call_during_source_import(self):
            fixture = PlainFixture()
            with self.protected() as guard:
                event = self.denied(guard, 'source_import', lambda: fixture(tiny))
            self.fact.update(phase='source_import', denied_event=event,
                             ordinary_existing_module_call_rejected=True)

        def test_02_default_keyword_closure_saved_aliases(self):
            fixture = DefaultsFixture()
            unbound_alias = DefaultsFixture.forward
            bound_alias = fixture.forward
            before = function_snapshot(unbound_alias)
            self.assertTrue(before['defaults'])
            self.assertTrue(before['kwdefaults'])
            self.assertIn('__class__', unbound_alias.__code__.co_freevars)
            self.assertGreaterEqual(len(unbound_alias.__code__.co_freevars), 2)
            with self.protected() as guard:
                first = self.denied(guard, 'source_import', bound_alias)
                second = self.denied(guard, 'source_import', lambda: unbound_alias(fixture))
            self.restored_function(before)
            self.assertIs(bound_alias(), tiny)
            self.fact.update(denied_events=[first, second], positional_default_alias_denied=True,
                keyword_only_defaults_preserved=True, closure_and_class_cell_preserved=True,
                code_defaults_kwdefaults_closure_exact_identity_restored=True)

        def test_03_saved_linear_forward_function_alias(self):
            linear = torch.nn.Linear(2, 1, device='cpu')
            before = function_snapshot(linear_forward_alias)
            with self.protected() as guard:
                event = self.denied(guard, 'source_import', lambda: linear_forward_alias(linear, tiny))
            self.restored_function(before)
            answer = linear_forward_alias(linear, tiny)
            counters['outside_forward_bodies'] += 1
            self.assertEqual(tuple(answer.shape), (1, 1))
            self.assertEqual(answer.device.type, 'cpu')
            self.fact.update(denied_event=event, saved_linear_function_alias_denied=True,
                             restored_linear_cpu_forward_completed=True)

        def test_04_saved_module_call_bound_alias(self):
            fixture = PlainFixture()
            bound_alias = fixture.__call__
            before = function_snapshot(bound_alias.__func__)
            with self.protected() as guard:
                event = self.denied(guard, 'source_import', lambda: bound_alias(tiny))
            self.restored_function(before)
            self.assertIs(bound_alias(tiny), tiny)
            self.fact.update(denied_event=event, saved_module_call_bound_alias_denied=True,
                             original_call_function_restored=True)

        def test_05_future_constructor_self_call(self):
            check = self
            with self.protected() as guard:
                guard.set_phase('model_construct')

                class FutureSelf(Module):
                    def __init__(self):
                        super().__init__()
                        self.event = check.denied(guard, 'model_construct', lambda: self(tiny))

                    def forward(self, value):
                        mark_forward_body()
                        return value

                    original_forward_code = forward.__code__

                fixture = FutureSelf()
                self.assertGreaterEqual(guard.receipt()['dynamic_classes_registered'], 1)
            self.assertIs(FutureSelf.forward.__code__, FutureSelf.original_forward_code)
            self.assertNotIn('__init_subclass__', FutureSelf.__dict__)
            self.assertIs(fixture(tiny), tiny)
            self.fact.update(denied_event=fixture.event, future_constructor_self_call_denied=True,
                             future_forward_and_hook_restored=True)

        def test_06_future_constructor_child_call(self):
            check = self
            with self.protected() as guard:
                guard.set_phase('model_construct')

                class FutureChild(Module):
                    def __init__(self):
                        super().__init__()
                        self.child = PlainFixture()
                        self.event = check.denied(guard, 'model_construct', lambda: self.child(tiny))

                    def forward(self, value):
                        mark_forward_body()
                        return value

                    original_forward_code = forward.__code__

                fixture = FutureChild()
            self.assertIs(FutureChild.forward.__code__, FutureChild.original_forward_code)
            self.assertIs(fixture.child(tiny), tiny)
            self.fact.update(denied_event=fixture.event, future_constructor_child_call_denied=True)

        def test_07_future_constructor_unbound_child_forward(self):
            check = self
            with self.protected() as guard:
                guard.set_phase('model_construct')

                class FutureDirect(Module):
                    def __init__(self):
                        super().__init__()
                        self.child = PlainFixture()
                        self.event = check.denied(guard, 'model_construct',
                            lambda: plain_forward_alias(self.child, tiny))

                    def forward(self, value):
                        mark_forward_body()
                        return value

                    original_forward_code = forward.__code__

                fixture = FutureDirect()
            self.assertIs(FutureDirect.forward.__code__, FutureDirect.original_forward_code)
            self.assertIs(plain_forward_alias(fixture.child, tiny), tiny)
            self.fact.update(denied_event=fixture.event, future_constructor_saved_unbound_alias_denied=True)

        def test_08_constructor_swallows_then_second_alias_denied(self):
            check = self
            with self.protected() as guard:
                guard.set_phase('model_construct')

                class FutureSwallow(Module):
                    def __init__(self):
                        super().__init__()
                        self.child = PlainFixture()
                        try:
                            self(tiny)
                        except ForwardDenied as error:
                            self.first = dict(phase=error.phase, entry=error.entry, attempt=error.attempt)
                        else:
                            raise AssertionError('Constructor forward was not denied')
                        self.second = check.denied(guard, 'model_construct',
                            lambda: plain_forward_alias(self.child, tiny))

                    def forward(self, value):
                        mark_forward_body()
                        return value

                fixture = FutureSwallow()
                self.assertEqual(fixture.first['phase'], 'model_construct')
                self.assertEqual(fixture.first['attempt'], 1)
                self.assertEqual(fixture.second['attempt'], 2)
                self.assertEqual(guard.receipt()['attempts'], 2)
            self.fact.update(denied_events=[fixture.first, fixture.second],
                             caught_denial_does_not_remove_persistent_protection=True)

        def test_09_load_state_dict_pre_hook_forward_paths(self):
            fixture = PlainFixture()
            fixture.child = PlainFixture()
            state = fixture.state_dict()
            events = []
            check = self
            with self.protected() as guard:
                guard.set_phase('checkpoint_load')

                def hook(module, state_dict, prefix, metadata, strict, missing_keys, unexpected_keys, error_messages):
                    events.append(check.denied(guard, 'checkpoint_load', lambda: module(tiny)))
                    events.append(check.denied(guard, 'checkpoint_load', lambda: module.child(tiny)))
                    events.append(check.denied(guard, 'checkpoint_load',
                        lambda: plain_forward_alias(module.child, tiny)))

                handle = fixture._register_load_state_dict_pre_hook(hook, with_module=True)
                try:
                    loaded = fixture.load_state_dict(state, strict=True)
                finally:
                    handle.remove()
                self.assertEqual(loaded.missing_keys, [])
                self.assertEqual(loaded.unexpected_keys, [])
                self.assertEqual(len(events), 3)
            self.fact.update(phase='checkpoint_load', denied_events=events,
                             torch_2_1_private_pre_hook_registration=True,
                             pre_hook_self_child_direct_alias_denied=True,
                             in_memory_load_completed_after_hook_denials=True)

        def test_10_load_state_dict_post_hook_forward_paths(self):
            fixture = PlainFixture()
            fixture.child = PlainFixture()
            state = fixture.state_dict()
            events = []
            check = self
            with self.protected() as guard:
                guard.set_phase('checkpoint_load')

                def hook(module, incompatible_keys):
                    events.append(check.denied(guard, 'checkpoint_load', lambda: module(tiny)))
                    events.append(check.denied(guard, 'checkpoint_load', lambda: module.child(tiny)))
                    events.append(check.denied(guard, 'checkpoint_load',
                        lambda: plain_forward_alias(module.child, tiny)))

                handle = fixture.register_load_state_dict_post_hook(hook)
                try:
                    loaded = fixture.load_state_dict(state, strict=True)
                finally:
                    handle.remove()
                self.assertEqual(loaded.missing_keys, [])
                self.assertEqual(loaded.unexpected_keys, [])
                self.assertEqual(len(events), 3)
            self.fact.update(phase='checkpoint_load', denied_events=events,
                             post_hook_self_child_direct_alias_denied=True,
                             in_memory_load_completed_after_hook_denials=True)

        def test_11_cpu_linear_init_and_memory_state_load_allowed(self):
            with self.protected() as guard:
                guard.set_phase('model_construct')
                linear = torch.nn.Linear(2, 1, device='cpu')
                self.assertEqual(linear.weight.device.type, 'cpu')
                guard.set_phase('checkpoint_load')
                state = linear.state_dict()
                replacement = {key: torch.zeros_like(value, device='cpu') for key, value in state.items()}
                loaded = linear.load_state_dict(replacement, strict=True)
                self.assertEqual(loaded.missing_keys, [])
                self.assertEqual(loaded.unexpected_keys, [])
                for value in linear.state_dict().values():
                    self.assertEqual(value.device.type, 'cpu')
                    self.assertEqual(value.count_nonzero().item(), 0)
                self.assertEqual(guard.receipt()['attempts'], 0)
            self.fact.update(ordinary_cpu_linear_initialization_allowed=True,
                cpu_tensor_state_dict_and_in_memory_load_allowed=True,
                file_checkpoint_read=False, all_parameters_verified_zero=True)

        def test_12_exception_restores_code_globals_descriptors_future_class(self):
            call_descriptor = Module.__dict__['__call__']
            hook_descriptor = Module.__dict__.get('__init_subclass__', missing)
            functions = (PlainFixture.forward, call_descriptor, linear_forward_alias, thread_start_alias)
            snapshots = [function_snapshot(function) for function in functions]
            globals_before = global_snapshot(functions)
            future = None
            with self.assertRaisesRegex(RuntimeError, '^fixed fixture unwind$'):
                with self.protected() as guard:

                    class FutureUnwind(Module):
                        def forward(self, value):
                            mark_forward_body()
                            return value

                        original_forward_code = forward.__code__

                    future = FutureUnwind
                    self.denied(guard, 'source_import', lambda: future()(tiny))
                    raise RuntimeError('fixed fixture unwind')
            for snapshot in snapshots:
                self.restored_function(snapshot)
            self.restored_globals(globals_before)
            self.assertIs(Module.__dict__['__call__'], call_descriptor)
            self.assertIs(Module.__dict__.get('__init_subclass__', missing), hook_descriptor)
            self.assertIs(future.forward.__code__, future.original_forward_code)
            self.assertNotIn('__init_subclass__', future.__dict__)
            self.assertIs(future()(tiny), tiny)
            self.fact.update(exception_propagated=True, original_function_identities_restored=True,
                global_keys_and_values_exact_identity_restored=True,
                base_class_descriptors_exact_identity_restored=True,
                future_class_forward_and_hook_exact_restoration=True)

        def test_13_new_python_thread_saved_start_alias_denied(self):
            def target():
                counters['thread_target_bodies'] += 1

            thread = threading.Thread(target=target, name='preconstruction_denied_cpu_fixture')
            before = function_snapshot(thread_start_alias)
            try:
                with self.protected() as guard:
                    event = self.denied(guard, 'source_import', lambda: thread_start_alias(thread))
                    self.assertFalse(thread.is_alive())
                    self.assertIsNone(thread.ident)
            finally:
                if thread.ident is not None:
                    counters['python_threads_started'] += 1
            self.restored_function(before)
            self.assertEqual(counters['thread_target_bodies'], 0)
            self.fact.update(denied_event=event, default_thread_start_and_saved_alias_denied=True,
                             python_thread_started=False, target_body_executions=0)

        def test_14_saved_compile_and_script_function_aliases_denied(self):
            fixture = PlainFixture()
            functions = (compile_alias, script_alias)
            snapshots = [function_snapshot(function) for function in functions]
            globals_before = global_snapshot(functions)
            blocked = ((compile_alias, 'torch.compile'), (script_alias, 'torch.jit.script'))
            with self.protected(blocked_functions=blocked) as guard:
                first = self.denied(guard, 'source_import', lambda: compile_alias(fixture))
                second = self.denied(guard, 'source_import', lambda: script_alias(fixture))
                self.assertEqual(first['entry'], 'torch.compile')
                self.assertEqual(second['entry'], 'torch.jit.script')
            for snapshot in snapshots:
                self.restored_function(snapshot)
            self.restored_globals(globals_before)
            self.fact.update(denied_events=[first, second], saved_compilation_aliases_denied=True,
                             compilation_performed=False, original_compilation_functions_restored=True)

        def test_15_parent_classmethod_hook_order_binding_and_restore(self):
            rows = []
            current_guard = [None]
            check = self

            class OriginalParent(Module):
                @classmethod
                def __init_subclass__(cls, *, marker, **kwargs):
                    rows.append((cls, marker, dict(kwargs)))
                    super().__init_subclass__()
                    if current_guard[0] is not None:
                        instance = cls.__new__(cls)
                        event = check.denied(current_guard[0], 'model_construct',
                            lambda: cls.forward(instance, tiny))
                        rows[-1] += (event,)

            original_descriptor = OriginalParent.__dict__['__init_subclass__']
            original_function = function_snapshot(original_descriptor.__func__)
            with self.protected() as guard:
                guard.set_phase('model_construct')
                current_guard[0] = guard

                class FutureParentHook(OriginalParent, marker='fixed-parent-hook', retained_keyword=17):
                    def forward(self, value):
                        mark_forward_body()
                        return value

                    original_forward_code = forward.__code__

                self.assertIs(rows[0][0], FutureParentHook)
                self.assertEqual(rows[0][1:3], ('fixed-parent-hook', {'retained_keyword': 17}))
                self.assertEqual(rows[0][3]['phase'], 'model_construct')
            current_guard[0] = None
            self.assertIs(OriginalParent.__dict__['__init_subclass__'], original_descriptor)
            self.restored_function(original_function)
            self.assertIs(FutureParentHook.forward.__code__, FutureParentHook.original_forward_code)
            self.assertNotIn('__init_subclass__', FutureParentHook.__dict__)
            self.assertIs(FutureParentHook()(tiny), tiny)
            self.fact.update(denied_event=rows[0][3], original_parent_hook_bound_to_future_child=True,
                parent_hook_keyword_values_preserved=True, child_forward_denied_before_parent_hook_call=True,
                original_parent_classmethod_descriptor_exact_identity_restored=True)

        def test_16_mid_entry_failure_rolls_back_prior_patches(self):
            api_bodies = [0]

            def good_extra():
                api_bodies[0] += 1

            def bad_factory():
                cell = None

                def bad_extra():
                    return cell

                return bad_extra

            bad_extra = bad_factory()
            bad_extra.__code__ = bad_extra.__code__.replace(co_freevars=('not an identifier',))
            call_descriptor = Module.__dict__['__call__']
            hook_descriptor = Module.__dict__.get('__init_subclass__', missing)
            functions = (PlainFixture.forward, call_descriptor, linear_forward_alias,
                         thread_start_alias, good_extra, bad_extra)
            snapshots = [function_snapshot(function) for function in functions]
            globals_before = global_snapshot(functions)
            with self.assertRaisesRegex(guard_module.ForwardGuardError, 'Ordinary freevar names required'):
                with self.protected(blocked_functions=((good_extra, 'good-extra'),
                                                       (bad_extra, 'invalid-freevar-extra'))):
                    raise AssertionError('Mid-entry invalid input must not enter the guard body')
            for snapshot in snapshots:
                self.restored_function(snapshot)
            self.restored_globals(globals_before)
            self.assertIs(Module.__dict__['__call__'], call_descriptor)
            self.assertIs(Module.__dict__.get('__init_subclass__', missing), hook_descriptor)
            self.assertEqual(api_bodies[0], 0)
            receipt = self.guards[-1].receipt()
            self.assertFalse(receipt['entry_complete'])
            self.assertTrue(receipt['thread_start_patch_registered'])
            self.assertEqual(receipt['attempts'], 0)
            self.fact.update(mid_entry_invalid_input_rejected=True, entry_body_reached=False,
                prior_extra_and_torch_and_thread_code_exact_identity_restored=True,
                prior_global_keys_values_and_class_descriptors_exact_identity_restored=True,
                extra_api_bodies=0)

        def test_17_shared_global_sentry_local_and_freevar_collisions_rejected(self):
            rows = []
            for collision_kind in ('local', 'freevar'):
                namespace = {'api_bodies': [0]}
                exec(compile('def good():\n    api_bodies[0] += 1\n'
                    'def placeholder():\n    api_bodies[0] += 1\n',
                    '<fixed-shared-sentry-fixture>', 'exec'), namespace)
                if collision_kind == 'local':
                    bad = namespace['placeholder']
                else:
                    names = ['cell_%04d' % index for index in range(4096)]
                    source = ('def factory():\n' + ''.join('    %s = None\n' % name for name in names)
                        + '    def bad():\n        return (' + ','.join(names) + ')\n    return bad\n')
                    self.assertLess(len(source.encode('utf8')), 1 << 20)
                    exec(compile(source, '<fixed-freevar-sentry-fixture>', 'exec'), namespace)
                    bad = namespace['factory']()
                good = namespace['good']
                guard = ForwardGuard(Module, blocked_functions=((good, 'first-shared-extra'),
                                                                (bad, 'collision-shared-extra')))
                self.guards.append(guard)
                # The guard has at most 4096 function rows; a previously inserted
                # callback cannot have a larger global-map index. This bounded
                # input covers the actual sentry key without guessing the current
                # Torch subclass inventory or editing the guard implementation.
                candidate_keys = ['__diffsheg_forward_guard_%x_%d' % (id(guard), index)
                                  for index in range(4096)]
                if collision_kind == 'local':
                    source = ('def bad(' + ','.join(candidate_keys)
                              + '):\n    api_bodies[0] += 1\n')
                    self.assertLess(len(source.encode('utf8')), 1 << 20)
                    scratch = {}
                    exec(compile(source, '<fixed-local-sentry-fixture>', 'exec'), scratch)
                    bad.__code__ = scratch['bad'].__code__
                else:
                    bad.__code__ = bad.__code__.replace(co_freevars=tuple(candidate_keys))
                call_descriptor = Module.__dict__['__call__']
                hook_descriptor = Module.__dict__.get('__init_subclass__', missing)
                functions = (PlainFixture.forward, call_descriptor, thread_start_alias, good, bad)
                snapshots = [function_snapshot(function) for function in functions]
                globals_before = global_snapshot(functions)
                with self.assertRaisesRegex(guard_module.ForwardGuardError,
                        'Callback global cannot collide with original local or closure names'):
                    with GuardScope(guard):
                        raise AssertionError('Collision input must never enter the guard body')
                for snapshot in snapshots:
                    self.restored_function(snapshot)
                self.restored_globals(globals_before)
                self.assertIs(Module.__dict__['__call__'], call_descriptor)
                self.assertIs(Module.__dict__.get('__init_subclass__', missing), hook_descriptor)
                self.assertEqual(namespace['api_bodies'][0], 0)
                receipt = guard.receipt()
                self.assertFalse(receipt['entry_complete'])
                self.assertEqual(receipt['attempts'], 0)
                rows.append(dict(collision_kind=collision_kind, candidate_key_count=len(candidate_keys),
                    same_globals_for_first_and_later_extra=good.__globals__ is bad.__globals__,
                    rejected_before_body=True, prior_code_globals_descriptors_exact_restore=True))
            self.fact.update(collision_checks=rows, invalid_extra_api_bodies=0,
                             sentry_local_and_freevar_input_collisions_rejected=True)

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

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(PreconstructionForwardGuardCPUChecks)
    loaded_names = tuple(test._testMethodName for test in suite)
    if loaded_names != CASE_NAMES:
        raise ValueError('Exact seventeen named fixed CPU checks are required')
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2,
        resultclass=RecordingResult, descriptions=False).run(suite)
    passed = result.wasSuccessful() and result.testsRun == len(CASE_NAMES)
    passed = passed and len(case_facts) == len(CASE_NAMES)
    passed = passed and counters['guarded_forward_bodies'] == 0
    passed = passed and counters['thread_target_bodies'] == 0 and counters['active_guards'] == 0
    passed = passed and counters['python_threads_started'] == 0
    denied_attempts = sum(receipt['attempts'] for fact in case_facts
                          for receipt in fact.get('guard_receipts', []))
    outcome = dict(schema=SCHEMA,
        status='PASS_REAL_TORCH_CPU_PRECONSTRUCTION_FORWARD_FIXTURES' if passed
            else 'FAIL_REAL_TORCH_CPU_PRECONSTRUCTION_FORWARD_FIXTURES',
        torch_version=version, fixture_device='cpu', expected_cases=len(CASE_NAMES),
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        skipped=len(result.skipped), successful=passed, case_names=list(CASE_NAMES),
        controls_log=stream.getvalue(), case_facts=case_facts,
        denied_attempts=denied_attempts,
        guarded_forward_bodies_observed=counters['guarded_forward_bodies'],
        fixture_outside_forward_bodies=counters['outside_forward_bodies'],
        fixture_outside_forward_bodies_are_restoration_oracles=True,
        python_threads_started=counters['python_threads_started'],
        thread_target_bodies=counters['thread_target_bodies'],
        project_model_imports=0, project_model_calls=0, optimizer_updates=0,
        checkpoint_file_reads=0, gpu_queries=0, training_authorized=False,
        ordinary_python_forward_paths_only=True,
        native_or_cpp_forward_coverage=False,
        adversarial_monkeypatch_or_custom_metaclass_coverage=False,
        forward_in_class_body_before_registration_coverage=False)
    encoded = json.dumps(outcome, ensure_ascii=False, allow_nan=False).encode('utf8')
    if len(encoded) > OUTPUT_CAP:
        raise ValueError('CPU fixture result exceeds the fixed 64 KiB output cap')
    outcome['result_json_bytes_before_size_field'] = len(encoded)
    if len(json.dumps(outcome, ensure_ascii=False, allow_nan=False).encode('utf8')) > OUTPUT_CAP:
        raise ValueError('Final CPU fixture result exceeds the fixed 64 KiB output cap')
    return outcome


if __name__ == '__main__':
    print(json.dumps(describe(), ensure_ascii=False, allow_nan=False))
