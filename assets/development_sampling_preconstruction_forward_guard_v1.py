"""Finite, temporary Python forward-entry refusal before model construction.

No Torch import, tracing hook, native API, or model authority is provided.
Ordinary subclasses are instrumented after their class body, before their
parent's initialization hook and before instance construction. This is not a
sandbox: saved CodeType reconstruction, foreign rebinding, native threads,
ScriptMethod/C aliases, and already compiled callables are outside its scope.
"""
from __future__ import annotations

import sys
import threading
import types

SCHEMA = 'development_sampling_preconstruction_forward_guard_v1'
ENTRIES = ('forward', '_forward_impl', '__call__', '_wrapped_call_impl',
           '_call_impl', '_slow_forward')
_ABSENT = object()
_ACTIVE = None


class ForwardGuardError(ValueError):
    pass


class ForwardDenied(ForwardGuardError):
    def __init__(self, phase, entry, attempt):
        self.phase, self.entry, self.attempt = phase, entry, attempt
        super().__init__('Zero-forward guard denied %s during %s' % (entry, phase))


def _need(condition, message):
    if not condition:
        raise ForwardGuardError(message)


def _shape(code):
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_flags & 12, code.co_varnames[:code.co_argcount + code.co_kwonlyargcount
            + bool(code.co_flags & 4) + bool(code.co_flags & 8)])


def _deny_code(original, global_key, label):
    """Closure cells keep their original names/order and are never read."""
    freevars = original.co_freevars
    _need(all(name.isidentifier() for name in freevars), 'Ordinary freevar names required')
    positional = list(original.co_varnames[:original.co_argcount])
    if original.co_posonlyargcount:
        positional.insert(original.co_posonlyargcount, '/')
    offset = original.co_argcount + original.co_kwonlyargcount
    keyword_only = list(original.co_varnames[original.co_argcount:offset])
    signature = positional
    if original.co_flags & 4:
        signature.append('*' + original.co_varnames[offset])
        offset += 1
    elif keyword_only:
        signature.append('*')
    signature.extend(keyword_only)
    if original.co_flags & 8:
        signature.append('**' + original.co_varnames[offset])
    assignments = ''.join('    %s = None\n' % name for name in freevars)
    reference = ('        (%s,)\n' % ', '.join(freevars)) if freevars else ''
    source = ('def factory():\n' + assignments + '    def denied(%s):\n' % ', '.join(signature)
              + '        return %s(%r)\n' % (global_key, label) + reference
              + '    return denied.__code__\n')
    scope = {}
    exec(compile(source, '<forward-guard-denial>', 'exec', dont_inherit=True), scope)
    code = scope['factory']()
    _need(code.co_freevars == freevars, 'Exact original closure layout required')
    _need(_shape(code) == _shape(original), 'Exact original argument binding shape required')
    return code


class ForwardGuard:
    def __init__(self, module_base, *, phase='source_import', blocked_functions=()):
        _need(isinstance(module_base, type), 'Explicit module base class required')
        _need(type(phase) is str and 0 < len(phase) <= 160, 'Bounded phase required')
        self.module_base, self.phase = module_base, phase
        self._owner = threading.get_ident()
        self._extras = tuple(blocked_functions)
        for item in self._extras:
            _need(type(item) is tuple and len(item) == 2
                  and type(item[0]) is types.FunctionType
                  and type(item[1]) is str and 0 < len(item[1]) <= 240,
                  'Extra blocked APIs require (Python function, bounded label) tuples')
        self._functions, self._globals, self._attributes = [], [], []
        self._function_ids, self._classes, self._global_maps = set(), set(), {}
        self._spent = self._active = self._restored = False
        self._conflicts, self._restore_errors, self._unsupported = [], [], []
        self._events, self.attempts, self._dynamic = [], 0, 0
        self._entry_complete = self._thread_patched = False
        self._status = 'NEW'

    def _owner_only(self):
        _need(threading.get_ident() == self._owner, 'Original owner thread required')

    def _deny(self, label):
        # Persistent function code refusal stays installed even if caught.
        self.attempts += 1
        if len(self._events) < 256:
            self._events.append(dict(phase=self.phase, entry=label, attempt=self.attempts))
        raise ForwardDenied(self.phase, label, self.attempts)

    def _patch_function(self, function, label):
        if id(function) in self._function_ids:
            return
        _need(len(self._functions) < 4096, 'Bounded Python function inventory')
        original = function.__code__
        namespace = function.__globals__
        if id(namespace) not in self._global_maps:
            key = '__diffsheg_forward_guard_%x_%d' % (id(self), len(self._globals))
            while key in namespace:
                key += '_'
            callback = self._deny
            row = dict(namespace=namespace, key=key, callback=callback, installed=False)
            self._globals.append(row)
            namespace[key] = callback
            row['installed'] = True
            self._global_maps[id(namespace)] = key
        key = self._global_maps[id(namespace)]
        _need(key not in original.co_varnames + original.co_freevars + original.co_cellvars,
              'Callback global cannot collide with original local or closure names')
        denied = _deny_code(original, key, label)
        _need(len(function.__closure__ or ()) == len(original.co_freevars), 'Exact closure cell count')
        self._functions.append((function, original, denied, label,
                                function.__defaults__, function.__kwdefaults__, function.__closure__))
        function.__code__ = denied
        self._function_ids.add(id(function))

    def _replace_attribute(self, owner, name, original, replacement, label):
        function = replacement.__func__ if isinstance(replacement, (classmethod, staticmethod)) else replacement
        self._attributes.append((owner, name, original, replacement, label, function.__code__))
        setattr(owner, name, replacement)

    def _attribute_denier(self, label):
        def refuse(*args, **kwargs):
            return self._deny(label)
        return refuse

    def _wrap_subclass_hook(self, owner):
        original = vars(owner).get('__init_subclass__', _ABSENT)
        # Only base needs an injected hook when none is defined locally.
        if original is _ABSENT and owner is not self.module_base:
            return
        guard = self

        def subclass_hook(new_class, **kwargs):
            guard._owner_only()
            _need(guard._active, 'Active original subclass-registration guard required')
            guard._instrument_class(new_class, dynamic=True)
            if original is _ABSENT:
                return super(owner, new_class).__init_subclass__(**kwargs)
            if type(original) is types.FunctionType:
                return original.__get__(new_class, type(new_class))(**kwargs)
            return original.__get__(None, new_class)(**kwargs)

        replacement = classmethod(subclass_hook)
        self._replace_attribute(owner, '__init_subclass__', original, replacement,
                                '%s.%s.__init_subclass__' % (owner.__module__, owner.__qualname__))

    def _instrument_class(self, cls, *, dynamic=False):
        if cls in self._classes:
            return
        _need(issubclass(cls, self.module_base) and len(self._classes) < 1024,
              'Bounded ordinary module subclass inventory')
        self._classes.add(cls)
        self._dynamic += int(dynamic)
        for name in ENTRIES:
            original = vars(cls).get(name, _ABSENT)
            if original is _ABSENT:
                continue
            label = '%s.%s.%s' % (cls.__module__, cls.__qualname__, name)
            function = original.__func__ if isinstance(original, (classmethod, staticmethod)) else original
            if type(function) is types.FunctionType:
                self._patch_function(function, label)
            else:
                self._unsupported.append(dict(entry=label, ordinary_attribute_denied=True,
                                              saved_native_alias_covered=False))
                self._replace_attribute(cls, name, original, self._attribute_denier(label), label)
        self._wrap_subclass_hook(cls)

    def __enter__(self):
        global _ACTIVE
        self._owner_only()
        _need(not self._spent and _ACTIVE is None, 'One nonoverlapping guard entry required')
        self._spent = True
        _need(sys.gettrace() is None and sys.getprofile() is None, 'Existing trace/profile rejected')
        _need(set(sys._current_frames()) == {self._owner}, 'Existing additional Python threads rejected')
        self._active, _ACTIVE, self._status = True, self, 'ACTIVE'
        try:
            pending = [self.module_base]
            while pending:
                cls = pending.pop(0)
                if cls in self._classes:
                    continue
                children = list(cls.__subclasses__())
                self._instrument_class(cls)
                pending.extend(children)
            self._patch_function(threading.Thread.start, 'threading.Thread.start')
            self._thread_patched = True
            for function, label in self._extras:
                self._patch_function(function, label)
            self._entry_complete = True
            return self
        except BaseException:
            self._restore()
            raise

    def set_phase(self, phase):
        self._owner_only()
        _need(self._active and type(phase) is str and 0 < len(phase) <= 160,
              'Active owner and bounded phase required')
        self.phase = phase

    def _restore(self):
        global _ACTIVE
        for owner, name, original, replacement, label, code in reversed(self._attributes):
            try:
                if vars(owner).get(name, _ABSENT) is not replacement:
                    self._conflicts.append('attribute:' + label)
                function = replacement.__func__ if isinstance(replacement, (classmethod, staticmethod)) else replacement
                if function.__code__ is not code:
                    self._conflicts.append('attribute_code:' + label)
                if original is _ABSENT:
                    if name in vars(owner):
                        delattr(owner, name)
                else:
                    setattr(owner, name, original)
            except BaseException as error:
                self._restore_errors.append('attribute:%s:%s' % (label, type(error).__name__))
        for function, original, denied, label, defaults, kwdefaults, closure in reversed(self._functions):
            try:
                if function.__code__ is not denied:
                    self._conflicts.append('code:' + label)
                if (function.__defaults__ is not defaults or function.__kwdefaults__ is not kwdefaults
                        or function.__closure__ is not closure):
                    self._conflicts.append('unowned_signature:' + label)
                function.__code__ = original
            except BaseException as error:
                self._restore_errors.append('code:%s:%s' % (label, type(error).__name__))
        for index in range(len(self._globals) - 1, -1, -1):
            row = self._globals[index]
            namespace, key, callback = row['namespace'], row['key'], row['callback']
            try:
                current = namespace.get(key, _ABSENT)
                if current is not callback and (row['installed'] or current is not _ABSENT):
                    self._conflicts.append('global_callback:%d' % index)
                namespace.pop(key, None)
            except BaseException as error:
                self._restore_errors.append('global_callback:' + type(error).__name__)
        self._active, self._restored = False, True
        if _ACTIVE is self:
            _ACTIVE = None
        else:
            self._conflicts.append('active_guard_registration')
        self._status = ('CLOSED_RESTORATION_CONFLICT' if self._conflicts or self._restore_errors else
                        'CLOSED_RESTORED_DENIED_ATTEMPTS' if self.attempts else 'CLOSED_RESTORED_ZERO_ATTEMPTS')

    def __exit__(self, error_type, error, traceback):
        self._owner_only()
        _need(self._active, 'Active original guard exit required')
        self._restore()
        if self._conflicts or self._restore_errors:
            facts = dict(conflicts=list(self._conflicts), errors=list(self._restore_errors))
            if error is not None:
                try:
                    error.forward_guard_restoration_conflicts = facts
                except BaseException:
                    pass
            else:
                raise ForwardGuardError('Forward guard restoration conflict: %r' % facts)
        return False

    def receipt(self):
        return dict(schema=SCHEMA, status=self._status, phase=self.phase, attempts=self.attempts,
                    denial_events=[dict(row) for row in self._events],
                    denial_events_truncated=self.attempts > len(self._events),
                    functions_patched=len(self._functions), classes_instrumented=len(self._classes),
                    dynamic_classes_registered=self._dynamic,
                    restoration_complete=self._restored and not self._conflicts and not self._restore_errors,
                    restore_conflicts=list(self._conflicts), restore_errors=list(self._restore_errors),
                    unsupported_entries=[dict(row) for row in self._unsupported],
                    trace_profile_modified=False, thread_start_denied=self._active and self._thread_patched,
                    thread_start_patch_registered=self._thread_patched, entry_complete=self._entry_complete,
                    ordinary_constructor_time_coverage=self._entry_complete, class_body_forward_coverage=False,
                    hostile_inprocess_protection=False, saved_code_reconstruction_covered=False,
                    saved_native_alias_covered=False, compiled_callable_covered=False,
                    native_thread_creation_covered=False, real_torch_runtime_verified=False,
                    gpu_calls=0, optimizer_updates=0, training_authorized=False)
