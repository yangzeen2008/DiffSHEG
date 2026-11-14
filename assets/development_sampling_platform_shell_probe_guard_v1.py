"""Explicit CPython 3.9 platform shell-probe fallback for a bounded worker.

The caller supplies the platform module. No platform, Torch, subprocess, DLL,
or native API is imported or called here. The original win32_ver/uname remain
responsible for native version fallback and any naturally generated cache.
This finite owner-thread protocol is not an in-process security sandbox.
"""
from __future__ import annotations

import sys
import threading
import types

SCHEMA = 'development_sampling_platform_shell_probe_guard_v1'
PARAMETERS = ('system', 'release', 'version', 'supported_platforms')
DEFAULTS = ('', '', '', ('win32', 'win16', 'dos'))
MAX_CALLS = 128
_ABSENT = object()
_ACTIVE = None


class PlatformProbeGuardError(ValueError):
    pass


def _need(value, message):
    if not value:
        raise PlatformProbeGuardError(message)


class PlatformShellProbeGuard:
    def __init__(self, platform_module, *, phase='framework_import'):
        _need(type(platform_module) is types.ModuleType, 'Explicit platform module required')
        _need(type(phase) is str and 0 < len(phase) <= 160, 'Bounded phase required')
        self.module, self.phase = platform_module, phase
        self._owner = threading.get_ident()
        self._spent = self._active = self._installed = self._restored = False
        self._function = self._original = self._denied = self._global = None
        self._defaults = self._kwdefaults = self._closure = None
        self._events, self._conflicts, self._errors = [], [], []
        self.calls = self.rejected_calls = 0
        self._status = 'NEW'

    def _owner_only(self):
        _need(threading.get_ident() == self._owner, 'Original owner thread required')

    def _validate(self):
        function = vars(self.module).get('_syscmd_ver')
        _need(type(function) is types.FunctionType, 'Original Python _syscmd_ver required')
        code = function.__code__
        _need(code.co_argcount == 4 and code.co_posonlyargcount == 0 and code.co_kwonlyargcount == 0
              and not code.co_flags & (12 | 32 | 128 | 512)
              and code.co_varnames[:4] == PARAMETERS, 'Fixed CPython 3.9 probe argument shape required')
        defaults = function.__defaults__
        _need(type(defaults) is tuple and len(defaults) == 4
              and all(type(value) is str for value in defaults[:3])
              and type(defaults[3]) is tuple and len(defaults[3]) == 3
              and all(type(value) is str for value in defaults[3])
              and defaults == DEFAULTS and function.__kwdefaults__ is None,
              'Fixed original probe defaults required')
        _need(function.__closure__ is None and not code.co_freevars,
              'Closure-free original platform probe required')
        return function

    def _fallback(self, system, release, version, supported_platforms):
        self._owner_only()
        _need(self._active, 'Active original platform probe guard required')
        valid = (all(type(value) is str and len(value) <= 512 for value in (system, release, version))
                 and type(supported_platforms) in (tuple, list) and len(supported_platforms) <= 8
                 and all(type(value) is str and len(value) <= 32 for value in supported_platforms))
        if not valid or self.calls >= MAX_CALLS:
            self.rejected_calls += 1
            raise PlatformProbeGuardError('Bounded JSON-compatible probe arguments and call count required')
        self.calls += 1
        self._events.append(dict(sequence=self.calls, phase=self.phase, system=system,
                                 release=release, version=version,
                                 supported_platforms=list(supported_platforms)))
        return system, release, version

    def __enter__(self):
        global _ACTIVE
        self._owner_only()
        _need(not self._spent and _ACTIVE is None, 'One nonoverlapping platform guard entry required')
        self._spent = True
        _need(sys.gettrace() is None and sys.getprofile() is None, 'Existing trace/profile rejected')
        _need(set(sys._current_frames()) == {self._owner}, 'Existing additional Python threads rejected')
        function = self._validate()
        self._function, self._original = function, function.__code__
        self._defaults, self._kwdefaults, self._closure = (
            function.__defaults__, function.__kwdefaults__, function.__closure__)
        namespace = function.__globals__
        key = '__diffsheg_platform_probe_guard_%x' % id(self)
        while key in namespace:
            key += '_'
        _need(key not in self._original.co_varnames + self._original.co_freevars + self._original.co_cellvars,
              'Probe callback global cannot collide with original local or closure names')
        scope = {}
        source = ('def fallback(system, release, version, supported_platforms):\n'
                  '    return %s(system, release, version, supported_platforms)\n' % key)
        exec(compile(source, '<platform-shell-probe-fallback>', 'exec', dont_inherit=True), scope)
        self._denied = scope['fallback'].__code__
        _need((self._denied.co_argcount, self._denied.co_posonlyargcount, self._denied.co_kwonlyargcount,
               self._denied.co_flags & 12, self._denied.co_varnames[:4], self._denied.co_freevars)
              == (4, 0, 0, 0, PARAMETERS, ()), 'Exact persistent fallback argument and closure layout')
        callback = self._fallback
        self._global = dict(namespace=namespace, key=key, callback=callback, installed=False)
        try:
            self._active, _ACTIVE, self._status = True, self, 'ACTIVE'
            namespace[key] = callback
            self._global['installed'] = True
            function.__code__ = self._denied
            self._installed = True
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
        try:
            if vars(self.module).get('_syscmd_ver', _ABSENT) is not self._function:
                self._conflicts.append('module_probe_attribute')
            setattr(self.module, '_syscmd_ver', self._function)
        except BaseException as error:
            self._errors.append('module_probe_attribute:' + type(error).__name__)
        try:
            if self._installed and self._function.__code__ is not self._denied:
                self._conflicts.append('probe_code')
            if (self._function.__defaults__ is not self._defaults
                    or self._function.__kwdefaults__ is not self._kwdefaults
                    or self._function.__closure__ is not self._closure):
                self._conflicts.append('probe_signature_identity')
            self._function.__code__ = self._original
            self._function.__defaults__, self._function.__kwdefaults__ = self._defaults, self._kwdefaults
        except BaseException as error:
            self._errors.append('probe_function:' + type(error).__name__)
        if self._global is not None:
            row = self._global
            try:
                current = row['namespace'].get(row['key'], _ABSENT)
                if current is not row['callback'] and (row['installed'] or current is not _ABSENT):
                    self._conflicts.append('probe_callback_global')
                row['namespace'].pop(row['key'], None)
            except BaseException as error:
                self._errors.append('probe_callback_global:' + type(error).__name__)
        self._active, self._restored = False, True
        if _ACTIVE is self:
            _ACTIVE = None
        else:
            self._conflicts.append('active_guard_registration')
        self._status = ('CLOSED_RESTORATION_CONFLICT' if self._conflicts or self._errors
                        else 'CLOSED_RESTORED_FALLBACK')

    def __exit__(self, error_type, error, traceback):
        self._owner_only()
        _need(self._active, 'Active original platform guard exit required')
        self._restore()
        if self._conflicts or self._errors:
            facts = dict(conflicts=list(self._conflicts), errors=list(self._errors))
            if error is None:
                raise PlatformProbeGuardError('Platform probe restoration conflict: %r' % facts)
            try:
                error.platform_probe_restore_facts = facts
            except BaseException:
                pass
        return False

    def receipt(self):
        self._owner_only()
        clean = not self._conflicts and not self._errors
        return dict(schema=SCHEMA, status=self._status, phase=self.phase, calls=self.calls,
                    rejected_calls=self.rejected_calls, call_events=[dict(row,
                        supported_platforms=list(row['supported_platforms'])) for row in self._events],
                    original_body_calls=0 if self._installed and clean else None,
                    restoration_complete=self._restored and clean,
                    restore_conflicts=list(self._conflicts), restore_errors=list(self._errors),
                    persistent_probe_code_installed=self._installed,
                    trace_profile_modified=False, uname_cache_modified_by_guard=False,
                    uname_cache_restored_by_guard=False, platform_module_full_state_restored=False,
                    native_version_fallback_owned_by_original_win32_ver=True,
                    subprocess_calls_by_guard=0, native_calls_by_guard=0,
                    hostile_inprocess_protection=False, native_thread_creation_covered=False,
                    saved_code_reconstruction_covered=False, actual_framework_verified=False,
                    gpu_authority=False, training_authorized=False)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', parameters=list(PARAMETERS),
                incoming_triple_returned=True, original_probe_body_called=False,
                platform_imported_by_guard=False, torch_imported_by_guard=False,
                native_calls=0, subprocess_calls=0, framework_authority=False)
