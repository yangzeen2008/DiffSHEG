"""CPU hook lifecycle for the E192 resource monitor; no GPU admission.

Frozen v1 keeps checking an installed hook after a backend has removed it.
This revision permits exactly one declared cleanup, verifies removal of that
original hook, and rejects calls through the original Monitor callback as
soon as cleanup begins.
Cleanup still runs after a resource stop; it cannot reset a spent budget.
"""
from __future__ import annotations

import sys

from assets import development_sampling_live_monitor_v1 as frozen

SCHEMA = 'development_sampling_live_monitor_v2'
MonitorError = frozen.MonitorError
ResourceStop = frozen.ResourceStop
require = frozen.require


class Monitor(frozen.Monitor):
    def __init__(self, **kwargs):
        self.backend_lifecycle = 'ACTIVE'
        self.cleanup_attempts = 0
        self.cleanup_operation_returned = False
        self.original_hook_removed = False
        super().__init__(**kwargs)

    def _validate_hook(self):
        if self.backend_lifecycle == 'CLOSED':
            require(getattr(self.hook_model, '_forward_pre_hooks', None) is self._hook_dict
                    and getattr(self.hook_handle, 'id', None) == self._hook_id
                    and self._hook_id not in self._hook_dict,
                    'Original removed hook must remain absent after cleanup')
        else:
            super()._validate_hook()

    def bind_registered_model_hook(self, model, hook_handle):
        self._ensure_active()
        try:
            self.check('hook_bind:before')
            require(self.backend_lifecycle == 'ACTIVE' and self.field_calls == 0
                    and self.hook_handle is None, 'One original hook before forwards')
            hooks = getattr(model, '_forward_pre_hooks', None)
            hook_id = getattr(hook_handle, 'id', None)
            require(isinstance(hooks, dict) and type(hook_id) is int
                    and callable(getattr(hook_handle, 'remove', None)),
                    'Registered removable model hook required')
            callback = hooks.get(hook_id)
            require(getattr(callback, '__self__', None) is self
                    and getattr(callback, '__func__', None) is Monitor.before_forward,
                    'Only this Monitor registered callback may count')
            self.hook_model, self.hook_handle = model, hook_handle
            self._hook_dict, self._hook_id, self._hook_callback = hooks, hook_id, callback
            self.check('hook_bind:after')
        except BaseException as error:
            raise self._remember(error)

    def before_forward(self, *inputs):
        if self.backend_lifecycle != 'ACTIVE':
            raise self._remember(MonitorError('Forward forbidden after cleanup has begun'))
        return super().before_forward(*inputs)

    def close_registered_backend(self, model, hook_handle, operation):
        """Call the backend's cleanup once, preserving any existing first error.

        Resource callbacks are not retried after failure. Removing the original
        hook and verifying its absence do not perform another model operation
        or grant more time. Native process cleanup is a separate parent duty.
        """
        require(self.backend_lifecycle == 'ACTIVE' and self.cleanup_attempts == 0,
                'Registered backend cleanup may be attempted only once')
        require(model is self.hook_model and hook_handle is self.hook_handle
                and self.hook_handle is not None and callable(operation),
                'Cleanup must join the original registered model and handle')
        self.cleanup_attempts += 1
        self.backend_lifecycle = 'CLOSING'
        try:
            # Even a prior STOP must not turn unnoticed hook tampering into
            # successful cleanup. Direct validation has no resource callbacks.
            super()._validate_hook()
            if self.primary_failure is None:
                self.check('backend_cleanup_entry')
        except BaseException as error:
            self._remember(error)
        try:
            operation()
            self.cleanup_operation_returned = True
        except BaseException as error:
            self._remember(error)
        finally:
            self.original_hook_removed = (
                getattr(model, '_forward_pre_hooks', None) is self._hook_dict
                and getattr(hook_handle, 'id', None) == self._hook_id
                and self._hook_id not in self._hook_dict)
            if not self.original_hook_removed:
                self._remember(MonitorError('Cleanup did not remove the original registered hook'))
            self.backend_lifecycle = ('CLOSED' if self.original_hook_removed
                                      and self.cleanup_operation_returned else 'CLEANUP_FAILED')
        if self.primary_failure is not None:
            # Refresh the attached receipt now that actual cleanup facts exist.
            raise self._remember(self.primary_failure)
        self.check('registered_backend_cleanup_complete')

    def receipt(self):
        value = super().receipt()
        value.update(schema=SCHEMA, backend_lifecycle=self.backend_lifecycle,
                     cleanup_attempts=self.cleanup_attempts,
                     cleanup_operation_returned=self.cleanup_operation_returned,
                     original_hook_removed=self.original_hook_removed,
                     forwards_allowed=self.backend_lifecycle == 'ACTIVE'
                                      and self.primary_failure is None)
        return value


def describe():
    value = frozen.describe()
    value.update(schema=SCHEMA, hook_lifecycle_implemented=True,
                 actual_ready=False, cpu_only=True)
    return value


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--describe']):
        return 2
    print(frozen.canonical(describe()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
