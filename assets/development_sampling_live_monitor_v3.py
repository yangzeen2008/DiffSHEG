"""One cleanup with removable strong hook custody; CPU controls, no GPU grant.

The split cleanup API lets an adapter prove hook removal and detach Monitor's
references before dropping backend resources, collecting cycles or clearing a
device cache. Weak collection is a Python ownership fact, never CUDA evidence.
"""
import sys
import weakref

from assets import development_sampling_live_monitor_v2 as frozen

SCHEMA = 'development_sampling_live_monitor_v3'
MonitorError = frozen.MonitorError
ResourceStop = frozen.ResourceStop
require = frozen.require


class Monitor(frozen.Monitor):
    def __init__(self, **kwargs):
        self._model_weak = self._handle_weak = None
        self._original_dict_id = None
        self.hook_refs_detached = self._detach_attempted = False
        self._cleanup_integrity_ok = True
        self._cleanup_finished = False
        super().__init__(**kwargs)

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
            model_weak, handle_weak = weakref.ref(model), weakref.ref(hook_handle)
            self._model_weak, self._handle_weak = model_weak, handle_weak
            self._original_dict_id = id(hooks)
            self.hook_model, self.hook_handle = model, hook_handle
            self._hook_dict, self._hook_id, self._hook_callback = hooks, hook_id, callback
            self.check('hook_bind:after')
        except BaseException as error:
            raise self._remember(error)

    def before_forward(self, *inputs):
        return super().before_forward(*inputs)

    def _validate_hook(self):
        if not self.hook_refs_detached:
            return super()._validate_hook()
        model = self._model_weak()
        handle = self._handle_weak()
        if model is not None:
            hooks = getattr(model, '_forward_pre_hooks', None)
            require(isinstance(hooks, dict) and id(hooks) == self._original_dict_id
                    and self._hook_id not in hooks,
                    'Original removed hook must remain absent on the surviving model')
        require(handle is None or getattr(handle, 'id', None) == self._hook_id,
                'Surviving original hook handle identity changed')

    def begin_cleanup(self, model, hook_handle):
        require(self.backend_lifecycle == 'ACTIVE' and self.cleanup_attempts == 0,
                'Registered backend cleanup may be attempted only once')
        require(model is self.hook_model and hook_handle is self.hook_handle
                and self.hook_handle is not None, 'Cleanup must join the original model and handle')
        self.cleanup_attempts += 1
        self.backend_lifecycle = 'CLOSING'
        active = sys.exc_info()[1]
        if active is not None:
            self._remember(active)
        try:
            super()._validate_hook()
        except BaseException as error:
            self._cleanup_integrity_ok = False
            self._remember(error)
        if self.primary_failure is None:
            try:
                self.check('backend_cleanup_entry')
            except BaseException as error:
                self._remember(error)

    def detach_removed_hook(self, model, hook_handle):
        require(self.backend_lifecycle == 'CLOSING' and not self._detach_attempted
                and model is self._model_weak() and hook_handle is self._handle_weak(),
                'Detach the original hook pair once during cleanup')
        self._detach_attempted = True
        try:
            require(getattr(model, '_forward_pre_hooks', None) is self._hook_dict
                    and getattr(hook_handle, 'id', None) == self._hook_id
                    and self._hook_id not in self._hook_dict,
                    'Cleanup did not remove the original registered hook')
            self.original_hook_removed = True
        except BaseException as error:
            self._cleanup_integrity_ok = False
            self._remember(error)
        finally:
            self.hook_model = self.hook_handle = self._hook_dict = self._hook_callback = None
            self.hook_refs_detached = True
        return self.original_hook_removed

    def finish_cleanup(self, operation_returned):
        require(type(operation_returned) is bool and self.backend_lifecycle == 'CLOSING'
                and self._detach_attempted and not self._cleanup_finished,
                'Finish one already detached cleanup with a typed return fact')
        self._cleanup_finished = True
        self.cleanup_operation_returned = operation_returned
        if not operation_returned and self.primary_failure is None:
            self._remember(MonitorError('Backend cleanup operation did not return'))
        try:
            # A finalizer or external alias may tamper after the detach proof.
            # Inspect weak custody without another resource callback, even STOP.
            self._validate_hook()
        except BaseException as error:
            self._cleanup_integrity_ok = False
            self._remember(error)
        self.backend_lifecycle = ('CLOSED' if operation_returned and self.original_hook_removed
                                  and self._cleanup_integrity_ok else 'CLEANUP_FAILED')
        if self.primary_failure is not None:
            raise self._remember(self.primary_failure)
        try:
            self.check('registered_backend_cleanup_complete')
        except BaseException as error:
            self.backend_lifecycle = 'CLEANUP_FAILED'
            raise self._remember(error)

    def close_registered_backend(self, model, hook_handle, operation):
        require(callable(operation), 'Callable backend cleanup required')
        self.begin_cleanup(model, hook_handle)
        returned = False
        try:
            operation()
            returned = True
        except BaseException as error:
            self._remember(error)
        finally:
            self.detach_removed_hook(model, hook_handle)
        return self.finish_cleanup(returned)

    def receipt(self):
        value = super().receipt()
        value.update(schema=SCHEMA, hook_refs_detached=self.hook_refs_detached,
                     cleanup_integrity_verified=self._cleanup_integrity_ok,
                     weak_model_alive=None if self._model_weak is None else self._model_weak() is not None,
                     weak_handle_alive=None if self._handle_weak is None else self._handle_weak() is not None,
                     cuda_release_verified=False)
        return value


def describe():
    value = frozen.describe()
    value.update(schema=SCHEMA, phased_cleanup_implemented=True,
                 strong_hook_refs_detachable=True, weak_collection_is_cuda_release=False)
    return value


def main(argv=None):
    import json
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv:
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
