"""Source-wired E237 guarded E9 initializer; actual native activation is pending.

The canonical native entry retains its original permission through target and
model stages. Six captured inference leaves execute once; sampling, reference,
training and scientific publication remain closed. Default is metadata only.
"""
from __future__ import annotations

import copy
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

from assets import probe_development_sampling_source_cost_v7 as frozen
from assets import development_sampling_full_backend_v2 as owned

ROOT = frozen.ROOT
CAPS = frozen.CAPS
require = frozen.require
same = frozen.same
confined = frozen.confined
observe_cuda_resources = frozen.observe_cuda_resources
SCHEMA = 'development_sampling_source_bound_model_init_backend_v2'
GUARD_RECEIPT_SCOPES = {
    'platform_probe_guard': 'TORCH_IMPORT_SYSCMD_VER_FALLBACK_ONLY',
    'preconstruction_forward_guard': 'CONTROLLED_PYTHON_ENTRIES_SOURCE_IMPORT_THROUGH_OWNED_CLEANUP_FINALLY',
}
_FACTORY = object()
_CORES = weakref.WeakKeyDictionary()
_CORE_ATTEMPTS = weakref.WeakKeyDictionary()
_HANDLES = weakref.WeakKeyDictionary()


def _registered_monitor(monitor, capability, *, core=None):
    from assets import development_sampling_actual_model_monitor_v23 as monitors
    if type(monitor) is owned._InitializationMonitor:
        require(core is not None and monitor.core is core, 'Original owned initialization monitor proxy')
        monitor = monitor.monitor
    actual = monitors.require_model_init_monitor(monitor, capability)
    require(type(actual) is monitors.ActualModelMonitor and actual is monitor,
            'Original canonical model-init Monitor bound to the same entry')
    return actual


def _fact(error):
    try:
        message = str(error)[:2048]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(type=type(error).__name__, message=message)


def _safe_capture(failures, label, operation):
    """Attempt each cleanup/logging stage once without replacing its first error."""
    try:
        return operation()
    except BaseException as error:
        failures.append((label, error))
        return None


def _attach_guard_receipts(core, primary, failures):
    """Snapshot scope evidence without replacing the original operation error."""
    for field, attribute in (
            ('platform_guard_receipt', 'candidate_platform_probe_guard_receipt'),
            ('forward_guard_receipt', 'candidate_forward_guard_receipt')):
        _safe_capture(failures, attribute+'_attachment', lambda field=field, attribute=attribute:
            setattr(primary, attribute, copy.deepcopy(getattr(core, field, None))))
    _safe_capture(failures, 'candidate_guard_receipt_scopes_attachment',
                  lambda: setattr(primary, 'candidate_guard_receipt_scopes', copy.deepcopy(GUARD_RECEIPT_SCOPES)))


def _record_secondary_failures(monitor, primary, failures):
    _safe_capture(failures, 'primary_failure_facts', lambda: monitor.failure_facts(primary))
    for label, error in list(failures):
        _safe_capture(failures, 'failure_facts:'+label,
                      lambda error=error: monitor.failure_facts(error))
    try:
        primary.guarded_backend_secondary_failures = [
            dict(stage=label, **_fact(error)) for label, error in failures if error is not primary]
    except BaseException as error:
        failures.append(('secondary_attachment', error))


def _require_forward_guard(core, phase=None, allow_denied=False):
    from assets import development_sampling_preconstruction_forward_guard_v1 as guards
    from assets import development_sampling_inference_source_loader_v25 as source_loader
    guard = getattr(core, 'forward_guard', None)
    require(type(guard) is guards.ForwardGuard and guards._ACTIVE is guard
            and guard._active and core.torch is sys.modules.get('torch')
            and guard.module_base is core.torch.nn.Module,
            'Original active candidate forward guard and actual Module base required')
    guard._owner_only()
    if phase is not None:
        guard.set_phase(phase)
    require(source_loader.require_forward_guard(guard, phase=guard.phase, allow_denied=allow_denied) is guard,
            'Source loader returns the same original guarded scope')
    return guard.receipt()


def _guarded_action(core, label, operation, *, phase_scope=None, phase=None):
    _require_forward_guard(core, phase=phase or label)
    result = core.monitor.action(label, operation, phase_scope=phase_scope)
    _require_forward_guard(core)
    return result


def _finish_forward_guard(core, error=None):
    guard = getattr(core, 'forward_guard', None)
    if guard is None:
        return getattr(core, 'forward_guard_receipt', None)
    failures = []
    require(core.forward_guard_finish_attempts == 0, 'One candidate forward restoration attempt')
    core.forward_guard_finish_attempts = 1
    if guard._active:
        _safe_capture(failures, 'forward_guard_exit', lambda: guard.__exit__(
            None if error is None else type(error), error, None))
    else:
        failures.append(('forward_guard_inactive', ValueError('Forward guard became inactive before owned finish')))
    facts = _safe_capture(failures, 'forward_guard_receipt', guard.receipt)
    core.forward_guard_receipt = facts
    core.forward_guard = None
    if facts is None or facts['restoration_complete'] is not True or facts['restore_conflicts'] or facts['restore_errors']:
        failures.append(('forward_guard_restore', ValueError('Candidate forward restoration was not clean')))
    if error is None and facts is not None and facts['attempts'] != 0:
        failures.append(('forward_guard_denied_terminal', ValueError('Cleanup caught a forbidden forward/API attempt')))
    monitor = getattr(core, '_forward_scope_monitor', None)
    if failures:
        if error is None:
            error = failures[0][1]
            _attach_guard_receipts(core, error, failures)
            _record_secondary_failures(monitor, error, failures)
            raise error
    if error is not None:
        _attach_guard_receipts(core, error, failures)
    if failures:
        _record_secondary_failures(monitor, error, failures)
    return facts


def _import_torch_with_platform_guard(core):
    from assets import development_sampling_platform_shell_probe_guard_v1 as probes
    platform = importlib.import_module('platform')
    guard = probes.PlatformShellProbeGuard(platform, phase='torch_import')
    primary = None
    try:
        with guard:
            return core.monitor.action('torch_import', lambda: importlib.import_module('torch'))
    except BaseException as error:
        primary = error
        raise
    finally:
        failures = []
        core.platform_guard_receipt = _safe_capture(failures, 'platform_guard_receipt', guard.receipt)
        facts = core.platform_guard_receipt
        if facts is None or facts['restoration_complete'] is not True or facts['restore_conflicts'] or facts['restore_errors']:
            failures.append(('platform_guard_restore', ValueError('Candidate platform probe restoration was not clean')))
        if failures:
            if primary is None:
                primary = failures[0][1]
                _attach_guard_receipts(core, primary, failures)
                _record_secondary_failures(core._forward_scope_monitor, primary, failures)
                raise primary
        if primary is not None:
            _attach_guard_receipts(core, primary, failures)
        if failures:
            _record_secondary_failures(core._forward_scope_monitor, primary, failures)


def _deny_sampling():
    raise ValueError('Model-init-only scope has zero forward, sampling or export authority')


class SourceBoundModelInitBackend(frozen.TorchColdBackend):
    def __init__(self, capability):
        require(type(self) is SourceBoundModelInitBackend, 'Exact canonical model-init core constructor required')
        from assets import development_sampling_model_init_admission_v23 as admission
        permission = admission.require_model_init_capability(capability, stage='TARGET_QUERY_ONLY')
        require(type(self) is SourceBoundModelInitBackend
                and type(capability) is admission.ModelInitCapability and type(permission) is dict,
                'Exact canonical model-init core and registered permission required')
        require(capability not in _CORE_ATTEMPTS, 'One core construction per original initialization entry')
        _CORE_ATTEMPTS[capability] = True
        self.capability, self.permission, self.source_session = capability, permission, None
        self.forward_guard = self.forward_guard_receipt = self.platform_guard_receipt = None
        self.forward_guard_finish_attempts = 0
        self._forward_scope_monitor = None
        _CORES[self] = dict(capability=capability, permission=permission, initialize_attempted=False)

    def initialize(self, permission, bank, monitor, *, root=ROOT):
        """Called only by build_real_backend after real stage and live-owner gates."""
        from assets import development_sampling_model_init_admission_v23 as admission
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
        self._forward_scope_monitor = actual_monitor
        self.monitor = monitor; self.root = Path(root)
        from assets import development_sampling_inference_source_loader_v25 as source_loader
        self.source_session = source_loader.capture_sources(
            permission['material']['model_source_hashes'], root=root,
            check=lambda: monitor.check('inference_source_capture'))
        np = monitor.action('numpy_import', lambda: importlib.import_module('numpy'))
        self.device = None; self.closed = False; self.hook = None
        def validate_bank():
            for key, shape, dtype in (('mel', (4, 16, 34, 128), np.float32),
                ('hubert', (4, 16, 34, 1024), np.float32), ('speaker', (4, 16, 1), np.int32),
                ('aa_mean', (141,), np.float32), ('aa_std', (141,), np.float32)):
                monitor.guard.check('bank_array_validation:'+key)
                value = bank[key]
                require(type(value) is np.ndarray and value.shape == shape and value.dtype == dtype
                    and np.isfinite(value).all(), 'Current source-bound bank dimensions: ' + key)
                monitor.guard.check('bank_array_validation_returned:'+key)
            require(np.array_equal(bank['speaker'][:, 0, 0], np.arange(4, dtype=np.int32)), 'Four source speaker identities')
        monitor.action('validate_material_bank_arrays',validate_bank)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        from assets import development_sampling_native_gpu_target_v23 as target
        expected = permission['identity']
        require('torch' not in sys.modules, 'Fresh CUDA runtime before physical UUID selection')
        monitor.check('physical_target_query_before')
        chosen = monitor.action('physical_target_query', lambda: target.select_device(capability, actual_monitor))
        monitor.check('physical_target_query_returned')
        require(chosen['uuid'] == expected['gpu_uuid'] and chosen['name'] == expected['gpu_name'],
            'Current NVIDIA physical UUID/name differs from reviewed target')
        os.environ['CUDA_VISIBLE_DEVICES'] = chosen['uuid']; os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        monitor.check('physical_target_query_after')
        torch = _import_torch_with_platform_guard(self)
        self.torch = torch; self.device = monitor.action('cuda_device_construct',lambda:torch.device('cuda',0))
        available = monitor.action('cuda_availability',torch.cuda.is_available)
        count = monitor.action('cuda_device_count',torch.cuda.device_count)
        require(expected['device_index'] == 0 and available and count == 1,
            'Exactly one reviewed physical CUDA device')
        monitor.action('cuda_set_device',lambda:torch.cuda.set_device(self.device))
        name = monitor.action('cuda_device_name',lambda:torch.cuda.get_device_name(0))
        require(name == expected['gpu_name'], 'CUDA name joins reviewed NVIDIA device')
        monitor.action('deterministic_algorithms',lambda:torch.use_deterministic_algorithms(True))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True; torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        monitor.action('default_float32_dtype',lambda:torch.set_default_dtype(torch.float32))
        monitor.action('torch_thread_count',lambda:torch.set_num_threads(4))
        monitor.action('torch_grad_disabled',lambda:torch.set_grad_enabled(False))
        monitor.check('current_qpc_host_boot')
        host, boot = monitor.descriptor['host_id'], monitor.descriptor['boot_id']
        cudnn = monitor.action('cudnn_version',torch.backends.cudnn.version)
        deterministic = monitor.action('deterministic_flag_read',torch.are_deterministic_algorithms_enabled)
        grad_enabled = monitor.action('grad_flag_read',torch.is_grad_enabled)
        software = dict(python='.'.join(map(str, sys.version_info[:3])), torch=str(torch.__version__),
            cuda=str(torch.version.cuda), cudnn=str(cudnn), driver=chosen['driver'])
        flags = dict(deterministic_algorithms=deterministic,
            cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark,
            allow_tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
            training=False, grad_enabled=grad_enabled)
        require(host == expected['host_id'] and boot == expected['boot_id'],
            'Current original native host/boot differs from initialization entry')
        verified_permission = monitor.action('verify_current_target',
            lambda: admission.verify_current_target(capability, torch, chosen, software, flags))
        require(verified_permission is permission
            and admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY') is permission,
            'Target verification must retain the original registered permission object')
        expected = permission['identity']
        require(host == expected['host_id'] and boot == expected['boot_id']
            and same(software, expected['software']) and same(flags, expected['deterministic_flags']),
            'Current host/boot/software/deterministic flags differ from reviewed target')
        properties = monitor.action('cuda_device_properties',lambda:torch.cuda.get_device_properties(self.device))
        monitor.action('cuda_memory_fraction',lambda:torch.cuda.set_per_process_memory_fraction(
            min(1., CAPS['cuda_allocated_bytes']/properties.total_memory),self.device))
        psutil = monitor.action('process_module_import',lambda:importlib.import_module('psutil'))
        process = monitor.action('worker_process_observation',lambda:psutil.Process(os.getpid()))
        monitor.resource_reader = lambda: observe_cuda_resources(torch, self.device, int(process.memory_info().rss))
        monitor.check('cuda_target_verified')
        from assets import development_sampling_preconstruction_forward_guard_v1 as guards
        self.forward_guard = guards.ForwardGuard(torch.nn.Module, phase='source_import', blocked_functions=(
            (torch.compile, 'torch.compile'), (torch.jit.script, 'torch.jit.script'),
            (torch.jit.trace, 'torch.jit.trace'), (torch.jit.trace_module, 'torch.jit.trace_module')))
        monitor.action('forward_guard_enter', self.forward_guard.__enter__)
        UniDiffuser, FlowMatching = _guarded_action(self, 'inference_source_import', lambda:
            self.source_session.import_admitted(self.capability, forward_guard=self.forward_guard), phase='source_import')
        config = _guarded_action(self, 'config_material_read', lambda: json.loads(
            confined(permission['material']['config']['path'], root).read_text(encoding='utf8')))
        opt = SimpleNamespace(**config)
        opt.mode, opt.is_train, opt.device = 'test', False, self.device
        opt.resume, opt.reset_lr, opt.new_cache, opt.rebuild_motion_cache = False, False, False, False
        opt.fm_solver, opt.fm_sample_steps = 'rk4', 50
        opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength = 0, 0., 0.
        opt.visualize_unify_x0_step, opt.mean_pose_path, opt.batch_size = 0, None, 4
        self.opt = opt
        self.model = _guarded_action(self, 'encoder_construct', lambda: UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE), phase='model_construct')
        monitor.check('encoder_constructed')
        checkpoint = confined(permission['material']['checkpoint']['path'], root)
        state = _guarded_action(self, 'checkpoint_material_read', lambda: torch.load(str(checkpoint),
            map_location='cpu', mmap=True, weights_only=True))
        self.initialize_encoder_state(state); del state
        self.diffusion = _guarded_action(self, 'diffusion_construct',lambda:FlowMatching(opt))
        _guarded_action(self, 'axis_angle_material_stats',lambda:self.diffusion.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141))
        require(self.diffusion.solver == 'rk4' and self.diffusion.sample_steps == 50
            and self.diffusion.transition_blend == 0 and self.diffusion.rotation_speed_limit_deg == 0
            and self.diffusion.rotation_smoothing_strength == 0, 'Cold RK4/50/postprocessing settings')
        self.hook = _guarded_action(self, 'register_forward_pre_hook',lambda:self.model.register_forward_pre_hook(monitor.before_forward))
        for key in ('mel','hubert','speaker'):
            copied = _guarded_action(self, 'bank_copy:'+key,lambda key=key:bank[key][:,0].copy())
            tensor = _guarded_action(self, 'bank_tensor:'+key,lambda copied=copied:torch.from_numpy(copied))
            moved = _guarded_action(self, 'bank_cuda_transfer:'+key,lambda tensor=tensor:tensor.to(self.device))
            setattr(self,key,moved)
        _guarded_action(self, 'initialize_assert_readonly',self.assert_readonly)
        monitor.check('independent_backend_loaded'); _require_forward_guard(self)
        return self

    def initialize_encoder_state(self, state):
        monitor=self.monitor; torch=self.torch
        require(type(state) is dict and 'encoder' in state,'Current checkpoint encoder dictionary')
        hashed=_guarded_action(self, 'checkpoint_encoder_hash',lambda:frozen.nested_tensor_hash(state['encoder'],torch,
            check=lambda:monitor.tensor_hash_check('checkpoint_tensor_hash_entry')))
        require(hashed==frozen.ENCODER,'Current checkpoint complete encoder hash differs')
        _guarded_action(self, 'model_load_state_dict',lambda:self.model.load_state_dict(state['encoder'],strict=True))
        _guarded_action(self, 'model_requires_grad_disabled',lambda:self.model.requires_grad_(False))
        _guarded_action(self, 'model_eval',self.model.eval)
        _guarded_action(self, 'model_cuda_transfer',lambda:self.model.to(self.device))
        require(self.state_hash(observation_scope='loaded_model')==frozen.ENCODER,'Current loaded complete model hash differs')

    def state_hash(self, *, observation_scope):
        require(type(observation_scope) is str and observation_scope in ('loaded_model', 'terminal_model'),
                'Explicit exact model hash observation scope')
        self.monitor.check('state_hash_before')
        state = _guarded_action(self, 'model_state_dict_snapshot',self.model.state_dict,
            phase_scope=observation_scope)
        value = _guarded_action(self, 'model_state_tensor_hash',lambda:frozen.nested_tensor_hash(state,self.torch,
            check=lambda:self.monitor.tensor_hash_check('model_tensor_hash_entry')),
            phase_scope=observation_scope)
        self.monitor.check('state_hash_after'); return value

    def prepare(self, *args, **kwargs):
        return _deny_sampling()

    def seed(self, *args, **kwargs):
        return _deny_sampling()

    def sample(self, *args, **kwargs):
        return _deny_sampling()


def _handle_record(handle):
    require(type(handle) is ModelInitHandle and handle in _HANDLES,
            'Original registered model-init handle required')
    return _HANDLES[handle]


class ModelInitHandle:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is ModelInitHandle and key is _FACTORY, 'Canonical model-init factory only')
        return super().__new__(cls)

    def receipt(self):
        record = _handle_record(self)
        return dict(schema=SCHEMA, status=record['status'], fixture_only=False,
            initialization=copy.deepcopy(record['initialization']),
            source_session=copy.deepcopy(record['source_session']),
            monitor=record['monitor'].receipt(),
            cleanup=copy.deepcopy(record['cleanup']), close_attempts=record['close_attempts'],
            close_failure=copy.deepcopy(record['close_failure']),
            platform_probe_guard=copy.deepcopy(record['platform_guard']),
            preconstruction_forward_guard=copy.deepcopy(record['forward_guard_receipt']),
            guard_receipt_scopes=copy.deepcopy(GUARD_RECEIPT_SCOPES),
            native_entry_source_wired=True,
            candidate_only=True, current_native_worker_connected=False,
            actual_model_initialized=True, initialization_attempts=1,
            sampling_authorized=False, full_job_authority=False, reference_authority=False,
            scientific_journal_authority=False, scientific_completion=False,
            optimizer_updates=0, training_authorized=False,
            cuda_reclamation_verified=False, native_process_cleanup_verified=False,
            automatic_retries=0, lifetime_renewed=False)

    def close(self):
        record = _handle_record(self)
        require(record['close_attempts'] == 0, 'One original owned model cleanup attempt; no retry')
        record['close_attempts'] = 1
        backend, core, monitor = record['backend'], record['core'], record['monitor']
        failures = []
        result = None
        try:
            _safe_capture(failures, 'forward_guard_before_cleanup',
                          lambda: _require_forward_guard(core, phase='owned_cleanup'))
            _safe_capture(failures, 'cleanup_phase_before',
                          lambda: monitor.phase('backend_cleanup', stage='BEFORE'))
            result = _safe_capture(failures, 'owned_backend_close', backend.close)
            record['cleanup'] = copy.deepcopy(result)
        finally:
            _safe_capture(failures, 'cleanup_phase_after',
                          lambda: monitor.phase('backend_cleanup', stage='AFTER'))
            primary = failures[0][1] if failures else None
            _safe_capture(failures, 'forward_guard_finish',
                          lambda: _finish_forward_guard(core, error=primary))
            record['forward_guard_receipt'] = copy.deepcopy(core.forward_guard_receipt)
            if getattr(backend, 'cleanup_owner', None) is not None:
                _safe_capture(failures, 'owned_cleanup_receipt', lambda: record.update(
                    cleanup=copy.deepcopy(backend.cleanup_owner.receipt())))
            record['backend'] = record['core'] = None
        if failures:
            primary = failures[0][1]
            record['close_failure'] = _fact(primary)
            record['status'] = 'MODEL_INIT_OWNED_CLEANUP_FAILED'
            _attach_guard_receipts(core, primary, failures)
            _record_secondary_failures(monitor, primary, failures)
            raise primary
        record['status'] = 'MODEL_INIT_OWNED_CLEANUP_RETURNED'
        return result

    def prepare(self, *args, **kwargs):
        return _deny_sampling()

    def seed(self, *args, **kwargs):
        return _deny_sampling()

    def sample(self, *args, **kwargs):
        return _deny_sampling()

    def to_numpy(self, *args, **kwargs):
        return _deny_sampling()


def _initialization_facts(core, monitor):
    _require_forward_guard(core, phase='readonly_terminal')
    monitor.phase('model_terminal_state_hash', stage='BEFORE')
    encoder_sha256 = core.state_hash(observation_scope='terminal_model')
    monitor.phase('model_terminal_state_hash', stage='AFTER')
    require(encoder_sha256 == frozen.ENCODER, 'Actual loaded encoder hash remains the original E9 encoder')
    _guarded_action(core, 'terminal_assert_readonly', core.assert_readonly)
    def parameter_facts():
        parameters = list(core.model.parameters())
        require(parameters and all(parameter.requires_grad is False and parameter.grad is None for parameter in parameters),
                'Actual model parameters remain readonly without gradients')
        require(all(module.training is False for module in core.model.modules()), 'Actual model modules remain eval')
        return dict(parameter_tensors=len(parameters), parameter_elements=sum(parameter.numel() for parameter in parameters),
            parameter_dtypes=sorted({str(parameter.dtype) for parameter in parameters}),
            parameter_devices=sorted({str(parameter.device) for parameter in parameters}),
            all_parameters_requires_grad_false=True, all_parameter_grad_none=True, all_modules_eval=True)
    parameters = _guarded_action(core, 'terminal_parameter_metadata', parameter_facts)
    def tensor_facts():
        return {key:dict(shape=list(getattr(core,key).shape), dtype=str(getattr(core,key).dtype),
                         device=str(getattr(core,key).device)) for key in ('mel','hubert','speaker')}
    tensors = _guarded_action(core, 'terminal_bank_tensor_metadata', tensor_facts)
    return dict(encoder_state_hash_observed=encoder_sha256, encoder_state_hash_expected=frozen.ENCODER,
        encoder_state_hash_current_verified=True, parameters=parameters, bank_tensors=tensors,
        solver=core.diffusion.solver, sample_steps=core.diffusion.sample_steps,
        transition_blend=core.diffusion.transition_blend,
        rotation_speed_limit_deg=core.diffusion.rotation_speed_limit_deg,
        rotation_smoothing_strength=core.diffusion.rotation_smoothing_strength,
        torch_grad_enabled=_guarded_action(core, 'terminal_grad_state',core.torch.is_grad_enabled),
        checkpoint_loader=dict(map_location='cpu', mmap=True, weights_only=True),
        original_model_hook_registered=monitor.hook_model is core.model and monitor.hook_handle is core.hook,
        material_before_current_verified=True, material_after_current_verified=True)


def build_model_init_backend(capability, bank, monitor, *, root=ROOT):
    from assets import development_sampling_model_init_admission_v23 as admission
    permission = admission.require_model_init_capability(capability, stage='TARGET_QUERY_ONLY')
    require(type(capability) is admission.ModelInitCapability and type(permission) is dict,
            'Original canonical target-query-only capability required')
    monitor = _registered_monitor(monitor, capability)
    require(Path(root).absolute() == ROOT, 'Actual model initialization requires the canonical workspace root')
    core = SourceBoundModelInitBackend(capability)
    backend = object.__new__(owned._FullTorchBackend)
    try:
        monitor.phase('model_material_read', stage='BEFORE')
        native = admission.native_entry(capability)
        monitor.action('verify_original_model_material_raw', lambda: frozen.verify_model_material(
            permission['material'], root=ROOT,
            check=lambda: native.budget_check('model_init_material:before')))
        monitor.phase('model_material_read', stage='AFTER')
        monitor.phase('backend_initialized', stage='BEFORE')
        backend.__init__(core, permission, bank, monitor, root=ROOT)
        require(admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY') is permission,
                'Initialized model retains the original model-init-only permission')
        _guarded_action(core, 'terminal_model_material_recheck',
                        lambda: admission.recheck_model_material(capability))
        initialization = _initialization_facts(core, monitor)
        monitor.check('model_init_terminal_original_owner')
        monitor.phase('backend_initialized', stage='AFTER')
        active_guard = _require_forward_guard(core, phase='handle_retained')
        handle = ModelInitHandle(_FACTORY)
        _HANDLES[handle] = dict(backend=backend, core=core, monitor=monitor, initialization=initialization,
            source_session=core.source_session.receipt(), cleanup=None, close_attempts=0,
            platform_guard=copy.deepcopy(core.platform_guard_receipt),
            forward_guard_receipt=copy.deepcopy(active_guard),
            close_failure=None, status='ACTUAL_MODEL_INITIALIZED_ZERO_FORWARD')
        return handle
    except BaseException as failure:
        failures = []
        try:
            if core.forward_guard is not None and core.forward_guard._active:
                _safe_capture(failures, 'forward_guard_failure_cleanup',
                    lambda: _require_forward_guard(core, phase='failed_cleanup', allow_denied=True))
            _safe_capture(failures, 'cleanup_phase_before',
                          lambda: monitor.phase('backend_cleanup', stage='BEFORE'))
            _safe_capture(failures, 'owned_failed_initialization',
                          lambda: owned._cleanup_failed_initialization(backend, core, monitor, bank, failure))
        finally:
            _safe_capture(failures, 'cleanup_phase_after',
                          lambda: monitor.phase('backend_cleanup', stage='AFTER'))
            _safe_capture(failures, 'forward_guard_finish',
                          lambda: _finish_forward_guard(core, error=failure))
            _attach_guard_receipts(core, failure, failures)
            _record_secondary_failures(monitor, failure, failures)
        raise


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', model_calls=0,
        candidate_only=True, current_native_worker_connected=False, real_issuer_connected=False,
        native_entry_source_wired=True, actual_native_entry_pending=True,
        guard_receipt_scopes=copy.deepcopy(GUARD_RECEIPT_SCOPES),
        native_calls=0, default_torch_import=False, default_numpy_import=False,
        actual_model_initialized=False, sampling_authorized=False, full_job_authority=False,
        reference_authority=False, scientific_journal_authority=False, scientific_completion=False,
        optimizer_updates=0, training_authorized=False, output_written=False,
        canonical_factory='build_model_init_backend', inherited_encoder_initialization=False,
        one_original_initialization=True, owned_cleanup_implemented=True)


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv) not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
