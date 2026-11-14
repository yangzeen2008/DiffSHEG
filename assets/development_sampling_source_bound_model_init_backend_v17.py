"""Actual source-bound E9 initialization and one owned cleanup, with zero forward.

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
_FACTORY = object()
_CORES = weakref.WeakKeyDictionary()
_CORE_ATTEMPTS = weakref.WeakKeyDictionary()
_HANDLES = weakref.WeakKeyDictionary()


def _registered_monitor(monitor, capability, *, core=None):
    from assets import development_sampling_actual_model_monitor_v17 as monitors
    if type(monitor) is owned._InitializationMonitor:
        require(core is not None and monitor.core is core, 'Original owned initialization monitor proxy')
        monitor = monitor.monitor
    actual = monitors.require_model_init_monitor(monitor, capability)
    require(type(actual) is monitors.ActualModelMonitor and actual is monitor,
            'Original canonical model-init Monitor bound to the same entry')
    return actual


def _fact(error):
    return dict(type=type(error).__name__, message=str(error)[:2048])


def _deny_sampling():
    raise ValueError('Model-init-only scope has zero forward, sampling or export authority')


class SourceBoundModelInitBackend(frozen.TorchColdBackend):
    def __init__(self, capability):
        require(type(self) is SourceBoundModelInitBackend, 'Exact canonical model-init core constructor required')
        from assets import development_sampling_model_init_admission_v17 as admission
        permission = admission.require_model_init_capability(capability, stage='TARGET_QUERY_ONLY')
        require(type(self) is SourceBoundModelInitBackend
                and type(capability) is admission.ModelInitCapability and type(permission) is dict,
                'Exact canonical model-init core and registered permission required')
        require(capability not in _CORE_ATTEMPTS, 'One core construction per original initialization entry')
        _CORE_ATTEMPTS[capability] = True
        self.capability, self.permission, self.source_session = capability, permission, None
        _CORES[self] = dict(capability=capability, permission=permission, initialize_attempted=False)

    def initialize(self, permission, bank, monitor, *, root=ROOT):
        """Called only by build_real_backend after real stage and live-owner gates."""
        from assets import development_sampling_model_init_admission_v17 as admission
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
        self.monitor = monitor; self.root = Path(root)
        from assets import development_sampling_inference_source_loader_v18 as source_loader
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
        from assets import development_sampling_native_gpu_target_v17 as target
        expected = permission['identity']
        require('torch' not in sys.modules, 'Fresh CUDA runtime before physical UUID selection')
        monitor.check('physical_target_query_before')
        chosen = monitor.action('physical_target_query', lambda: target.select_device(capability, actual_monitor))
        monitor.check('physical_target_query_returned')
        require(chosen['uuid'] == expected['gpu_uuid'] and chosen['name'] == expected['gpu_name'],
            'Current NVIDIA physical UUID/name differs from reviewed target')
        os.environ['CUDA_VISIBLE_DEVICES'] = chosen['uuid']; os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        monitor.check('physical_target_query_after')
        torch = monitor.action('torch_import', lambda: importlib.import_module('torch'))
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
        UniDiffuser, FlowMatching = monitor.action('inference_source_import', lambda: self.source_session.import_admitted(self.capability))
        config = monitor.action('config_material_read', lambda: json.loads(
            confined(permission['material']['config']['path'], root).read_text(encoding='utf8')))
        opt = SimpleNamespace(**config)
        opt.mode, opt.is_train, opt.device = 'test', False, self.device
        opt.resume, opt.reset_lr, opt.new_cache, opt.rebuild_motion_cache = False, False, False, False
        opt.fm_solver, opt.fm_sample_steps = 'rk4', 50
        opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength = 0, 0., 0.
        opt.visualize_unify_x0_step, opt.mean_pose_path, opt.batch_size = 0, None, 4
        self.opt = opt
        self.model = monitor.action('encoder_construct', lambda: UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE))
        monitor.check('encoder_constructed')
        checkpoint = confined(permission['material']['checkpoint']['path'], root)
        state = monitor.action('checkpoint_material_read', lambda: torch.load(str(checkpoint),
            map_location='cpu', mmap=True, weights_only=True))
        self.initialize_encoder_state(state); del state
        self.diffusion = monitor.action('diffusion_construct',lambda:FlowMatching(opt))
        monitor.action('axis_angle_material_stats',lambda:self.diffusion.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141))
        require(self.diffusion.solver == 'rk4' and self.diffusion.sample_steps == 50
            and self.diffusion.transition_blend == 0 and self.diffusion.rotation_speed_limit_deg == 0
            and self.diffusion.rotation_smoothing_strength == 0, 'Cold RK4/50/postprocessing settings')
        self.hook = monitor.action('register_forward_pre_hook',lambda:self.model.register_forward_pre_hook(monitor.before_forward))
        for key in ('mel','hubert','speaker'):
            copied = monitor.action('bank_copy:'+key,lambda key=key:bank[key][:,0].copy())
            tensor = monitor.action('bank_tensor:'+key,lambda copied=copied:torch.from_numpy(copied))
            moved = monitor.action('bank_cuda_transfer:'+key,lambda tensor=tensor:tensor.to(self.device))
            setattr(self,key,moved)
        monitor.action('initialize_assert_readonly',self.assert_readonly); monitor.check('independent_backend_loaded')
        return self

    def initialize_encoder_state(self, state):
        monitor=self.monitor; torch=self.torch
        require(type(state) is dict and 'encoder' in state,'Current checkpoint encoder dictionary')
        hashed=monitor.action('checkpoint_encoder_hash',lambda:frozen.nested_tensor_hash(state['encoder'],torch,
            check=lambda:monitor.tensor_hash_check('checkpoint_tensor_hash_entry')))
        require(hashed==frozen.ENCODER,'Current checkpoint complete encoder hash differs')
        monitor.action('model_load_state_dict',lambda:self.model.load_state_dict(state['encoder'],strict=True))
        monitor.action('model_requires_grad_disabled',lambda:self.model.requires_grad_(False))
        monitor.action('model_eval',self.model.eval)
        monitor.action('model_cuda_transfer',lambda:self.model.to(self.device))
        require(self.state_hash(observation_scope='loaded_model')==frozen.ENCODER,'Current loaded complete model hash differs')

    def state_hash(self, *, observation_scope):
        require(type(observation_scope) is str and observation_scope in ('loaded_model', 'terminal_model'),
                'Explicit exact model hash observation scope')
        self.monitor.check('state_hash_before')
        state = self.monitor.action('model_state_dict_snapshot',self.model.state_dict,
            phase_scope=observation_scope)
        value = self.monitor.action('model_state_tensor_hash',lambda:frozen.nested_tensor_hash(state,self.torch,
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
        backend = record['backend']
        record['monitor'].phase('backend_cleanup', stage='BEFORE')
        try:
            result = backend.close()
            record['cleanup'] = copy.deepcopy(result)
            record['status'] = 'MODEL_INIT_OWNED_CLEANUP_RETURNED'
            return result
        except BaseException as error:
            record['close_failure'] = _fact(error)
            record['status'] = 'MODEL_INIT_OWNED_CLEANUP_FAILED'
            raise
        finally:
            record['monitor'].phase('backend_cleanup', stage='AFTER')
            if getattr(backend, 'cleanup_owner', None) is not None:
                record['cleanup'] = copy.deepcopy(backend.cleanup_owner.receipt())
            record['backend'] = None

    def prepare(self, *args, **kwargs):
        return _deny_sampling()

    def seed(self, *args, **kwargs):
        return _deny_sampling()

    def sample(self, *args, **kwargs):
        return _deny_sampling()

    def to_numpy(self, *args, **kwargs):
        return _deny_sampling()


def _initialization_facts(core, monitor):
    monitor.phase('model_terminal_state_hash', stage='BEFORE')
    encoder_sha256 = core.state_hash(observation_scope='terminal_model')
    monitor.phase('model_terminal_state_hash', stage='AFTER')
    require(encoder_sha256 == frozen.ENCODER, 'Actual loaded encoder hash remains the original E9 encoder')
    monitor.action('terminal_assert_readonly', core.assert_readonly)
    def parameter_facts():
        parameters = list(core.model.parameters())
        require(parameters and all(parameter.requires_grad is False and parameter.grad is None for parameter in parameters),
                'Actual model parameters remain readonly without gradients')
        require(all(module.training is False for module in core.model.modules()), 'Actual model modules remain eval')
        return dict(parameter_tensors=len(parameters), parameter_elements=sum(parameter.numel() for parameter in parameters),
            parameter_dtypes=sorted({str(parameter.dtype) for parameter in parameters}),
            parameter_devices=sorted({str(parameter.device) for parameter in parameters}),
            all_parameters_requires_grad_false=True, all_parameter_grad_none=True, all_modules_eval=True)
    parameters = monitor.action('terminal_parameter_metadata', parameter_facts)
    def tensor_facts():
        return {key:dict(shape=list(getattr(core,key).shape), dtype=str(getattr(core,key).dtype),
                         device=str(getattr(core,key).device)) for key in ('mel','hubert','speaker')}
    tensors = monitor.action('terminal_bank_tensor_metadata', tensor_facts)
    return dict(encoder_state_hash_observed=encoder_sha256, encoder_state_hash_expected=frozen.ENCODER,
        encoder_state_hash_current_verified=True, parameters=parameters, bank_tensors=tensors,
        solver=core.diffusion.solver, sample_steps=core.diffusion.sample_steps,
        transition_blend=core.diffusion.transition_blend,
        rotation_speed_limit_deg=core.diffusion.rotation_speed_limit_deg,
        rotation_smoothing_strength=core.diffusion.rotation_smoothing_strength,
        torch_grad_enabled=monitor.action('terminal_grad_state',core.torch.is_grad_enabled),
        checkpoint_loader=dict(map_location='cpu', mmap=True, weights_only=True),
        original_model_hook_registered=monitor.hook_model is core.model and monitor.hook_handle is core.hook,
        material_before_current_verified=True, material_after_current_verified=True)


def build_model_init_backend(capability, bank, monitor, *, root=ROOT):
    from assets import development_sampling_model_init_admission_v17 as admission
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
            check=lambda: native.check('model_init_material:before')))
        monitor.phase('model_material_read', stage='AFTER')
        monitor.phase('backend_initialized', stage='BEFORE')
        backend.__init__(core, permission, bank, monitor, root=ROOT)
        require(admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY') is permission,
                'Initialized model retains the original model-init-only permission')
        admission.recheck_model_material(capability)
        initialization = _initialization_facts(core, monitor)
        monitor.check('model_init_terminal_original_owner')
        monitor.phase('backend_initialized', stage='AFTER')
        handle = ModelInitHandle(_FACTORY)
        _HANDLES[handle] = dict(backend=backend, monitor=monitor, initialization=initialization,
            source_session=core.source_session.receipt(), cleanup=None, close_attempts=0,
            close_failure=None, status='ACTUAL_MODEL_INITIALIZED_ZERO_FORWARD')
        return handle
    except BaseException as failure:
        monitor.phase('backend_cleanup', stage='BEFORE')
        try:
            owned._cleanup_failed_initialization(backend, core, monitor, bank, failure)
        except BaseException as secondary:
            failure.model_init_cleanup_secondary = _fact(secondary)
            try:
                monitor.failure_facts(secondary)
            except BaseException as remember_failure:
                failure.model_init_cleanup_recording_secondary = _fact(remember_failure)
        finally:
            monitor.phase('backend_cleanup', stage='AFTER')
        raise


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', model_calls=0,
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
