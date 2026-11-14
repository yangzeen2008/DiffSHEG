"""Cold initializer using captured inference source bytes; no new issuer.

Only the front gate, raw-source capture and inference import call differ from
frozen source_cost_v7.TorchColdBackend.initialize. All remaining backend methods
are inherited. Future require_job_capability must idempotently validate an
already admitted live token and return its original permission object; these
checks do not consume another entry or renew an owner lifetime.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from assets import probe_development_sampling_source_cost_v7 as frozen

ROOT = frozen.ROOT
CAPS = frozen.CAPS
require = frozen.require
same = frozen.same
confined = frozen.confined
observe_cuda_resources = frozen.observe_cuda_resources
SCHEMA = 'development_sampling_source_bound_cold_backend_v1'


class SourceBoundColdBackend(frozen.TorchColdBackend):
    def __init__(self, capability):
        from assets import development_sampling_job_admission_v3 as admission
        permission = admission.require_job_capability(capability)
        require(type(capability) is admission.JobAdmissionCapability
                and type(permission) is dict,
                'Concrete registered full Job capability required before construction')
        self.capability = capability
        self.permission = permission
        self.source_session = None

    def initialize(self, permission, bank, monitor, *, root=ROOT):
        """Called only by build_real_backend after real stage and live-owner gates."""
        from assets import development_sampling_job_admission_v3 as admission
        capability = getattr(self, 'capability', None)
        verified_permission = admission.require_job_capability(capability)
        require(type(capability) is admission.JobAdmissionCapability
                and type(verified_permission) is dict,
                'Concrete registered full Job capability required before initialization')
        require(verified_permission is getattr(self, 'permission', None)
                and permission is verified_permission,
                'Initializer must retain the original registered permission object')
        require(Path(root).absolute() == ROOT,
                'Actual initializer requires the canonical current workspace root')
        self.monitor = monitor; self.root = Path(root)
        from assets import development_sampling_inference_source_loader_v1 as source_loader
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
        from assets import probe_development_sampling_target_v7 as target
        expected = permission['identity']
        require('torch' not in sys.modules, 'Fresh CUDA runtime before physical UUID selection')
        import subprocess
        monitor.check('physical_target_query_before')
        query = subprocess.run(['nvidia-smi', '-i', expected['gpu_uuid'],
            '--query-gpu=index,uuid,name,driver_version', '--format=csv,noheader,nounits'],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=max(.001, min(10., monitor.remaining_seconds('nvidia_timeout_request'))), shell=False)
        monitor.check('physical_target_query_returned')
        require(len(query.stderr.encode('utf8')) <= 16384, 'Bounded NVIDIA query stderr')
        first = query.stdout.split(',')[0].strip()
        require(re.fullmatch(r'\d{1,2}', first) is not None, 'Physical NVIDIA index')
        chosen = target.parse_nvidia_rows(query.stdout, int(first))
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

    def source_session_receipt(self):
        session = getattr(self, 'source_session', None)
        return dict(schema=SCHEMA,
            status='SOURCE_BINDING_CANDIDATE_ONLY_REAL_ISSUER_PENDING',
            source_session=None if session is None else session.receipt(),
            raw_source_capture_is_authority=False, execution_ready=False,
            actual_authority=False, gpu_capability_issued=False,
            real_reference_admitted=False, scientific_completion=False,
            execution_counters_observed=False,
            lifetime_renewed=False, new_entry_consumed=False)


def describe():
    return dict(schema=SCHEMA,
        status='EXACT_SOURCE_INITIALIZER_PREPARED_REAL_ISSUER_PENDING',
        execution_ready=False, actual_authority=False,
        gpu_capability_issued=False, real_reference_admitted=False,
        real_execution_connected=False, model_calls=0, optimizer_updates=0,
        scientific_completion=False, default_numpy_import=False,
        default_torch_import=False, raw_source_capture_is_authority=False,
        source_package_initializers_executed=False,
        frozen_backend_methods_inherited=True, new_entry_consumed=False,
        lifetime_renewed=False,
        future_capability_validation_contract='IDEMPOTENT_LIVE_TOKEN_CHECK_RETURNS_ORIGINAL_PERMISSION_AFTER_ENTRY_CONSUMPTION')


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv) not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
