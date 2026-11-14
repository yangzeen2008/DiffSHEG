"""E167 read-only RK4/50-versus-25 closed-loop comparison.

The default command validates an immutable protocol without importing Torch or
writing output. Production sampling is admitted only by a separately frozen
target preflight. The NumPy scheduler is also used by injected CPU fixtures;
fixture success is never GPU, checkpoint, replay or quality evidence.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from types import SimpleNamespace
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (144123, 244123)
STEPS = (50, 25)
SHAPE = (2, 34, 192)
OUTPUT_SHAPE = (2, 2, 16, 34, 192)
CAPS = dict(wall_seconds=900, field_calls=30000,
            cuda_allocated_bytes=2 << 30, host_rss_bytes=8 << 30,
            raw_export_bytes=32 << 20)
EXPECTED_CALLS = 29100
CASE_ID = 'e167_readonly_sampling'
COMPLETE_STATUS = 'COMPLETE_READONLY_SAMPLING_REQUIRES_SCIENTIFIC_REVIEW'


class IncompleteRun(RuntimeError):
    """Stop once, preserving partial data; never change budget or retry."""


def array_hash(array):
    array = np.asarray(array)
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order='C')).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def write_new_json(path, value):
    """Exclusive writes prevent accidental resume or evidence replacement."""
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def replace_telemetry(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        write_new_json(temporary, value)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def contract_module():
    # Import only the lightweight contract; no production runtime on default.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / 'assets') not in sys.path:
        sys.path.insert(0, str(ROOT / 'assets'))
    return importlib.import_module('e9_solver_comparison_contract')


def require_execution_ready(protocol):
    """This gate deliberately precedes all Torch imports and output writes."""
    if protocol.get('execution_ready') is not True:
        raise IncompleteRun('Execution is not ready: frozen target preflight is required')
    preflight = protocol.get('target_preflight')
    if not isinstance(preflight, dict) or preflight.get('status') != 'FROZEN_TARGET_PREFLIGHT_READY':
        raise IncompleteRun('Missing frozen target preflight')
    if preflight.get('readonly_inference_authorized') is not True:
        raise IncompleteRun('Frozen read-only inference authorization is absent')
    return preflight


def confined_output(protocol, output, *, root=ROOT):
    """Only the fresh runtime child of the frozen E167 directory is admitted."""
    root = Path(root).resolve()
    expected = root / protocol['output_dir'] / 'runtime'
    requested = Path(output).absolute()
    if not expected.is_relative_to(root) or requested != expected.absolute():
        raise IncompleteRun('Output must be the frozen E167 runtime child directory')
    current = expected
    while current != root:
        if current.is_symlink():
            raise IncompleteRun('Output ancestors cannot be symbolic links')
        current = current.parent
    if expected.resolve() != expected.absolute():
        raise IncompleteRun('Resolved output leaves the frozen directory')
    return expected


def verify_target_stop_proof(protocol, *, root=ROOT):
    """Require observed owned-process wall and RSS stops on the frozen target.

    This is a future preflight content contract. No such proof is fabricated by
    preparation or fixtures. Allocator telemetry is still cooperative CUDA
    enforcement, and these receipts do not prove a physical VRAM hard limit.
    """
    preflight = require_execution_ready(protocol)
    binding = preflight['owned_process_stop_proof']
    contract = contract_module()
    path = contract.relative_path(binding['path'], root)
    if file_hash(path) != binding['sha256'] or path.stat().st_size != binding['bytes']:
        raise IncompleteRun('Owned-process stop proof identity changed')
    proof = json.loads(path.read_text(encoding='utf-8'))
    if (proof.get('status') != 'OWNED_PROCESS_STOP_VERIFIED'
            or proof.get('environment') != preflight['environment']
            or proof.get('device_identity') != preflight['device_identity']
            or proof.get('supervisor_source_sha256') != protocol['source_hashes']['utils/rollout_process_supervisor.py']):
        raise IncompleteRun('Stop proof target/environment/supervisor identity differs')
    receipts = proof.get('receipts')
    if not isinstance(receipts, list) or len(receipts) != 2:
        raise IncompleteRun('Both independently observed wall and host-RSS stop receipts are required')
    observed = set()
    for member in receipts:
        if not isinstance(member, dict) or set(member) != {'kind', 'path', 'sha256', 'bytes'}:
            raise IncompleteRun('Stop receipt binding schema differs')
        path = contract.relative_path(member['path'], root)
        if file_hash(path) != member['sha256'] or path.stat().st_size != member['bytes']:
            raise IncompleteRun('Stop receipt file identity changed')
        receipt = json.loads(path.read_text(encoding='utf-8'))
        reason = {'wall': 'AGGREGATE_WALL_DEADLINE', 'host_rss': 'PROCESS_TREE_RSS_CAP'}.get(member['kind'])
        if (reason is None or member['kind'] in observed
                or receipt.get('schema_version') != 1 or receipt.get('status') != 'STOP_INCOMPLETE'
                or receipt.get('stop_reason') != reason or receipt.get('completed') is not False
                or receipt.get('cleanup_verified') is not True or receipt.get('remaining_running_pids') != []
                or receipt.get('cleanup_errors') != [] or receipt.get('automatic_retries') != 0
                or receipt.get('budget_extension') is not False or receipt.get('training_authorized') is not False
                or receipt.get('optimizer_updates') != 0 or not isinstance(receipt.get('nonce'), str)
                or not receipt['nonce'] or type(receipt.get('pid')) is not int or receipt['pid'] <= 0
                or not isinstance(receipt.get('resource_enforcement_scope'), dict)):
            raise IncompleteRun('Owned-process stop was not independently observed and cleaned')
        observed.add(member['kind'])
    return proof


def current_rss_bytes():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        class Memory(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        data = Memory(); data.cb = ctypes.sizeof(data)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(data.WorkingSetSize)
    if sys.platform.startswith('linux'):
        return int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    raise IncompleteRun('No admitted RSS observer on this platform')


class BudgetMonitor:
    """Per-forward cooperative checks plus parent-owned independent supervision."""
    def __init__(self, clock=time.monotonic, *, started=None, caps=None,
                 resource_reader=None, heartbeat=None, stop_reader=None):
        self.clock = clock
        self.started = clock() if started is None else started
        self.caps = dict(CAPS if caps is None else caps)
        self.resource_reader = resource_reader or (lambda: dict(
            cuda_allocated_bytes=0, cuda_reserved_bytes=0, host_rss_bytes=current_rss_bytes()))
        self.heartbeat = heartbeat
        self.stop_reader = stop_reader
        self.field_calls = 0
        self.peak_cuda_allocated_bytes = 0
        self.peak_cuda_reserved_bytes = 0
        self.peak_host_rss_bytes = 0
        self.raw_export_bytes = 0
        self.stage = 'loading'

    def check(self, stage=None):
        if stage is not None:
            self.stage = stage
        now = self.clock()
        if now - self.started >= self.caps['wall_seconds']:
            raise IncompleteRun('Inclusive wall budget exhausted')
        if self.stop_reader is not None and self.stop_reader():
            raise IncompleteRun('Owned supervisor requested stop')
        resources = self.resource_reader()
        for name in ('cuda_allocated_bytes', 'cuda_reserved_bytes', 'host_rss_bytes'):
            value = resources.get(name)
            if type(value) is not int or value < 0:
                raise IncompleteRun('Invalid resource telemetry: ' + name)
            peak = 'peak_' + name
            setattr(self, peak, max(getattr(self, peak), value))
        if resources['cuda_reserved_bytes'] < resources['cuda_allocated_bytes']:
            raise IncompleteRun('CUDA reserved bytes below allocated bytes')
        for name in ('cuda_allocated_bytes', 'host_rss_bytes'):
            if resources[name] > self.caps[name]:
                raise IncompleteRun('Resource budget exhausted: ' + name)
        if self.field_calls > self.caps['field_calls']:
            raise IncompleteRun('Field-call budget exhausted')
        if self.raw_export_bytes > self.caps['raw_export_bytes']:
            raise IncompleteRun('Raw export budget exhausted')
        if self.heartbeat is not None:
            self.heartbeat(self.stage, resources, now)

    def before_forward(self, *unused):
        self.check('sampling')
        # Refuse the next call rather than execute a 30001st field evaluation.
        if self.field_calls >= self.caps['field_calls']:
            raise IncompleteRun('Field-call budget exhausted before next evaluation')
        self.field_calls += 1

    def reserve_export(self, byte_count):
        if type(byte_count) is not int or byte_count < 0:
            raise IncompleteRun('Invalid raw export size')
        self.raw_export_bytes += byte_count
        self.check('export')

    def receipt(self):
        return dict(actual_field_calls=self.field_calls, raw_export_bytes=self.raw_export_bytes,
                    peak_cuda_allocated_bytes=self.peak_cuda_allocated_bytes,
                    peak_cuda_reserved_bytes=self.peak_cuda_reserved_bytes,
                    peak_host_rss_bytes=self.peak_host_rss_bytes,
                    inclusive_elapsed_seconds=self.clock() - self.started)


def same_float32_bytes(first, second):
    first, second = np.asarray(first), np.asarray(second)
    return (first.dtype == second.dtype == np.float32 and first.shape == second.shape
            and first.tobytes(order='C') == second.tobytes(order='C'))


def run_comparison(bank, backend, monitor, *, clock=time.monotonic, progress=None):
    """Run fixed chains using an injected sampler backend.

    backend.prepare(window_index, prefix), seed(integer), synchronize(),
    sample(steps, prepared), to_numpy(prediction), state_hash(), assert_readonly()
    are the runtime interface. Production forward hooks increment monitor;
    fixtures implement that hook independently. No target enters this interface.
    progress receives partial timing/output state after each completed window.
    """
    archived = np.asarray(bank['archived_e9'])
    if archived.shape != OUTPUT_SHAPE or archived.dtype != np.float32 or not np.isfinite(archived).all():
        raise IncompleteRun('Archived E9 output schema mismatch')
    outputs = {f'step_{steps}': np.full(OUTPUT_SHAPE, np.nan, dtype=np.float32) for steps in STEPS}
    completed = {f'step_{steps}': np.zeros((2, 16), dtype=bool) for steps in STEPS}
    timing = dict(status='WORKER_TIMING_DESCRIPTIVE_ONLY', repetitions=[], warmups=[],
                  timing_scope='synchronized sampler using cached mel/HuBERT; excludes condition preparation and D2H; includes observer overhead',
                  timing_scope_id='sampling_precomputed_features', replay_accepted=False,
                  model_updates=0, actual_field_calls=0)
    state_before = backend.state_hash()

    def sample_window(steps, seed, wi, prefix):
        monitor.check('condition_prepare')
        prepared = backend.prepare(wi, None if prefix is None else prefix.copy())
        backend.seed(seed)
        backend.synchronize()
        start = clock()
        before = monitor.field_calls
        pred = backend.sample(steps, prepared)
        backend.synchronize()
        seconds = clock() - start
        calls = monitor.field_calls - before
        monitor.check('sample_complete')
        if calls != 4 * steps:
            raise IncompleteRun('Observed field calls differ from RK4 contract')
        if not math.isfinite(seconds) or seconds <= 0:
            raise IncompleteRun('Invalid synchronized sampler duration')
        array = np.asarray(backend.to_numpy(pred))
        if array.shape != SHAPE or array.dtype != np.float32 or not np.isfinite(array).all():
            raise IncompleteRun('Sampler output is not finite float32[2,34,192]')
        if prefix is not None and not same_float32_bytes(array[:, :20], prefix):
            raise IncompleteRun('Own-history prefix was not preserved bitwise')
        return array.copy(), seconds, calls

    def warmup(steps):
        _, seconds, calls = sample_window(steps, SEEDS[0], 0, None)
        timing['warmups'].append(dict(steps=steps, seed=SEEDS[0], window_index=0,
                                      field_calls=calls, sampling_seconds=seconds))

    def chains(steps, repetition):
        for si, seed in enumerate(SEEDS):
            previous = None
            rows, durations, counts = [], [], []
            for wi in range(16):
                prefix = None if previous is None else previous[:, 10:30]
                previous, seconds, calls = sample_window(steps, seed + wi, wi, prefix)
                rows.append(previous); durations.append(seconds); counts.append(calls)
                if repetition == 0:
                    outputs[f'step_{steps}'][si, :, wi] = previous
                    completed[f'step_{steps}'][si, wi] = True
                timing['actual_field_calls'] = monitor.field_calls
                if progress is not None:
                    progress(outputs, completed, timing)
            chain = np.stack(rows, axis=1)
            if repetition and not same_float32_bytes(chain, outputs[f'step_{steps}'][si]):
                raise IncompleteRun('Repeated same-seed chain changed bytes')
            timing['repetitions'].append(dict(steps=steps, seed=seed, repetition=repetition,
                window_seconds=durations, window_field_calls=counts,
                sampling_seconds=float(sum(durations)), first_window_seconds=durations[0],
                later_windows_seconds=float(sum(durations[1:])), normalized_sha256=array_hash(chain)))

    warmup(50)
    chains(50, 0)
    # Both seed/clip/full-window chains must replay before any RK4/25 call,
    # including its warmup. Replay uses existing repetition0 calls only.
    if not same_float32_bytes(outputs['step_50'], archived):
        raise IncompleteRun('RK4/50 archive replay differs; RK4/25 was not started')
    timing['replay_accepted'] = True
    warmup(25)
    chains(25, 0)
    for repetition, order in ((1, (25, 50)), (2, (50, 25))):
        for steps in order:
            chains(steps, repetition)
    backend.assert_readonly()
    state_after = backend.state_hash()
    if state_before != state_after:
        raise IncompleteRun('Model parameters or buffers changed')
    if monitor.field_calls != EXPECTED_CALLS:
        raise IncompleteRun('Final actual field-call count differs from 29100')
    if not all(value.all() for value in completed.values()):
        raise IncompleteRun('Incomplete first-repetition output bank')
    timing.update(actual_field_calls=monitor.field_calls, model_hash_before=state_before,
                  model_hash_after=state_after, state_unchanged=True)
    monitor.check('sampling_finished')
    return dict(normalized_outputs=outputs, timing=timing, completed=completed,
                model_hash_before=state_before, model_hash_after=state_after)


def commit_windows(array):
    """Join actual unique generated frames; discard all lookahead frames."""
    array = np.asarray(array)
    if array.shape != OUTPUT_SHAPE:
        raise ValueError('Expected complete normalized output shape')
    pieces = [array[:, :, 0, :30]]
    pieces.extend(array[:, :, wi, 20:30] for wi in range(1, 16))
    joined = np.concatenate(pieces, axis=2)
    if joined.shape != (2, 2, 180, 192):
        raise ValueError('Unique commit support differs')
    return joined


def nested_tensor_hash(value, torch):
    """Byte-identical historical encoder hash convention; no training imports."""
    result = hashlib.sha256()
    def visit(item):
        if isinstance(item, torch.Tensor):
            result.update(str((str(item.dtype), tuple(item.shape))).encode())
            result.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            result.update(b'dict')
            for key in sorted(item, key=lambda k: (type(k).__name__, str(k))):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            result.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            result.update(repr((type(item).__name__, item)).encode())
    visit(value)
    return result.hexdigest()


def current_environment(torch):
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=str(np.__version__), cuda=str(torch.version.cuda),
                cudnn=str(torch.backends.cudnn.version()), platform=platform.platform())


def current_device_identity(torch, device):
    properties = torch.cuda.get_device_properties(device)
    identity = dict(name=properties.name, total_memory_bytes=properties.total_memory,
                    capability=[properties.major, properties.minor], uuid=str(getattr(properties, 'uuid', '')))
    if not identity['uuid']:
        # Older Torch device-properties objects omit UUID. Query the CUDA
        # driver in this process, using the same visible device ordinal.
        import ctypes
        driver = ctypes.WinDLL('nvcuda.dll') if os.name == 'nt' else ctypes.CDLL('libcuda.so.1')
        class CudaUUID(ctypes.Structure):
            _fields_ = [('bytes', ctypes.c_ubyte * 16)]
        cuda_device, gpu_uuid = ctypes.c_int(), CudaUUID()
        driver.cuInit.argtypes = [ctypes.c_uint]
        driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        driver.cuDeviceGetUuid.argtypes = [ctypes.POINTER(CudaUUID), ctypes.c_int]
        index = torch.cuda.current_device() if device.index is None else device.index
        if (driver.cuInit(0) != 0 or driver.cuDeviceGet(ctypes.byref(cuda_device), index) != 0
                or driver.cuDeviceGetUuid(ctypes.byref(gpu_uuid), cuda_device.value) != 0):
            raise IncompleteRun('Frozen device UUID cannot be verified by this runtime')
        identity['uuid'] = 'GPU-' + str(uuid.UUID(bytes=bytes(gpu_uuid.bytes)))
    return identity


class TorchBackend:
    """Direct encoder+FlowMatching inference, with no trainer or optimizer."""
    def __init__(self, protocol, bank, monitor, *, root=ROOT):
        preflight = require_execution_ready(protocol)
        verify_target_stop_proof(protocol, root=root)
        # These imports and any CUDA calls occur only after admission.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import torch
        from models.transformer import UniDiffuser
        from models.flow_matching import FlowMatching
        self.torch, self.monitor = torch, monitor
        self.device = torch.device(preflight['device'])
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise IncompleteRun('The frozen CUDA target is unavailable')
        if current_environment(torch) != preflight['environment']:
            raise IncompleteRun('Environment differs from frozen target preflight')
        torch.cuda.set_device(self.device)
        if current_device_identity(torch, self.device) != preflight['device_identity']:
            raise IncompleteRun('Device differs from frozen target preflight')
        if preflight.get('precision') != 'float32':
            raise IncompleteRun('Only frozen float32 precision is admitted')
        expected_flags = dict(deterministic_algorithms=True, cudnn_benchmark=False,
                              cudnn_deterministic=True, matmul_allow_tf32=False,
                              cudnn_allow_tf32=False, cublas_workspace_config=':4096:8')
        if preflight.get('deterministic_flags') != expected_flags:
            raise IncompleteRun('Deterministic flags differ from frozen contract')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_default_dtype(torch.float32)
        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        torch.cuda.set_per_process_memory_fraction(
            min(1., CAPS['cuda_allocated_bytes'] / torch.cuda.get_device_properties(self.device).total_memory), self.device)
        monitor.resource_reader = lambda: dict(cuda_allocated_bytes=int(torch.cuda.memory_allocated(self.device)),
            cuda_reserved_bytes=int(torch.cuda.memory_reserved(self.device)), host_rss_bytes=current_rss_bytes())
        monitor.check('loading')
        config_path = root / protocol['inputs']['config']['path']
        config = json.loads(config_path.read_text(encoding='utf-8'))
        opt = SimpleNamespace(**config)
        # Start from an independent option object; construction mutates its
        # branch flags but cannot mutate archived config/defaults.
        opt.mode, opt.is_train, opt.device = 'test', False, self.device
        opt.resume, opt.reset_lr, opt.new_cache, opt.rebuild_motion_cache = False, False, False, False
        opt.fm_solver, opt.fm_sample_steps = 'rk4', 50
        opt.fm_transition_blend = 0
        opt.fm_rotation_speed_limit_deg = 0.
        opt.fm_rotation_smoothing_strength = 0.
        opt.visualize_unify_x0_step = 0
        opt.mean_pose_path = None  # Only use hash-bound bank statistics below.
        self.opt = opt
        self.model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
            audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
            style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim,
            no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
        checkpoint = root / protocol['inputs']['checkpoint']['path']
        # Trusted, SHA-bound historical checkpoint. No optimizer is constructed
        # or restored; only its encoder state is retained.
        state = torch.load(str(checkpoint), map_location='cpu', mmap=True)
        expected = protocol['historical_identity']['encoder_state_sha256']
        if nested_tensor_hash(state['encoder'], torch) != expected:
            raise IncompleteRun('Checkpoint encoder state hash differs')
        self.model.load_state_dict(state['encoder'], strict=True)
        del state
        self.model.requires_grad_(False); self.model.eval(); self.model.to(self.device)
        if self.state_hash() != expected:
            raise IncompleteRun('Loaded model hash differs')
        self.diffusion = FlowMatching(opt)
        self.diffusion.set_axis_angle_stats(bank['aa_mean'], bank['aa_std'], 141)
        if (self.diffusion.solver != 'rk4' or self.diffusion.transition_blend != 0
                or self.diffusion.rotation_speed_limit_deg != 0
                or self.diffusion.rotation_smoothing_strength != 0):
            raise IncompleteRun('Sampler/postprocessing contract differs')
        self.hook = self.model.register_forward_pre_hook(monitor.before_forward)
        # Precomputed features are uploaded once before measured windows.
        self.mel = torch.from_numpy(bank['mel']).to(self.device)
        self.hubert = torch.from_numpy(bank['hubert']).to(self.device)
        self.speaker = torch.from_numpy(bank['speaker']).to(self.device)
        self.assert_readonly(); monitor.check('loading_complete')

    def prepare(self, wi, prefix):
        torch = self.torch
        context = torch.zeros(SHAPE, dtype=torch.float32, device=self.device)
        mask = torch.zeros(SHAPE, dtype=torch.bool, device=self.device)
        if prefix is not None:
            context[:, :20] = torch.from_numpy(prefix).to(self.device)
            mask[:, :20] = True
        condition = dict(gt=context, outpainting_mask=mask)
        kwargs = dict(audio_emb=self.mel[:, wi],
            length=torch.full((2,), 34, dtype=torch.long, device=self.device),
            person_id=torch.nn.functional.one_hot(self.speaker[:, wi].long().reshape(-1),
                num_classes=self.opt.speaker_dim).float(),
            add_cond=dict(pretrain_aud_feat=self.hubert[:, wi]), y=condition, pe_type=self.opt.PE)
        return dict(condition=condition, kwargs=kwargs)

    def seed(self, value):
        random.seed(value); np.random.seed(value)
        self.torch.manual_seed(value); self.torch.cuda.manual_seed_all(value)

    def synchronize(self):
        self.torch.cuda.synchronize(self.device)

    def sample(self, steps, prepared):
        self.diffusion.sample_steps = steps
        with self.torch.no_grad():
            return self.diffusion.sample_with_inpaint(self.model, SHAPE,
                model_kwargs=prepared['kwargs'], inpaint_dict=prepared['condition'],
                progress=False, device=self.device)

    def to_numpy(self, pred):
        return pred.detach().cpu().contiguous().numpy()

    def state_hash(self):
        return nested_tensor_hash(self.model.state_dict(), self.torch)

    def assert_readonly(self):
        if (self.model.training or any(module.training for module in self.model.modules())
                or any(parameter.requires_grad or parameter.grad is not None for parameter in self.model.parameters())):
            raise IncompleteRun('Eval/no-gradient inference contract differs')
        if any(name.startswith('trainers') for name in sys.modules):
            raise IncompleteRun('Unexpected trainer module imported')

    def close(self):
        if hasattr(self, 'hook'):
            self.hook.remove()
        for name in ('model', 'diffusion', 'mel', 'hubert', 'speaker'):
            if hasattr(self, name):
                delattr(self, name)
        gc.collect()
        self.torch.cuda.empty_cache()
        self.torch.cuda.synchronize(self.device)


def export_npz_new(path, arrays, monitor):
    raw_bytes = sum(np.asarray(array).nbytes for array in arrays.values())
    monitor.reserve_export(raw_bytes)
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
    monitor.check('export')


def worker(protocol_path, output):
    contract = contract_module()
    original_protocol_sha = file_hash(protocol_path)
    protocol = contract.validate_protocol(protocol_path, root=ROOT, verify_files=True)
    require_execution_ready(protocol)
    output = confined_output(protocol, output)
    if (os.environ.get('DIFFSHEG_SUPERVISOR_DIR') != str(output)
            or not os.environ.get('DIFFSHEG_SUPERVISOR_NONCE')):
        raise IncompleteRun('Worker requires owning supervisor nonce/directory')
    nonce = os.environ['DIFFSHEG_SUPERVISOR_NONCE']
    started = float(os.environ['DIFFSHEG_SUPERVISOR_STARTED_MONOTONIC'])
    seq, last_heartbeat = 0, -math.inf
    def heartbeat(stage, resources, now):
        nonlocal seq, last_heartbeat
        if now - last_heartbeat < .5 and stage == 'sampling':
            return
        seq += 1; last_heartbeat = now
        replace_telemetry(output / 'heartbeat.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), seq=seq, case_id=CASE_ID, stage=stage, monotonic_seconds=now,
            cuda_allocated_bytes=resources['cuda_allocated_bytes'],
            cuda_reserved_bytes=resources['cuda_reserved_bytes'], cpu_gradient_storage_bytes=0,
            optimizer_updates=0))
    monitor = BudgetMonitor(started=started, heartbeat=heartbeat,
        stop_reader=lambda: (output / 'stop_requested.json').exists())
    # The first owned heartbeat is the loading case, before framework imports.
    monitor.check('loading')
    backend, partial, mask, timing = None, None, None, None
    def progress(arrays, completed, report):
        nonlocal partial, mask, timing
        partial, mask, timing = arrays, completed, report
    try:
        bank = contract.load_bank(protocol, root=ROOT)
        backend = TorchBackend(protocol, bank, monitor)
        result = run_comparison(bank, backend, monitor, progress=progress)
        expected = protocol['historical_identity']['encoder_state_sha256']
        if result['model_hash_before'] != expected or result['model_hash_after'] != expected:
            raise IncompleteRun('Sampling model identity changed')
        # Re-verify all bindings before successful export. Protocol changes or
        # historical source drift do not silently gain acceptance from replay.
        current = contract.validate_protocol(protocol_path, root=ROOT, verify_files=True)
        if current != protocol or file_hash(protocol_path) != original_protocol_sha:
            raise IncompleteRun('Protocol changed during execution')
        export_npz_new(output / 'normalized_outputs.npz', result['normalized_outputs'], monitor)
        write_new_json(output / 'timing.json', result['timing'])
        backend.assert_readonly(); backend.close(); backend = None
        monitor.check('cleanup_complete')
        write_new_json(output / 'worker_report.json', dict(status='WORKER_COMPLETE_REQUIRES_REVIEW',
            state_unchanged=True, gradients_absent=True, optimizer_constructed=False,
            model_hash_before=result['model_hash_before'], model_hash_after=result['model_hash_after'],
            field_calls=monitor.field_calls, model_updates=0, optimizer_updates=0,
            replay_accepted=True, training_authorized=False, resources=monitor.receipt(),
            protocol_sha256=original_protocol_sha, source_drift=protocol.get('source_drift', {})))
        monitor.check('complete')
        write_new_json(output / 'worker_finish.json', dict(schema_version=1, nonce=nonce,
            pid=os.getpid(), status='WORKER_COMPLETE_REQUIRES_REVIEW', case_ids=[CASE_ID],
            optimizer_updates=0, training_authorized=False, heartbeat_seq=seq))
    except BaseException as error:
        # Failure artifacts carry no PASS/acceptance. If a hard parent stop
        # interrupts this block, supervisor receipt remains the terminal record.
        # Preserve the first error before any potentially exhausted-budget
        # partial export. Cleanup/export failures cannot replace its identity.
        write_new_json(output / 'failure.json', dict(status='INCOMPLETE_NO_SCIENTIFIC_RESULT',
            error_type=type(error).__name__, error=str(error), replay_accepted=False,
            model_updates=0, optimizer_updates=0, training_authorized=False,
            resources=monitor.receipt(), timing_partial=timing))
        try:
            if partial is not None:
                export_npz_new(output / 'partial_outputs.npz', {
                    **partial, **{name + '_completed': value for name, value in mask.items()}}, monitor)
        except BaseException as export_error:
            write_new_json(output / 'partial_export_failure.json', dict(status='PARTIAL_EXPORT_UNAVAILABLE',
                primary_error_type=type(error).__name__, error_type=type(export_error).__name__, error=str(export_error)))
        try:
            if backend is not None:
                backend.close()
        except BaseException as cleanup_error:
            write_new_json(output / 'worker_cleanup_failure.json', dict(status='WORKER_CLEANUP_FAILED',
                primary_error_type=type(error).__name__, error_type=type(cleanup_error).__name__, error=str(cleanup_error)))
        raise


def publish_completion(output, protocol_path, supervisor_receipt, *, started):
    """Only the owning parent seals completion after observed process cleanup."""
    output = Path(output)
    if (supervisor_receipt.get('status') != 'WORKER_COMPLETE_REQUIRES_REVIEW'
            or supervisor_receipt.get('completed') is not True
            or supervisor_receipt.get('cleanup_verified') is not True
            or supervisor_receipt.get('optimizer_updates') != 0):
        raise IncompleteRun('Supervisor did not verify complete owned-process cleanup')
    if time.monotonic() - started >= CAPS['wall_seconds']:
        raise IncompleteRun('Inclusive publication deadline exhausted')
    protocol_sha = file_hash(protocol_path)
    report = json.loads((output / 'worker_report.json').read_text(encoding='utf-8'))
    if (report.get('status') != 'WORKER_COMPLETE_REQUIRES_REVIEW'
            or report.get('field_calls') != EXPECTED_CALLS
            or report.get('replay_accepted') is not True or report.get('state_unchanged') is not True
            or report.get('gradients_absent') is not True or report.get('model_updates') != 0):
        raise IncompleteRun('Worker did not complete fixed no-update replay contract')
    entered = json.loads((output / 'execution_started.json').read_text(encoding='utf-8'))
    if report.get('protocol_sha256') != protocol_sha or entered.get('protocol_sha256') != protocol_sha:
        raise IncompleteRun('Parent/worker/raw frozen protocol identity differs')
    inventory = {name: dict(path=name, sha256=file_hash(output / name), bytes=(output / name).stat().st_size)
                 for name in ('normalized_outputs.npz', 'timing.json', 'worker_report.json',
                              'worker_finish.json', 'supervisor_receipt.json', 'heartbeat.json')}
    if inventory['worker_finish.json']['sha256'] != supervisor_receipt.get('finish_sha256'):
        raise IncompleteRun('Observed supervisor finish binding differs')
    completion = dict(status=COMPLETE_STATUS, field_calls=EXPECTED_CALLS,
        model_updates=0, optimizer_updates=0, training_authorized=False,
        replay_accepted=True, scientific_quality_accepted=False,
        protocol_sha256=protocol_sha, inventory=inventory,
        hashes=dict(normalized_outputs=inventory['normalized_outputs.npz']['sha256'],
                    timing=inventory['timing.json']['sha256'], worker_report=inventory['worker_report.json']['sha256'],
                    supervisor_receipt=inventory['supervisor_receipt.json']['sha256'], protocol=protocol_sha),
        inclusive_elapsed_seconds=time.monotonic() - started)
    if time.monotonic() - started >= CAPS['wall_seconds']:
        raise IncompleteRun('Inclusive identity/publication deadline exhausted')
    write_new_json(output / 'runtime_completion.json', completion)
    return completion


def execute(protocol_path, output):
    started = time.monotonic()
    contract = contract_module()
    protocol_path = Path(protocol_path).resolve()
    protocol = contract.validate_protocol(protocol_path, root=ROOT, verify_files=True)
    require_execution_ready(protocol)
    # A fresh directory is the only supported execution target; no resume.
    output = confined_output(protocol, output); output.mkdir(parents=True, exist_ok=False)
    write_new_json(output / 'execution_started.json', dict(status='IN_PROGRESS_NOT_ACCEPTED',
        protocol_sha256=file_hash(protocol_path), started_monotonic=started,
        optimizer_updates=0, training_authorized=False))
    from utils.rollout_process_supervisor import supervise_worker
    receipt = supervise_worker([sys.executable, '-B', str(Path(__file__).resolve()),
        '--protocol', str(protocol_path), '--worker', '--output', str(output)], output,
        dict(wall_time_seconds=CAPS['wall_seconds'], case_wall_time_seconds=CAPS['wall_seconds'],
             host_rss_bytes=CAPS['host_rss_bytes'], cuda_allocated_bytes=CAPS['cuda_allocated_bytes'],
             cpu_gradient_storage_bytes=1, case_ids=[CASE_ID], aggregate_started_monotonic=started), cwd=ROOT)
    # One byte permits supervisor schema compatibility, while worker telemetry
    # always declares exactly zero CPU gradient storage and no gradients exist.
    try:
        return publish_completion(output, protocol_path, receipt, started=started)
    except Exception as error:
        if not (output / 'parent_failure.json').exists():
            write_new_json(output / 'parent_failure.json', dict(status='INCOMPLETE_NO_SCIENTIFIC_RESULT',
                error_type=type(error).__name__, error=str(error), optimizer_updates=0,
                training_authorized=False, automatic_retries=0, budget_extension=False))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--output')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execute and args.worker:
        parser.error('Choose owning execution or worker mode')
    if args.execute or args.worker:
        if not args.output:
            parser.error('Fresh output directory required')
        if args.worker:
            worker(Path(args.protocol), Path(args.output))
        else:
            execute(Path(args.protocol), Path(args.output))
    else:
        protocol = contract_module().validate_protocol(Path(args.protocol), root=ROOT, verify_files=True)
        print(json.dumps(dict(status='PROTOCOL_VALIDATED_NO_EXECUTION',
            execution_ready=protocol['execution_ready'], torch_imported='torch' in sys.modules,
            model_modules_imported=any(name == 'models' or name.startswith('models.') for name in sys.modules),
            model_calls=0, checkpoint_loaded=False, output_written=False, optimizer_updates=0,
            training_authorized=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
