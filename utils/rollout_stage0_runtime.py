"""State, resource and gradient diagnostics for the zero-update rollout probe."""
from contextlib import contextmanager
import hashlib
import math
import random
import time
import os

import numpy as np
import torch


class ResourceStop(RuntimeError):
    pass


def resident_memory_bytes():
    """Current RSS without an optional monitoring package (Windows/Linux)."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.WorkingSetSize
    with open('/proc/self/statm', encoding='ascii') as stream:
        resident_pages = int(stream.read().split()[1])
    return resident_pages * os.sysconf('SC_PAGE_SIZE')


def nested_tensor_hash(value):
    """Hash values (including complete optimizer tensors), not object addresses."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((str(item.dtype), item.shape)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(repr((type(item).__name__, item)).encode())
    visit(value)
    return digest.hexdigest()


def execution_state_hash(model, device):
    """Modes/options and all RNG streams used by this single-device probe."""
    device = torch.device(device)
    opt = getattr(model, 'opt', None)
    return nested_tensor_hash({
        'modes': [module.training for module in model.modules()],
        'flags': {name: getattr(opt, name, None) for name in
                  ('expression_only', 'expCondition_gesture_only', 'gesture_only')},
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch_cpu': torch.random.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
    })


@contextmanager
def isolated_model_state(model, *, seed, training, device):
    """Keep train/dropout/BN and RNG changes local; gradients are not updated."""
    modules = list(model.modules())
    modes = [module.training for module in modules]
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    opt = getattr(model, 'opt', None)
    flags = {name: getattr(opt, name) for name in
             ('expression_only', 'expCondition_gesture_only', 'gesture_only')
             if opt is not None and hasattr(opt, name)}
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            random.seed(seed); np.random.seed(seed % (2**32))
            model.train(training)
            try:
                yield
            finally:
                with torch.no_grad():
                    for name, value in model.named_buffers():
                        # Avoid changing autograd version counters for eval buffers
                        # that were not mutated by this branch.
                        if not torch.equal(value, buffers[name]):
                            value.copy_(buffers[name])
                for module, mode in zip(modules, modes):
                    module.training = mode
                for name, value in flags.items():
                    setattr(opt, name, value)
    finally:
        random.setstate(python_rng); np.random.set_state(numpy_rng)


class ResourceGuard:
    """Cooperative per-field checks; the parent process enforces wall timeout."""
    def __init__(self, budget, device, *, clock=time.monotonic, rss_reader=None):
        self.budget, self.device, self.clock = budget, torch.device(device), clock
        self.started = clock()
        if rss_reader is None:
            rss_reader = resident_memory_bytes
        self.rss_reader = rss_reader
        self.calls = 0
        self.peak_rss = 0

    def check(self):
        elapsed = self.clock() - self.started
        if elapsed >= self.budget['wall_time_seconds']:
            raise ResourceStop('Wall time cap reached')
        rss = self.rss_reader()
        self.peak_rss = max(self.peak_rss, rss)
        if rss > self.budget['host_rss_bytes']:
            raise ResourceStop('Host resident memory cap reached')
        if self.device.type == 'cuda':
            if torch.cuda.memory_allocated(self.device) > self.budget['cuda_allocated_bytes']:
                raise ResourceStop('CUDA allocated memory cap reached')
        return elapsed

    def before_forward(self):
        self.calls += 1
        self.check()


def parameter_group(name):
    return {'encoder_aud': 'audio', 'encoder_exp': 'expression',
            'encoder_ges': 'gesture'}.get(name.removeprefix('module.').split('.')[0], 'other')


class GradientBank:
    """CPU-only per-component gradients; no .grad assignment or optimizer step."""
    def __init__(self, named_parameters, max_bytes):
        self.parameters = [(name, value) for name, value in named_parameters if value.requires_grad]
        if not self.parameters:
            raise ValueError('No trainable parameters to diagnose')
        self.max_bytes, self.bytes = max_bytes, 0
        self.gradients, self.summaries = {}, {}

    def add(self, name, loss, *, retain_graph=True):
        if name in self.gradients:
            raise ValueError('Duplicate gradient component')
        if loss.numel() != 1 or not torch.isfinite(loss).all():
            raise FloatingPointError('Nonfinite or nonscalar objective')
        required = sum(parameter.numel() * 4 for _, parameter in self.parameters)
        if self.bytes + required > self.max_bytes:
            raise ResourceStop('CPU gradient storage cap reached before allocation')
        gradients = (torch.autograd.grad(loss, [p for _, p in self.parameters],
                                        allow_unused=True, retain_graph=retain_graph)
                     if loss.requires_grad else (None,) * len(self.parameters))
        stored, groups = [], {}
        for (param_name, parameter), gradient in zip(self.parameters, gradients):
            group = groups.setdefault(parameter_group(param_name),
                                      {'squared_norm': 0., 'connected_tensors': 0,
                                       'nonzero_tensors': 0, 'parameter_tensors': 0})
            group['parameter_tensors'] += 1
            if gradient is None:
                stored.append(None); continue
            if not torch.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite parameter gradient: ' + param_name)
            cpu = gradient.detach().to(device='cpu', dtype=torch.float32, copy=True)
            stored.append(cpu)
            self.bytes += cpu.numel() * cpu.element_size()
            energy = float(cpu.double().square().sum())
            group['squared_norm'] += energy
            group['connected_tensors'] += 1
            group['nonzero_tensors'] += int(energy > 0)
        for group in groups.values():
            group['l2'] = math.sqrt(group.pop('squared_norm'))
        self.gradients[name] = stored
        self.summaries[name] = {'loss': float(loss.detach()), 'groups': groups,
                                'l2': math.sqrt(sum(group['l2']**2 for group in groups.values()))}

    def report(self, before_pair=None):
        comparisons = []
        names = list(self.gradients)
        for index, left in enumerate(names):
            for right in names[index + 1:]:
                if before_pair is not None:
                    before_pair()
                stats = {key: [0., 0., 0.] for key in ('all', 'audio', 'expression', 'gesture', 'other')}
                for (param_name, _), a, b in zip(self.parameters, self.gradients[left], self.gradients[right]):
                    ea = float(a.double().square().sum()) if a is not None else 0.
                    eb = float(b.double().square().sum()) if b is not None else 0.
                    dot = float((a.double() * b.double()).sum()) if a is not None and b is not None else 0.
                    for group in ('all', parameter_group(param_name)):
                        stats[group][0] += ea; stats[group][1] += eb; stats[group][2] += dot
                by_group = {}
                for group, (ea, eb, dot) in stats.items():
                    by_group[group] = {
                        'cosine': max(-1., min(1., dot / math.sqrt(ea * eb))) if ea and eb else None,
                        'right_to_left_norm_ratio': math.sqrt(eb / ea) if ea else None,
                    }
                comparisons.append({'left': left, 'right': right, 'groups': by_group})
        return {'components': self.summaries, 'pairwise': comparisons,
                'cpu_storage_bytes': self.bytes,
                'parameter_tensor_count': len(self.parameters),
                'zero_or_unused_gradients_are_reported_not_filled_with_fake_connections': True}


def json_scalars(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, dict):
        return {key: json_scalars(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_scalars(item) for item in value]
    return value
