"""Lazy, read-only OS/device telemetry. Import and construction query nothing."""
import os
from pathlib import Path
import subprocess

from assets.c010_antithetic_observer_v1 import Limits, require


def output_usage(root):
    root = Path(root).resolve()
    total, largest_json, largest_vector = 0,0,0
    if root.exists():
        for directory, dirs, files in os.walk(root, followlinks=False):
            for name in dirs+files:
                path = Path(directory)/name
                require(not path.is_symlink() and not (getattr(path.lstat(),'st_file_attributes',0) & 0x400),
                        'Output links/junctions forbidden')
            for name in files:
                path = Path(directory)/name
                require(path.resolve().is_relative_to(root), 'Output accounting boundary')
                size = path.stat().st_size
                total += size
                if path.suffix == '.json': largest_json = max(largest_json,size)
                if name.endswith('.fp32.bin'): largest_vector = max(largest_vector,size)
                require(total <= Limits().output_bytes and largest_json <= Limits().json_bytes and
                        largest_vector <= Limits().vector_bytes, 'Output quota exceeded')
    return dict(output_bytes=total,largest_json_bytes=largest_json,largest_vector_bytes=largest_vector)


def nvidia_free_bytes(device_index=0):
    require(type(device_index) is int and device_index == 0, 'Fixed active device index')
    result = subprocess.run(['nvidia-smi','--id='+str(device_index),'--query-gpu=memory.free',
        '--format=csv,noheader,nounits'], capture_output=True,text=True,check=True,timeout=3,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    lines = result.stdout.strip().splitlines()
    require(len(lines) == 1 and lines[0].strip().isdigit(), 'Unambiguous active GPU telemetry')
    return int(lines[0].strip()) << 20


class ReadonlyResources:
    def __init__(self, output, *, torch=None, device=None, rss_reader=None, gpu_free_reader=None):
        self.output, self.torch, self.device = Path(output).resolve(),torch,device
        self.rss_reader, self.gpu_free_reader = rss_reader,gpu_free_reader

    def __call__(self):
        import psutil
        metrics = output_usage(self.output)
        metrics.update(host_RSS_bytes=int(self.rss_reader() if self.rss_reader else psutil.Process().memory_info().rss),
            host_available_bytes=int(psutil.virtual_memory().available),
            disk_free_bytes=int(psutil.disk_usage(str(self.output if self.output.exists() else self.output.parent)).free),
            cuda_allocated_bytes=0,cuda_reserved_bytes=0)
        if self.torch is not None:
            require(self.torch.cuda.is_initialized(), 'Worker CUDA must already be initialized by owned restoration')
            metrics.update(cuda_allocated_bytes=int(self.torch.cuda.max_memory_allocated(self.device)),
                cuda_reserved_bytes=int(self.torch.cuda.max_memory_reserved(self.device)),
                GPU_free_bytes=int(self.torch.cuda.mem_get_info(self.device)[0]))
        else:
            metrics['GPU_free_bytes'] = int((self.gpu_free_reader or nvidia_free_bytes)())
        return metrics
