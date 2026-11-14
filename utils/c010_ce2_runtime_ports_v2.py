"""Windows disk-path compatibility for CE2 startup; no model math changes.

The frozen production stage bodies and all other ports are inherited unchanged.
"""
from utils.c010_ce2_stages import ProductionPorts as FrozenProductionPorts
from utils.c010_original_endpoint_driver import require


class ProductionPorts(FrozenProductionPorts):
    def startup(self,plan,root,check):
        check()
        import psutil
        require(psutil.virtual_memory().available>=plan['limits']['minimum_available_host_bytes'],'Startup available host RAM')
        require(psutil.disk_usage(str(root)).free>=plan['limits']['minimum_free_output_disk_bytes'],'Startup free output disk')
        import torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=plan['limits']['minimum_free_GPU_bytes'],'Startup free GPU')
        torch.cuda.reset_peak_memory_stats();check()
