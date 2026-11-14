"""Real CPU RSS telemetry, without fabricating CUDA observations or limits."""
import ast
import copy
from pathlib import Path
import time
from assets import c010_matched_exposure_once_lan_v1 as O
from assets.c010_matched_exposure_training_v1 import require

def read_cpu_telemetry(job,clock=time.monotonic):
    require(job.expected['stage']=='EVALUATE'
        and job.role_contract['current_worker_capabilities']==dict(models=False,checkpoint_reads=False,generation=False,risk_forwards=False,CPU_metrics=True),
        'Only this explicitly model-free CPU contract')
    ready=job.worker_root/'monitor_ready.json'
    if not ready.exists():O.write_packet(ready,dict(job.expected,monitor_owns_registered_identity=True))
    require(job.pump is not None and job.pump.error is None,'Current bounded CPU progress pipe')
    frame=job.pump.latest
    if frame is None:return None
    require(frame['nonce']==job.expected['nonce'] and frame['pid']==job.registration['pid'],'Current actual CPU subject and nonce')
    now=clock()
    require(0<=now-frame['monotonic']<60,'Current CPU observation has original60-second freshness limit')
    for key in ('phase_deadline','child_deadline'):
        if frame.get(key) is not None:require(now<frame[key],'Original absolute phase/child deadlines')
    observed=frame['observed_resources'];rss=observed['sampled_process_RSS_peak_bytes']
    require(observed['current_CPU_only_actor'] is True and observed['torch_imported'] is False
        and observed['RSS_samples']>0 and observed['RSS_last_error'] is None and type(rss) is int and rss>=0,
        'Actual current CPU RSS and enforced no-Torch state')
    require(observed['torch_allocator']['status']=='NOT_OBSERVED','Do not reinterpret CUDA as measured zero')
    return dict(job.expected,sequence=frame['seq'],cpu_only_no_torch=True,sampled_process_RSS_peak_bytes=rss,
        cuda_allocated_bytes=None,cuda_reserved_bytes=None,cuda_observation='NOT_OBSERVED_NOT_ZERO')

def monitor_body(quota):
    node,old=O.F.monitor_body(quota);node=copy.deepcopy(node);original=copy.deepcopy(node)
    blocks=[n for n in ast.walk(node) if isinstance(n,ast.For) and ast.unparse(n.target)=='key'
        and ast.unparse(n.iter)=="('cuda_allocated_bytes', 'cuda_reserved_bytes')"]
    require(len(blocks)==1,'One exact tensor-only telemetry admission loop')
    loop=blocks[0];saved=copy.deepcopy(loop.body)
    loop.body=ast.parse("require(telemetry['cpu_only_no_torch'] is True and telemetry[key] is None and type(telemetry['sampled_process_RSS_peak_bytes']) is int and 0 <= telemetry['sampled_process_RSS_peak_bytes'] <= limits.host_rss_bytes, 'Current CPU RSS and absent CUDA observation; never fake CUDA0')").body
    masked=copy.deepcopy(node)
    target=next(n for n in ast.walk(masked) if isinstance(n,ast.For) and ast.unparse(n.target)=='key'
        and ast.unparse(n.iter)=="('cuda_allocated_bytes', 'cuda_reserved_bytes')")
    target.body=saved
    require(ast.dump(masked)==ast.dump(original),'Tree RSS, family quota, issued deadlines, stale60, STOP and exact exits all unchanged')
    namespace=dict(old.__globals__,issued_deadline=O._issued)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<CPU-only-real-RSS-original-supervision>','exec'),namespace)
    return namespace['_watch_body']

class Supervisor(O.F.FullOwnerSupervisor):
    def __init__(self,quota):self.quota=quota;self._monitor=monitor_body(quota)
