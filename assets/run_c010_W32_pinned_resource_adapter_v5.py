"""W32 pinned-census resource adapter v5; unchanged v3 science and budgets."""
import argparse
from pathlib import Path
import math
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_W32_pinned_resource_adapter_v5 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require,await_release,WindowsJob,python_command,watchdog,output_sizes
from utils.c010_pinned_output_scan_v1 import FastCompletedSampleGuard as LiveResourceGuard
from assets import run_c010_whitened_zero_update_v2 as OWNER
from unittest.mock import patch


def prepare():
    C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,C.build(C.DEFAULT));C.load();print(dict(status='W32_OWNED_TRAINING_IMPLEMENTED_DISABLED',actual_updates=0,quality_runner_implemented=False))


def worker(p,token,root,check):
    ports=None
    try:
        C.admit(p,token['launch_scope']);check()
        import psutil
        require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'] and psutil.disk_usage(str(root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Host/disk floor before tensor/model load')
        import torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Original9GiB training GPU floor')
        torch.cuda.reset_peak_memory_stats()
        from utils.c010_W32_progress_journal_v3 import JournaledPorts as RealPorts
        ports=RealPorts(p,token,root,check);C.CORE.drive(p,ports,check,scope=token['launch_scope'])
    except BaseException as exc:
        if not (root/'worker_result_v1.json').exists():bounded_json(root/'worker_result_v1.json',dict(schema='c010_W32_continuation_startup_failure_v2',origin='prospective_learning',protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
            failure=dict(type=type(exc).__name__,message=str(exc)),initial_absolute_step=32,absolute_step=32,updates=0,VJPs=0,fields=0,optimizer_instances=0,quality_evaluated=False,queued_actions=[]))
        raise


def scorer(p,token,root,check):
    os.environ['CUDA_VISIBLE_DEVICES']='-1';w=C.read(root/'worker_result_v1.json')
    require(w['schema']=='c010_W32_continuation_worker_v2' and w.get('progress_journal_version')==3 and w['origin']=='prospective_learning' and w['protocol_sha256']==C.digest(p) and w['attempt_nonce']==token['nonce'],'Only new real owned worker')
    from utils.c010_W32_continuation_readback_v2 import audit_worker
    r=audit_worker(p,root,w,check);C.sources(p);check();r.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],worker_binding=file_binding(root/'worker_result_v1.json'))
    bounded_json(root/'CPU_readback_v2.json',r)


def stage(p,path,sha,kind):
    # Called only after CLI admission; check again before release or data.
    require(all(p[k] is True for k in C.FLAGS),'Disabled stage before handshake')
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact stage scope')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);started=time.monotonic();last=[-math.inf]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Original absolute deadline/STOP')
        if kind=='scorer':require(now-started<p['limits']['CPU_scoring_seconds'],'Shared120s CPU readback cap')
        if now-last[0]>=.25:guard.sample();last[0]=time.monotonic()
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Unchanged6/8GiB training allocator caps')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:scorer(p,token,root,check)
    finally:job.close()


def finalize(p,root,token):
    root=Path(root);w=C.read(root/'worker_result_v1.json');r=C.read(root/'CPU_readback_v2.json');life=C.read(root/'lifecycle_v1.json')
    require(life['failure'] is None and life['resources_closed'] and not life['remaining_job_PIDs'],'Owned resources fully closed')
    require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,r,life)) and r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact worker/readback/owner binding')
    filename,result=C.publication(p,w,r);C.sources(p)
    for b in [x['binding'] for x in w['snapshots']]+[x['binding'] for x in w['traces']]+[w['observations_binding']]:require(file_binding(b['path'])==b,'Artifacts unchanged after CPU review')
    require(not (root/('operation_stop_v2.json' if filename=='completion_v2.json' else 'completion_v2.json')).exists(),'No simultaneous STOP and completion')
    result.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],resources_closed=True,bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v2.json','lifecycle_v1.json','restore_receipt_v1.json')])
    total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Final publication budget')
    bounded_json(root/filename,result);return result


def run(p,output,scope):
    C.admit(p,scope);C.sources(p)
    # Resource preflight before consuming the independent single-start scope.
    import subprocess,psutil
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())<<20
    require(free>=p['limits']['minimum_free_GPU_bytes'] and psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'] and psutil.disk_usage(str(ROOT)).free>=p['limits']['minimum_free_output_disk_bytes'],'Original training startup floors')
    b=Path(scope['path']);bounded_json(b.with_name(b.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
    def command(kind,path,sha):return python_command(__file__,['--'+kind,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    try:
        with patch.object(OWNER,'LiveResourceGuard',LiveResourceGuard):
            token=OWNER.owned_pair(p,output,command,extra_token=dict(launch_scope=scope))
        result=finalize(p,output,token)
        print(dict(status=result['status'],updates_since_resume=512,absolute_step=544,quality_evaluated=False))
    except BaseException as exc:
        from utils.c010_W32_progress_journal_v3 import failure_accounting
        root=Path(output);tp=root/'owner_token_v1.json'
        if tp.exists():
            accounting=failure_accounting(p,root,C.read(tp));accounting['failure']=dict(type=type(exc).__name__,message=str(exc))
            bounded_json(root/'failure_accounting_v3.json',accounting)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    for n in ('protocol','scope','out','token'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare()
    else:
        p=C.load(C.DEFAULT if a.protocol is None else a.protocol);require(all(p[k] is True for k in C.FLAGS),'Training template disabled')
        if a.run:run(p,a.out,file_binding(a.scope))
        elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
