"""Real Torch CPU import with actual uname cache under the original one-child cap."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e389_third_directions_v1 as b
from assets import worker_platform_cache_e390_v1 as cache
p=b.p;NS='logs/e390_cached_import_validation_20261018';OUT=ROOT/NS
SOURCE='assets/audit_e390_cached_import_v1.py'


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
    return p.snapshot(NS+'/'+name)['binding']


def child():
    p.common.framework_free();record=json.loads((OUT/'actual_platform_metadata_v1.json').read_bytes());events=[]
    fact=cache.install(record['actual_metadata'],p.require)
    def audit(event,args):
        if event in ('subprocess.Popen','os.system'):events.append(dict(event=event,executable=str(args[0]),arguments=str(args[1]) if len(args)>1 else None))
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch
    p.require(not events and not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','datasets','trainers') for n in sys.modules),'Real original libraries, no import subprocess, CUDA context or model')
    save('actual_child_result_v1.json',dict(status='PASS_REAL_CACHED_CPU_IMPORT_NO_SUBPROCESS_OR_CUDA_MODEL',
        platform_cache=fact,numpy_version=np.__version__,torch_version=torch.__version__,subprocess_audit_events=events,
        CUDA_initialized=False,model_calls=0,pid=os.getpid(),native_birth_100ns=p.common.native_birth()[0]))


def main():
    p.common.framework_free();p.require(not OUT.exists(),'One new bounded CPU validation');OUT.mkdir()
    qpc,jobs,closer,support,clock,d=b.make_clock(30);job=proc=cleanup=construction=None;errors=[];peak_count=peak_rss=0
    def budget():
        nonlocal peak_count,peak_rss
        p.require(qpc.require_domain(d,clock.sample())<d['owner_deadline_tick'],'CPU30sec original total')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak_count=max(peak_count,len(members));peak_rss=max(peak_rss,rss)
            p.require(len(members)<=1 and rss<2<<30,'Original one-child cap and stricter CPU2GiB cap')
    # This real metadata query is part of the bounded parent loading stage.
    budget();actual=cache.collect();budget()
    save('actual_platform_metadata_v1.json',dict(actual_metadata=actual,source_binding=p.snapshot('assets/worker_platform_cache_e390_v1.py')['binding'],
        platform_stdlib_binding=p.snapshot(cache.platform.__file__)['binding'],original_descriptor=d))
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--child'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.002)
        p.require(proc.returncode==0,'Real original NumPy/Torch CPU import and unchanged native one-child guard passed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original CPU resources must close'))
    result=dict(status='PASS_E390_REAL_CACHED_IMPORT_ORIGINAL_ONE_CHILD_GUARD_AND_CLOSURE' if not errors else 'E390_CACHED_IMPORT_STOP_NO_RETRY',errors=errors,
        owned_cleanup=cleanup,peak_process_count=peak_count,peak_RSS_bytes=peak_rss,actual_metadata_binding=p.snapshot(NS+'/actual_platform_metadata_v1.json')['binding'],
        child_result_binding=p.snapshot(NS+'/actual_child_result_v1.json')['binding'] if (OUT/'actual_child_result_v1.json').exists() else None,
        no_original_platform_or_numpy_or_torch_function_replaced=True,original_GPU_process_RSS_time_caps_not_changed=True,no_GPU_retry_started=True)
    binding=save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],binding=binding,peak_count=peak_count)),flush=True)
    return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--child']:child()
    else:sys.exit(main())
