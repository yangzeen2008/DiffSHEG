"""One bounded real CPU import, recording its original transient subprocesses."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e389_third_directions_v1 as b
p=b.p
NS='logs/e390_import_resource_diagnosis_20261018';OUT=ROOT/NS
SOURCE='assets/audit_e390_import_processes_v1.py'


def save(name,value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return p.snapshot(NS+'/'+name)['binding']


def child():
    p.common.framework_free();sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import traceback
    events=[]
    with (OUT/'actual_import_audit_events_v1.ndjson').open('x',encoding='utf8') as f:
        def audit(event,args):
            if event not in ('subprocess.Popen','os.system'):return
            row=dict(event=event,executable=str(args[0]),arguments=str(args[1]) if len(args)>1 else None,
                stack=[dict(file=x.filename,line=x.lineno,name=x.name,text=x.line) for x in traceback.extract_stack(limit=22)[:-1]])
            events.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
        sys.addaudithook(audit)
        import numpy as np
        import torch
        p.require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','datasets','trainers') for k in sys.modules),'Real CPU import only; no CUDA context or model')
        save('actual_import_child_result_v1.json',dict(status='PASS_REAL_NUMPY_TORCH_CPU_IMPORT_NO_CUDA_MODEL',
            pid=os.getpid(),native_birth_100ns=p.common.native_birth()[0],numpy_version=np.__version__,torch_version=torch.__version__,
            CUDA_initialized=torch.cuda.is_initialized(),subprocess_events=events,model_calls=0,new_parameter_points=0))


def main():
    p.common.framework_free();p.require(not OUT.exists(),'Fresh once-only CPU diagnosis');OUT.mkdir()
    save('CPU_plan_v1.json',dict(source_binding=p.snapshot(SOURCE)['binding'],scope='One real installed NumPy/Torch CPU import, observe subprocess audit stack and original owned descendants. No mocked callback, CUDA initialization, network model, new point, or GPU retry.',
        total_seconds=30,CPU_RSS_bytes=2<<30,diagnostic_maximum_owned_processes=4,
        diagnostic_cap_not_a_change_to_original_GPU_single_child_limit=True,
        torch_init_binding=p.snapshot('.venv/Lib/site-packages/torch/__init__.py')['binding']))
    qpc,jobs,closer,support,clock,d=b.make_clock(30);job=proc=cleanup=construction=None;errors=[];samples=[];seen={};peak_rss=peak_count=0
    def budget():
        nonlocal peak_rss,peak_count
        p.require(qpc.require_domain(d,clock.sample())<d['owner_deadline_tick'] and not (OUT/'STOP.json').exists(),'Original CPU30sec/STOP')
        if job is not None:
            members=job.members();rss=sum(r['rss_bytes'] for r in members.values());peak_rss=max(peak_rss,rss);peak_count=max(peak_count,len(members))
            p.require(len(members)<=4 and rss<2<<30,'CPU diagnostic4 process/2GiB cap, not original GPU admission')
            if len(members)>1 and len(samples)<50:samples.append(dict(sample=clock.sample(),members=members))
            for pid in members:
                if pid in seen:continue
                seen[pid]=dict(pid=pid)
                try:
                    import ctypes
                    # Parent module remains framework-free; psutil only inspects original Job members.
                    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
                    target=psutil.Process(pid)
                    seen[pid].update(name=target.name(),exe=target.exe(),cmdline=target.cmdline(),parent_pid=target.ppid(),create_time=target.create_time())
                except BaseException as exc:seen[pid]['observation_error']=dict(type=type(exc).__name__,message=str(exc))
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--child'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.002)
        p.require(proc.returncode==0,'Actual CPU import completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original CPU import process/Job/handle must close'))
    result=dict(status='PASS_E390_ACTUAL_CPU_IMPORT_SUBPROCESS_OBSERVATIONS_CLOSED' if not errors else 'E390_CPU_IMPORT_STOP_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,original_descriptor=d,actual_members=list(seen.values()),multi_process_samples=samples,
        peak_process_count=peak_count,peak_RSS_bytes=peak_rss,
        child_result_binding=p.snapshot(NS+'/actual_import_child_result_v1.json')['binding'] if (OUT/'actual_import_child_result_v1.json').exists() else None,
        original_GPU_guard_not_relaxed=True,no_GPU_retry_started=True)
    binding=save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],binding=binding,peak_count=peak_count,actual_members=list(seen.values()))),flush=True)
    return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--child']:child()
    else:sys.exit(main())
