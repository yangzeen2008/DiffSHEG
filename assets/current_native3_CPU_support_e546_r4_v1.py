from pathlib import Path
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import current_native3_owned_runtime_e546_r4_v1 as runtime
from assets.prepare_e546_current_native3_parameter_pipeline_r4_v1 import preflight_worker as worker
p=runtime;c=p.c;NS=p.PREP;OUT=ROOT/NS;closed=runtime.closed
SOURCE='assets/current_native3_CPU_support_e546_r4_v1.py'
read=p.read;verify=p.binding_check
def bind(path):return c.snapshot(path)['binding']
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)
def owned(plan_binding,mode):
    prefix="REPLAY_CPU" if mode=="--cpu-worker" else "BOUNDARY_CPU"
    qpc,unused,closer,support=p.c.helpers();env=p.read('logs/e524_first_triplet_executor_20261020/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[];began=time.monotonic();nonce=uuid.uuid4().hex
    save(prefix+'_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding))
    def budget():
        p.c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU owner110s/STOP')
        if job is not None:
            members=job.members();p.c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One CPU child/2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(prefix+'_stdout.txt')).open('xb') as stdout,(OUT/(prefix+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([p.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),mode],cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E546_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.c.require(proc.returncode==0,'Actual CPU input/context worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    closed=bool(cleanup and p.closed(cleanup));save(prefix+'_owned_outcome_v1.json',dict(errors=errors,resources_closed=closed,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    p.c.require(not errors and closed,'CPU preflight and original native resource closure')

def guard_worker(mode):
    c.framework_free();token=read(NS+'/'+mode+'_guard_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E546_NONCE')==token['nonce'],'Original real CPU guard child')
    verify(token['runtime_binding']);first=time.monotonic_ns();stop=OUT/(mode+'_STOP.json')
    remaining=runtime.deadline_check(token['descriptor'],stop)
    save(mode+'_guard_ready_v1.json',dict(shared_remaining_seconds=remaining,child_first_monotonic_ns=first,
        original_descriptor=token['descriptor'],frameworks_imported=False))
    try:
        while True:runtime.deadline_check(token['descriptor'],stop);time.sleep(.005)
    except RuntimeError as exc:
        expected='FIRST_TRIPLET_SHARED_STOP' if mode=='STOP' else 'FIRST_TRIPLET_SHARED_OWNER_DEADLINE'
        c.require(str(exc)==expected,'Exact production stop condition observed')
        save(mode+'_guard_result_v1.json',dict(status='PASS_REAL_CPU_PRODUCTION_GUARD',condition=str(exc),
            elapsed_child_seconds=(time.monotonic_ns()-first)/1e9,owner_descriptor_unchanged=True,
            new_GPU_calls=0,new_model_calls=0,guard_implementation='assets/current_native3_owned_runtime_e546_r4_v1.py:deadline_check'))

def test_guard(mode):
    qpc,unused,closer,support=c.helpers();env=read(NS+'/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[]
    nonce=uuid.uuid4().hex;now=time.monotonic_ns();start=now if mode=='STOP' else now-2099*10**9
    descriptor=dict(clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9)
    save(mode+'_guard_token_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,descriptor=descriptor,
        runtime_binding=c.snapshot('assets/current_native3_owned_runtime_e546_r4_v1.py')['binding'],
        short_deadline_test_uses_old_start_only_for_CPU_guard_acceptance=mode=='DEADLINE'))
    began=time.monotonic();triggered=False
    def budget():
        c.require(time.monotonic()-began<5,'CPU guard test5-second cap')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<256<<20,'Guard test oneCPU/256MiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(mode+'_stdout.txt')).open('xb') as stdout,(OUT/(mode+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--guard-worker',mode],cwd=ROOT,
                env=dict(os.environ,E546_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                if mode=='STOP' and not triggered and (OUT/(mode+'_guard_ready_v1.json')).exists():
                    save(mode+'_STOP.json',dict(reason='Real cross-process CPU STOP acceptance only'));triggered=True
                time.sleep(.01)
        c.require(proc.returncode==0,'Production guard stopped in actual child as expected')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Guard test native cleanup incomplete'))
    out=save(mode+'_owned_outcome_v1.json',dict(errors=errors,owned_cleanup=cleanup,resources_closed=resources,seconds=time.monotonic()-began))
    c.require(not errors,'Production guard and actual original resource closure')
    return out

if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif sys.argv[1:]==['--boundary-worker']:worker('BOUNDARY')
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:raise SystemExit('Explicit CPU preparation only')
