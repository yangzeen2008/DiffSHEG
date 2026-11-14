"""Owned two-case CPU output-only AD and independent no-Torch readback."""
from pathlib import Path
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e565_two_case_mixed5_output_cotangent_20261020_r2';OUT=ROOT/NS
PREP='logs/e565_mixed5_CPU_preflight_20261020_r2'
SOURCE='assets/execute_e565_two_case_mixed5_cotangent_r2_v1.py'
read=lambda path:json.loads((ROOT/path).read_bytes())
bind=lambda path:c.snapshot(path)['binding']
def check(b):c.require(bind(b['path'])==b,'Frozen CPU output input '+b['path'])
def save(folder,name,value):
    with (folder/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return bind((folder/name).relative_to(ROOT).as_posix())


def deadline(token,stop):
    now=time.monotonic_ns()
    c.require(token['owner_deadline_ns']-token['owner_start_ns']==180*10**9,'Original180-second CPU owner')
    c.require(token['owner_start_ns']<=now<token['owner_deadline_ns'],'CPU_PROOF_OWNER_DEADLINE')
    c.require(not stop.exists(),'CPU_PROOF_STOP')

def owned(folder,prefix,args,token,env,guard=False):
    qpc,unused,closer,support=c.helpers();jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding'])
    job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();triggered=False
    def budget():
        nonlocal peak,triggered
        c.require(time.monotonic()-began<(5 if guard else 20 if prefix=='READBACK' else 150),'CPU owner phase watchdog')
        if not guard:deadline(token,folder/'STOP.json')
        if job is not None:
            members=job.members();peak=max(peak,sum(r['rss_bytes'] for r in members.values()))
            c.require(len(members)<=1 and peak<(256<<20 if guard else 2<<30),'One CPU child and RSS cap')
        if guard and prefix=='STOP' and not triggered and (folder/'STOP_guard_ready_v1.json').exists():
            save(folder,'STOP_guard_STOP.json',dict(reason='Actual production CPU STOP preflight'));triggered=True
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (folder/(prefix+'_stdout.txt')).open('xb') as stdout,(folder/(prefix+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE)]+args,cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E565_R2_NONCE=token['nonce'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.01 if guard else .1)
        c.require(proc.returncode==0,'Actual original CPU worker returned0')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    result=dict(errors=errors,owned_cleanup=cleanup,resources_closed=bool(cleanup and closed(cleanup)),
        peak_RSS_bytes=peak,phase_seconds=time.monotonic()-began)
    save(folder,prefix+'_owned_outcome_v1.json',result);return result

def guard_worker(mode):
    c.framework_free();folder=ROOT/PREP;token=read(PREP+'/'+mode+'_guard_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E565_R2_NONCE')==token['nonce'],'Original CPU guard identity')
    check(token['executor_binding']);stop=folder/(mode+'_guard_STOP.json');deadline(token,stop)
    save(folder,mode+'_guard_ready_v1.json',dict(original_descriptor=token,framework_imported=False))
    try:
        while True:deadline(token,stop);time.sleep(.005)
    except RuntimeError as exc:
        expected='CPU_PROOF_STOP' if mode=='STOP' else 'CPU_PROOF_OWNER_DEADLINE'
        c.require(str(exc)==expected,'Exact production guard condition')
        save(folder,mode+'_guard_result_v1.json',dict(status='PASS_ACTUAL_CPU_PRODUCTION_GUARD',condition=str(exc),solver_calls=0,new_GPU_calls=0))

def test_guard(mode,environment):
    start=time.monotonic_ns()-(179*10**9 if mode=='DEADLINE' else 0)
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+180*10**9,executor_binding=bind(SOURCE))
    save(ROOT/PREP,mode+'_guard_token_v1.json',token)
    out=owned(ROOT/PREP,mode,['--guard-worker',mode],token,environment,True)
    c.require(not out['errors'] and out['resources_closed'],'Actual CPU production STOP/deadline resources closed')


def archive_worker():
    c.framework_free();plan=read(PREP+'/preparation_plan_v1.json');token=read(PREP+'/archive_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E565_R2_NONCE')==token['nonce'],'Original CPU archive policy preflight')
    from assets.cpu_archive_boundary_e555_v1 import install
    target=ROOT/PREP/'actual_reference_copy_v1.npz'
    policy=install(ROOT,plan['array_bindings'],target,plan['blocked_parameter_paths'],c.require)
    for b in plan['input_bindings']:check(b)
    rejected=[]
    actions=[('input_write',ROOT/plan['array_bindings'][0]['path'],'ab'),
        ('unlisted_array',ROOT/PREP/'not_declared_v1.npz','rb'),
        ('unlisted_numpy',ROOT/PREP/'not_declared_v1.npy','rb'),
        ('parameter_map',ROOT/'logs/e547_current_native3_parameter_vjp_20261020/Wayne_GPU/native3_parameter_gradients.bin','rb'),
        ('wrong_output',ROOT/PREP/'not_declared_output_v1.npz','xb')]
    for label,path,mode in actions:
        try:
            with path.open(mode):pass
        except RuntimeError as exc:rejected.append(dict(check=label,reason=str(exc)))
        else:raise RuntimeError('Actual archive boundary failed '+label)
    original=plan['array_bindings'][0];check(original);raw=(ROOT/original['path']).read_bytes()
    with target.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    c.require(target.read_bytes()==raw,'Actual original reference copy byte exact after exclusive write/readback')
    try:
        with target.open('xb'):pass
    except RuntimeError as exc:rejected.append(dict(check='duplicate_output',reason=str(exc)))
    else:raise RuntimeError('Exclusive output second creation admitted')
    check(original);deadline(token,ROOT/PREP/'STOP.json')
    save(ROOT/PREP,'archive_boundary_preflight_result_v1.json',dict(status='PASS_E565_ACTUAL_BINARY_ARCHIVE_POLICY',
        policy=policy,actual_reference_binding=original,exclusive_copy_binding=bind(target.relative_to(ROOT).as_posix()),
        denied_operations=rejected,CPU_output_AD_calls=0,new_GPU_calls=0))


def worker(readback=False,numeric=False):
    c.framework_free();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/run_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E565_R2_NONCE')==token['nonce']
        and sys.flags.isolated==sys.flags.no_site==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Original isolated CPU output worker')
    check(token['plan_binding'])
    from assets.cpu_archive_boundary_e555_v1 import install
    install(ROOT,plan['array_bindings'],OUT/'two_case_mixed5_output_cotangent_arrays_v1.npz',plan['blocked_parameter_paths'],c.require,readback=readback)
    for b in plan['input_bindings']:check(b)
    from assets.mixed_output_worker_e565_r2_v1 import run as compute
    compute(sys.modules[__name__],plan,token,readback=readback,preflight_only=numeric)


def run():
    c.framework_free();c.require(not OUT.exists(),'One named CPU output-AD attempt, no automatic retry')
    ready=read(PREP+'/ready_one_CPU_mixed5_execution_scope_v1.json')
    for b in ready['input_bindings']:check(b)
    plan=read(ready['plan_binding']['path']);environment=read(plan['environment_binding']['path'])
    import ctypes
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory)
    c.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)),'Current host available memory')
    if memory.available<3<<30:
        print(json.dumps(dict(status='CPU_RESOURCE_NOT_READY_NO_ATTEMPT',available_bytes=int(memory.available))));return 3
    OUT.mkdir();plan_binding=save(OUT,'CPU_plan_v1.json',plan);start=time.monotonic_ns()
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+180*10**9,
        plan_binding=plan_binding,available_host_bytes_at_start=int(memory.available))
    save(OUT,'run_consumed_v1.json',token);outcomes=[];errors=[]
    for phase,args in (('AD',['--cpu-worker']),('READBACK',['--readback-worker'])):
        c.require((token['owner_deadline_ns']-time.monotonic_ns())/1e9>=(150 if phase=='AD' else 30),'Reserve full remaining workers and cleanup')
        result=owned(OUT,phase,args,token,environment);outcomes.append(result)
        if result['errors'] or not result['resources_closed']:
            errors.extend(result['errors'] or [dict(message='Original resources not all closed')]);break
    if not errors:
        try:
            worker_result=read(NS+'/CPU_worker_result_v1.json');review=read(NS+'/independent_arrays_and_pairs_readback_v1.json')
            for b in plan['input_bindings']+[worker_result['array_binding'],worker_result['seed_binding']]:check(b)
            c.require(worker_result['CPU_output_AD_calls']==1 and review['CPU_output_AD_calls']==0 and not review['Torch_imported'],'Exactly one joint CPU output AD and fresh independent no-Torch readback')
            deadline(token,OUT/'STOP.json')
        except BaseException as exc:errors.append(dict(stage='independent_delivery',message=str(exc)))
    outcome=dict(status='STOP_CPU_MIXED5_NO_RETRY' if errors else 'COMPLETE_TWO_CASE_MIXED5_OUTPUT_AD_AND_INDEPENDENT_READBACK',
        errors=errors,owner_seconds=(time.monotonic_ns()-start)/1e9,resources_closed=all(r['resources_closed'] for r in outcomes),
        owned_phases=len(outcomes),CPU_output_AD_calls=1 if (OUT/'output_AD_call_consumed_v1.json').exists() else 0,
        new_parameter_VJPs=0,new_GPU_calls=0,new_parameter_points=0,new_parameter_directions=0,new_coefficients=0,optimizer_updates=0)
    save(OUT,'actual_outcome_v1.json',outcome);print(json.dumps(outcome));return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--cpu-worker']:worker()
    elif sys.argv[1:]==['--readback-worker']:worker(True)
    elif sys.argv[1:]==['--archive-worker']:archive_worker()
    elif sys.argv[1:]==['--numeric-worker']:
        NS=PREP;OUT=ROOT/NS;worker(numeric=True)
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:raise SystemExit('Explicit owned CPU mixed5 entry only')

