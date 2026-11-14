"""One future owned CPU proof search; no parameter-coordinate solve or GPU."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
from assets.five_column_affine_proof_e571_v1 import refine_weights,verify_obstruction
NS='logs/e575_wayne_necessary_obstruction_20261020';OUT=ROOT/NS
PREP='logs/e575_wayne_proof_preflight_20261020'
SOURCE='assets/execute_e575_wayne_obstruction_v1.py'
read=lambda path:json.loads((ROOT/path).read_bytes())
bind=lambda path:c.snapshot(path)['binding']


def check(b):c.require(bind(b['path'])==b,'Frozen CPU proof input '+b['path'])


def save(folder,name,value):
    with (folder/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return bind((folder/name).relative_to(ROOT).as_posix())


def deadline(token,stop):
    now=time.monotonic_ns()
    c.require(token['owner_deadline_ns']-token['owner_start_ns']==120*10**9,'Original120-second CPU owner')
    c.require(token['owner_start_ns']<=now<token['owner_deadline_ns'],'CPU_PROOF_OWNER_DEADLINE')
    c.require(not stop.exists(),'CPU_PROOF_STOP')


def owned(folder,prefix,args,token,env,guard=False):
    qpc,unused,closer,support=c.helpers();jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding'])
    job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();triggered=False
    def budget():
        nonlocal peak,triggered
        c.require(time.monotonic()-began<(5 if guard else 100),'CPU owner phase watchdog')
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
                env=dict(os.environ,**env['expected_CPU'],E575_NONCE=token['nonce'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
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
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E575_NONCE')==token['nonce'],'Original CPU guard identity')
    check(token['executor_binding']);stop=folder/(mode+'_guard_STOP.json');deadline(token,stop)
    save(folder,mode+'_guard_ready_v1.json',dict(original_descriptor=token,framework_imported=False))
    try:
        while True:deadline(token,stop);time.sleep(.005)
    except RuntimeError as exc:
        expected='CPU_PROOF_STOP' if mode=='STOP' else 'CPU_PROOF_OWNER_DEADLINE'
        c.require(str(exc)==expected,'Exact production guard condition')
        save(folder,mode+'_guard_result_v1.json',dict(status='PASS_ACTUAL_CPU_PRODUCTION_GUARD',condition=str(exc),solver_calls=0,new_GPU_calls=0))


def test_guard(mode,environment):
    start=time.monotonic_ns()-(119*10**9 if mode=='DEADLINE' else 0)
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+120*10**9,executor_binding=bind(SOURCE))
    save(ROOT/PREP,mode+'_guard_token_v1.json',token)
    out=owned(ROOT/PREP,mode,['--guard-worker',mode],token,environment,True)
    c.require(not out['errors'] and out['resources_closed'],'Actual CPU production STOP/deadline resources closed')


def worker():
    c.framework_free();token=read(NS+'/run_consumed_v1.json');check(token['plan_binding']);plan=read(token['plan_binding']['path'])
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E575_NONCE')==token['nonce']
        and sys.flags.isolated==sys.flags.no_site==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Isolated original CPU proof worker')
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No proof worker children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pth','.pt'),'No model, parameter map or output-array reads')
    sys.addaudithook(audit)
    for b in plan['input_bindings']:check(b)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,scipy,psutil
    from scipy.optimize import linprog
    from fractions import Fraction as F
    began=time.monotonic();process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline(token,OUT/'STOP.json')
        c.require(time.monotonic()-began<90 and peak<2<<30 and not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules),'CPU90s/2GiB/no model or CUDA framework')
    protocol=plan['protocol'];c.require(scipy.__version__==protocol['scipy_version'],'Frozen SciPy implementation')
    bank=read(plan['exact_contract_binding']['path']);rows=bank['conjunction_rows']
    from assets.e575_wayne_contract_v1 import verify_selection
    original_binding=plan['original_full_contract_binding'];check(original_binding)
    verify_selection(bank,read(original_binding['path']),original_binding)
    c.require(len(rows)==13583 and len(bank['OR_groups'])==7 and sum(len(g['alternatives']) for g in bank['OR_groups'])==13680,'All unchanged Wayne necessary rows and OR alternatives preserved')
    c.require(bank['columns']==['existing_direction0','existing_direction1','current_Wayne_native3_negative_gradient','current_shared_native4_negative_rounded_sum_gradient','current_retained_Scott_native4_negative_gradient'],'Exactly frozen five measured column identities')
    constants=[];derivatives=[]
    for i,row in enumerate(rows):
        if i%256==0:budget()
        c.require(len(row['slack_derivatives_exact'])==5,'Exactly five measured coordinates')
        constants.append(float(F(row['constant_exact'])));derivatives.append([float(F(x)) for x in row['slack_derivatives_exact']])
    base=np.asarray(constants,dtype=np.float64);G=np.asarray(derivatives,dtype=np.float64)
    scales=np.maximum(1.0,np.maximum(np.abs(base),np.max(np.abs(G),axis=1)))
    scaled=G/scales[:,None];columns=np.maximum(1e-12,np.max(np.abs(scaled),axis=0))
    equality=np.vstack([(scaled/columns).T,np.ones(len(rows))]);rhs=np.asarray([0.,0.,0.,0.,0.,1.])
    budget();started=time.monotonic()
    save(OUT,'solver_call_consumed_v1.json',dict(maximum_solver_calls=1,actual_call_index=1,owner_nonce=token['nonce']))
    answer=linprog(base/scales,A_eq=equality,b_eq=rhs,bounds=(0,None),method=protocol['method'],options=protocol['options'])
    seconds=time.monotonic()-started;budget()
    support=np.flatnonzero(answer.x>0).tolist() if answer.x is not None else []
    discovery=save(OUT,'numerical_proof_support_discovery_v1.json',dict(status='NUMERICAL_DISCOVERY_NOT_EXACT_ADMISSION',
        solver_status=int(answer.status),solver_success=bool(answer.success),message=str(answer.message),solver_seconds=seconds,
        objective=float(answer.fun) if answer.fun is not None else None,strictly_positive_support_indices=support,
        new_solver_calls=1,parameter_coordinate_variables=0,numpy_version=np.__version__,scipy_version=scipy.__version__))
    certificate=None;reason='No successful strictly negative numerical support of at most6 rows'
    if answer.success and answer.fun is not None and answer.fun<0 and 0<len(support)<=6:
        try:
            selected=[rows[i] for i in support];certificate=verify_obstruction(selected,refine_weights(selected));reason=None
        except (ValueError,ArithmeticError) as exc:reason=str(exc)
    proof=None
    if certificate is not None:
        proof=save(OUT,'exact_necessary_conjunction_obstruction_v1.json',dict(status='EXACT_SAVED_LOCAL_FIVE_COLUMN_OBSTRUCTION',
            contract_binding=plan['exact_contract_binding'],original_full_contract_binding=original_binding,
            original_case_index=1,original_joint_support_indices=[bank['selection_lineage']['original_conjunction_positions'][i] for i in support],
            support_indices=support,support_rows=[rows[i] for i in support],**certificate))
    for b in plan['input_bindings']:check(b)
    budget();save(OUT,'CPU_worker_result_v1.json',dict(status='EXACT_SAVED_LOCAL_MODEL_OBSTRUCTION' if proof else 'UNDECIDED_NO_EXACT_OBSTRUCTION',
        numerical_discovery_binding=discovery,exact_proof_binding=proof,reason_if_undecided=reason,new_solver_calls=1,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0,
        full_model_feasibility_not_asserted=True,finite_or_full_space_infeasibility_not_asserted=True))


def run():
    c.framework_free();c.require(not OUT.exists(),'One named CPU attempt, no automatic retry')
    ready=read(PREP+'/next_one_CPU_obstruction_execution_scope_v1.json')
    for b in ready['input_bindings']:check(b)
    plan=read(ready['plan_binding']['path']);environment=read(plan['environment_binding']['path'])
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=Memory();m.length=ctypes.sizeof(m)
    c.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)),'Current available CPU host memory')
    if m.available<3<<30:print(json.dumps(dict(status='CPU_RESOURCE_NOT_READY_NO_ATTEMPT',available_bytes=int(m.available))));return 3
    OUT.mkdir();save(OUT,'execution_plan_v1.json',plan);start=time.monotonic_ns()
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+120*10**9,
        plan_binding=bind(NS+'/execution_plan_v1.json'),available_host_bytes_at_start=int(m.available))
    save(OUT,'run_consumed_v1.json',token);out=owned(OUT,'CPU',['--worker'],token,environment)
    errors=list(out['errors']);result=None
    if not errors and out['resources_closed']:
        try:
            result=read(NS+'/CPU_worker_result_v1.json')
            for b in plan['input_bindings']:check(b)
            if result['exact_proof_binding']:
                check(result['exact_proof_binding']);proof=read(result['exact_proof_binding']['path']);bank=read(plan['exact_contract_binding']['path'])
                support=[bank['conjunction_rows'][i] for i in proof['support_indices']]
                c.require(support==proof['support_rows'],'Independent original rows')
                again=verify_obstruction(support,proof['proof_weights_exact'])
                c.require(all(proof[k]==v for k,v in again.items()),'Independent exact proof admission')
            deadline(token,OUT/'STOP.json')
        except BaseException as exc:errors.append(dict(stage='independent_readback',message=str(exc)))
    status='STOP_CPU_PROOF_NO_RETRY' if errors else result['status'] if result else 'STOP_CPU_PROOF_NO_RETRY'
    save(OUT,'actual_outcome_v1.json',dict(status=status,errors=errors,resources_closed=out['resources_closed'],owner_seconds=(time.monotonic_ns()-start)/1e9,
        new_solver_calls=result['new_solver_calls'] if result else None,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_outcome_v1.json')));return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:raise SystemExit('Explicit owned CPU proof entry only')
