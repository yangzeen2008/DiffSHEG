from pathlib import Path
import ast,copy,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import strict_common_anchor_runtime_e537_v1 as runtime
from assets.finalize_e431_screen23_v1 import closed
p=runtime;c=p.c;NS=p.PREP;OUT=ROOT/NS
SOURCE='assets/direction01_CPU_support_e537_v1.py'
read=p.read;verify=p.binding_check
def bind(path):return c.snapshot(path)['binding']
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)

def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/REPLAY_CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E537_NONCE')==token['nonce'] and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Owned CPU replay identity')
    for b in plan['bindings']:verify(b)
    original=read(plan['original_plan_binding']['path']);forbidden={str((ROOT/x).resolve()).casefold() for x in original['blocked_parameter_paths']}
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU child/network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'No checkpoint or parameter map reads')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(original['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not torch.cuda.is_initialized() and not (OUT/'STOP.json').exists()
            and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU90s/2GiB/no model/no CUDA/STOP')
    def arrays(b):
        verify(b)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read(original['original_runtime_protocol_binding']['path']),budget)
    from assets.case_response_e530_v1 import review
    from assets.saved_output_proxy_e433_v1 import validate_capture
    from assets.prepare_e528_two_case_contract_r2_v1 import project
    topology=read(original['physical_template_binding']['path']);physical=read(original['physical_plan_binding']['path'])
    bank=arrays(physical['inputs']['bank']['binding']);score={k:bank[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std')}
    score['gt_normalized']=bank['gt_normalized'][:1,:64].copy()
    catalog=read(original['direction_catalog_binding']['path']);captured=arrays(catalog['directions'][1]['JVP_capture_binding'])
    primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')};validate_capture(np,captured,primal,c.require)
    old_arrays=arrays(physical['inputs']['arrays']['binding']);old_native=read(physical['inputs']['anchor_native']['binding']['path'])['profiles']['anchor_E346']
    case=project('HISTORICAL_SCOTT_E346_DIRECTION01_REPLAY_ONLY',topology,physical['inputs']['anchor_native']['binding'],catalog['directions'][1]['JVP_capture_binding'],'HISTORICAL_ONLY_NOT_E521')
    values=[row['base'] for row in topology['primitive_rows']];rules=read(plan['response_numeric_binding']['path'])
    result=review(np,torch,captured,score,case,topology,dict(native_guard_rows=topology['native173_original_direct_guards']),rules,old_native,values,budget,c.require)
    native_index={r['metric']:i for i,r in enumerate(topology['native173_original_direct_guards'])};errors=[];primitive_errors=[]
    for row in result['native_rows']:
        i=native_index[row['metric']]
        for name,key in (('plus','native_plus'),('minus','native_minus')):
            want=float(old_arrays[key][i,1]);got=row[name+'_derivative'];error=abs(got-want)
            c.require(error<=rules['slope_abs']+rules['slope_rel']*abs(want),'All346 historical signed native responses equal original direction1');errors.append(error)
    for i,row in enumerate(result['primitive_rows']):
        want=float(old_arrays['primitive_response'][i,1]);error=abs(row['plus_derivative']-want)
        c.require(error<=rules['slope_abs']+rules['slope_rel']*abs(want),'All5985 historical primitive responses equal original direction1');primitive_errors.append(error)
    for b in plan['bindings']:verify(b)
    from assets import common_anchor_direction01_e537_v1 as adapter
    tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')}
    rejection=[]
    for spec in adapter.design(ROOT,c.require)['case_specs']:
        reference=adapter.load_reference(root=ROOT,np=np,require=c.require,case_id=spec['case_id'])
        error=None
        try:adapter.validate_capture(np=np,primal=primal,tangent=tangent,archived=reference,require=c.require)
        except (RuntimeError,ValueError,AssertionError) as exc:error=str(exc)
        c.require(error is not None,'Historical direction1 must not pass either current E521 primal reference')
        rejection.append(dict(case_id=spec['case_id'],rejected=True,message=error))
    save('CPU_historical_direction01_current_reference_rejections_v1.json',dict(cases=rejection,new_network_AD_calls=0))
    budget();save('CPU_actual_historical_direction01_replay_v1.json',dict(status='PASS_REAL_HISTORICAL_DIRECTION01_CASE_RESPONSE_REPLAY',
        native_values=173,native_signed_responses=346,physical_primitive_responses=5985,physical_sides=11970,OR_alternatives=13680,
        maximum_native_response_error=max(errors),maximum_primitive_response_error=max(primitive_errors),
        original_numeric_rules_binding=plan['response_numeric_binding'],historical_anchor_not_relabelled_as_E521=True,
        both_Torch_output_geometry_and_independent_SO3_reviewed=True,CPU_output_geometry_dual_levels=1,
        new_network_AD_calls=0,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak))

def boundary_worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/BOUNDARY_CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E537_NONCE')==token['nonce'] and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Actual strict-boundary CPU child')
    target=read(plan['prepared_plan_binding']['path'])
    # Exactly the production installer, before any scientific startup hashes.
    from assets.strict_gpu_input_audit_e533_v1 import install
    split=install(target,ROOT,c.require)
    for b in split['GPU_startup_binding_checks']:verify(b)
    for row in target['sources']+target['protected']+split['GPU_post_small_input_checks']:c.verify(row)
    denials=[]
    for b in split['CPU_only_bindings']:
        error=None
        try:
            with (ROOT/b['path']).open('rb') as f:f.read(1)
        except RuntimeError as exc:error=str(exc)
        c.require(error=='STRICT_GPU_DENIED_INPUT_OPEN','Every actual scoring/archived file blocked before any byte read')
        denials.append(dict(binding=b,denied_before_read=True))
    c.framework_free();c.require(time.monotonic()-began<30 and len(denials)==6,'Real six-file boundary test, no framework/model')
    save('CPU_actual_read_boundary_review_v1.json',dict(status='PASS_PRODUCTION_STRICT_AUDIT_AND_REAL_INPUT_LISTS',
        startup_bindings_checked=len(split['GPU_startup_binding_checks']),postcheck_rows_checked=len(target['sources']+target['protected']+split['GPU_post_small_input_checks']),
        actual_denied_file_opens=denials,production_installer_used=True,no_checkpoint_or_parameter_map_content_read=True,
        no_framework_or_model_imported=True,new_GPU_calls=0,CPU_seconds=time.monotonic()-began))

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
                env=dict(os.environ,**env['expected_CPU'],E537_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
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
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E537_NONCE')==token['nonce'],'Original real CPU guard child')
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
            new_GPU_calls=0,new_model_calls=0,guard_implementation='assets/strict_common_anchor_runtime_e537_v1.py:deadline_check'))

def test_guard(mode):
    qpc,unused,closer,support=c.helpers();env=read(NS+'/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[]
    nonce=uuid.uuid4().hex;now=time.monotonic_ns();start=now if mode=='STOP' else now-2099*10**9
    descriptor=dict(clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9)
    save(mode+'_guard_token_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,descriptor=descriptor,
        runtime_binding=c.snapshot('assets/strict_common_anchor_runtime_e537_v1.py')['binding'],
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
                env=dict(os.environ,E537_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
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
    elif sys.argv[1:]==['--boundary-worker']:boundary_worker()
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:raise SystemExit('Explicit CPU worker only')
