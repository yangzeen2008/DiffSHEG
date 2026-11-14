"""One owned current Wayne fixed-q VJP and independent streaming CPU review."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e547_current_native3_parameter_vjp_20261020';OUT=ROOT/NS
PREP='logs/e546_current_native3_parameter_pipeline_20261020_r3'
SOURCE='assets/execute_e547_current_native3_parameter_vjp_r3_v1.py'
GPU_POINTS={'Wayne_GPU':'fixed_E521'}
WATCH={'Wayne_GPU':1230,'Wayne_CPU':450};WORK={'Wayne_GPU':1200,'Wayne_CPU':420}
ORDER=list(WATCH);CASE_INDEX={'Wayne_GPU':1,'Wayne_CPU':1}
def read(path):return json.loads((ROOT/path).read_bytes())

def role():return os.environ.get('E547_PHASE')

def relative(name):return NS+'/'+(role()+'/' if role() else '')+name

def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'One compact phase artifact')
    path=ROOT/relative(name)
    with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(relative(name))['binding']

def load(name):return read(relative(name))

def binding_check(b,budget=lambda:None):c.require(c.snapshot(b['path'],budget)['binding']==b,'Frozen first-case input '+b['path'])

def deadline_check(token,stop_path,now_ns=None):
    now=time.monotonic_ns() if now_ns is None else now_ns
    c.require(token['clock']=='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS' and token['owner_deadline_ns']-token['owner_start_ns']==2100*10**9,
        'Original2100-second owner descriptor, no legacy900/1800 cap')
    c.require(token['owner_start_ns']<=now<token['owner_deadline_ns'],'FIRST_TRIPLET_SHARED_OWNER_DEADLINE')
    c.require(not Path(stop_path).exists(),'FIRST_TRIPLET_SHARED_STOP')
    return (token['owner_deadline_ns']-now)/10**9

def verify_worker_environment(phase):
    contract=read(PREP+'/worker_environment_contract_v1.json');kind='GPU' if phase in GPU_POINTS else 'CPU'
    observed={key:os.environ.get(key) for key in contract['expected_'+kind]}
    c.require(observed==contract['expected_'+kind] and role()==phase,'Original environment before any framework import')
    return dict(phase=phase,environment=observed,frameworks_imported=False)

def owned_phase(phase,nonce):
    qpc,unused,closer,support=c.helpers();contract=read(PREP+'/worker_environment_contract_v1.json');c.verify(contract['phase_job_factory_source'])
    jobs=qpc.load_bound_module(contract['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic()
    token=read(NS+'/run_consumed_v1.json')
    def budget():
        nonlocal peak
        deadline_check(token,OUT/'STOP.json');c.require(time.monotonic()-began<WATCH[phase],'FIRST_TRIPLET_PHASE_WATCHDOG')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<(8<<30 if phase in GPU_POINTS else 2<<30),'Original single-worker phase/RSS gate')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        (OUT/phase).mkdir()
        with (OUT/(phase+'_stdout.txt')).open('xb') as stdout,(OUT/(phase+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--gpu-worker' if phase in GPU_POINTS else '--cpu-worker'],
                cwd=ROOT,env=worker_environment(phase,nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual first-case phase completed: '+phase)
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Phase native cleanup incomplete'))
    record=dict(errors=errors,owned_cleanup=cleanup,resources_closed=resources,phase_seconds=time.monotonic()-began,peak_RSS_bytes=peak)
    save(phase+'_owned_phase_outcome_v1.json',record);return record

def resource_inventory(plan):
    c.framework_free();r=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],
        capture_output=True,text=True,timeout=10,creationflags=subprocess.CREATE_NO_WINDOW)
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory);ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    import shutil
    disk=shutil.disk_usage(ROOT).free;parts=[s.strip() for s in r.stdout.strip().split(',')]
    free=int(parts[2]) if len(parts)==3 and parts[2].isdigit() else -1
    ready=r.returncode==0 and parts[:2]==[c.UUID,c.GPU_NAME] and free>=10240 and ok and memory.available>=16<<30 and disk>=16<<30
    value=dict(ready=bool(ready),host_available_bytes=int(memory.available),GPU_free_MiB=free,nvidia_stdout=r.stdout,
        nvidia_stderr=r.stderr,disk_free_bytes=disk,actual_case_consumed=False)
    path=ROOT/PREP/('runtime_resource_inventory_'+uuid.uuid4().hex+'.json')
    with path.open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,separators=(',',':'))
    return bool(ready),c.snapshot(path)['binding']

def arm(phase):
    c.framework_free();token=read(NS+'/run_consumed_v1.json');plan=read(NS+'/execution_plan_v1.json')
    c.require(phase in ORDER and role()==phase and os.environ.get('E547_NONCE')==token['nonce'] and os.getppid()==token['parent_pid'],'Original four-phase owner identity')
    binding_check(token['execution_plan_binding'])
    if phase in GPU_POINTS:
        from assets.strict_gpu_input_audit_e533_v1 import install
        split=install(plan,ROOT,c.require)
        for b in split['GPU_startup_binding_checks']:binding_check(b)
        plan=dict(plan,small_inputs=split['GPU_post_small_input_checks'])
    else:
        for b in plan['worker_bindings']:binding_check(b)
    deadline_check(token,OUT/'STOP.json')
    spec=plan['case_specs'][CASE_INDEX[phase]]
    plan=dict(plan,case=spec['condition_case'],generation_inputs_binding=spec['generation_inputs_binding'],scoring_only_inputs_binding=spec['scoring_only_inputs_binding'],generation_field_keys=spec['generation_field_keys'])
    plan['GPU_input_bindings']=[b for b in plan['GPU_input_bindings'] if b['path']!=plan['original_Wayne_generation_binding']['path']]+[spec['generation_inputs_binding'],spec['fixed_primal_reference_binding']]
    return plan

def worker_environment(phase,nonce):
    return dict(os.environ,E547_NONCE=nonce,E547_PHASE=phase,CUDA_VISIBLE_DEVICES=c.UUID if phase in GPU_POINTS else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')

def require_phase_closed(phase):
    out=read(NS+'/'+phase+'_owned_phase_outcome_v1.json');receipt=read(NS+'/'+phase+'/GPU_worker_result_v1.json')
    c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']) and receipt['source_probe_restored'],'Original GPU resources closed and source restored')
    c.require(receipt['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),1600) and receipt['new_parameter_VJPs']==1,'Only one complete current pullback')
    for k in ('raw_binding','capture_binding','construction_binding'):binding_check(receipt[k])
    return receipt

def independent_readback(plan):
    from assets.finalize_e400_composite_output_v1 import arrays
    from assets.current_native3_parameter_review_e546_v1 import compare
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    exits=[]
    for phase in ORDER:
        out=read(NS+'/'+phase+'_owned_phase_outcome_v1.json')
        c.require(not out['errors'] and closed(out['owned_cleanup']) and out['resources_closed'],'All original phase resources closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    gpu=require_phase_closed('Wayne_GPU');cpu=read(NS+'/Wayne_CPU/CPU_review_v1.json');binding_check(cpu['details_binding'])
    result=read(cpu['details_binding']['path']);review=compare(result,read(plan['stable_adjoint_reference_binding']['path']),c.require)
    binding_check(gpu['map_row']['binding']);c.require(cpu['map_binding']==gpu['map_row']['binding'],'One identical full map')
    raw=arrays(gpu['raw_binding']['path']);reference=arrays(plan['case_specs'][1]['fixed_primal_reference_binding']['path'])
    q=arrays(plan['native3_array_binding']['path'])
    for key,(shape,value,dtype) in reference.items():
        a=raw['primal_'+key[len('fixed_candidate_'):]];c.require(a[0]==shape and a[2]==dtype and a[1].tobytes()==value.tobytes(),'Parent every13 byte/dtype exact')
    for key in ('cotangent','independent_cotangent'):c.require(raw[key]==q[key] or raw[key][1].tobytes()==q[key][1].tobytes(),'Parent saved output seed unchanged')
    c.require(gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521'] and gpu['temporary_point_unchanged'],'Same original fixed point after AD')
    deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
    return save('independent_current_parameter_VJP_readback_v1.json',dict(status='PASS_ONE_CURRENT_NATIVE3_PARAMETER_VJP',review=review,
        original_process_exit_facts=exits,full_gradient_map_binding=gpu['map_row']['binding'],parameter_VJPs=1,parameter_gradient_admitted=True,
        new_parameter_directions=0,new_unique_parameter_points=0,optimizer_updates=0,training_admitted=False,quality='NOT_EVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'One named current pullback, no automatic retry')
    scope=read(PREP+'/next_one_current_parameter_VJP_scope_v1.json')
    for b in scope['input_bindings']:binding_check(b)
    plan=read(scope['prepared_plan_binding']['path']);ready=read(scope['preflight_binding']['path'])
    c.require(ready['ready_for_one_current_parameter_VJP'] and plan['owner_seconds']==2100,'Actual CPU preparation delivered')
    ok,inventory=resource_inventory(plan)
    if not ok:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_CASE_CONSUMED',inventory_binding=inventory)));return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);start=time.monotonic_ns();nonce=uuid.uuid4().hex
    save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,
        clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9,automatic_retries=0))
    errors=[];completed=[];independent=None
    for i,phase in enumerate(ORDER):
        try:
            c.require(deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')>=sum(WORK[x] for x in ORDER[i:])+150,'Reserve all remaining work and cleanup')
            for b in plan['parent_integrity_bindings']:binding_check(b)
            outcome=owned_phase(phase,nonce)
            for b in plan['parent_integrity_bindings']:binding_check(b)
            c.require(not outcome['errors'] and outcome['resources_closed'],'Current phase complete and original resources closed');completed.append(phase)
        except BaseException as exc:errors.append(dict(phase=phase,type=type(exc).__name__,message=str(exc)));break
    if not errors:
        try:independent=independent_readback(plan)
        except BaseException as exc:errors.append(dict(stage='independent_readback',type=type(exc).__name__,message=str(exc)))
    save('actual_outcome_v1.json',dict(status='PASS_ONE_CURRENT_NATIVE3_PARAMETER_VJP' if not errors else 'STOP_CURRENT_NATIVE3_PARAMETER_VJP_NO_RETRY',
        errors=errors,completed_phases=completed,independent_binding=independent,owner_seconds=(time.monotonic_ns()-start)/1e9,
        new_unique_parameter_points=0,new_parameter_directions=0,optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_outcome_v1.json')));return int(bool(errors))
