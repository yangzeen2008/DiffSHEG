"""Derive the case-aware owned pipeline from the already measured E547 body."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
RUNTIME='assets/two_case_native4_owned_runtime_e556_v1.py'
TARGET='assets/execute_e557_two_case_native4_parameter_vjp_v1.py'


def function(path,name):
    source=(ROOT/path).read_text('utf8');node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return '\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])+'\n'


def build():
    old='assets/current_native3_owned_runtime_e546_r4_v1.py'
    header='''"""Owned same-E521 Scott/Wayne parameter VJPs and shared stable CPU review."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e557_two_case_native4_parameter_vjp_20261020';OUT=ROOT/NS
PREP='logs/e556_two_case_parameter_pipeline_20261020'
SOURCE='assets/execute_e557_two_case_native4_parameter_vjp_v1.py'
GPU_POINTS={'Scott_GPU':'fixed_E521','Wayne_GPU':'fixed_E521'}
WATCH={'Scott_GPU':1230,'Wayne_GPU':1230,'SHARED_CPU':930}
WORK={'Scott_GPU':1200,'Wayne_GPU':1200,'SHARED_CPU':900}
ORDER=list(WATCH);CASE_INDEX={'Scott_GPU':0,'Wayne_GPU':1}
'''
    parts='\n'.join(function(old,n) for n in ('read','role','relative','save','load','binding_check','deadline_check','verify_worker_environment','owned_phase','resource_inventory','worker_environment'))
    parts=parts.replace('E547_','E557_').replace('2100*10**9','3600*10**9').replace('Original2100-second','Original3600-second')
    runtime=header+parts+RUNTIME_TAIL
    source=(ROOT/'assets/execute_e547_current_native3_parameter_vjp_r4_v1.py').read_text('utf8')
    gpu=function('assets/execute_e547_current_native3_parameter_vjp_r4_v1.py','gpu_worker')
    gpu=gpu.replace('assets.current_native3_parameter_vjp_e546_v1','assets.case_native4_parameter_vjp_e556_v1')
    gpu=gpu.replace('native3_parameter_gradients.bin','native4_parameter_gradients.bin').replace('COMPLETE_ONE_CURRENT_NATIVE3_VJP_UNADMITTED','COMPLETE_ONE_CASE_NATIVE4_VJP_UNADMITTED')
    gpu=gpu.replace("<1400<<20,'One raw gradient and bounded metadata output'","<2800<<20,'Two raw gradients and bounded metadata output'")
    prefix=source[:source.index('def gpu_worker():')].replace('assets.current_native3_owned_runtime_e546_r4_v1','assets.two_case_native4_owned_runtime_e556_v1')
    worker=prefix+gpu+CPU_WORKER+"\nif __name__=='__main__':\n    if sys.argv[1:]==['--run']:sys.exit(run())\n    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()\n    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()\n    else:raise SystemExit('Explicit prepared two-case VJP entry only')\n"
    for path,text in ((RUNTIME,runtime),(TARGET,worker)):compile(text,path,'exec')
    return runtime,worker


RUNTIME_TAIL='''
def arm(phase):
    c.framework_free();token=read(NS+'/run_consumed_v1.json');plan=read(NS+'/execution_plan_v1.json')
    c.require(phase in ORDER and role()==phase and os.environ.get('E557_NONCE')==token['nonce'] and os.getppid()==token['parent_pid'],'Original two-case pipeline owner')
    binding_check(token['execution_plan_binding'])
    if phase in GPU_POINTS:
        from assets.strict_gpu_input_audit_e533_v1 import install
        split=install(plan,ROOT,c.require)
        for b in split['GPU_startup_binding_checks']:binding_check(b)
        index=CASE_INDEX[phase];spec=plan['case_specs'][index]
        plan=dict(plan,small_inputs=split['GPU_post_small_input_checks'],case_index=index,case=spec['condition_case'],
            generation_inputs_binding=spec['generation_inputs_binding'],scoring_only_inputs_binding=spec['scoring_only_inputs_binding'],generation_field_keys=spec['generation_field_keys'])
        plan['GPU_input_bindings']=[b for b in plan['GPU_input_bindings'] if b['path']!=plan['original_Wayne_generation_binding']['path']]+[spec['generation_inputs_binding'],spec['fixed_primal_reference_binding']]
    else:
        for b in plan['worker_bindings']:binding_check(b)
    deadline_check(token,OUT/'STOP.json');return plan

def require_phase_closed(phase):
    out=read(NS+'/'+phase+'_owned_phase_outcome_v1.json');receipt=read(NS+'/'+phase+'/GPU_worker_result_v1.json')
    c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']) and receipt['source_probe_restored'],'Original GPU closed/restored')
    c.require(receipt['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),1600) and receipt['new_parameter_VJPs']==1
        and receipt['prefix_grad_flags']==[False,True,True,True] and receipt['all13_actual_E521_arrays_exact'],'One complete full-history case VJP')
    for key in ('raw_binding','capture_binding','construction_binding'):binding_check(receipt[key])
    return receipt

def independent_readback(plan):
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    from assets.shared_native4_parameter_review_e556_v1 import compare
    exits=[]
    for phase in ORDER:
        out=read(NS+'/'+phase+'_owned_phase_outcome_v1.json');c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'All three original phases closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for index,phase in enumerate(GPU_POINTS):
        gpu=require_phase_closed(phase);binding_check(gpu['map_row']['binding'])
        c.require(gpu['case_id']==plan['case_specs'][index]['case_id'] and gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521']
            and gpu['temporary_point_unchanged'],'Own case and same unchanged E521 point')
    review=read(NS+'/SHARED_CPU/CPU_review_v1.json');binding_check(review['details_binding'])
    result=read(review['details_binding']['path']);again=compare(result,read(plan['native4_seed_binding']['path']),c.require)
    c.require(result['coordinates']==156042224 and result['bytes_read']==6241688960 and all(review[k]==v for k,v in again.items()),'Independent stable full five-map exact result admission')
    deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
    return save('independent_two_case_parameter_VJP_readback_v1.json',dict(status='PASS_TWO_CASE_CURRENT_NATIVE4_PARAMETER_VJPS',
        stable_review=again,original_process_exit_facts=exits,parameter_VJPs=2,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0,quality='NOT_EVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'One named two-case VJP attempt, no automatic retry')
    scope=read(PREP+'/next_two_case_parameter_VJP_scope_v1.json')
    for b in scope['input_bindings']:binding_check(b)
    plan=read(scope['prepared_plan_binding']['path']);ready=read(scope['preflight_binding']['path'])
    c.require(ready['ready_for_two_case_parameter_VJP'] and plan['owner_seconds']==3600,'Complete actual CPU readiness')
    ok,inventory=resource_inventory(plan)
    if not ok:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_CASE_CONSUMED',inventory_binding=inventory)));return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);start=time.monotonic_ns();nonce=uuid.uuid4().hex
    save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,
        clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+3600*10**9,automatic_retries=0))
    errors=[];completed=[];independent=None
    for i,phase in enumerate(ORDER):
        try:
            c.require(deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')>=sum(WORK[x] for x in ORDER[i:])+150,'Reserve all remaining work and cleanup')
            for b in plan['parent_integrity_bindings']:binding_check(b)
            outcome=owned_phase(phase,nonce)
            for b in plan['parent_integrity_bindings']:binding_check(b)
            c.require(not outcome['errors'] and outcome['resources_closed'],'Owned phase complete and all original resources closed');completed.append(phase)
        except BaseException as exc:errors.append(dict(phase=phase,type=type(exc).__name__,message=str(exc)));break
    if not errors:
        try:independent=independent_readback(plan)
        except BaseException as exc:errors.append(dict(stage='independent_readback',type=type(exc).__name__,message=str(exc)))
    save('actual_outcome_v1.json',dict(status='PASS_TWO_CASE_NATIVE4_PARAMETER_VJP' if not errors else 'STOP_TWO_CASE_NATIVE4_PARAMETER_VJP_NO_RETRY',
        errors=errors,completed_phases=completed,independent_binding=independent,owner_seconds=(time.monotonic_ns()-start)/1e9,
        new_unique_parameter_points=0,new_parameter_directions=0,optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_outcome_v1.json')));return int(bool(errors))
'''


CPU_WORKER='''
def cpu_worker():
    phase=role();plan=arm(phase);began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    gpu=[require_phase_closed(name) for name in GPU_POINTS];directions=plan['review_directions']
    rows=[r['map_row'] for r in gpu]+[dict(d['raw_gradient'],named_digest=d['direction_raw_named_digest']) for d in directions]
    allowed=[r['binding']['path'] for r in rows]+[g['raw_binding']['path'] for g in gpu]+[s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']]+[plan['native4_array_binding']['path']]
    from assets.native3_binary_boundary_e546_r2_v1 import install
    install(root=ROOT,inputs=allowed,outputs=[],denied=[x for x in plan['blocked_parameter_paths'] if x not in allowed],require=c.require)
    from assets.worker_platform_cache_e390_v1 import install as platform
    platform(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(time.monotonic()-began<900 and peak<2<<30 and 'torch' not in sys.modules,'Shared CPU900s/2GiB/no Torch')
    from assets.shared_native4_parameter_review_e556_v1 import stream,compare
    result=stream(root=ROOT,np=np,rows=rows,layout=plan['named_layout'],directions=directions,budget=budget,require=require,identity=c.identity,plain=c.plain)
    admitted=compare(result,read(plan['native4_seed_binding']['path']),require)
    with np.load(ROOT/plan['native4_array_binding']['path'],allow_pickle=False) as z:seeds={k:z[k].copy() for k in z.files}
    for index,(label,g) in enumerate(zip(('Scott','Wayne'),gpu)):
        with np.load(ROOT/g['raw_binding']['path'],allow_pickle=False) as z:actual={k:z[k].copy() for k in z.files}
        require(len(actual)==15,'13 reference arrays and2 detached seeds per actual case')
        for key in ('cotangent','independent_cotangent'):
            want=seeds[label+'_'+key];require(actual[key].dtype==want.dtype and actual[key].shape==want.shape and actual[key].tobytes()==want.tobytes(),'Own case actual detached output seed byte exact')
        with np.load(ROOT/plan['case_specs'][index]['fixed_primal_reference_binding']['path'],allow_pickle=False) as z:
            for key in z.files:
                a=actual['primal_'+key[len('fixed_candidate_'):]];b=z[key]
                require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),'All26 actual E521 checkpoint arrays byte exact')
    budget();details=save('stable_five_map_shared_review_v1.json',result)
    save('CPU_review_v1.json',dict(status='PASS_TWO_CASE_VJPS_THREE_ADJOINTS_AND_ROUNDED_SHARED_GRADIENT',details_binding=details,
        **admitted,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_AD_calls=0,optimizer_updates=0))
'''


if __name__=='__main__':
    for path,text in zip((RUNTIME,TARGET),build()):
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print('Prepared sequential two-case parameter VJP ownership and shared stable review.')
