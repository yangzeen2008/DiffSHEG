"""Derive current fixed-q VJP ownership from the bound actual E538 setup."""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
RUNTIME='assets/current_native3_owned_runtime_e546_r3_v1.py'
TARGET='assets/execute_e547_current_native3_parameter_vjp_r3_v1.py'


def function(path,name):
    text=(ROOT/path).read_text('utf8'); n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return '\n'.join(text.splitlines()[n.lineno-1:n.end_lineno])+'\n'


def build():
    old='assets/strict_common_anchor_runtime_e537_v1.py'
    header='''"""One owned current Wayne fixed-q VJP and independent streaming CPU review."""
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
'''
    funcs='\n'.join(function(old,n) for n in ('read','role','relative','save','load','binding_check','deadline_check','verify_worker_environment','owned_phase','resource_inventory','arm','worker_environment'))
    funcs=funcs.replace('E538_','E547_').replace('disk>=2<<30','disk>=16<<30')
    runtime=header+funcs+RUNTIME_TAIL
    source=(ROOT/'assets/execute_e538_strict_common_anchor_direction01_v1.py').read_text('utf8')
    prefix=source[:source.index('    from assets.common_anchor_direction01_e537_v1 import stream_existing_direction')]
    prefix=prefix.replace('assets.strict_common_anchor_runtime_e537_v1','assets.current_native3_owned_runtime_e546_r3_v1')
    prefix=prefix.replace("require(sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<64<<20,'Whole triplet64MiB output cap')", "require(sum(v.stat().st_size for v in OUT.rglob('*') if v.is_file())<1400<<20,'One raw gradient and bounded metadata output')")
    marker="    from assets.worker_platform_cache_e390_v1 import install"
    insertion="""    from assets.native3_binary_boundary_e546_r2_v1 import install as binary_boundary
    binary_boundary(root=ROOT,inputs=plan['allowed_GPU_binary_inputs'],outputs=[relative(n) for n in ('checkpoint_primal_and_seed_v1.npz','native3_parameter_gradients.bin')],denied=plan['GPU_forbidden_scoring_and_old_outputs'],require=require)
"""
    assert prefix.count(marker)==1; prefix=prefix.replace(marker,insertion+marker,1)
    worker=prefix+GPU_TAIL+CPU_WORKER+"\nif __name__=='__main__':\n    if sys.argv[1:]==['--run']:sys.exit(run())\n    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()\n    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()\n    else:raise SystemExit('Explicit prepared single current VJP only')\n"
    for path,text in ((RUNTIME,runtime),(TARGET,worker)): compile(text,path,'exec')
    return runtime,worker


GPU_TAIL='''    def source_probe():
        return dict(state=digest(model.state_dict()),execution=execution_state_hash(model,opt.device),parameters={n:id(v) for n,v in model.named_parameters()},buffers={n:id(v) for n,v in model.named_buffers()},parameter_versions={n:v._version for n,v in model.named_parameters()},buffer_versions={n:v._version for n,v in model.named_buffers()})
    from assets.current_native3_parameter_vjp_e546_v1 import run as pullback
    result=pullback(root=ROOT,np=np,torch=torch,model=model,sampler=sampler,features=features,state=state,
        plan=dict(plan,device=opt.device),protocol=protocol,budget=budget,require=require,source_probe=source_probe,
        output=OUT/phase,save=save,digest=digest)
    require(all(t.grad is None for n,t in params) and digest(model.state_dict())==before,'Original source restored/no gradients')
    torch.cuda.synchronize();budget()
    raw_binding=c.snapshot(relative('checkpoint_primal_and_seed_v1.npz'),budget)['binding']
    map_row=c.snapshot(relative('native3_parameter_gradients.bin'),budget);map_row['named_digest']=result['gradient']['named_digest']
    require(map_row['binding']['sha256']==result['gradient']['raw_sha256'],'Full exported map hash independently read')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed original maps retain identities')
    receipt=dict(result,status='COMPLETE_ONE_CURRENT_NATIVE3_VJP_UNADMITTED',case_id=plan['case']['case_id'],
        raw_binding=raw_binding,map_row=map_row,construction_binding=construction_binding,capture_binding=c.snapshot(relative('checkpoint_capture_v1.json'),budget)['binding'],
        GPU_worker_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated())
    del result,state,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    save('GPU_worker_result_v1.json',receipt)
'''

CPU_WORKER='''
def cpu_worker():
    phase=role();plan=arm(phase);began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    gpu=require_phase_closed('Wayne_GPU')
    from assets.native3_binary_boundary_e546_r2_v1 import install
    directions=plan['review_directions'];rows=[gpu['map_row']]+[dict(d['raw_gradient'],named_digest=d['direction_raw_named_digest']) for d in directions]
    allowed=[r['binding']['path'] for r in rows]+[gpu['raw_binding']['path'],plan['case_specs'][1]['fixed_primal_reference_binding']['path'],plan['native3_array_binding']['path']]
    install(root=ROOT,inputs=allowed,outputs=[],denied=[p for p in plan['blocked_parameter_paths'] if p not in allowed],require=c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(time.monotonic()-began<WORK[phase] and peak<2<<30 and 'torch' not in sys.modules,'CPU streaming420s/2GiB/no Torch')
    from assets.current_native3_parameter_review_e546_v1 import stream,compare
    result=stream(root=ROOT,np=np,rows=rows,layout=plan['named_layout'],directions=directions,budget=budget,require=require,identity=c.identity,plain=c.plain)
    reference=read(plan['stable_adjoint_reference_binding']['path']);review=compare(result,reference,require)
    with np.load(ROOT/gpu['raw_binding']['path'],allow_pickle=False) as z: actual={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['native3_array_binding']['path'],allow_pickle=False) as z:
        require(actual['cotangent'].dtype==z['cotangent'].dtype and actual['cotangent'].tobytes()==z['cotangent'].tobytes(),'Exact detached seed exported unchanged')
        require(actual['independent_cotangent'].tobytes()==z['independent_cotangent'].tobytes(),'Independent output seed unchanged')
    with np.load(ROOT/plan['case_specs'][1]['fixed_primal_reference_binding']['path'],allow_pickle=False) as z:
        require(len(actual)==15 and len(z.files)==13,'Complete current checkpoint and two seed arrays')
        for k in z.files:
            a=actual['primal_'+k[len('fixed_candidate_'):]];b=z[k]
            require(a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),'Every original13 current output array exact')
    budget();details=save('stable_three_map_review_v1.json',dict(result,**review))
    save('CPU_review_v1.json',dict(status='PASS_CURRENT_NATIVE3_PARAMETER_MAP_AND_TWO_ADJOINTS',details_binding=details,
        map_binding=gpu['map_row']['binding'],CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        all13_actual_E521_arrays_exact=True,parameter_gradient_admitted=True,new_GPU_calls=0,new_AD_calls=0,optimizer_updates=0))
'''

RUNTIME_TAIL='''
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
'''
