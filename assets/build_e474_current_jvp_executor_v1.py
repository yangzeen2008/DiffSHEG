"""Generate the unexecuted owned same-point JVP pipeline from proven E470 setup."""
import ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET='assets/execute_e475_same_point_direction06_v1.py'

GPU_TAIL = '''    from assets.same_point_direction06_jvp_e473_v1 import stream_existing_direction,run_same_point_direction
    direction,direction_receipt=stream_existing_direction(root=ROOT,np=np,torch=torch,device=opt.device,budget=budget,require=require,common=c)
    direction_binding=save('existing_direction06_materialization_v1.json',direction_receipt)
    calls=dict.fromkeys(('joint','audio','expression','gesture'),0);handles=[]
    def observer(name):
        def hook(module,args):
            budget();require(not module.training and not torch.is_grad_enabled(),'Original no reverse graph/eval JVP')
            calls[name]+=1;require(calls[name]<=800,'One full existing-direction JVP, no replay')
        return hook
    for name,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:handles.append(module.register_forward_pre_hook(observer(name)))
    def source_probe():
        return dict(state=digest(model.state_dict()),execution=execution_state_hash(model,opt.device),parameters={n:id(v) for n,v in model.named_parameters()},buffers={n:id(v) for n,v in model.named_buffers()},parameter_versions={n:v._version for n,v in model.named_parameters()},buffer_versions={n:v._version for n,v in model.named_buffers()})
    before_probe=source_probe();point_hash=digest(state);capture_binding=None;started=time.monotonic()
    def on_capture(captured):
        nonlocal capture_binding
        primal,tangent,prefix=captured
        raw={**{'primal_'+n:t.numpy().copy() for n,t in primal.items()},**{'tangent_'+n:t.numpy().copy() for n,t in tangent.items()}}
        require(len(raw)==22 and all(np.isfinite(v).all() for v in raw.values()),'Complete actual22-array capture')
        with (OUT/'direction_primal_and_tangent_v1.npz').open('xb') as f:np.savez(f,**raw);f.flush();os.fsync(f.fileno())
        capture_binding=save('direction_capture_v1.json',dict(status='UNADMITTED_CURRENT_POINT_JVP_CAPTURE',raw_binding=c.snapshot(NS+'/direction_primal_and_tangent_v1.npz',budget)['binding'],prefix_facts=prefix,admitted=False))
    try:
        result=run_same_point_direction(root=ROOT,model=model,sampler=sampler,features=features,primal_state=state,unit_parameter_direction=direction,direction_receipt=direction_receipt,device=opt.device,seed=protocol['case']['seed'],budget=budget,source_probe=source_probe,require=require,construction=construction,on_capture=on_capture)
    finally:
        for h in handles:h.remove()
    torch.cuda.synchronize()
    require(capture_binding is not None and result['all13_actual_E470_arrays_exact'] and calls==dict.fromkeys(('joint','audio','expression','gesture'),800),'One complete same-point JVP and exact actual current primals')
    require(source_probe()==before_probe and digest(state)==point_hash and all(v.grad is None for n,v in params),'Source and temporary point fully restored/no source gradients')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All consumed map identities unchanged')
    receipt=dict(status='COMPLETE_ONE_SAME_E470_POINT_DIRECTION06_JVP_CAPTURE_NO_ADMISSION',raw_binding=load('direction_capture_v1.json')['raw_binding'],capture_binding=capture_binding,construction_binding=construction_binding,direction_binding=direction_binding,state_hash_before=before,state_hash_after=digest(model.state_dict()),source_probe_restored=True,temporary_point_hash=point_hash,temporary_point_unchanged=True,all13_actual_E470_arrays_exact=True,actual_counts=calls,actual_JVP_seconds=time.monotonic()-started,GPU_worker_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),new_unique_parameter_points=0,new_parameter_JVPs=1,new_VJP_calls=0,new_gradient_directions=0,optimizer_updates=0,quality='163/173_SAME_POINT_NOT_REEVALUATED',current_direction_admitted=False)
    del result,state,direction,model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    save('GPU_worker_result_v1.json',receipt)

'''

CPU_WORKER = '''def cpu_worker():
    plan=arm('CPU');began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment('CPU'))
    physical=read(plan['physical_plan_binding']['path']);protocol=read(plan['original_runtime_protocol_binding']['path'])
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row)
    phase=load('GPU_owned_phase_outcome_v1.json');from assets.finalize_e431_screen23_v1 import closed
    require(not phase['errors'] and phase['resources_closed'] and closed(phase['owned_cleanup']),'Actual GPU resources closed before CPU review')
    gpu=load('GPU_worker_result_v1.json')
    require(gpu['source_probe_restored'] and gpu['temporary_point_unchanged'] and gpu['all13_actual_E470_arrays_exact'] and gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800),'Complete actual current JVP and source restoration')
    for key in ('raw_binding','capture_binding','construction_binding','direction_binding'):require(c.snapshot(gpu[key]['path'])['binding']==gpu[key],'Actual saved worker artifact SHA')
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);require(time.monotonic()-began<120 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Current response CPU120 seconds/2GiB/STOP');require(not torch.cuda.is_initialized(),'No CUDA initialization in CPU review')
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    captured=archive(gpu['raw_binding']['path'])
    from assets.same_point_direction06_jvp_e473_v1 import load_reference,validate_capture
    reference=load_reference(root=ROOT,np=np,require=require)
    validate_capture(np=np,primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')},tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')},archived=reference,require=require)
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.current_point_response_e474_v1 import review
    old=archive(physical['inputs']['arrays']['binding']['path'])
    details=review(np,torch,captured,archive(physical['inputs']['bank']['binding']['path']),read(physical['inputs']['model']['binding']['path']),read(plan['response_numeric_binding']['path']),read(plan['current_details_binding']['path']),old['native_plus'],old['primitive_response'],budget,require)
    b=save('current173_and5985_response_and_all_guards_v1.json',details)
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='COMPLETE_CURRENT_POINT_DIRECTION06_CPU_REVIEW',details_binding=b,raw_binding=gpu['raw_binding'],current_direction_admitted=True,actual_point_passed=False,same_point_quality='163/173_UNCHANGED_REJECTED',native_responses=173,primitive_responses=5985,physical_sides=11970,OR_alternatives=13680,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,parameter_AD_calls=0,CPU_output_geometry_dual_levels=1,new_parameter_points=0,optimizer_updates=0))

'''


def build():
    path='assets/execute_e470_real_fixed_point_v2.py';text=(ROOT/path).read_text(encoding='utf8')
    tree=ast.parse(text);lines=text.splitlines(keepends=True)
    functions={n.name:''.join(lines[n.lineno-1:n.end_lineno])+'\n\n' for n in tree.body if isinstance(n,ast.FunctionDef)}
    pre='''"""Unexecuted owned single same-point direction06 JVP, original zero-update case."""
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/execute_e475_same_point_direction06_v1.py'
HELPER='assets/fixed_parameter_combination_e466_v1.py'
NS='logs/e475_same_point_direction06_20261020';OUT=ROOT/NS
PREP='logs/e474_current_jvp_pipeline_20261020'
SCOPE=PREP+'/next_one_same_point_JVP_execution_scope_v1.json'
STAGED_PLAN=PREP+'/prepared_same_point_JVP_execution_plan_v1.json'
GPU_NAME,ENCODER=c.GPU_NAME,c.ENCODER
require,verify=c.require,c.verify
_PHASE_FACTORY_CUSTODY={}

'''
    for name in ('read','load','save','arm','phase_job_helpers','worker_environment','verify_worker_environment'):
        pre+=functions[name].replace('E470_NONCE','E475_NONCE').replace('E470_PHASE','E475_PHASE')
    gpu=functions['gpu_worker'].split("    calls=dict.fromkeys(('joint','audio','expression','gesture'),0);handles=[]")[0]+GPU_TAIL
    pre+=gpu+CPU_WORKER+functions['resource_inventory']+functions['owned_phase']
    run=functions['run']
    run=run.replace("plan['maximum_new_parameter_points']==1", "plan['maximum_new_parameter_points']==0 and plan['maximum_parameter_JVPs']==1")
    run=run.replace('maximum_candidates=1','maximum_existing_point_JVPs=1')
    run=run.replace('COMPLETE_ONE_REAL_PARAMETER_POINT_AND_ORIGINAL_CPU_REVIEW','COMPLETE_ONE_SAME_POINT_JVP_AND_CURRENT_CPU_REVIEW')
    run=run.replace('STOP_ONE_REAL_PARAMETER_POINT_NO_AUTOMATIC_RETRY','STOP_ONE_SAME_POINT_JVP_NO_AUTOMATIC_RETRY')
    run=run.replace('new_parameter_points_attempted=1','new_unique_parameter_points=0,parameter_JVPs_attempted=1')
    pre+=run+'''if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Prepared one-case execution only')
'''
    compile(pre,TARGET,'exec')
    return pre


if __name__=='__main__':
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as f:f.write(build())
    print('Prepared unexecuted '+TARGET)
