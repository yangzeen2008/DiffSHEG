"""Derive a reference-first two-case adapter from actual E538 math/ownership."""
from pathlib import Path
import ast,re
ROOT=Path(__file__).resolve().parents[1]
ADAPTER='assets/current_gradient_direction_e550_v1.py'
RUNTIME='assets/current_gradient_runtime_e550_v1.py'
TARGET='assets/execute_e551_current_gradient_two_case_v1.py'
SUPPORT='assets/current_gradient_CPU_support_e550_v1.py'


def function(path,name):
    s=(ROOT/path).read_text('utf8');n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return '\n'.join(s.splitlines()[n.lineno-1:n.end_lineno])+'\n'


def build_adapter(binding):
    old='assets/common_anchor_direction01_e537_v1.py'
    header='''"""Same E521/full-history JVP; new direction requires owned full CPU reference."""
import hashlib,json,math,os
DESIGN_BINDING='''+repr(binding)+'''\n
def design(root,require):
    value=json.loads(bound_bytes(root,DESIGN_BINDING,require))
    require(value['prospective_sign']==-1 and value['maximum_new_parameter_points']==0,'Only frozen mathematical current negative gradient, no point')
    return value

def stream_current_direction(*,root,np,torch,device,budget,require,common,reference):
    from assets.current_gradient_reference_e550_v1 import materialize
    contract=design(root,require)
    return materialize(root=root,np=np,torch=torch,device=device,row=contract['source_gradient_row'],
        layout=contract['named_layout'],reference=reference,budget=budget,require=require,identity=common.identity,plain=common.plain)

'''
    parts='\n'.join(function(old,n) for n in ('bound_bytes','load_reference','validate_capture'))
    original=function(old,'run_same_point_direction');body=original[original.index('    import numpy as np'):]
    body=body.replace('new_gradient_directions=0','new_gradient_directions=1')
    entry='''
def run_same_point_direction(*,root,case_id,model,sampler,features,primal_state,unit_parameter_direction,
        direction_receipt,device,seed,budget,source_probe,require,construction,on_capture,reference):
    contract=design(root,require)
    expected=json.loads(bound_bytes(root,contract['fixed_parameter_construction_binding'],require))
    require(construction==expected,'Identical actual E521 construction, no repair or rescale')
    require(reference['full_raw_SHA_and_named_verified'] and not reference['prefix_only'] and reference['original_handle_closed']
        and reference['source_gradient_binding']==contract['source_gradient_row']['binding']
        and reference['normalizer']==contract['normalizer'],'Owned full reference for exact frozen source map and normalization')
    require(direction_receipt['direction_sign']==-1 and direction_receipt['full_SHA_verified'] and direction_receipt['original_handle_closed']
        and direction_receipt['source_gradient_binding']==reference['source_gradient_binding']
        and direction_receipt['rounded_direction_named_digest']==reference['rounded_direction_named_digest'],'Actual rounded device tangent matches full CPU reference')
    contract=dict(contract,normalized_direction_named_digest=reference['rounded_direction_named_digest'])
'''
    text=header+parts+entry+body;compile(text,ADAPTER,'exec');return text


def build_runtime():
    old='assets/strict_common_anchor_runtime_e537_v1.py'
    header='''"""One full stable reference then two current same-vector JVPs; no import work."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e551_current_gradient_two_case_response_20261020';OUT=ROOT/NS
PREP='logs/e550_current_gradient_pipeline_preparation_20261020'
SOURCE='assets/execute_e551_current_gradient_two_case_v1.py'
GPU_POINTS={'Scott_GPU':'fixed_E521','Wayne_GPU':'fixed_E521'}
WATCH={'REFERENCE_CPU':210,'Scott_GPU':810,'Scott_CPU':150,'Wayne_GPU':810,'Wayne_CPU':150}
WORK={'REFERENCE_CPU':180,'Scott_GPU':780,'Scott_CPU':120,'Wayne_GPU':780,'Wayne_CPU':120}
ORDER=list(WATCH);CASE_INDEX={'Scott_GPU':0,'Scott_CPU':0,'Wayne_GPU':1,'Wayne_CPU':1}
'''
    parts='\n'.join(function(old,n) for n in ('read','role','relative','save','load','binding_check','deadline_check','verify_worker_environment','require_phase_closed','owned_phase','resource_inventory','arm','worker_environment'))
    parts=parts.replace('E538_','E551_').replace('2100','2700').replace('disk>=2<<30','disk>=16<<30')
    parts=parts.replace("'--gpu-worker' if phase in GPU_POINTS else '--cpu-worker'","'--reference-worker' if phase=='REFERENCE_CPU' else '--gpu-worker' if phase in GPU_POINTS else '--cpu-worker'")
    before="    spec=plan['case_specs'][CASE_INDEX[phase]]";assert parts.count(before)==1
    parts=parts.replace(before,"    if phase=='REFERENCE_CPU':return plan\n"+before,1)
    independent=function(old,'independent_readback')
    before="        c.require(direction['existing_direction_index']==1 and direction['normalized_named_digest']==plan['normalized_direction1_digest'] and direction['full_SHA_verified'] and direction['original_handle_closed'],'Original direction bytes verified')"
    after="""        reference=require_reference_closed()
        c.require(direction['direction_sign']==-1 and direction['source_gradient_binding']==plan['source_gradient_row']['binding']
            and direction['rounded_direction_named_digest']==reference['rounded_direction_named_digest'] and direction['full_SHA_verified'] and direction['original_handle_closed'],'One identical actual new rounded vector in both cases')"""
    assert independent.count(before)==1;independent=independent.replace(before,after,1)
    independent=independent.replace("    return save('independent_two_case_direction01_readback_v1.json'", "    wayne=read(NS+'/Wayne_CPU/case173_and5985_directional_response_v1.json')\n    c.require(wayne['current_native3_adjoint']['status']=='PASS_CURRENT_WAYNE_NATIVE3_AND_STABLE_SELF_ADJOINT','Current independent native3 and self adjoints complete')\n    return save('independent_two_case_current_gradient_readback_v1.json'")
    independent=independent.replace('COMPLETE_TWO_CASE_COMMON_E521_DIRECTION01','COMPLETE_TWO_CASE_CURRENT_GRADIENT_RESPONSE').replace("joint_feasibility='UNKNOWN_SECOND_COLUMN_NOT_YET_COMBINED'","joint_feasibility='UNKNOWN_NEW_COLUMN_NOT_YET_ANALYZED'")
    text=header+parts+REFERENCE_OWNER+independent+RUN
    compile(text,RUNTIME,'exec');return text


def build_worker():
    text=(ROOT/'assets/execute_e538_strict_common_anchor_direction01_v1.py').read_text('utf8')
    text=text.replace('Future owned two-case common E521 direction1 JVP','Future owned reference-first two-case current-gradient JVP')
    text=text.replace('assets.strict_common_anchor_runtime_e537_v1','assets.current_gradient_runtime_e550_v1').replace('assets.common_anchor_direction01_e537_v1','assets.current_gradient_direction_e550_v1')
    marker='    from assets.worker_platform_cache_e390_v1 import install'
    insertion="""    reference=require_reference_closed()
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary_boundary
    binary_boundary(root=ROOT,inputs=plan['allowed_GPU_binary_inputs'],outputs=[relative('direction_primal_and_tangent_v1.npz')],denied=plan['GPU_forbidden_scoring_and_old_outputs'],require=require)
"""
    assert text.count(marker)==2;text=text.replace(marker,insertion+marker,1)
    text=text.replace('import stream_existing_direction,run_same_point_direction','import stream_current_direction,run_same_point_direction')
    before='direction,direction_receipt=stream_existing_direction(root=ROOT,np=np,torch=torch,device=opt.device,budget=budget,require=require,common=c)'
    assert text.count(before)==1;text=text.replace(before,'direction,direction_receipt=stream_current_direction(root=ROOT,np=np,torch=torch,device=opt.device,budget=budget,require=require,common=c,reference=reference)',1)
    text=text.replace("save('existing_direction01_materialization_v1.json'","save('current_gradient_direction_materialization_v1.json'")
    text=text.replace('construction=construction,on_capture=on_capture)','construction=construction,on_capture=on_capture,reference=reference)')
    text=text.replace('new_gradient_directions=0','new_gradient_directions=1')
    marker="    result['status']='COMPLETE_ONE_CASE_SAME_POINT_DIRECTION01_RESPONSE'"
    insertion="""    if phase=='Wayne_CPU':
        from assets.current_gradient_reference_e550_v1 import review_native3
        with np.load(ROOT/plan['native3_array_binding']['path'],allow_pickle=False) as z:q_arrays={k:z[k].copy() for k in z.files}
        result['current_native3_adjoint']=review_native3(np=np,captured=captured,q_arrays=q_arrays,
            seed=read(plan['native3_seed_binding']['path']),packet=read(plan['native3_scalar_packet_binding']['path']),
            response=result,reference=require_reference_closed(),numeric=plan['native3_numerical_rules'],require=require)
"""
    assert text.count(marker)==1;text=text.replace(marker,insertion+"    result['status']='COMPLETE_ONE_CASE_CURRENT_GRADIENT_RESPONSE'",1)
    footer=text.index("if __name__=='__main__':")
    text=text[:footer]+REFERENCE_WORKER+text[footer:]
    text=text.replace("    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()","    elif sys.argv[1:]==['--reference-worker']:reference_worker()\n    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()")
    text=text.replace('COMPLETE_ONE_COMMON_E521_DIRECTION01_JVP_NO_ADMISSION','COMPLETE_ONE_CURRENT_GRADIENT_JVP_NO_ADMISSION')
    compile(text,TARGET,'exec');return text


def build_support():
    old='assets/current_native3_CPU_support_e546_r4_v1.py'
    header='''from pathlib import Path
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import current_gradient_runtime_e550_v1 as runtime
from assets.preflight_e550_current_gradient_v1 import numeric_worker as worker,boundary_worker
p=runtime;c=p.c;NS=p.PREP;OUT=ROOT/NS;closed=runtime.closed
SOURCE='assets/current_gradient_CPU_support_e550_v1.py'
read=p.read;verify=p.binding_check
def bind(path):return c.snapshot(path)['binding']
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)
'''
    parts='\n'.join(function(old,n) for n in ('owned','guard_worker','test_guard'))
    parts=parts.replace('E546_NONCE','E550_NONCE').replace('assets/current_native3_owned_runtime_e546_r4_v1.py',RUNTIME)
    parts=parts.replace('2099','2699').replace('2100','2700')
    text=header+parts+"\nif __name__=='__main__':\n    if sys.argv[1:]==['--cpu-worker']:worker()\n    elif sys.argv[1:]==['--boundary-worker']:boundary_worker()\n    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])\n    else:raise SystemExit('CPU preflight only')\n"
    compile(text,SUPPORT,'exec');return text


REFERENCE_OWNER='''
def require_reference_closed():
    out=read(NS+'/REFERENCE_CPU_owned_phase_outcome_v1.json');receipt=read(NS+'/REFERENCE_CPU/reference_worker_result_v1.json')
    c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'Full reference original resources closed')
    binding_check(receipt['reference_binding']);reference=read(receipt['reference_binding']['path']);plan=read(NS+'/execution_plan_v1.json')
    c.require(reference['full_raw_SHA_and_named_verified'] and not reference['prefix_only'] and reference['original_handle_closed']
        and reference['coordinates']==156042224 and reference['source_gradient_binding']==plan['source_gradient_row']['binding']
        and reference['normalizer']==plan['normalizer'] and reference['direction_sign']==-1,'Complete genuine stable self reference, never theoretical or prefix substitute')
    return reference

'''

REFERENCE_WORKER='''
def reference_worker():
    phase=role();require(phase=='REFERENCE_CPU','Only first reference phase');plan=arm(phase)
    save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase));began=time.monotonic()
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary_boundary
    path=plan['source_gradient_row']['binding']['path']
    binary_boundary(root=ROOT,inputs=[path],outputs=[],denied=[p for p in plan['blocked_parameter_paths'] if p!=path],require=require)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(time.monotonic()-began<WORK[phase] and peak<2<<30 and 'torch' not in sys.modules,'Reference180s/2GiB/no Torch')
    from assets.current_gradient_reference_e550_v1 import stream_reference
    reference=stream_reference(root=ROOT,np=np,row=plan['source_gradient_row'],layout=plan['named_layout'],normalizer=plan['normalizer'],budget=budget,require=require,identity=c.identity,plain=c.plain)
    rb=save('actual_full_stable_current_gradient_reference_v1.json',reference);budget()
    save('reference_worker_result_v1.json',dict(status='COMPLETE_FULL_REFERENCE_BEFORE_ANY_GPU',reference_binding=rb,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_AD_calls=0,new_parameter_direction_file_exports=0))

'''

RUN='''
def run():
    c.framework_free();c.require(not OUT.exists(),'One named reference/two-JVP attempt, no automatic retry')
    scope=read(PREP+'/next_reference_first_two_case_GPU_scope_v1.json')
    for b in scope['input_bindings']:binding_check(b)
    plan=read(scope['prepared_plan_binding']['path']);ready=read(scope['preflight_binding']['path'])
    c.require(ready['ready_for_one_reference_first_two_case_run'] and plan['owner_seconds']==2700,'Complete CPU readiness and actual2700 clock acceptance')
    ok,inventory=resource_inventory(plan)
    if not ok:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_CASE_CONSUMED',inventory_binding=inventory)));return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);start=time.monotonic_ns();nonce=uuid.uuid4().hex
    save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,
        clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2700*10**9,automatic_retries=0))
    errors=[];completed=[];independent=None
    for i,phase in enumerate(ORDER):
        try:
            c.require(deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')>=sum(WORK[x] for x in ORDER[i:])+270,'Reserve every remaining worker, readback150s and cleanup120s')
            for b in plan['parent_integrity_bindings']:binding_check(b)
            outcome=owned_phase(phase,nonce)
            for b in plan['parent_integrity_bindings']:binding_check(b)
            c.require(not outcome['errors'] and outcome['resources_closed'],'Actual phase complete and original resources closed');completed.append(phase)
        except BaseException as exc:errors.append(dict(phase=phase,type=type(exc).__name__,message=str(exc)));break
    if not errors:
        try:independent=independent_readback(plan)
        except BaseException as exc:errors.append(dict(stage='independent_readback',type=type(exc).__name__,message=str(exc)))
    save('actual_outcome_v1.json',dict(status='COMPLETE_TWO_CASE_CURRENT_GRADIENT_RESPONSE' if not errors else 'STOP_CURRENT_GRADIENT_TWO_CASE_NO_RETRY',
        errors=errors,completed_phases=completed,independent_binding=independent,owner_seconds=(time.monotonic_ns()-start)/1e9,
        new_JVPs_completed=sum(x in GPU_POINTS for x in completed),new_unique_parameter_directions=int(any(x in GPU_POINTS for x in completed)),
        new_parameter_VJPs=0,new_unique_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_outcome_v1.json')));return int(bool(errors))
'''
