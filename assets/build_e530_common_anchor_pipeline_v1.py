"""Generate the unexecuted four-phase pipeline from already exercised sources."""
from pathlib import Path
import ast,sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RUNTIME='assets/common_anchor_runtime_e530_v1.py'
TARGET='assets/execute_e531_common_anchor_direction00_v1.py'

RUNTIME_EXTRA='''
def arm(phase):
    c.framework_free();token=read(NS+'/run_consumed_v1.json');plan=read(NS+'/execution_plan_v1.json')
    c.require(phase in ORDER and role()==phase and os.environ.get('E531_NONCE')==token['nonce'] and os.getppid()==token['parent_pid'],'Original four-phase owner identity')
    binding_check(token['execution_plan_binding'])
    for b in plan['worker_bindings']:binding_check(b)
    deadline_check(token,OUT/'STOP.json')
    spec=plan['case_specs'][CASE_INDEX[phase]]
    plan=dict(plan,case=spec['condition_case'],generation_inputs_binding=spec['generation_inputs_binding'],scoring_only_inputs_binding=spec['scoring_only_inputs_binding'],generation_field_keys=spec['generation_field_keys'])
    plan['GPU_input_bindings']=[b for b in plan['GPU_input_bindings'] if b['path']!=plan['original_Wayne_generation_binding']['path']]+[spec['generation_inputs_binding'],spec['fixed_primal_reference_binding']]
    return plan

def worker_environment(phase,nonce):
    return dict(os.environ,E531_NONCE=nonce,E531_PHASE=phase,CUDA_VISIBLE_DEVICES=c.UUID if phase in GPU_POINTS else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')

def independent_readback(plan):
    from fractions import Fraction as F
    from decimal import Decimal
    from assets.finalize_e400_composite_output_v1 import arrays
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    from assets.two_case_finite_gate_e528_v1 import evaluate_case
    deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json');exits=[];summaries=[]
    joint=read(plan['joint_contract_binding']['path']);rules=read(plan['response_numeric_binding']['path'])
    for phase in ORDER:
        out=read(NS+'/'+phase+'_owned_phase_outcome_v1.json')
        c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'Every original phase fully closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for i,case in enumerate(joint['cases']):
        phase=('Scott','Wayne')[i];spec=plan['case_specs'][i];gpu=require_phase_closed(phase+'_GPU')
        c.require(gpu['case_id']==case['case_id'] and gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521'] and gpu['all13_actual_E521_arrays_exact'],'Same fixed point and exact case')
        binding_check(gpu['direction_binding']);direction=read(gpu['direction_binding']['path'])
        c.require(direction['existing_direction_index']==0 and direction['normalized_named_digest']==plan['normalized_direction0_digest'] and direction['full_SHA_verified'] and direction['original_handle_closed'],'Original direction bytes verified')
        raw=arrays(gpu['raw_binding']['path']);reference=arrays(spec['fixed_primal_reference_binding']['path'])
        c.require(len(raw)==22 and len(reference)==13,'Complete real22-array JVP and13-array reference')
        for key,(shape,value,dtype) in reference.items():
            name=key[len('fixed_candidate_'):];actual=raw['primal_'+name]
            c.require(actual[0]==shape and actual[2]==dtype and actual[1].tobytes()==value.tobytes(),'Every real case primal byte equals E521')
            if not name.startswith('mask_'):
                tangent=raw['tangent_'+name];c.require(tangent[0]==shape and tangent[2]==dtype,'Every actual tangent retains original dtype/shape')
        for j in range(4):
            mask=raw['primal_mask_'+str(j)][1];w=raw['tangent_window_'+str(j)][1];prefix=raw['tangent_prefix_'+str(j)][1]
            c.require(all(v==prefix[k] for k,v in enumerate(w) if mask[k]),'Every known tangent survives')
            if j:c.require(prefix[:20*192].tobytes()==raw['tangent_window_'+str(j-1)][1][10*192:30*192].tobytes(),'Every generated20-frame tangent recurrence')
            else:c.require(not any(prefix),'Only actual constant initial tangent is zero')
        chunks=[raw['tangent_window_0'][1][:30*192].tobytes()]+[raw['tangent_window_'+str(j)][1][20*192:30*192].tobytes() for j in (1,2,3)]
        c.require(b''.join(chunks)==raw['tangent_committed'][1].tobytes(),'Exact tangent60-frame stitching')
        cpu=read(NS+'/'+phase+'_CPU/CPU_review_v1.json');binding_check(cpu['details_binding']);detail=read(cpu['details_binding']['path'])
        saved=read(case['saved_native_values_binding']['path']);native=saved['native']['profiles']['fixed_candidate'] if 'native' in saved else saved['native_profile']
        values=[r['value'] for r in saved['all5985_actual_values']] if 'all5985_actual_values' in saved else saved['primitive_values']
        actual=evaluate_case(case,native,values);caps={r['metric']:r['cap'] for r in case['native173']}
        c.require(len(detail['native_rows'])==173 and len(detail['primitive_rows'])==5985 and len(detail['physical_sides'])==11970 and len(detail['OR_alternatives'])==13680,'All original response counts')
        for row in detail['native_rows']:
            c.require(row['value']==native[row['metric']] and row['cap']==caps[row['metric']] and row['passed']==(row['value']<=row['cap']),'Exact original native decision')
            for side in ('plus','minus'):
                x,y=row[side+'_derivative'],row['independent_'+side]
                c.require(abs(x-y)<=rules['slope_abs']+rules['slope_rel']*abs(y),'Every native orientation independently read back')
        for k,row in enumerate(detail['primitive_rows']):
            c.require(row['index']==k and row['key']==case['physical_primitives'][k]['key'] and row['value']==values[k] and row['minus_derivative']==-row['plus_derivative'],'Every primitive identity and signed response')
            c.require(abs(row['plus_derivative']-row['independent_plus'])<=rules['slope_abs']+rules['slope_rel']*abs(row['independent_plus']),'Every analytic physical response agrees')
            for side,sign,bound in ((2*k,1,case['physical_primitives'][k]['upper_exact']),(2*k+1,-1,case['physical_primitives'][k]['lower_exact'])):
                seen=detail['physical_sides'][side];slack=sign*(F(Decimal(bound))-F(values[k]))
                c.require(seen['original_side_index']==side and F(seen['current_exact_slack'])==slack and seen['failed']==(slack<0) and seen['plus_slack_derivative']==-sign*row['plus_derivative'] and seen['minus_slack_derivative']==sign*row['plus_derivative'],'Each exact physical slack/derivative')
        position=0
        for group in case['OR7']:
            le=group['operator']=='some_cell_le';bound=F(Decimal(group['bound_exact']))
            for k in group['candidate_primitive_indices']:
                seen=detail['OR_alternatives'][position];position+=1;slack=bound-F(values[k]) if le else F(values[k])-bound;d=detail['primitive_rows'][k]['plus_derivative']
                c.require(seen['metric']==group['metric'] and seen['primitive_index']==k and F(seen['exact_slack'])==slack and seen['satisfied']==(slack>=0) and seen['plus_slack_derivative']==(-d if le else d) and seen['minus_slack_derivative']==(d if le else -d),'Every original OR alternative and both orientations')
        c.require(detail['OR_groups']==actual['OR_groups'] and all(detail['actual_case_decision'][k]==actual[k] for k in detail['actual_case_decision']),'Original case scientific outcome unchanged')
        summaries.append(dict(case_id=case['case_id'],passed_native173=actual['passed_native173'],passed_canonical42=actual['passed_canonical42'],passed_floor1440=actual['passed_floor1440'],physical_failed_sides=len(actual['failed_physical_sides']),response_admitted=True))
    deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
    return save('independent_two_case_direction00_readback_v1.json',dict(status='COMPLETE_TWO_CASE_COMMON_E521_DIRECTION00',cases=summaries,original_process_exit_facts=exits,new_JVPs=2,new_VJPs=0,new_unique_parameter_points=0,new_coefficients=0,optimizer_updates=0,joint_feasibility='UNKNOWN_ONE_COLUMN_ONLY',training_admitted=False))

def run():
    c.framework_free();c.require(not OUT.exists(),'One named two-case direction measurement, no automatic retries')
    scope=read(PREP+'/next_two_case_direction00_GPU_scope_v1.json')
    for b in scope['input_bindings']:binding_check(b)
    plan=read(scope['prepared_plan_binding']['path']);ready=read(scope['independent_preflight_binding']['path'])
    c.require(ready['ready_for_named_two_case_JVP'] and plan['owner_seconds']==2100,'Complete independent CPU readiness')
    ok,inventory=resource_inventory(plan)
    if not ok:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_CASE_CONSUMED',inventory_binding=inventory)));return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);start=time.monotonic_ns();nonce=uuid.uuid4().hex
    save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9,automatic_retries=0))
    errors=[];completed=[];independent=None
    for i,phase in enumerate(ORDER):
        try:
            remaining=deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
            c.require(remaining>=sum(WORK[x] for x in ORDER[i:])+150,'Reserve remaining workers and cleanup before launch')
            outcome=owned_phase(phase,nonce);c.require(not outcome['errors'] and outcome['resources_closed'],'Original phase completed and resources closed');completed.append(phase)
        except BaseException as exc:errors.append(dict(phase=phase,type=type(exc).__name__,message=str(exc)));break
    if not errors:
        try:independent=independent_readback(plan)
        except BaseException as exc:errors.append(dict(stage='independent_readback',type=type(exc).__name__,message=str(exc)))
    save('actual_outcome_v1.json',dict(status='COMPLETE_TWO_CASE_COMMON_E521_DIRECTION00' if not errors else 'STOP_COMMON_E521_DIRECTION00_NO_RETRY',errors=errors,completed_phases=completed,independent_binding=independent,owner_seconds=(time.monotonic_ns()-start)/1e9,new_JVPs_completed=sum(x in GPU_POINTS for x in completed),new_unique_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_outcome_v1.json')));return int(bool(errors))
'''

CPU_WORKER='''
def cpu_worker():
    phase=role();plan=arm(phase);began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    gpu_phase=phase.replace('_CPU','_GPU');gpu=require_phase_closed(gpu_phase)
    blocked={str((ROOT/x).resolve()).casefold() for x in plan['blocked_parameter_paths']}
    def audit(event,args):
        require(event not in ('subprocess.Popen','socket.__new__'),'No CPU children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in blocked,'No CPU model/checkpoint/map reads')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        require(time.monotonic()-began<120 and peak<2<<30 and not torch.cuda.is_initialized(),'CPU120s/2GiB/no CUDA')
    def arrays(b):
        binding_check(b,budget)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.common_anchor_direction00_e529_v1 import load_reference,validate_capture
    captured=arrays(gpu['raw_binding']);reference=load_reference(root=ROOT,np=np,require=require,case_id=plan['case']['case_id'])
    validate_capture(np=np,primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')},tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')},archived=reference,require=require)
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read(plan['original_runtime_protocol_binding']['path']),budget)
    from assets.case_response_e530_v1 import review
    spec=plan['case_specs'][CASE_INDEX[phase]];case=read(plan['joint_contract_binding']['path'])['cases'][CASE_INDEX[phase]]
    saved=read(case['saved_native_values_binding']['path']);native=saved['native']['profiles']['fixed_candidate'] if 'native' in saved else saved['native_profile']
    values=[r['value'] for r in saved['all5985_actual_values']] if 'all5985_actual_values' in saved else saved['primitive_values']
    result=review(np,torch,captured,arrays(spec['scoring_only_inputs_binding']),case,read(plan['physical_template_binding']['path']),read(spec['native_expression_context_binding']['path']),read(plan['response_numeric_binding']['path']),native,values,budget,require)
    b=save('case173_and5985_directional_response_v1.json',result)
    for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='COMPLETE_CASE_CURRENT_DIRECTION00_CPU_RESPONSE',case_id=case['case_id'],details_binding=b,raw_binding=gpu['raw_binding'],response_admitted=True,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CPU_output_geometry_dual_levels=1,new_network_AD_calls=0,new_parameter_points=0,optimizer_updates=0))
'''


def build():
    old=(ROOT/'assets/triplet_runtime_e524_v1.py').read_text('utf8');tree=ast.parse(old);lines=old.splitlines(keepends=True)
    functions={n.name:''.join(lines[n.lineno-1:n.end_lineno])+'\n\n' for n in tree.body if isinstance(n,ast.FunctionDef)}
    runtime='''"""One future four-phase existing-direction measurement, no import-time work."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e531_common_anchor_direction00_20261020';OUT=ROOT/NS
PREP='logs/e530_common_anchor_pipeline_20261020'
SOURCE='assets/execute_e531_common_anchor_direction00_v1.py'
GPU_POINTS={'Scott_GPU':'fixed_E521','Wayne_GPU':'fixed_E521'}
WATCH={'Scott_GPU':810,'Scott_CPU':150,'Wayne_GPU':810,'Wayne_CPU':150}
WORK={'Scott_GPU':780,'Scott_CPU':120,'Wayne_GPU':780,'Wayne_CPU':120}
ORDER=list(WATCH);CASE_INDEX={'Scott_GPU':0,'Scott_CPU':0,'Wayne_GPU':1,'Wayne_CPU':1}
'''
    for name in ('read','role','relative','save','load','binding_check','deadline_check','verify_worker_environment','require_phase_closed','owned_phase','resource_inventory'):
        runtime+=functions[name].replace('E525_PHASE','E531_PHASE')
    runtime+=RUNTIME_EXTRA;compile(runtime,RUNTIME,'exec')
    source=(ROOT/'assets/execute_e525_first_cross_clip_triplet_v1.py').read_text('utf8');tree=ast.parse(source);lines=source.splitlines(keepends=True)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='gpu_worker')
    prefix=''.join(lines[fn.lineno-1:fn.end_lineno]).split("    calls=dict.fromkeys(('joint','audio','expression','gesture'),0);handles=[]")[0]
    changes=[("    if point=='fixed_E521':require_reference_handoff(plan)\n",''),
        ("glob('candidate_output_capture_v1.json')","glob('direction_capture_v1.json')"),
        ("set(bank)=={'audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std'}","set(bank)==set(plan['generation_field_keys'])")]
    for before,after in changes:
        assert prefix.count(before)==1;prefix=prefix.replace(before,after,1)
    from assets.build_e474_current_jvp_executor_v1 import GPU_TAIL
    tail=GPU_TAIL.replace('same_point_direction06_jvp_e473_v1','common_anchor_direction00_e529_v1').replace('E470','E521').replace('direction06','direction00')
    tail=tail.replace("OUT/'direction_primal_and_tangent_v1.npz'","OUT/phase/'direction_primal_and_tangent_v1.npz'")
    tail=tail.replace("NS+'/direction_primal_and_tangent_v1.npz'","relative('direction_primal_and_tangent_v1.npz')")
    tail=tail.replace('run_same_point_direction(root=ROOT,','run_same_point_direction(root=ROOT,case_id=plan[\'case\'][\'case_id\'],')
    tail=tail.replace("seed=protocol['case']['seed']","seed=plan['case']['seed']")
    tail=tail.replace("status='COMPLETE_ONE_SAME_E521_POINT_DIRECTION06_JVP_CAPTURE_NO_ADMISSION'","status='COMPLETE_ONE_COMMON_E521_DIRECTION00_JVP_NO_ADMISSION',case_id=plan['case']['case_id']")
    tail=tail.replace("quality='163/173_SAME_POINT_NOT_REEVALUATED'","quality='CASE_SAVED_VALUE_RECHECK_REQUIRED'")
    pre='''"""Future owned two-case common E521 direction0 JVP, never a training entry."""
from pathlib import Path
import ast,ctypes,gc,importlib,importlib.abc,importlib.util,json,math,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.common_anchor_runtime_e530_v1 import *
GPU_NAME,ENCODER=c.GPU_NAME,c.ENCODER
require,verify=c.require,c.verify
'''
    text=pre+prefix+tail+CPU_WORKER+'''\nif __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--gpu-worker']:gpu_worker()
    elif sys.argv[1:]==['--cpu-worker']:cpu_worker()
    else:raise SystemExit('Explicit prepared two-case direction entry only')
'''
    compile(text,TARGET,'exec');return runtime,text


if __name__=='__main__':
    runtime,target=build()
    for path,text in ((RUNTIME,runtime),(TARGET,target)):
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print('Prepared unexecuted four-phase sources')
