"""One full stable reference then two current same-vector JVPs; no import work."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e569_retained_Scott_two_case_response_20261020';OUT=ROOT/NS
PREP='logs/e568_retained_Scott_pipeline_preparation_20261020'
SOURCE='assets/execute_e569_retained_Scott_two_case_v1.py'
GPU_POINTS={'Scott_GPU':'fixed_E521','Wayne_GPU':'fixed_E521'}
WATCH={'REFERENCE_CPU':450,'Scott_GPU':810,'Scott_CPU':150,'Wayne_GPU':810,'Wayne_CPU':150}
WORK={'REFERENCE_CPU':420,'Scott_GPU':780,'Scott_CPU':120,'Wayne_GPU':780,'Wayne_CPU':120}
ORDER=list(WATCH);CASE_INDEX={'Scott_GPU':0,'Scott_CPU':0,'Wayne_GPU':1,'Wayne_CPU':1}
def read(path):return json.loads((ROOT/path).read_bytes())

def role():return os.environ.get('E569_PHASE')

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
    c.require(token['clock']=='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS' and token['owner_deadline_ns']-token['owner_start_ns']==3600*10**9,
        'Original3600-second owner descriptor, no legacy900/1800 cap')
    c.require(token['owner_start_ns']<=now<token['owner_deadline_ns'],'FIRST_TRIPLET_SHARED_OWNER_DEADLINE')
    c.require(not Path(stop_path).exists(),'FIRST_TRIPLET_SHARED_STOP')
    return (token['owner_deadline_ns']-now)/10**9

def verify_worker_environment(phase):
    contract=read(PREP+'/worker_environment_contract_v1.json');kind='GPU' if phase in GPU_POINTS else 'CPU'
    observed={key:os.environ.get(key) for key in contract['expected_'+kind]}
    c.require(observed==contract['expected_'+kind] and role()==phase,'Original environment before any framework import')
    return dict(phase=phase,environment=observed,frameworks_imported=False)

def require_phase_closed(phase):
    out=read(NS+'/'+phase+'_owned_phase_outcome_v1.json');receipt=read(NS+'/'+phase+'/GPU_worker_result_v1.json')
    c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']) and receipt['source_probe_restored'],
        'Prior actual GPU phase restored and original resources closed: '+phase)
    for k in ('raw_binding','capture_binding','construction_binding'):binding_check(receipt[k])
    c.require(receipt['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800), 'One complete fresh reference800 fields')
    return receipt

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
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--reference-worker' if phase=='REFERENCE_CPU' else '--gpu-worker' if phase in GPU_POINTS else '--cpu-worker'],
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
    c.require(phase in ORDER and role()==phase and os.environ.get('E569_NONCE')==token['nonce'] and os.getppid()==token['parent_pid'],'Original four-phase owner identity')
    binding_check(token['execution_plan_binding'])
    if phase in GPU_POINTS:
        from assets.strict_gpu_input_audit_e533_v1 import install
        split=install(plan,ROOT,c.require)
        for b in split['GPU_startup_binding_checks']:binding_check(b)
        plan=dict(plan,small_inputs=split['GPU_post_small_input_checks'])
    else:
        for b in plan['worker_bindings']:binding_check(b)
    deadline_check(token,OUT/'STOP.json')
    if phase=='REFERENCE_CPU':return plan
    spec=plan['case_specs'][CASE_INDEX[phase]]
    plan=dict(plan,case=spec['condition_case'],generation_inputs_binding=spec['generation_inputs_binding'],scoring_only_inputs_binding=spec['scoring_only_inputs_binding'],generation_field_keys=spec['generation_field_keys'])
    plan['GPU_input_bindings']=[b for b in plan['GPU_input_bindings'] if b['path']!=plan['original_Wayne_generation_binding']['path']]+[spec['generation_inputs_binding'],spec['fixed_primal_reference_binding']]
    return plan

def worker_environment(phase,nonce):
    return dict(os.environ,E569_NONCE=nonce,E569_PHASE=phase,CUDA_VISIBLE_DEVICES=c.UUID if phase in GPU_POINTS else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')

def require_reference_closed():
    out=read(NS+'/REFERENCE_CPU_owned_phase_outcome_v1.json');receipt=read(NS+'/REFERENCE_CPU/reference_worker_result_v1.json')
    c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'Full reference original resources closed')
    binding_check(receipt['reference_binding']);reference=read(receipt['reference_binding']['path']);plan=read(NS+'/execution_plan_v1.json')
    c.require(reference['full_raw_SHA_and_named_verified'] and not reference['prefix_only'] and reference['original_handle_closed']
        and reference['coordinates']==156042224 and reference['source_gradient_bindings']==[r['binding'] for r in plan['reference_gradient_rows']]
        and reference['normalizer']==plan['normalizer'] and reference['direction_sign']==-1,'Complete genuine stable self reference, never theoretical or prefix substitute')
    return reference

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
        reference=require_reference_closed()
        c.require(direction['direction_sign']==-1 and direction['source_gradient_bindings']==[r['binding'] for r in plan['source_gradient_rows']]
            and direction['rounded_direction_named_digest']==reference['rounded_direction_named_digest'] and direction['full_SHA_verified'] and direction['original_handle_closed'],'One identical actual new rounded vector in both cases')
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
        for local in case['local_caps']:
            c.require(F(native[local['metric']])<=F(local['local_prediction_upper']), 'Every retained stricter Scott local cap')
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
    reference=require_reference_closed();products=[];limits=[]
    for label in ('Scott','Wayne'):
        extra=read(NS+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')['current_native4_adjoint']
        c.require(extra['status']=='PASS_CURRENT_CASE_NATIVE4_AND_STABLE_PARAMETER_ADJOINT','Both own native2 and full parameter adjoints complete')
        products.append(F(extra['actual_q_dot_JVP_exact']));limits.append(F(extra['self_numeric_limit']))
    total=sum(products,F(0));limit=sum(limits,F(0))+F(reference['self_arithmetic_allowance'])
    c.require(abs(total-F(reference['self_adjoint']))<=limit,'Actual two-case composite matches full actual rounded shared reference')
    save('two_case_native4_combined_adjoint_v1.json',dict(actual_output_product_exact=str(total),actual_output_product=float(total),
        parameter_reference=reference['self_adjoint'],numeric_limit=float(limit),individual_improvements_not_implied=True,
        true_network_derivative_error_not_certified=True,finite_feasibility_unknown=True))
    from assets.retained_Scott_reference_e568_v1 import combine_mixed5,independent_mixed5_readback
    binding_check(plan['mixed5_array_binding']);seed_arrays=arrays(plan['mixed5_array_binding']['path']);mixed_design=read(plan['mixed5_design_binding']['path']);proof=read(plan['mixed5_proof_binding']['path']);independent_mixed=[]
    for i,label in enumerate(('Scott','Wayne')):
        gpu=require_phase_closed(label+'_GPU');raw=arrays(gpu['raw_binding']['path']);detail=read(NS+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')
        independent_mixed.append(independent_mixed5_readback(raw=raw,seed_arrays=seed_arrays,packet=mixed_design['cases'][i],detail=detail,proof=proof,numeric=plan['mixed5_numeric_rules'],require=c.require,case_index=i))
    save('independent_two_case_mixed5_original_array_readback_v1.json',dict(cases=independent_mixed,no_Torch_or_AD=True))
    mixed=[read(NS+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')['current_mixed5_response'] for label in ('Scott','Wayne')]
    save('two_case_mixed5_information_response_v1.json',combine_mixed5(mixed,c.require))
    return save('independent_two_case_current_gradient_readback_v1.json',dict(status='COMPLETE_TWO_CASE_CURRENT_GRADIENT_RESPONSE',cases=summaries,original_process_exit_facts=exits,new_JVPs=2,new_VJPs=0,new_unique_parameter_points=0,new_coefficients=0,optimizer_updates=0,joint_feasibility='UNKNOWN_NEW_COLUMN_NOT_YET_ANALYZED',training_admitted=False))

def run():
    c.framework_free();c.require(not OUT.exists(),'One named reference/two-JVP attempt, no automatic retry')
    scope=read(PREP+'/next_reference_first_two_case_GPU_scope_v1.json')
    for b in scope['input_bindings']:binding_check(b)
    plan=read(scope['prepared_plan_binding']['path']);ready=read(scope['preflight_binding']['path'])
    c.require(ready['ready_for_one_reference_first_two_case_run'] and plan['owner_seconds']==3600,'Complete CPU readiness and actual3600 clock acceptance')
    ok,inventory=resource_inventory(plan)
    if not ok:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_CASE_CONSUMED',inventory_binding=inventory)));return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);start=time.monotonic_ns();nonce=uuid.uuid4().hex
    save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,
        clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+3600*10**9,automatic_retries=0))
    errors=[];completed=[];independent=None
    for i,phase in enumerate(ORDER):
        try:
            c.require(deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')>=sum(WORK[x] for x in ORDER[i:])+300,'Reserve every remaining worker, readback150s and cleanup150s')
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
