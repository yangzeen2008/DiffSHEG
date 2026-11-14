"""Shared owner/deadline and phase custody for one future real first triplet."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e525_first_cross_clip_triplet_20261020';OUT=ROOT/NS
PREP='logs/e524_first_triplet_executor_20261020'
SOURCE='assets/execute_e525_first_cross_clip_triplet_v1.py'
GPU_POINTS={'B1_GPU':'unmoved_B1','CFM_GPU':'original_CFM_fixed_point','E521_GPU':'fixed_E521'}
WATCH={'B1_GPU':450,'CFM_GPU':450,'REF_CPU':90,'E521_GPU':810,'FINAL_CPU':150}
WORK={'B1_GPU':420,'CFM_GPU':420,'REF_CPU':60,'E521_GPU':780,'FINAL_CPU':120}
ORDER=list(WATCH)


def read(path):return json.loads((ROOT/path).read_bytes())
def role():return os.environ.get('E525_PHASE')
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


def arm(phase):
    c.framework_free();token=read(NS+'/run_consumed_v1.json');plan=read(NS+'/execution_plan_v1.json')
    c.require(phase in ORDER and role()==phase and os.environ.get('E525_NONCE')==token['nonce'] and os.getppid()==token['parent_pid'],
        'Original owner and phase identity')
    c.require(c.snapshot(NS+'/execution_plan_v1.json')['binding']==token['execution_plan_binding'],'Original plan SHA')
    for b in plan['worker_bindings']:binding_check(b)
    deadline_check(token,OUT/'STOP.json')
    return plan


def worker_environment(phase,nonce):
    c.require(phase in ORDER,'One of five fixed phases')
    return dict(os.environ,E525_NONCE=nonce,E525_PHASE=phase,CUDA_VISIBLE_DEVICES=c.UUID if phase in GPU_POINTS else '',
        CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')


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


def require_reference_handoff(plan):
    admission=read(NS+'/reference_handoff_admission_v1.json');binding_check(admission['handoff_binding'])
    handoff=read(admission['handoff_binding']['path']);binding_check(handoff['contract_binding'])
    c.require(handoff['case_id']==plan['case']['case_id'] and not handoff['candidate_changed_by_reference']
        and handoff['generation_binding']==plan['generation_inputs_binding']
        and handoff['scoring_binding']==plan['scoring_only_inputs_binding']
        and handoff['candidate_scalar_binding']==plan['correction_coefficient_binding'], 'Fresh references handed to the same fixed case and unchanged scalar point')
    for phase in ('B1_GPU','CFM_GPU'):
        receipt=require_phase_closed(phase)
        c.require(handoff['reference_receipts'][phase]==receipt['raw_binding'],'Exactly the closed fresh reference outputs')
    return handoff


def independent_readback(plan):
    from fractions import Fraction as F
    from decimal import Decimal
    from assets.finalize_e400_composite_output_v1 import arrays
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
    exits=[]
    for phase in ORDER:
        out=read(NS+'/'+phase+'_owned_phase_outcome_v1.json')
        c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'All five native phase resources closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for phase,point in GPU_POINTS.items():
        receipt=require_phase_closed(phase)
        c.require(receipt['point']==point and receipt['case_id']==plan['case']['case_id'] and receipt['fresh_case_forward']
            and not receipt['verified_archived_prediction_reused'] and receipt['point_state_hash']==plan['expected_point_state_hashes'][point]
            and receipt['state_hash_before']==receipt['state_hash_after'] and receipt['execution_state_hash_restored'],
            'Actual same-parameter fresh case, no old output reuse and complete source restoration')
        raw=arrays(receipt['raw_binding']['path']);c.require(len(raw)==13,'Three complete fresh13-array captures')
        for i in range(4):
            window=raw['fixed_candidate_window_'+str(i)];prefix=raw['fixed_candidate_prefix_'+str(i)];mask=raw['fixed_candidate_mask_'+str(i)]
            c.require(window[0]==prefix[0]==mask[0]==(1,34,192) and window[2]==prefix[2]=='<f8' and mask[2]=='|b1'
                and all(v==prefix[1][k] for k,v in enumerate(window[1]) if mask[1][k]), 'Every actual shape/dtype/known-value history')
            if i:
                previous=raw['fixed_candidate_window_'+str(i-1)][1]
                c.require(prefix[1][:20*192].tobytes()==previous[10*192:30*192].tobytes(),'Three generated-prefix recurrences')
            else:c.require(not any(prefix[1]) and not any(mask[1]),'No GT or old output at cold start')
        committed=raw['fixed_candidate_committed']
        chunks=[raw['fixed_candidate_window_0'][1][:30*192].tobytes()]+[raw['fixed_candidate_window_'+str(i)][1][20*192:30*192].tobytes() for i in (1,2,3)]
        c.require(committed[0]==(1,60,192) and committed[2]=='<f8' and b''.join(chunks)==committed[1].tobytes(),'Actual unique60-frame stitching')
    handoff=require_reference_handoff(plan);contract=read(handoff['contract_binding']['path'])
    final=read(NS+'/FINAL_CPU/CPU_review_v1.json');binding_check(final['details_binding']);detail=read(final['details_binding']['path'])
    reference=contract['strict_paired_reference_profiles'];caps={r['metric']:r['original_native_cap'] for r in contract['native173_original_direct_guards']}
    c.require(len(caps)==173 and caps=={k:min(reference['unmoved_B1'][k],reference['original_CFM_fixed_point'][k]) for k in caps},'All173 fresh paired reference minima')
    decisions={k:detail['native_profile'][k]<=caps[k] for k in caps}
    c.require(len(detail['all173_native_rows'])==173 and all(r==dict(metric=r['metric'],value=detail['native_profile'][r['metric']],
        cap=caps[r['metric']],passed=decisions[r['metric']]) for r in detail['all173_native_rows']), 'Every final native cap and decision')
    values=list(map(F,detail['primitive_values']));fail=[]
    for i,(v,row) in enumerate(zip(values,contract['primitive_rows'])):
        for side,excess in ((2*i,v-F(Decimal(row['upper_exact']))),(2*i+1,F(Decimal(row['lower_exact']))-v)):
            if excess>0:fail.append(dict(original_side_index=side,key=row['key'],excess=float(excess)))
    c.require(len(values)==5985 and fail==detail['physical']['failed_physical_sides'],'All11970 new-case exact physical sides independently checked')
    OR=[]
    for group in contract['existential_obligations']:
        bound=F(Decimal(group['bound_exact']));count=sum(values[i]>=bound if group['operator']=='some_cell_ge' else values[i]<=bound for i in group['candidate_primitive_indices'])
        OR.append(dict(metric=group['metric'],operator=group['operator'],candidate_count=len(group['candidate_primitive_indices']),satisfying_count=count,passed=count>0,witness_selected=False))
    canonical=sum(decisions[r['metric']] for r in contract['canonical42_original_direct_guards'])
    floors=sum(values[r['primitive_index']]>=F(r['original_floor']['required_raw_floor']) for r in contract['original1440_floor_links'])
    passed=all(decisions.values()) and canonical==42 and floors==1440 and not fail and all(r['passed'] for r in OR)
    c.require(OR==detail['physical']['OR_groups'] and passed==detail['all_guards_passed']==final['actual_point_passed']
        and sum(decisions.values())==final['passed_native173'] and canonical==final['passed_canonical42'] and floors==final['passed_floor1440'], 'Actual scientific outcome separately admitted from execution')
    deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
    return save('independent_first_triplet_readback_v1.json',dict(status='COMPLETE_INDEPENDENT_ONE_FIRST_CROSS_CLIP_CASE',
        case_id=plan['case']['case_id'],original_process_exit_facts=exits,passed_native173=sum(decisions.values()),passed_canonical42=canonical,
        passed_floor1440=floors,physical_failed_sides=fail,OR_groups=OR,actual_point_passed=passed,
        scientific_tolerance=0,new_unique_parameter_definitions=0,temporary_state_reconstructions=3,optimizer_updates=0,
        historical_val_exposure_disclosed=True,untouched_test_or_generalization_claim=False))


def cpu_worker():
    phase=role();plan=arm(phase);began=time.monotonic();save('CPU_environment_before_framework_v1.json',verify_worker_environment(phase))
    refs={k:require_phase_closed(k) for k in ('B1_GPU','CFM_GPU')}
    if phase=='FINAL_CPU':refs['E521_GPU']=require_phase_closed('E521_GPU')
    blocked={str((ROOT/x).resolve()).casefold() for x in plan['blocked_parameter_paths']}
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU child or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in blocked,'CPU cannot load checkpoint/maps')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
        c.require(time.monotonic()-began<WORK[phase] and peak<2<<30 and not torch.cuda.is_initialized(), 'CPU phase work/RSS/no CUDA')
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read(plan['original_runtime_protocol_binding']['path']),budget)
    from assets.cross_clip_contract_e523_v1 import profile_output,compile_contract,review_output
    def arrays(b):
        binding_check(b,budget)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    score=arrays(plan['scoring_only_inputs_binding']);template=read(plan['physical_template_binding']['path'])
    raw={k:arrays(v['raw_binding'])['fixed_candidate_committed'] for k,v in refs.items()}
    if phase=='REF_CPU':
        b,unused=profile_output(np,torch,raw['B1_GPU'],score,budget,c.require);f,unused=profile_output(np,torch,raw['CFM_GPU'],score,budget,c.require)
        contract=compile_contract(template,b,f,c.require)
        cb=save('new_case_paired_reference_contract_v1.json',contract)
        save('reference_handoff_v1.json',dict(status='NEW_REFERENCE_CONTRACT_READY_CANDIDATE_NOT_YET_EXECUTED',
            case_id=plan['case']['case_id'],contract_binding=cb,reference_receipts={k:v['raw_binding'] for k,v in refs.items()},
            generation_binding=plan['generation_inputs_binding'],scoring_binding=plan['scoring_only_inputs_binding'],
            candidate_scalar_binding=plan['correction_coefficient_binding'],candidate_changed_by_reference=False,CPU_seconds=time.monotonic()-began))
    else:
        handoff=read(NS+'/REF_CPU/reference_handoff_v1.json');binding_check(handoff['contract_binding'],budget)
        contract=read(handoff['contract_binding']['path'])
        result=review_output(np,torch,raw['E521_GPU'],score,contract,budget,c.require)
        rb=save('new_case_native_and_physical_review_v1.json',result)
        save('CPU_review_v1.json',dict(status='COMPLETE_ONE_NEW_CASE_FULL_NATIVE_PHYSICAL_REVIEW',details_binding=rb,
            actual_point_passed=result['all_guards_passed'],passed_native173=result['passed_native173'],passed_canonical42=result['passed_canonical42'],
            passed_floor1440=result['passed_floor1440'],physical_failed_sides=len(result['physical']['failed_physical_sides']),
            OR_groups_passed=sum(r['passed'] for r in result['physical']['OR_groups']),CPU_seconds=time.monotonic()-began))
    budget()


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
    ready=r.returncode==0 and parts[:2]==[c.UUID,c.GPU_NAME] and free>=10240 and ok and memory.available>=16<<30 and disk>=2<<30
    value=dict(ready=bool(ready),host_available_bytes=int(memory.available),GPU_free_MiB=free,nvidia_stdout=r.stdout,
        nvidia_stderr=r.stderr,disk_free_bytes=disk,actual_case_consumed=False)
    path=ROOT/PREP/('runtime_resource_inventory_'+uuid.uuid4().hex+'.json')
    with path.open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,separators=(',',':'))
    return bool(ready),c.snapshot(path)['binding']


def run():
    c.framework_free();c.require(not OUT.exists(),'One unconsumed first-case triplet, no retries')
    scope=read(PREP+'/next_one_GPU_first_triplet_scope_v1.json')
    for b in scope['input_bindings']:binding_check(b)
    plan=read(scope['prepared_plan_binding']['path']);ready=read(scope['independent_preflight_binding']['path'])
    c.require(ready['pipeline_ready_for_one_case'] and plan['owner_seconds']==2100 and plan['case']['case_id']=='1_wayne_0_89_89/144123/cold_start_first60',
        'Independent first-case pipeline and exact shared budget')
    unused,inventory=resource_inventory(plan);iv=read(inventory['path'])
    if not iv['ready']:print(json.dumps(dict(status='RESOURCE_NOT_READY_NO_CASE_CONSUMED',inventory_binding=inventory)));return 3
    OUT.mkdir();pb=save('execution_plan_v1.json',plan);start=time.monotonic_ns();nonce=uuid.uuid4().hex
    save('run_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,execution_plan_binding=pb,resource_inventory_binding=inventory,
        clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9,automatic_retries=0))
    errors=[];completed=[]
    for i,phase in enumerate(ORDER):
        try:
            remaining=deadline_check(read(NS+'/run_consumed_v1.json'),OUT/'STOP.json')
            c.require(remaining>=sum(WORK[x] for x in ORDER[i:])+150,'Remaining worker budgets and cleanup reserved before phase launch')
            if phase=='E521_GPU':
                save('reference_handoff_admission_v1.json',dict(handoff_binding=c.snapshot(NS+'/REF_CPU/reference_handoff_v1.json')['binding']))
                require_reference_handoff(plan)
            out=owned_phase(phase,nonce);c.require(not out['errors'] and out['resources_closed'],'Phase and native cleanup completed')
            completed.append(phase)
        except BaseException as exc:errors.append(dict(phase=phase,type=type(exc).__name__,message=str(exc)));break
    review=read(NS+'/FINAL_CPU/CPU_review_v1.json') if not errors and len(completed)==5 else None
    independent=None
    if review is not None:
        try:independent=independent_readback(plan)
        except BaseException as exc:errors.append(dict(stage='independent_readback',type=type(exc).__name__,message=str(exc)))
    save('actual_outcome_v1.json',dict(status='COMPLETE_FIRST_CROSS_CLIP_TRIPLET' if not errors else 'STOP_FIRST_TRIPLET_NO_RETRY',errors=errors,
        completed_phases=completed,actual_point_passed=review['actual_point_passed'] if review else None,
        independent_binding=independent,owner_seconds=(time.monotonic_ns()-start)/1e9,methods_executed=len([x for x in completed if x in GPU_POINTS]),optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_outcome_v1.json')));return int(bool(errors))
