"""Prepare the complete first-triplet plan and exercise real CPU stop guards."""
from pathlib import Path
import ast,copy,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets import triplet_runtime_e524_v1 as runtime
from assets.finalize_e431_screen23_v1 import closed
from assets.build_e524_first_triplet_executor_v1 import build,TARGET
NS=runtime.PREP;OUT=ROOT/NS;SOURCE='assets/prepare_e524_first_triplet_executor_v1.py'
PREV='logs/e523_cross_clip_adapter_and_contract_20261020_r3'
SCOPE=PREV+'/next_CPU_first_triplet_executor_preparation_scope_v1.json'


def read(path):return json.loads((ROOT/path).read_bytes())
def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Frozen first-triplet preparation input '+b['path'])
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<8<<20,'Compact first-triplet preparation output')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def guard_worker(mode):
    c.framework_free();token=read(NS+'/'+mode+'_guard_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E524_NONCE')==token['nonce'],'Original real CPU guard child')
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
            new_GPU_calls=0,new_model_calls=0,guard_implementation='assets/triplet_runtime_e524_v1.py:deadline_check'))


def test_guard(mode):
    qpc,unused,closer,support=c.helpers();env=read(NS+'/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[]
    nonce=uuid.uuid4().hex;now=time.monotonic_ns();start=now if mode=='STOP' else now-2099*10**9
    descriptor=dict(clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9)
    save(mode+'_guard_token_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,descriptor=descriptor,
        runtime_binding=c.snapshot('assets/triplet_runtime_e524_v1.py')['binding'],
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
                env=dict(os.environ,E524_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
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


def main():
    c.framework_free();c.require(not OUT.exists() and not runtime.OUT.exists(),'Fresh CPU preparation; future actual case absent')
    scope=read(SCOPE)
    for b in scope['input_bindings']:verify(b)
    c.require((ROOT/TARGET).read_text('utf8')==build(),'Actual GPU executor exactly equals deterministic verified-source wiring')
    files=[SOURCE,TARGET,'assets/triplet_runtime_e524_v1.py','assets/fixed_triplet_state_e524_v1.py',
        'assets/build_e524_first_triplet_executor_v1.py','assets/cross_clip_contract_e523_v1.py']
    for path in files:compile((ROOT/path).read_bytes(),path,'exec')
    original=read('logs/e521_fixed_reserve_candidate_20261020/execution_plan_v1.json');base_protocol=read(original['original_runtime_protocol_binding']['path'])
    ref_protocol=read('logs/e296_finite_points_20261014/protocol_v1.json');CFM=next(r for r in ref_protocol['materials'] if r['role']=='CFM_delta')
    refs=read('logs/e296_finite_points_20261014/worker_result_v1.json');candidate=read('logs/e521_fixed_reserve_candidate_20261020/GPU_worker_result_v1.json')
    expected={dict(baseline_B1='unmoved_B1',CFM_proposed_point='original_CFM_fixed_point')[r['point']]:r['temporary_point_state_hash']
        for r in refs['records'] if r['point'] in ('baseline_B1','CFM_proposed_point')};expected['fixed_E521']=candidate['point_state_hash']
    env=read('logs/e520_fixed_reserve_candidate_pipeline_20261020/worker_environment_contract_v1.json')
    for row in original['sources']+original['protected']+original['small_inputs']:c.verify(row)
    inputs={b['path']:b for b in scope['input_bindings']}
    for path in files+['logs/e296_finite_points_20261014/worker_result_v1.json',
        'logs/e521_fixed_reserve_candidate_20261020/GPU_worker_result_v1.json',
        'logs/e521_fixed_reserve_candidate_20261020/fixed_parameter_construction_receipt_v1.json']:
        inputs[path]=c.snapshot(path)['binding']
    for b in inputs.values():verify(b)
    OUT.mkdir();save('worker_environment_contract_v1.json',env)
    bp=copy.deepcopy(original);bp.update(status='PREPARED_ONE_FIRST_CROSS_CLIP_TRIPLET_NOT_EXECUTED',case=scope['first_case'],
        generation_inputs_binding=scope['generation_inputs_binding'],scoring_only_inputs_binding=scope['scoring_only_inputs_binding'],
        CFM_delta=CFM,expected_point_state_hashes=expected,
        expected_E521_named_digest=read('logs/e521_fixed_reserve_candidate_20261020/fixed_parameter_construction_receipt_v1.json')['candidate_parameter_named_digest'],
        physical_template_binding=read(PREV+'/CPU_plan_v1.json')['template_binding'],owner_seconds=2100,
        phase_worker_seconds=runtime.WORK,phase_watchdog_seconds=runtime.WATCH,final_cleanup_reserve_seconds=150,
        remaining_phases_reservation='sum remaining work caps+150sec cleanup, not watchdog sum equality at initial start',
        temporary_state_reconstructions=3,new_unique_parameter_definitions=0,expected_fields_per_network=2400,
        old_predicted_or_archived_output_reuse_authorized=False,remaining_seven_cases_authorized=False,
        point_definition_bindings=dict(unmoved_B1=original['original_runtime_protocol_binding'],original_CFM_fixed_point=CFM['binding'],fixed_E521=original['correction_coefficient_binding']))
    bp['sources'] += [c.snapshot(path) for path in files if path not in {r['binding']['path'] for r in bp['sources']}]
    bp['worker_bindings']=[c.snapshot(path)['binding'] for path in files]
    catalogue=read(original['direction_catalog_binding']['path'])
    bp['blocked_parameter_paths']=[r['binding']['path'] for r in base_protocol['materials'] if r['role']=='checkpoint']+[CFM['binding']['path'],
        catalogue['common_materials']['anchor_delta']['binding']['path']]+[r['raw_gradient']['binding']['path'] for r in catalogue['directions']]
    bp['GPU_forbidden_scoring_and_old_outputs']=[scope['scoring_only_inputs_binding']['path']]+[r['binding']['path'] for r in base_protocol['materials'] if r['role'] in ('bank','anchor_raw')]
    bp['GPU_forbidden_scoring_and_old_outputs'] += [original[k]['path'] for k in ('E470_output_binding','E515_output_binding')]+[candidate['raw_binding']['path']]
    keys=('generation_inputs_binding','direction_catalog_binding','CPU_readiness_binding','E470_construction_binding','correction_coefficient_binding','original_runtime_protocol_binding','platform_binding')
    bp['GPU_input_bindings']=[bp[k] for k in keys]
    bp['worker_environment_contract_binding']=c.snapshot(NS+'/worker_environment_contract_v1.json')['binding']
    prepared=save('prepared_first_triplet_execution_plan_v1.json',bp)
    save('CPU_preparation_plan_v1.json',dict(input_bindings=list(inputs.values()),sources=[c.snapshot(path) for path in files],
        prepared_plan_binding=prepared,CFM_large_map_full_SHA_reverified=False,actual_GPU_calls=0,new_parameter_points=0))
    stop=test_guard('STOP');deadline=test_guard('DEADLINE')
    c.require(not runtime.OUT.exists(),'CPU guard tests never create actual case namespace')
    save('CPU_preparation_result_v1.json',dict(status='COMPLETE_FIRST_TRIPLET_EXECUTOR_AND_REAL_SHARED_GUARDS_INDEPENDENT_REVIEW_PENDING',
        prepared_plan_binding=prepared,STOP_outcome_binding=stop,DEADLINE_outcome_binding=deadline,
        actual_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_output_points=0,new_solver_calls=0,new_coefficients=0,optimizer_updates=0,
        original_2100_descriptor_accepted_in_child=True,real_cross_process_STOP_and_deadline_triggered=True))
    print('PASS_E524_CPU_EXECUTOR_AND_REAL_SHARED_DEADLINE_STOP_PREPARATION')


if __name__=='__main__':
    if sys.argv[1:]==['--run']:main()
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:raise SystemExit('CPU-only explicit --run, no GPU entry')
