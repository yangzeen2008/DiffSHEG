"""Owned real saved-output replay and preparation of one E515 forward case."""
from pathlib import Path
import copy,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e520_fixed_reserve_candidate_pipeline_20261020';OUT=ROOT/NS
SOURCE='assets/prepare_e520_fixed_reserve_pipeline_v1.py'
TARGET='assets/execute_e521_fixed_reserve_candidate_v1.py'
REVIEW='assets/review_e520_fixed_reserve_candidate_v1.py'
SCOPE='logs/e519_exact_empirical_reserve_witness_20261020/next_fixed_reserve_candidate_validation_scope_v1.json'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Frozen correction CPU input '+b['path'])


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded correction metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_preflight_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E520_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_preflight_plan_v1.json')['binding']==token['plan_binding'],'Original saved-output replay worker')
    protocol=read(plan['original_runtime_protocol_binding']['path']);catalog=read(plan['direction_catalog_binding']['path'])
    blocked={str((ROOT/r['binding']['path']).resolve()).casefold() for r in protocol['materials'] if r['role']=='checkpoint'}
    blocked.update(str((ROOT/r['raw_gradient']['binding']['path']).resolve()).casefold() for r in catalog['directions'])
    blocked.add(str((ROOT/catalog['common_materials']['anchor_delta']['binding']['path']).resolve()).casefold())
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No replay children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in blocked,'No checkpoint or full parameter maps in CPU replay')
    sys.addaudithook(audit)
    for b in plan['input_bindings']:verify(b)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU replay90/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Replay no CUDA, model or training')
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.review_e520_fixed_reserve_candidate_v1 import review
    design=read(plan['construction_design_binding']['path']);physical=read(plan['physical_plan_binding']['path'])
    reference=read(plan['E470_details_binding']['path']);raw=archive(design['base_output_reference_binding']['path'])
    detail=review(np=np,torch=torch,raw=raw,physical=physical,read=read,archive=archive,
        model=read(physical['inputs']['model']['binding']['path']),baseline_details=reference,E470_raw=raw,
        registry=read(design['current_registry_binding']['path']),scalar_contract=read(design['serialized_coefficient_contract_binding']['path']),
        E515_details=read(plan['E515_details_binding']['path']),budget=budget,require=c.require)
    c.require(detail['native']['profiles']==reference['native']['profiles']
              and detail['all5985_actual_values']==reference['all5985_actual_values']
              and detail['physical']==reference['physical'],'All actual original native values, physical primitives and exact guards replay identically')
    c.require(detail['native']['passed_original173_metrics']==163 and detail['native']['passed_original42_regions']==38
              and detail['native']['passed_lower_floors']==1439 and len(detail['physical']['failed_physical_sides'])==11
              and not detail['actual_point_all_original_gates_passed']
              and all(r['change']==0 for r in detail['all173_actual_changes_from_E470']),
              'Replay preserves rejected E470, no false new-point admission')
    reference515=read(plan['E515_details_binding']['path']);raw515=archive(plan['E515_output_binding']['path'])
    replay515=review(np=np,torch=torch,raw=raw515,physical=physical,read=read,archive=archive,
        model=read(physical['inputs']['model']['binding']['path']),baseline_details=reference,E470_raw=raw,
        registry=read(design['current_registry_binding']['path']),scalar_contract=read(design['serialized_coefficient_contract_binding']['path']),
        E515_details=reference515,budget=budget,require=c.require)
    c.require(replay515['native']['profiles']==reference515['native']['profiles']
              and replay515['all5985_actual_values']==reference515['all5985_actual_values']
              and replay515['physical']==reference515['physical']
              and replay515['native']['passed_original173_metrics']==169
              and replay515['native']['passed_original42_regions']==40
              and replay515['native']['passed_lower_floors']==1440
              and len(replay515['physical']['failed_physical_sides'])==4
              and all(r['change']==0 for r in replay515['all173_actual_changes_from_E515']),
              'Actual saved E515 replays exactly and all173 E515 comparisons are zero')
    save('real_E515_saved_output_replay_v1.json',dict(status='PASS_REAL_SAVED_E515_ALL173_5985_GUARDS_AND_COMPARISON',
        native_rows=173,primitive_rows=5985,original_sides=11970,OR_groups=7,OR_alternatives=13680,
        passed_native173=169,passed_canonical42=40,passed_floor1440=1440,failed_sides=4,
        all_actual_values_and_original_guard_records_exact=True,all173_E515_comparison_changes_zero=True,
        CUDA_initialized=False,model_calls=0,new_parameter_points=0,new_solver_calls=0))
    for b in plan['input_bindings']:verify(b)
    budget();save('real_E470_saved_output_replay_v1.json',dict(status='PASS_ALL173_NATIVE_5985_PRIMITIVES_AND_ALL_ORIGINAL_GUARDS_REAL_SAVED_E470_REPLAY',
        native_rows=173,primitive_rows=5985,original_sides=11970,OR_groups=7,OR_alternatives=13680,
        all_actual_values_and_original_guard_records_exact=True,passed_native173=163,passed_canonical42=38,passed_floor1440=1439,
        current_point_still_rejected=True,CUDA_initialized=False,model_calls=0,new_parameter_points=0,new_solver_calls=0,
        helper_constructed_or_executed=False,new_candidate_output_generated=False,seconds=time.monotonic()-began,peak_RSS_bytes=peak))


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh correction pipeline preparation only')
    scope=read(SCOPE)
    for b in scope['input_bindings']:verify(b)
    design=read(scope['construction_design_binding']['path'])
    original=read('logs/e470_real_fixed_point_20261020_v2/execution_plan_v1.json')
    from assets.build_e520_fixed_reserve_pipeline_v1 import build
    c.require((ROOT/TARGET).read_text('utf8')==build(),'Entire new executor equals deterministic fixed-point wiring')
    files=[SOURCE,TARGET,REVIEW,'assets/build_e520_fixed_reserve_pipeline_v1.py','assets/fixed_E470_affine_correction_e513_v1.py','assets/review_e514_fixed_correction_output_v1.py']
    for path in files:compile((ROOT/path).read_bytes(),path,'exec')
    baseline=c.snapshot('logs/e470_real_fixed_point_20261020_v2/actual_native_and_physical_all_original_gates_v1.json')['binding']
    inputs=scope['input_bindings']+[c.snapshot(SCOPE)['binding'],baseline,original['physical_plan_binding'],original['platform_binding'],original['original_runtime_protocol_binding']]
    inputs += [design[k] for k in ('base_output_reference_binding','current_registry_binding','serialized_coefficient_contract_binding')]
    inputs += [c.snapshot(path)['binding'] for path in files]
    E515_details=design['prior_actual_comparison_binding'];E515_output=read(E515_details['path'])['raw_binding']
    inputs += [E515_details,E515_output,c.snapshot('assets/review_e514_fixed_correction_output_v1.py')['binding']]
    for row in original['sources']+original['protected']+original['small_inputs']:c.verify(row)
    for b in inputs:verify(b)
    OUT.mkdir();env_contract=read(design['worker_environment_contract_binding']['path'])
    save('worker_environment_contract_v1.json',env_contract)
    env=dict(env_contract['expected_CPU'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    pb=save('CPU_preflight_plan_v1.json',dict(input_bindings=inputs,construction_design_binding=scope['construction_design_binding'],
        original_runtime_protocol_binding=original['original_runtime_protocol_binding'],direction_catalog_binding=original['direction_catalog_binding'],
        physical_plan_binding=original['physical_plan_binding'],platform_binding=original['platform_binding'],E470_details_binding=baseline,
        E515_details_binding=E515_details,E515_output_binding=E515_output,worker_environment=env,worker_seconds=90,owner_seconds=110,RSS_cap_bytes=2<<30,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();peak=0;nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Replay parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<2<<30,'One replay process/2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,**env,E520_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Complete actual saved-output replay before GPU readiness')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Replay native resources not closed'))
    outcome=save('CPU_owned_outcome_v1.json',dict(status='PASS_REAL_SAVED_REPLAY_AND_RESOURCES_CLOSED' if not errors else 'STOP_PIPELINE_REPLAY_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,owner_seconds=time.monotonic()-began,peak_RSS_bytes=peak))
    c.require(not errors,'Real CPU replay and original resources closed')
    staged=copy.deepcopy(original);staged.pop('physical_proxy_binding',None)
    staged.update(status='PREPARED_ONE_FIXED_E470_CORRECTION_FORWARD_ORIGINAL_NATIVE_REVIEW',
        correction_coefficient_binding=design['serialized_coefficient_contract_binding'],
        E470_construction_binding=design['exact_E470_base_construction_binding'],E470_output_binding=design['base_output_reference_binding'],
        E470_details_binding=baseline,current_registry_binding=design['current_registry_binding'],
        CPU_pipeline_readiness_binding=outcome,E515_details_binding=E515_details,E515_output_binding=E515_output,actual_GPU_runtime_exercised=False)
    staged['worker_environment_contract_binding']=c.snapshot(NS+'/worker_environment_contract_v1.json')['binding']
    staged['sources'] += [c.snapshot(path) for path in files if path not in {r['binding']['path'] for r in staged['sources']}]
    add=[design[k] for k in ('serialized_coefficient_contract_binding','exact_E470_base_construction_binding','base_output_reference_binding','current_registry_binding')]+[baseline,scope['construction_design_binding'],staged['worker_environment_contract_binding']]
    add += [E515_details,E515_output]
    staged['small_inputs'] += [c.snapshot(b['path']) for b in add if b['path'] not in {r['binding']['path'] for r in staged['small_inputs']}]
    save('prepared_real_fixed_point_execution_plan_v1.json',staged)
    save('CPU_preparation_result_v1.json',dict(status='COMPLETE_CPU_REAL_REPLAY_EXECUTOR_WIRED_INDEPENDENT_REVIEW_PENDING',
        prepared_plan_binding=c.snapshot(NS+'/prepared_real_fixed_point_execution_plan_v1.json')['binding'],
        CPU_outcome_binding=outcome,construction_design_binding=scope['construction_design_binding'],
        actual_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_solver_calls=0))
    print('PASS_E520_REAL_SAVED_OUTPUT_REPLAY_AND_EXECUTOR_WIRING')


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('CPU-only real saved-output preparation')
