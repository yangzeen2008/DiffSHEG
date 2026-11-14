"""CPU-only original worker environment audit and unexecuted E470 preparation."""
from pathlib import Path
import ast,copy,importlib,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e469_original_environment_20261020_v2';OUT=ROOT/NS
SOURCE='assets/prepare_e469_original_environment_v2.py'
OLD='assets/execute_e468_real_fixed_point_v1.py'
NEW='assets/execute_e470_real_fixed_point_v2.py'
OLD_PREP='logs/e467_gpu_worker_bootstrap_fix_20261019'
FAILED='logs/e468_real_fixed_point_20261019'
SCOPE=FAILED+'/next_CPU_environment_contract_audit_scope_v1.json'
REFERENCE='assets/probe_e376_saved_anchor_fixed_point_v1.py'


def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<8<<20,'Bounded CPU-only environment metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def functions(text):return {n.name:n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}


def original_env_expression(text):
    run=functions(text)['run']
    return next(n.value for n in ast.walk(run) if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='env' for t in n.targets))


def reference_environment(expression):
    c.require(isinstance(expression,ast.Call) and isinstance(expression.func,ast.Name)
              and expression.func.id=='dict' and len(expression.args)==1
              and ast.dump(expression.args[0])==ast.dump(ast.parse('os.environ',mode='eval').body),
              'Original explicit inherited environment dictionary')
    result={}
    for item in expression.keywords:
        c.require(item.arg is not None,'No dynamic original environment keyword expansion')
        if isinstance(item.value,ast.Name):
            c.require(item.value.id=='UUID','Only original bound GPU UUID name');value=c.UUID
        else:value=ast.literal_eval(item.value)
        c.require(isinstance(value,str),'Original environment values are strings')
        result[item.arg]=value
    return result


def setup_block(text,name):
    body=functions(text)[name].body
    first=next(i for i,n in enumerate(body) if isinstance(n,ast.Expr)
        and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='torch.set_num_threads')
    last=next(i for i,n in enumerate(body[first:],first) if isinstance(n,ast.Expr)
        and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='torch.cuda.manual_seed_all')
    return ast.Module(body=body[first:last+1],type_ignores=[])


def probe(phase):
    began=time.monotonic();c.framework_free()
    module=importlib.import_module('assets.execute_e470_real_fixed_point_v2')
    observed=module.verify_worker_environment(phase)
    plan=read(FAILED+'/execution_plan_v1.json')
    protocol=read(plan['original_runtime_protocol_binding']['path'])
    catalog=read(plan['direction_catalog_binding']['path'])
    blocked={str((ROOT/x['binding']['path']).resolve()).casefold() for x in protocol['materials']}
    blocked.update(str((ROOT/x['raw_gradient']['binding']['path']).resolve()).casefold()
                   for x in catalog['directions'])
    def audit(event,args):
        c.require(event!='subprocess.Popen','Isolated CPU environment probe cannot spawn children')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in blocked,
                      'CPU environment probe cannot open original model/data/maps')
    sys.addaudithook(audit)
    # Execute the real GPU bootstrap statements only, without substituting arm,
    # model, sampler or evaluation callbacks. The full worker is never called.
    from assets.prepare_e467_gpu_bootstrap_fix_v1 import bootstrap_statements
    namespace=dict(module.__dict__,plan=plan)
    exec(compile(bootstrap_statements(NEW),NEW+':actual-bootstrap-only','exec'),namespace)
    import numpy as np,torch,psutil
    import scipy
    importlib.import_module('assets.current28_native_gate_e375_v1')
    importlib.import_module('assets.saved_output_proxy_e433_v1')
    c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','datasets','trainers') for n in sys.modules),
              'No CUDA initialization or model/data/training imports in CPU probe')
    expected=read(NS+'/worker_environment_contract_v1.json')['expected_'+phase]
    actual={k:os.environ.get(k) for k in expected}
    c.require(actual==expected==observed['environment'],'Actual environment survives real CPU library imports')
    c.require(sys.flags.isolated==1 and sys.flags.no_site==1 and str(torch.__version__)=='2.1.0+cu121',
              'Exact original isolated interpreter and Torch build')
    print(json.dumps(dict(status='PASS_REAL_ISOLATED_CPU_ENVIRONMENT_AND_IMPORTS_ONLY',phase=phase,
        environment_before_Torch=observed,environment_after_CPU_imports=actual,
        source_binding=c.snapshot(NEW)['binding'],versions=dict(torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,psutil=psutil.__version__),
        psutil_path=psutil.__file__,seconds=time.monotonic()-began,CUDA_initialized=False,
        full_GPU_worker_executed=False,model_calls=0,new_parameter_points=0,original_material_contents_opened=False)),flush=True)


def owned_probe(module,phase):
    unused,jobs,closer,support=module.phase_job_helpers(phase);job=proc=cleanup=construction=None;errors=[]
    began=time.monotonic();peak=0
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<60,'CPU environment probe parent60 seconds')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One CPU probe worker and1GiB RSS')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        env=module.worker_environment(phase,uuid.uuid4().hex)
        with (OUT/(phase+'_CPU_stdout.txt')).open('xb') as stdout,(OUT/(phase+'_CPU_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--probe',phase],
                cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual isolated '+phase+'-environment CPU probe completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    native_closed=bool(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed']
                       and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'])
    if not native_closed:errors.append(dict(message='Original CPU probe native resource closure not confirmed'))
    report=dict(status='PASS_CPU_ENVIRONMENT_PROBE_AND_RESOURCES_CLOSED' if not errors else 'STOP_CPU_ENVIRONMENT_PROBE_NO_RETRY',
        phase=phase,errors=errors,owned_cleanup=cleanup,resources_closed=native_closed,peak_RSS_bytes=peak,
        parent_seconds=time.monotonic()-began,stdout_binding=c.snapshot(NS+'/'+phase+'_CPU_stdout.txt')['binding'] if (OUT/(phase+'_CPU_stdout.txt')).exists() else None,
        stderr_binding=c.snapshot(NS+'/'+phase+'_CPU_stderr.txt')['binding'] if (OUT/(phase+'_CPU_stderr.txt')).exists() else None,actual_GPU_calls=0,new_parameter_points=0)
    binding=save(phase+'_CPU_owned_outcome_v1.json',report)
    c.require(not errors and closed(cleanup),'Actual CPU probe successful and original handles closed')
    result=json.loads((OUT/(phase+'_CPU_stdout.txt')).read_bytes())
    c.require(result['phase']==phase and not result['CUDA_initialized'] and result['new_parameter_points']==result['model_calls']==0,
              'CPU-only actual environment observation, no real-point replay')
    return binding,result


def main():
    c.framework_free();c.require(not OUT.exists() and not (ROOT/NEW).exists(),'Fresh CPU environment audit, no automatic retry')
    scope=read(SCOPE)
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Original scoped input binding')
    plan=read(scope['original_execution_plan_binding']['path']);stop=read(scope['actual_stop_readback_binding']['path'])
    phase=read(FAILED+'/GPU_owned_phase_outcome_v1.json')
    c.require(closed(phase['owned_cleanup']) and stop['temporary_parameter_point_constructed']
              and not stop['outputs_saved'] and not stop['CPU_quality_review_started'],'Original actual construction and stop preserved')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    old=(ROOT/OLD).read_text('utf8');reference=(ROOT/REFERENCE).read_text('utf8')
    ref=reference_environment(original_env_expression(reference))
    c.require(ref==dict(CUDA_VISIBLE_DEVICES=c.UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline'),
              'Complete exact original explicit worker environment, not one guessed variable')
    c.require(ast.dump(setup_block(reference,'worker'))==ast.dump(setup_block(old,'gpu_worker')),
              'All original threads/determinism/TF32/cudnn/seed setup statements already identical')
    fixed=old.replace('execute_e468_real_fixed_point_v1.py','execute_e470_real_fixed_point_v2.py')
    fixed=fixed.replace('logs/e468_real_fixed_point_20261019','logs/e470_real_fixed_point_20261020_v2').replace(OLD_PREP,NS)
    fixed=fixed.replace('E468_NONCE','E470_NONCE').replace('E468_PHASE','E470_PHASE')
    helper="""_PHASE_FACTORY_CUSTODY={}
def phase_job_helpers(phase):
    require(phase in ('GPU','CPU') and phase not in _PHASE_FACTORY_CUSTODY,
            'Each distinct phase gets one independent factory, no phase retry')
    qpc,unused,closer,support=c.helpers()
    source=read(PREP+'/worker_environment_contract_v1.json')['phase_job_factory_source']
    verify(source)
    factory=qpc.load_bound_module(source['binding'])
    _PHASE_FACTORY_CUSTODY[phase]=factory
    return qpc,factory,closer,support

def worker_environment(phase,nonce):
    require(phase in ('GPU','CPU'),'Only original GPU/CPU worker phases')
    return dict(os.environ,E470_NONCE=nonce,E470_PHASE=phase,
        CUDA_VISIBLE_DEVICES=c.UUID if phase=='GPU' else '',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')

def verify_worker_environment(phase):
    c.framework_free()
    contract=read(PREP+'/worker_environment_contract_v1.json')
    expected=contract['expected_'+phase]
    observed={key:os.environ.get(key) for key in expected}
    require(os.environ.get('E470_PHASE')==phase and bool(os.environ.get('E470_NONCE'))
            and observed==expected,'Original complete worker environment before framework import')
    return dict(phase=phase,environment=observed,frameworks_imported=False,
        CUBLAS_configuration_checked_before_any_Torch_import=True)

"""
    c.require(fixed.count('def gpu_worker():')==1,'Single original GPU worker')
    fixed=fixed.replace('def gpu_worker():',helper+'def gpu_worker():',1)
    oldenv="env=dict(os.environ,E470_NONCE=nonce,E470_PHASE=phase,CUDA_VISIBLE_DEVICES='0' if phase=='GPU' else '')"
    c.require(fixed.count(oldenv)==1,'One actual owned worker environment launch')
    fixed=fixed.replace(oldenv,'env=worker_environment(phase,nonce)',1)
    fixed=fixed.replace('unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;', 'unused,jobs,closer,support=phase_job_helpers(phase);job=proc=construction=cleanup=None;',1)
    for target,name in [("    candidate=read(plan['candidate_binding']['path']);",'GPU'),
                        ("    physical=read(plan['physical_plan_binding']['path']);",'CPU')]:
        c.require(fixed.count(target)==1,'One '+name+' receipt insertion')
        fixed=fixed.replace(target,"    save('"+name+"_environment_before_framework_v1.json',verify_worker_environment('"+name+"'))\n"+target,1)
    compile(fixed,NEW,'exec')
    before,after=functions(old),functions(fixed)
    for name in ('gpu_worker','cpu_worker'):
        body=copy.deepcopy(after[name]);body.body=[n for n in body.body if not (isinstance(n,ast.Expr)
            and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='save'
            and n.value.args and isinstance(n.value.args[0],ast.Constant) and str(n.value.args[0].value).endswith('_environment_before_framework_v1.json'))]
        c.require(ast.dump(body)==ast.dump(before[name]),'Whole '+name+' science/source/restoration body unchanged apart from preimport environment receipt')
    control=copy.deepcopy(after['owned_phase'])
    old_launch=next(n for n in ast.walk(before['owned_phase']) if isinstance(n,ast.Call) and ast.unparse(n.func)=='subprocess.Popen')
    new_launch=next(n for n in ast.walk(control) if isinstance(n,ast.Call) and ast.unparse(n.func)=='subprocess.Popen')
    for kw in new_launch.keywords:
        if kw.arg=='env':kw.value=copy.deepcopy(next(k.value for k in old_launch.keywords if k.arg=='env'))
    control.body[0].value=copy.deepcopy(before['owned_phase'].body[0].value)
    c.require(ast.dump(control)==ast.dump(before['owned_phase']) and ast.dump(after['run'])==ast.dump(before['run']),
              'Only Popen env and per-phase factory custody changed; whole budget/cleanup/no-retry owner otherwise identical')
    c.require(ast.dump(setup_block(fixed,'gpu_worker'))==ast.dump(setup_block(reference,'worker')),'Original complete deterministic setup remains identical')
    OUT.mkdir()
    with (ROOT/NEW).open('x',encoding='utf8',newline='\n') as f:f.write(fixed)
    contract=save('worker_environment_contract_v1.json',dict(status='EXACT_ORIGINAL_EXPLICIT_WORKER_ENVIRONMENT',
        phase_job_factory_source=c.snapshot('assets/development_sampling_owned_job_construction_v1.py'),reference_source_binding=c.snapshot(REFERENCE)['binding'],original_environment_statement=ast.unparse(original_env_expression(reference)),
        expected_GPU=ref,expected_CPU=dict(ref,CUDA_VISIBLE_DEVICES=''),inherited_noncontract_values_not_recorded=True,
        isolated_flags=['-I','-S','-B','-X','utf8'],base_python=c.BASE,
        required_before_Popen_and_before_Torch=True,scientific_tolerance=0))
    audit=save('complete_original_environment_and_setup_diff_v1.json',dict(status='COMPLETE_ORIGINAL_ENVIRONMENT_DIFF_AND_SCIENTIFIC_SETUP_AST_REVIEW',
        old_failed_executor_binding=c.snapshot(OLD)['binding'],new_executor_binding=c.snapshot(NEW)['binding'],
        reference_source_binding=c.snapshot(REFERENCE)['binding'],missing_original_explicit_variables=['CUDA_DEVICE_ORDER','CUBLAS_WORKSPACE_CONFIG','MPLBACKEND','WANDB_MODE'],
        visibility_mapping_before='0 alias after exact device resource gate',visibility_mapping_after=ref['CUDA_VISIBLE_DEVICES'],
        prior_wrong_GPU_not_claimed=True,original_determinism_threads_TF32_cudnn_seed_block_AST_identical=True,
        entire_GPU_and_CPU_workers_unchanged_except_preimport_environment_receipt=True,
        entire_owner_budget_cleanup_no_retry_unchanged_except_launch_environment_and_independent_phase_factories=True,
        original_single_use_job_factory_source_unchanged=True,no_factory_global_reset_or_retry=True,
        actual_GPU_runtime_exercised=False,new_parameter_points=0))
    module=importlib.import_module('assets.execute_e470_real_fixed_point_v2');probes=[]
    for name in ('GPU','CPU'):
        binding,result=owned_probe(module,name);probes.append(dict(phase=name,outcome_binding=binding,observed=result))
    c.require(module._PHASE_FACTORY_CUSTODY['GPU'] is not module._PHASE_FACTORY_CUSTODY['CPU'] and all(v._CONSTRUCTION_ATTEMPTED for v in module._PHASE_FACTORY_CUSTODY.values()),'Actual two phases used distinct original single-use factories, no reset')
    review=save('CPU_environment_review_v1.json',dict(status='PASS_BOTH_ACTUAL_ISOLATED_CPU_ENVIRONMENT_PROBES_AND_NATIVE_CLEANUP',
        contract_binding=contract,diff_binding=audit,probes=probes,all_probes_closed=True,distinct_single_use_factories_verified_in_same_parent=True,
        actual_environment_recorded_before_Torch_import=True,no_original_material_contents_opened=True,
        actual_GPU_runtime_exercised=False,new_parameter_points=0,new_model_calls=0,new_optimizer_updates=0,
        complete_GPU_rollout_not_validated=True,automatic_actual_retries=0))
    failure_files=[c.snapshot(p.relative_to(ROOT).as_posix()) for p in sorted((ROOT/FAILED).iterdir()) if p.is_file()]
    staged=copy.deepcopy(plan);staged['sources'] += [c.snapshot(NEW),c.snapshot(SOURCE),c.snapshot('assets/prepare_e469_original_environment_v1.py'),c.snapshot('assets/execute_e470_real_fixed_point_v1.py')]
    staged['small_inputs'] += [c.snapshot(p.relative_to(ROOT).as_posix()) for p in sorted((ROOT/'logs/e469_original_environment_20261020').iterdir()) if p.is_file()]+failure_files+[c.snapshot(SCOPE),c.snapshot(contract['path']),c.snapshot(audit['path']),c.snapshot(review['path'])]
    staged['small_inputs'] += [c.snapshot(x['outcome_binding']['path']) for x in probes]
    staged['worker_environment_contract_binding']=contract
    staged_binding=save('prepared_real_fixed_point_execution_plan_v1.json',staged)
    future=copy.deepcopy(read(OLD_PREP+'/next_one_GPU_fixed_parameter_forward_scope_v1.json'))
    future.update(status='PREPARED_E470_ORIGINAL_ENVIRONMENT_RESTORED_ONE_REAL_POINT_NOT_RUN',
        prepared_execution_plan_binding=staged_binding,executor_binding=c.snapshot(NEW)['binding'],
        previous_failed_attempt_binding=c.snapshot(FAILED+'/actual_outcome_v1.json')['binding'],
        previous_actual_stop_readback_binding=scope['actual_stop_readback_binding'],
        CPU_bootstrap_test_binding=review,static_preflight_binding=audit,worker_environment_contract_binding=contract,
        scope='One separately directed E470 actual fixed-parameter forward and original full CPU review, same immutable E46123 coefficients, maps, original generated-history/noise/masks/case and scientific guards. Retain original owner2100sec/GPUworker1800/watchdog1860/CPU120/field800 and resource thresholds, zero optimizer/AD/solver/training/holdout/parameter exports, durable output before posthashes, full source restoration and original Job/process cleanup. Use a separate private frozen original one-use Job factory for each GPU/CPU phase, no resets and no duplicate phase calls. Restore the complete E376 explicit worker environment before Popen and verify/record it before Torch import; GPU visibility is original bound UUID and CPU phase has no visible device. Full deterministic/TF32/cudnn/thread/seed setup is unchanged. E468 built and verified one temporary parameter state but stopped at its first CUDA time-embedding linear op without output; retain its consumed attempt, receipts and original files. E469 performs CPU-only environment repair/preparation and must not launch E470. A successful CPU environment probe is not proof of a complete CUDA rollout or scientific passage. Do not automatically retry E468 or launch a later actual attempt from this preparation; resume E470 upon a new direct user execution instruction, without new minute questions. Any consumed actual failure is retained with no automatic retry, repair, rescale, scan or training.')
    next_binding=save('next_one_GPU_fixed_parameter_forward_scope_v1.json',future)
    for row in staged['sources']+staged['protected']+staged['small_inputs']:c.verify(row)
    c.require(not (ROOT/'logs/e470_real_fixed_point_20261020_v2').exists(),'No new actual-point namespace or GPU attempt in CPU preparation')
    save('preparation_summary_v1.json',dict(status='E469_ORIGINAL_ENVIRONMENT_RESTORED_CPU_PROBES_PASSED_E470_UNEXECUTED',
        CPU_review_binding=review,next_scope_binding=next_binding,new_GPU_calls=0,new_parameter_points=0,
        old_actual_failure_preserved=True,all_source_and_original_material_bindings_unchanged=True,
        real_quality='147/173_NOT_REEVALUATED'))
    print(json.dumps(dict(status='E469_CPU_PREPARED_E470_NOT_RUN',next_scope_binding=next_binding)),flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--probe':probe(sys.argv[2])
    elif sys.argv[1:]==['--prepare']:main()
    else:raise SystemExit('CPU-only --prepare; this source has no actual GPU execution entry')
