"""Preserve E543 stop and preflight one CPU-only archive-boundary repair."""
from pathlib import Path
import ast,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import strict_common_anchor_runtime_e537_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
c=p.c
NS='logs/e544_CPU_archive_boundary_repair_20261020';OUT=ROOT/NS
OLD='logs/e543_current_Wayne_native3_output_cotangent_20261020'
SOURCE='assets/prepare_e544_archive_write_repair_v1.py'
POLICY='assets/cpu_archive_boundary_e544_v1.py'
TARGET='assets/prepare_e545_current_native3_cotangent_v1.py'
read=p.read;bind=lambda path:c.snapshot(path)['binding'];check=p.binding_check


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def derive():
    original=(ROOT/'assets/prepare_e543_current_native3_cotangent_v1.py').read_text('utf8')
    source=original.replace('e543_current_Wayne_native3_output_cotangent','e545_current_Wayne_native3_output_cotangent').replace('prepare_e543_current_native3_cotangent_v1.py','prepare_e545_current_native3_cotangent_v1.py').replace('E543_NONCE','E545_NONCE').replace('PASS_E543_','PASS_E545_')
    source=source.replace("PREV='logs/e542_current_certificate_information_design_20261020'", "PREV='logs/e544_CPU_archive_boundary_repair_20261020'")
    source=source.replace('next_CPU_current_Wayne_native3_cotangent_preparation_scope_v2.json','next_named_current_native3_CPU_scope_v1.json')
    start=source.index('    forbidden=',source.index('def worker():'));end=source.index('    for b in plan[',start)
    source=source[:start]+"    from assets.cpu_archive_boundary_e544_v1 import install as install_archive_boundary\n    install_archive_boundary(ROOT,plan['array_bindings'],OUT/'current_native3_output_cotangent_arrays_v1.npz',plan['blocked_parameter_paths'],c.require)\n"+source[end:]
    marker="    paths=[SOURCE,'assets/build_e543_native3_output_geometry_v1.py'"
    assert source.count(marker)==1
    source=source.replace(marker,"    paths=[SOURCE,'assets/cpu_archive_boundary_e544_v1.py','assets/build_e543_native3_output_geometry_v1.py'",1)
    compile(source,TARGET,'exec');return source


def worker():
    c.framework_free();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E544_NONCE')==token['nonce'] and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Original CPU real archive-test identity')
    for b in plan['input_bindings']:check(b)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    from assets.cpu_archive_boundary_e544_v1 import install
    output=OUT/'actual_values_archive_preflight_v1.npz'
    policy=install(ROOT,plan['array_bindings'],output,plan['blocked_parameter_paths'],c.require)
    for b in plan['array_bindings']:
        check(b)
        with (ROOT/b['path']).open('rb') as f:c.require(f.read(2)==b'PK','Actual scientific input readable under production audit')
    values=np.asarray([r['expected'] for r in read(plan['pre_AD_binding']['path'])['value_checks']],dtype=np.float64)
    with output.open('xb') as f:np.savez(f,actual_native_values=values);f.flush();os.fsync(f.fileno())
    written=bind(output.relative_to(ROOT).as_posix())
    with np.load(output,allow_pickle=False) as z:c.require(z.files==['actual_native_values'] and np.array_equal(z['actual_native_values'],values),'Production exclusive output and integrity/readback path actually passed')
    blocked=[]
    for label,path,mode in (('input_write',ROOT/plan['array_bindings'][0]['path'],'wb'),('output_recreate',output,'xb'),('parameter_read',ROOT/plan['blocked_parameter_paths'][0],'rb')):
        error=None
        try:
            with path.open(mode):pass
        except RuntimeError as exc:error=str(exc)
        c.require(error is not None,'Disallowed real open rejected before bytes '+label);blocked.append(dict(action=label,error=error))
    for b in plan['array_bindings']:check(b)
    check(written)
    save('actual_production_archive_boundary_review_v1.json',dict(status='PASS_PRODUCTION_CURRENT_INPUTS_AND_EXCLUSIVE_OUTPUT_WRITE_HASH_READBACK',
        policy=policy,real_written_archive_binding=written,actual_native_values=values.tolist(),actual_blocked_opens=blocked,
        original_inputs_unchanged=True,CPU_output_AD_calls=0,new_GPU_calls=0,no_torch_or_model_import=True))


def owned(plan_binding,environment):
    qpc,unused,closer,support=c.helpers();jobs=qpc.load_bound_module(environment['phase_job_factory_source']['binding'])
    job=proc=construction=cleanup=None;errors=[];began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding))
    def budget():
        c.require(time.monotonic()-began<30 and not (OUT/'STOP.json').exists(),'Actual archive CPU30s/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<512<<20,'One CPU preflight child/512MiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,**environment['expected_CPU'],E544_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual archive write/hash/readback CPU worker passed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    out=dict(errors=errors,resources_closed=bool(cleanup and p.closed(cleanup)),owned_cleanup=cleanup,parent_seconds=time.monotonic()-began)
    save('CPU_owned_outcome_v1.json',out);c.require(not errors and out['resources_closed'],'Actual archive CPU proof and resource closure')


def main():
    c.framework_free();c.require(not OUT.exists() and not (ROOT/'logs/e545_current_Wayne_native3_output_cotangent_20261020').exists(),'Fresh CPU-only repair and unconsumed future output AD')
    old_plan=read(OLD+'/CPU_plan_v1.json');old_out=read(OLD+'/CPU_owned_outcome_v1.json')
    for b in old_plan['input_bindings']:check(b)
    c.require(old_out['errors'] and old_out['resources_closed'] and p.closed(old_out['owned_cleanup']),'Original stopped computation resources closed')
    error=(ROOT/OLD/'CPU_stderr.txt').read_text('utf8')
    c.require('Only four actual current-Wayne scientific archives' in error and "with path.open('xb') as f:np.savez" in error,'Original failure at output archive open after output AD/coordinate/pair checks')
    c.require(not (ROOT/OLD/'current_native3_output_cotangent_arrays_v1.npz').exists(),'No archived full output cotangent from stopped task')
    OUT.mkdir()
    stopped=save('original_E543_stop_and_evidence_boundary_v1.json',dict(status='PRESERVED_E543_OUTPUT_WRITE_BOUNDARY_STOP',
        old_plan_binding=bind(OLD+'/CPU_plan_v1.json'),old_owned_outcome_binding=bind(OLD+'/CPU_owned_outcome_v1.json'),stderr_binding=bind(OLD+'/CPU_stderr.txt'),
        pre_AD_binding=bind(OLD+'/pre_AD_actual_native3_values_and_six_pairings_v1.json'),
        CPU_output_AD_reached_once_by_executed_code_path=True,full_cotangent_not_saved=True,output_seed_not_admitted=True,
        original_resources_closed=True,new_AD_calls_in_repair=0,automatic_AD_retry_this_repair=False))
    with (ROOT/TARGET).open('x',encoding='utf8',newline='\n') as f:f.write(derive())
    plan=save('CPU_plan_v1.json',dict(input_bindings=[bind(SOURCE),bind(POLICY),bind(TARGET),stopped]+old_plan['array_bindings'],
        array_bindings=old_plan['array_bindings'],blocked_parameter_paths=old_plan['blocked_parameter_paths'],
        pre_AD_binding=bind(OLD+'/pre_AD_actual_native3_values_and_six_pairings_v1.json')))
    environment=read('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    owned(plan,environment)
    old_tree=ast.parse((ROOT/'assets/prepare_e543_current_native3_cotangent_v1.py').read_text('utf8'));new_tree=ast.parse((ROOT/TARGET).read_text('utf8'))
    def mathematical_body(tree):
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
        start=next(i for i,n in enumerate(node.body) if isinstance(n,ast.ImportFrom) and n.module=='assets.worker_platform_cache_e390_v1')
        return [ast.dump(n) for n in node.body[start:]]
    c.require(mathematical_body(old_tree)==mathematical_body(new_tree),'All actual native/analytic/AD/coordinate/pair/save operations unchanged; only outer archive policy changes')
    c.require((ROOT/TARGET).read_text('utf8')==derive(),'Exact deterministic future source derivation')
    out=read(NS+'/CPU_owned_outcome_v1.json');proc=out['owned_cleanup']['popen_close']['original_process']
    exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    ready=save('independent_archive_boundary_repair_preflight_v1.json',dict(status='PASS_E544_REAL_EXCLUSIVE_OUTPUT_BOUNDARY_REPAIR',
        original_stop_binding=stopped,actual_archive_test_binding=bind(NS+'/actual_production_archive_boundary_review_v1.json'),
        future_source_binding=bind(TARGET),mathematical_worker_tail_AST_unchanged=True,original_process_exit_fact=exit_fact,
        full_cotangent_still_not_admitted=True,new_output_AD_calls=0,new_parameter_AD_calls=0,new_GPU_calls=0))
    scope=read('logs/e542_current_certificate_information_design_20261020/next_CPU_current_Wayne_native3_cotangent_preparation_scope_v2.json')
    scope.update(status='READY_LATER_NAMED_E545_CPU_OUTPUT_AD_AFTER_WRITE_BOUNDARY_REPAIR',input_bindings=scope['input_bindings']+[ready,bind(POLICY),bind(TARGET)],
        later_continuation_may_execute='One new named E545 CPU output-leaf AD preparation with unchanged native3 math and limits. This E544 repair does not rerun AD.',
        original_E543_stop_preserved=True,automatic_AD_retry_this_repair=False)
    next_scope=save('next_named_current_native3_CPU_scope_v1.json',scope)
    for b in old_plan['input_bindings']:check(b)
    save('CPU_repair_completion_v1.json',dict(status='COMPLETE_E544_CPU_ARCHIVE_REPAIR',independent_binding=ready,next_scope_binding=next_scope,
        old_namespace=OLD,old_stop_preserved=True,new_output_AD_calls=0,new_GPU_calls=0,original_process_exit_fact=exit_fact))
    print(json.dumps(dict(status='PASS_E544_CPU_REPAIR',actual_archive_write_readback=True,new_AD_calls=0,ready_for_later_named_CPU_run=True)))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    else:main()
