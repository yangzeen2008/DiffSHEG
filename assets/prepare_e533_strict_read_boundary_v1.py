# -*- coding: utf-8 -*-
"""Actual CPU file-boundary tests for an unexecuted versioned GPU repair."""
from pathlib import Path
import ast,copy,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import strict_common_anchor_runtime_e533_v1 as runtime
from assets.finalize_e431_screen23_v1 import closed
from assets.gpu_read_manifest_e532_v1 import partition
from assets.build_e533_strict_read_pipeline_v1 import build,RUNTIME,TARGET
from assets.audit_e273_single_real_field_precision_v1 import not_live
p=runtime;c=p.c;NS=runtime.PREP;OUT=ROOT/NS
SOURCE='assets/prepare_e533_strict_read_boundary_v1.py'
PREV='logs/e532_stopped_Scott_capture_CPU_20261020'
SCOPE=PREV+'/next_CPU_strict_GPU_read_partition_repair_scope_v1.json'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
read=p.read;verify=p.binding_check


def bind(path):return c.snapshot(path)['binding']


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Compact strict-boundary CPU artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E533_NONCE')==token['nonce'] and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Actual strict-boundary CPU child')
    target=read(plan['prepared_plan_binding']['path'])
    # Exactly the production installer, before any scientific startup hashes.
    from assets.strict_gpu_input_audit_e533_v1 import install
    split=install(target,ROOT,c.require)
    for b in split['GPU_startup_binding_checks']:verify(b)
    for row in target['sources']+target['protected']+split['GPU_post_small_input_checks']:c.verify(row)
    denials=[]
    for b in split['CPU_only_bindings']:
        error=None
        try:
            with (ROOT/b['path']).open('rb') as f:f.read(1)
        except RuntimeError as exc:error=str(exc)
        c.require(error=='STRICT_GPU_DENIED_INPUT_OPEN','Every actual scoring/archived file blocked before any byte read')
        denials.append(dict(binding=b,denied_before_read=True))
    c.framework_free();c.require(time.monotonic()-began<30 and len(denials)==6,'Real six-file boundary test, no framework/model')
    save('CPU_actual_read_boundary_review_v1.json',dict(status='PASS_PRODUCTION_STRICT_AUDIT_AND_REAL_INPUT_LISTS',
        startup_bindings_checked=len(split['GPU_startup_binding_checks']),postcheck_rows_checked=len(target['sources']+target['protected']+split['GPU_post_small_input_checks']),
        actual_denied_file_opens=denials,production_installer_used=True,no_checkpoint_or_parameter_map_content_read=True,
        no_framework_or_model_imported=True,new_GPU_calls=0,CPU_seconds=time.monotonic()-began))


def owned(plan_binding):
    qpc,unused,closer,support=p.c.helpers();env=p.read('logs/e524_first_triplet_executor_20261020/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[];began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding))
    def budget():
        p.c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU owner110s/STOP')
        if job is not None:
            members=job.members();p.c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One CPU child/2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([p.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E533_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.c.require(proc.returncode==0,'Actual CPU input/context worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    closed=bool(cleanup and p.closed(cleanup));save('CPU_owned_outcome_v1.json',dict(errors=errors,resources_closed=closed,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    p.c.require(not errors and closed,'CPU preflight and original native resource closure')


def guard_worker(mode):
    c.framework_free();token=read(NS+'/'+mode+'_guard_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E533_NONCE')==token['nonce'],'Original real CPU guard child')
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
            new_GPU_calls=0,new_model_calls=0,guard_implementation='assets/strict_common_anchor_runtime_e533_v1.py:deadline_check'))


def test_guard(mode):
    qpc,unused,closer,support=c.helpers();env=read(NS+'/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[]
    nonce=uuid.uuid4().hex;now=time.monotonic_ns();start=now if mode=='STOP' else now-2099*10**9
    descriptor=dict(clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9)
    save(mode+'_guard_token_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,descriptor=descriptor,
        runtime_binding=c.snapshot('assets/strict_common_anchor_runtime_e533_v1.py')['binding'],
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
                env=dict(os.environ,E533_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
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
    c.framework_free();c.require(not OUT.exists() and not runtime.OUT.exists(),'Fresh CPU strict repair, future GPU absent');OUT.mkdir()
    scope=read(SCOPE)
    for b in scope['input_bindings']:verify(b)
    expected=build();c.require((ROOT/RUNTIME).read_text('utf8')==expected[0] and (ROOT/TARGET).read_text('utf8')==expected[1],'Exact versioned read-boundary derivation')
    base=read('logs/e531_common_anchor_direction00_20261020/execution_plan_v1.json');new=copy.deepcopy(base)
    env=read('logs/e530_common_anchor_pipeline_20261020/worker_environment_contract_v1.json');save('worker_environment_contract_v1.json',env)
    paths=[SOURCE,RUNTIME,TARGET,'assets/build_e533_strict_read_pipeline_v1.py','assets/strict_gpu_input_audit_e533_v1.py','assets/gpu_read_manifest_e532_v1.py']
    new['sources']=base['sources']+[c.snapshot(x) for x in paths]
    new['worker_bindings']=list({b['path']:b for b in base['worker_bindings']+[bind(x) for x in paths]+[bind(NS+'/worker_environment_contract_v1.json')]}.values())
    new['status']='PREPARED_STRICT_READ_BOUNDARY_TWO_CASE_SAME_E521_DIRECTION00'
    split=partition(new);new['parent_integrity_bindings']=split['CPU_parent_before_after_integrity_bindings']
    new['GPU_read_policy']='INSTALL_DENIED_AUDIT_IN_ARM_BEFORE_SCIENTIFIC_BINDINGS_GPU_HASH_ALLOWED_ONLY_CPU_PARENT_FULL_BEFORE_AFTER'
    for b in new['parent_integrity_bindings']:verify(b)
    pb=save('prepared_two_case_JVP_execution_plan_v1.json',new)
    cp=save('CPU_plan_v1.json',dict(prepared_plan_binding=pb,input_bindings=scope['input_bindings']))
    owned(cp);test_guard('STOP');test_guard('DEADLINE')
    # No numerical/model change: reuse the existing actual replay only after its sources verify.
    numerical=['assets/case_response_e530_v1.py','assets/current_point_response_e474_v1.py','assets/saved_direction_protection_e383_v2.py','assets/common_anchor_direction00_e529_v1.py']
    oldplan=read('logs/e530_common_anchor_pipeline_20261020/prepared_two_case_JVP_execution_plan_v1.json')
    for name in numerical:
        b=next(b for b in oldplan['worker_bindings'] if b['path']==name);verify(b)
    replay_binding=bind('logs/e530_common_anchor_pipeline_20261020/CPU_actual_historical_direction00_replay_v1.json')
    replay=read(replay_binding['path']);c.require(replay['native_signed_responses']==346 and replay['physical_primitive_responses']==5985,'Previously completed unchanged-source analytic replay')
    oldtree=ast.parse((ROOT/'assets/execute_e531_common_anchor_direction00_v1.py').read_bytes());newtree=ast.parse((ROOT/TARGET).read_bytes())
    get=lambda tree,name:next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    for name in ('gpu_worker','cpu_worker'):c.require(ast.dump(get(oldtree,name))==ast.dump(get(newtree,name)),'No model/JVP/scientific CPU worker change')
    rt=ast.parse((ROOT/RUNTIME).read_bytes());arm=get(rt,'arm');run=get(rt,'run')
    scientific_loop=next(i for i,x in enumerate(arm.body) if isinstance(x,ast.If) and ast.unparse(x.test)=='phase in GPU_POINTS')
    gpu=arm.body[scientific_loop].body
    c.require(isinstance(gpu[0],ast.ImportFrom) and gpu[0].module=='assets.strict_gpu_input_audit_e533_v1'
        and ast.unparse(gpu[1].value)=='install(plan, ROOT, c.require)' and isinstance(gpu[2],ast.For),'Production audit precedes first scientific startup hash loop')
    c.require(ast.unparse(run).count("plan['parent_integrity_bindings']")==2,'CPU parent integrity before and after GPU')
    outcomes=[];exits=[]
    for name in ('CPU_owned_outcome_v1.json','STOP_owned_outcome_v1.json','DEADLINE_owned_outcome_v1.json'):
        row=read(NS+'/'+name);c.require(not row['errors'] and row['resources_closed'] and closed(row['owned_cleanup']),'Original strict-test resources closed')
        proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])));outcomes.append(bind(NS+'/'+name))
    c.require(sum(runtime.WATCH.values())+150==2070 and new['owner_seconds']==2100 and not runtime.OUT.exists(),'Original budget and unconsumed actual diagnostic')
    for b in new['parent_integrity_bindings']:verify(b)
    independent=save('independent_pipeline_preflight_v1.json',dict(status='PASS_E533_STRICT_ACTUAL_READ_MANIFEST_REPAIR',
        ready_for_named_two_case_JVP=True,prepared_plan_binding=pb,actual_read_test_binding=bind(NS+'/CPU_actual_read_boundary_review_v1.json'),
        original_process_exit_facts=exits,owned_outcome_bindings=outcomes,reused_unchanged_numerical_replay_binding=replay_binding,
        GPU_audit_precedes_scientific_startup_hashes=True,all_six_actual_forbidden_files_denied=True,
        CPU_parent_full_integrity_before_after_GPU=True,model_JVP_and_response_worker_AST_unchanged=True,
        original_E531_STOP_preserved=True,old_Scott_capture_not_upgraded=True,
        new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    next_scope=save('next_two_case_direction00_GPU_scope_v1.json',dict(status='READY_VERSIONED_STRICT_TWO_CASE_DIRECTION00_NO_AUTOMATIC_RETRY_THIS_REPAIR',
        prepared_plan_binding=pb,independent_preflight_binding=independent,input_bindings=[pb,independent]+new['worker_bindings'],
        scope='A later user continuation may launch one new strict two-case direction0 diagnostic at identical E521, under2100s and unchanged original resource gates. Not an automatic retry inside E533 CPU repair. Do not reuse E531 stopped capture as a fully admitted protocol. No finite point, coefficient solve, other direction/case, training or automatic retry after a new stop.',
        owner_seconds=2100,maximum_real_JVPs=2,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0,
        resource_preflight_does_not_consume_case=True,minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30))
    report=['# E533：GPU读取边界修复版CPU验收', '',
        '**读取边界修复已实现并通过真实文件CPU验收；本轮未重跑GPU。原E531停止保持，Scott捕获仍只作离线数值证据，Wayne响应未采集。**', '',
        '新arm在读取owner/执行计划后、任何科学绑定哈希前安装生产拒绝打开审计。GPU启动和末尾只校验允许文件；评分GT和旧输出仍禁止打开，完整性改由父CPU在每个GPU阶段前后检查，不删除任何来源或科学条件。', '',
        '使用生产安装器在真实隔离CPU进程中，对允许的全启动/末尾清单实际执行哈希，并尝试打开原计划6个CPU专用文件；6次均在读取任何字节前被拒绝。不是替代模型、模拟网络或放宽隔离。', '',
        'GPU工作函数和逐案例CPU响应函数AST与E531完全一致，参数构造、方向0、26个原始参考、GT/目标/分支、173/5985/原侧/OR和数值限均不变。原历史346正负/5985物理响应回放因数值源码SHA未变而明确复用，未把停止捕获升级为完整协议。', '',
        '新版本真实跨进程STOP/截止验收通过，3个CPU原进程、Job和句柄关闭。仍为共享2100秒，watchdog及清理2070秒；保持10GiB空闲显存/16GiB可用主存门槛。后续用户继续推进可启动唯一新命名双案例方向0诊断，无需再询问分钟数；本轮修复不自动GPU重试。', '',
        '[独立CPU验收](independent_pipeline_preflight_v1.json) · [真实文件拒绝测试](CPU_actual_read_boundary_review_v1.json) · [固定修复版计划](prepared_two_case_JVP_execution_plan_v1.json) · [后续唯一执行范围](next_two_case_direction00_GPU_scope_v1.json)', '']
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E533读取边界修复版CPU验收完成**：生产隔离在arm科学哈希前启用，GPU全启动/末尾允许清单实测通过；6真实CPU专用文件均读前拒绝，父CPU保留GPU前后全完整性校验。'
        '模型/JVP/逐例响应AST及科学门不变，数值回放按源码SHA复用；真实STOP/截止及3CPU原资源闭。原E531 STOP及Scott数值证据边界保持，0GPU重试。后续继续可按原门槛启动唯一新版本双例方向0。见[修复版验收]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E533读取边界修复版CPU验收完成' not in raw.decode('utf8'),'Fresh E533 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();c.require(b'| E-533 |' not in raw and raw.count(b'| E-532 |')==1,'One E533 row');nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-533 | GPU读取边界新版本CPU验收 | 前置生产隔离/允许清单/父CPU前后完整性；模型及响应AST不变 | 全允许清单实际哈希通过、6真实文件读前拒绝、STOP/截止/3CPU资源闭，0GPU | [修复版证据](../'+NS+'/result_summary_zh.md) | E531仍STOP，数值证据不升级；新GPU待测 | 后续继续可执行唯一新命名双例方向0，非本轮自动重试 |')
    path.write_bytes(raw.replace(b'| E-532 |',(row+nl).encode('utf8')+b'| E-532 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    c.require('broken links     : 0' in update['stdout'],'No broken links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted(OUT.rglob('*')) if x.is_file()]+paths+DOCS
    for b in new['parent_integrity_bindings']:verify(b)
    save('post_delivery_check_v1.json',dict(status='PASS_E533_STRICT_GPU_READ_BOUNDARY_CPU_REPAIR_DELIVERED',bindings=[bind(x) for x in files],
        independent_binding=independent,next_scope_binding=next_scope,original_process_exit_facts=exits,new_GPU_calls=0,new_JVP_calls=0,
        original_E531_STOP_preserved=True,old_capture_protocol_admitted=False,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        automatic_GPU_retries=0,training_admitted=False,original_inputs_outputs_and_scientific_criteria_preserved=True,
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E533_DELIVERY',strict_real_file_denials=6,new_GPU_calls=0,ready_for_later_named_run=True,broken_links=0)))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:main()
