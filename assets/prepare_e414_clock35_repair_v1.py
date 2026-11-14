"""Preserve E413 startup STOP; repair only its isolated35min clock chain on CPU."""
from pathlib import Path
from fractions import Fraction as F
import ast,hashlib,importlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/prepare_e414_clock35_repair_v1.py'
NS='logs/e414_clock35_repair_20261018';OUT=ROOT/NS
OLD='logs/e413_composite22_vjp_preparation_20261018/'
PROBE='assets/probe_e414_composite22_vjp_v1.py';REVIEW='assets/audit_e414_composite22_vjp_v1.py'
COORD='logs/run_e414_composite22_vjp_pipeline_20261018_v1.py';START='assets/start_e414_composite22_vjp_v1.py'
CLOCK='assets/development_sampling_owned_clock_e414_v1.py';CONTRACT='assets/development_sampling_qpc_contract_e414_v1.py'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Bounded CPU metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def renamed(text):return text.replace('e413_composite22_vjp','e414_composite22_vjp').replace('E413','E414')
def publish(path,text):
    ast.parse(text);c.require(not (ROOT/path).exists(),'Fresh isolated source path')
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)

def build():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh CPU repair namespace; original STOP stays consumed')
    old=read(OLD+'protocol_v1.json');oldplan=read(OLD+'CPU_review_plan_v1.json');root=read(OLD+'root_coordinator_outcome_v1.json');error=(ROOT/(OLD+'root_coordinator_stderr.txt')).read_text('utf8')
    c.require(root['status']=='ONE_COMPOSITE22_OUTPUT_ROOT_STOP' and root['returncode']==1 and 'make_clock(2100)' in error and 'integer(wall_seconds, 1, 1800)' in error,'Exact pre-GPU clock-construction rejection')
    c.require(not any((ROOT/(OLD+x)).exists() for x in ('pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json','actual_outcome_v1.json','coordinator_GPU_stdout.txt')),'No descriptor, GPU supervisor, worker or model reached')
    for row in old['sources']+old['protected']:c.verify(row)
    h=root['original_coordinator_handle_close'];proc=h['original_process']
    c.require(h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original failed coordinator handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    OUT.mkdir();stop=save('preserved_E413_startup_STOP_v1.json',dict(status='E413_STOP_BEFORE_QPC_DESCRIPTOR_GPU_SUPERVISOR_OR_MODEL',root_outcome_binding=c.snapshot(OLD+'root_coordinator_outcome_v1.json')['binding'],root_attempt_binding=c.snapshot(OLD+'root_attempt_v1.json')['binding'],authorization_binding=c.snapshot(OLD+'user_authorization_v1.json')['binding'],traceback_binding=c.snapshot(OLD+'root_coordinator_stderr.txt')['binding'],original_coordinator_exit=exited,root_elapsed_seconds=root['root_elapsed_seconds'],root_cause='Original E305 clock constructor and validators cap wall_seconds at1800; new E413 requested2100. Previous10sec native smoke did not exercise2100.',new_GPU_calls=0,new_model_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_maps=0,new_parameter_points=0,new_updates=0,original_GPU_case_not_retried=True,original_stop_unchanged=True))
    # A separately named, separately bound clock supports exactly the published
    # maximum. It does not alter any historical schema or existing deadline.
    old_clock='assets/development_sampling_owned_clock_e305_v1.py';old_contract='assets/development_sampling_qpc_contract_e305_v1.py'
    ct=(ROOT/old_clock).read_text('utf8');qt=(ROOT/old_contract).read_text('utf8')
    c.require(ct.count(', 1800)')==2 and qt.count(', 1800)')==1,'Exactly constructor/two-validator upper bounds')
    new_clock=ct.replace('e305_1800','e414_2100').replace(', 1800)',', 2100)');publish(CLOCK,new_clock)
    clock_b=c.snapshot(CLOCK)['binding'];new_contract=qt.replace('e305_1800','e414_2100').replace(', 1800)',', 2100)')
    old_binding_line=next(line for line in new_contract.splitlines() if line.startswith('CLOCK_BINDING = '));new_contract=new_contract.replace(old_binding_line,'CLOCK_BINDING = '+repr(clock_b));publish(CONTRACT,new_contract)
    outputs={}
    for dest,src in [(PROBE,'assets/probe_e413_composite22_vjp_v1.py'),(REVIEW,'assets/audit_e413_composite22_vjp_v1.py'),(COORD,'logs/run_e413_composite22_vjp_pipeline_20261018_v1.py'),(START,'assets/start_e413_composite22_vjp_v1.py')]:
        text=renamed((ROOT/src).read_text('utf8'))
        # Namespace is deliberately distinct from the stopped case.
        text=text.replace('logs/e414_composite22_vjp_preparation_20261018',NS)
        if dest==PROBE:
            c.require(text.count('development_sampling_qpc_contract_e305_v1')==1,'One explicit actual helper contract import');text=text.replace('development_sampling_qpc_contract_e305_v1','development_sampling_qpc_contract_e414_v1')
        if dest==COORD:
            c.require(text.count('make_clock(10);job=None')==1,'Original native test clock boundary');text=text.replace('make_clock(10);job=None','make_clock(2100);job=None')
            text=text.replace('Original10sec CPU smoke budget','Actual2100sec descriptor; native hard-stop test at2sec')
        outputs[dest]=text;publish(dest,text)
    # Preserve all original actual graph arithmetic and stable rounded products.
    original=(ROOT/'assets/probe_e413_composite22_vjp_v1.py').read_text('utf8');fn=lambda t,name:next(n for n in ast.walk(ast.parse(t)) if isinstance(n,ast.FunctionDef) and n.name==name)
    for name in ('run_phase','export_gradient'):
        c.require(ast.dump(ast.parse(renamed(ast.unparse(fn(original,name)))).body[0],include_attributes=False)==ast.dump(fn(outputs[PROBE],name),include_attributes=False),'Original actual network math, export and restoration unchanged')
    new_paths=[SOURCE,CLOCK,CONTRACT,*outputs]
    sources=list(old['sources'])+[c.snapshot(path) for path in new_paths]
    protocol=dict(old,status='PREPARED_E414_ISOLATED35MIN_CLOCK_REPAIR_CPU_ONLY',sources=sources,clock_schema='development_sampling_owned_qpc_clock_e414_2100_v1',clock_contract_binding=c.snapshot(CONTRACT)['binding'],clock_source_binding=clock_b,preserved_original_STOP_binding=stop)
    pb=save('protocol_v1.json',protocol);plan=dict(oldplan,source_binding=c.snapshot(REVIEW)['binding'],protocol_binding=pb);cp=save('CPU_review_plan_v1.json',plan)
    oldpre=read(OLD+'CPU_preflight_v1.json');oldout=read(OLD+'CPU_preflight_outcome_v1.json')
    c.require(oldpre['status']=='PASS_E413_REAL_PREFIX_STABLE22_PRODUCT_PATH' and oldpre['all_exact_samples'] and oldpre['exact_real_sample_count']==5632 and oldout['status']=='PASS_E413_REAL_PREFIX_PREFLIGHT_RESOURCES_CLOSED' and not oldout['errors'],'Reuse complete existing real-coordinate proof, no repeated full input work')
    unpack=lambda r:F(int(r['numerator']),int(r['denominator']))
    c.require(all(unpack(s['exact_product'])==unpack(s['expanded_product']) and unpack(s['difference'])==0 for s in oldpre['exact_sample_checks']),'All saved5632 exact arithmetic checks replayed')
    for row in plan['existing21_files']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All original21 map identities unchanged')
    save('CPU_preflight_v1.json',dict(status='PASS_E414_REAL_PREFIX_STABLE22_PRODUCT_PATH',all_exact_samples=True,exact_real_sample_count=5632,validation_mode='Revalidated E413 original real-prefix samples and input/source identities; arithmetic sources unchanged. No new parameter file streams or full-map SHA claim.',inherited_real_prefix_binding=c.snapshot(OLD+'CPU_preflight_v1.json')['binding'],inherited_closed_CPU_binding=c.snapshot(OLD+'CPU_preflight_outcome_v1.json')['binding'],new_model_calls=0,new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0))
    save('platform_metadata_v1.json',read(OLD+'platform_metadata_v1.json'))
    save('measured_history_and_fixed_budget_v1.json',read(OLD+'measured_history_and_fixed_budget_v1.json'))
    b=save('prepared_review_v1.json',dict(status='PASS_E414_FIXED22_SEED_AND21_DIRECTION_CPU_PREPARATION',protocol_binding=pb,CPU_plan_binding=cp,preserved_STOP_binding=stop,new_model_calls=0,new_GPU_calls=0,new_parameter_VJPs=0,real_admitted_output_seed_checked=True,original_actual_graph_and_stable_review_unchanged=True,isolated_clock_constructor_and_both_validators_updated=True,CPU_preparation_seconds=time.monotonic()-began))
    c.require(time.monotonic()-began<90,'CPU-only preparation90sec');c.framework_free();print(json.dumps(dict(status='PASS_E414_CPU_REPAIR_BUILT_NO_GPU',binding=b)),flush=True)

def clock_preflight():
    c.framework_free();began=time.monotonic()
    from assets import probe_e414_composite22_vjp_v1 as p
    contract,*unused=p.helpers();m=contract.clock_module();clock=m.NativeQPC();start=clock.sample();birth,birth_seconds=c.native_birth()
    kwargs=dict(owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds)
    d=m.make_descriptor(start,wall_seconds=2100,**kwargs);contract.validate_descriptor(d);m.validate_descriptor(d)
    c.require(d['owner_deadline_tick']-d['owner_start_tick']==2100*d['frequency_hz'] and contract.require_domain(d,clock.sample())>=d['owner_start_tick'],'Actual future2100 descriptor and native same-domain raw clock')
    rejected=[]
    for value in (2101,0,-1,True,2100.0):
        try:m.make_descriptor(start,wall_seconds=value,**kwargs)
        except m.OwnedClockError:rejected.append(repr(value))
        else:raise RuntimeError('New constructor accepted invalid budget '+repr(value))
    altered=dict(d,owner_deadline_tick=d['owner_deadline_tick']+1)
    for validator in (m.validate_descriptor,contract.validate_descriptor):
        try:validator(altered)
        except ValueError:pass
        else:raise RuntimeError('Validator accepted changed original deadline')
    # The previous clock still rejects this request; the repair is isolated.
    from assets import development_sampling_qpc_contract_e305_v1 as historical
    old=historical.clock_module()
    try:old.make_descriptor(start,wall_seconds=2100,**kwargs)
    except old.OwnedClockError:pass
    else:raise RuntimeError('Historical1800sec behavior changed')
    cpu=importlib.import_module('assets.audit_e414_composite22_vjp_v1');c.require(cpu.SOURCE==REVIEW,'Actual future CPU reviewer imports cleanly without framework')
    coordinator=importlib.import_module('logs.run_e414_composite22_vjp_pipeline_20261018_v1');parts=coordinator.make_clock(2100);c.require(parts[-1]['schema']==d['schema'] and parts[-1]['wall_seconds']==2100,'Exact actual future coordinator constructor exercised')
    b=save('actual2100_clock_preflight_v1.json',dict(status='PASS_E414_ACTUAL35MIN_DESCRIPTOR_AND_ALL_REAL_HELPER_PATHS',actual_descriptor=d,actual_coordinator_descriptor=parts[-1],invalid_constructor_values_rejected=rejected,altered_deadline_rejected_by_both_validators=True,historical1800_clock_still_rejects2100=True,future_CPU_reviewer_imported_no_framework=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,CPU_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E414_REAL35MIN_CLOCK_PREFLIGHT',binding=b)),flush=True)

def finalize():
    c.framework_free();began=time.monotonic();protocol=load('protocol_v1.json');ready=load('startup_acceptance_v1.json');native=load('native_smoke_result_v1.json');pre=load('actual2100_clock_preflight_v1.json');stop=load('preserved_E413_startup_STOP_v1.json');plan=load('CPU_review_plan_v1.json')
    c.require(ready['GPU_started'] is False and pre['status']=='PASS_E414_ACTUAL35MIN_DESCRIPTOR_AND_ALL_REAL_HELPER_PATHS','New actual2100 clock and startup accepted without GPU')
    c.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'] and native['descriptor']['wall_seconds']==2100 and native['descriptor']['schema']==protocol['clock_schema'],'Native parent and child tested the actual2100 descriptor, not a shorter substitute')
    clean=native['owned_cleanup'];h=clean['popen_close'];proc=h['original_process'];c.require(clean['job_empty'] and clean['job_close']['closed'] and h['physical_handle_closed'] and not clean['failure_facts'] and h['primary_failure'] is None,'New real nested Jobs, processes and original handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    for row in protocol['sources']+protocol['protected']:c.verify(row)
    for key in ('root_outcome_binding','root_attempt_binding','authorization_binding','traceback_binding'):c.require(c.snapshot(stop[key]['path'])['binding']==stop[key],'Original consumed STOP and evidence preserved')
    c.require(protocol['owner_seconds']==2100 and protocol['worker_seconds']==720 and protocol['watchdog_seconds']==740 and plan['CPU_seconds']==1300 and plan['CPU_latest_owner_second']==2040 and protocol['cleanup_reserve_seconds']==60,'Original35min envelope, no budget extension')
    # Check all real producer and consumer helper routes refer to the new pinned
    # contract. Mathematical reference, fixed seed and numeric limits unchanged.
    c.require('development_sampling_qpc_contract_e414_v1' in (ROOT/PROBE).read_text('utf8') and 'probe_e414_composite22_vjp_v1' in (ROOT/REVIEW).read_text('utf8') and 'make_clock(2100)' in (ROOT/COORD).read_text('utf8'),'Actual supervisor/worker/coordinator/CPU review helper chain fixed')
    c.require(not any((OUT/x).exists() for x in ('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json')) and not list(OUT.glob('*_gradients.bin')),'No GPU retry, authorization or new parameter export in repaired case')
    independent=save('independent_clock_chain_review_v1.json',dict(status='PASS_E414_ISOLATED35MIN_CLOCK_CHAIN_AND_ACTUAL_NESTED_STOP_CPU_REVIEW',actual_native_exit=exit_fact,actual2100_native_parent_and_child=True,all_real_helper_paths_fixed=True,original_STOP_binding=c.snapshot(NS+'/preserved_E413_startup_STOP_v1.json')['binding'],original_network_and_stable_arithmetic_unchanged=True,original_sources_protected=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0,CPU_seconds=time.monotonic()-began))
    text='''# E414 35分钟时钟修复与实际链路CPU验收

本次已接受的E413真实执行在0.204秒停止：协调器调用make_clock(2100)，旧E305时钟的构造器和两处验证器仅允许最大1800秒。错误发生在共享截止文件、GPU监督器、工作进程及模型创建之前；没有GPU计算、网络回传或新参数图，原协调器退出且物理句柄已关闭。原尝试和授权均保留为已消耗STOP，未自动重试。

之前的CPU原生测试只使用10秒描述符，没有覆盖实际2100秒配置；这是本次准备遗漏，不能把此前预检PASS解释为真实35分钟链路可启动。

修复采用独立E414时钟和契约文件，明确2100秒新schema与源码绑定；旧E305文件及1800秒行为完全保留。新构造器、契约/时钟两验证器共同支持最大2100秒，拒绝2101秒和错误类型，也拒绝修改原始截止值。实际未来协调器make_clock(2100)、GPU父/工作进程使用的帮助器和CPU复核器导入链已核验。

真实CPU嵌套进程以2100秒描述符共享原生QPC域，在约2秒执行停止测试；子进程验证同一个2100秒描述符，父监督关闭Job并核对原句柄和进程退出。这验证的是实际35分钟配置与停止链路，并未等待35分钟或调用模型。旧21图前缀/5632精确乘积证据只在源码与输入身份不变后复用，没有模拟新梯度或重跑大文件复核。

真实网络、固定22项种子、21方向逐坐标舍入及稳定内积算法不改。后续仍为单次最多2100秒：GPU720秒/独立硬停740秒，CPU1300秒且截止2040秒，60秒清理；一个完整参数图与22文件27.46GB流读。原伴随、科学和资源门限保持。不求解、不构造新方向/点、不更新或训练，不自动重试。质量仍147/173，参数新信息未知。

本轮仅完成CPU修复与验收。下一次真实回传需要单独接受修复版同范围35分钟任务；目前无需开启远端GPU服务器。
'''
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=save('execution_summary_20261018_v1.json',dict(status='PASS_E414_CLOCK35_REPAIR_CPU_ADMITTED_E413_GPU_NOT_STARTED',preserved_STOP_binding=c.snapshot(NS+'/preserved_E413_startup_STOP_v1.json')['binding'],protocol_binding=c.snapshot(NS+'/protocol_v1.json')['binding'],CPU_plan_binding=c.snapshot(NS+'/CPU_review_plan_v1.json')['binding'],startup_binding=c.snapshot(NS+'/startup_acceptance_v1.json')['binding'],clock_preflight_binding=c.snapshot(NS+'/actual2100_clock_preflight_v1.json')['binding'],native_stop_binding=c.snapshot(NS+'/native_smoke_result_v1.json')['binding'],independent_review_binding=independent,readable_result_binding=c.snapshot(NS+'/result_summary_zh.md')['binding'],original_attempt_seconds=stop['root_elapsed_seconds'],proposed_total_seconds=2100,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_maps=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,original_quality='147/173',original_STOP_preserved=True,actual35min_clock_and_native_cleanup_admitted=True,paper_files_edited=False,no_automatic_GPU_retry=True))
    title='E414时钟30分钟上限启动停止定位与35分钟独立链路CPU修复完成'
    notice=f'> **2026-10-18 {title}**：E413本次0.204秒在make_clock(2100)触发旧1800秒上限，未创建GPU监督/模型/参数图，原协调器退出与句柄关闭；原STOP/授权消耗保留、不自动重试。旧10秒原生预检漏覆盖实际2100秒配置。新E414独立时钟/契约构造与双验证器支持2100且拒绝2101/篡改截止，旧1800行为保持；实际未来构造器与2100描述符跨进程QPC/约2秒真实硬停止及资源关闭通过，网络/种子/稳定21方向算法与原数值资源门保持，原5632真实乘积证据只按不变源码/输入复用。未新增GPU/回传/点/求解/更新/训练，质量147/173、参数新信息未知。下一需单独接受修复版同范围35分钟含CPU与清理。见[实际停止与CPU修复验收](logs/e414_clock35_repair_20261018/execution_summary_20261018_v1.json)。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E414 delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E414本次E413真实启动STOP定位、独立35分钟时钟及实际2100描述符跨进程停止验收；原尝试保留且不重跑GPU。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');position=body.index('| E-413 |');row=f'| E-414 | 35分钟真实启动停止与时钟修复 | 旧1800上限/实际2100原生链路/独立schema | 原案0.204秒STOP、GPU/模型0；CPU修复与资源关闭通过 | [实际停止与修复验收](../{summary["path"]}) | 原10秒预检漏检，旧案不改；质量147/173 | 待单独接受修复版35分钟，不自动重试 |\n';c.require('| E-414 |' not in body,'Unique E414 ledger');path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(r.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in protocol['sources']+protocol['protected']:c.verify(row)
    receipt=save('post_delivery_checks_v1.json',dict(status='PASS_E414_CPU_CLOCK_REPAIR_DELIVERED_NO_GPU_RETRY',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],original_sources_and_manuscripts_unchanged=True,no_repaired_GPU_authorization_or_execution=True))
    print(json.dumps(dict(status='PASS_E414_CLOCK35_CPU_REPAIR_NO_GPU_RETRY',receipt=receipt)),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--build']:build()
    elif sys.argv[1:]==['--clock-preflight']:clock_preflight()
    elif sys.argv[1:]==['--finalize']:finalize()
    else:raise SystemExit('CPU-only modes')
