"""Independent CPU delivery checks; no actual reference/model/JVP execution."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e560_shared_gradient_pipeline_v1 as p
from assets import shared_gradient_runtime_e560_v1 as runtime
from assets.build_e560_shared_gradient_pipeline_v1 import build_adapter,build_runtime,build_worker,build_support
from assets.derive_e560_preparation_sources_v1 import preparation,preflight
SOURCE='assets/finalize_e560_shared_gradient_pipeline_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();p.c.require(not runtime.OUT.exists(),'Future E561 reference and actual pair remain unconsumed')
    done=p.read(p.NS+'/CPU_preparation_completion_v1.json');plan=p.read(done['prepared_plan_binding']['path'])
    for b in (done['prepared_plan_binding'],done['independent_preflight_binding'],done['CPU_preparation_plan_binding']):
        p.c.require(p.bind(b['path'])==b,'Completed CPU preparation immutable')
    scope=p.read(p.PREV+'/next_CPU_shared_gradient_JVP_pipeline_preparation_scope_v1.json')
    formula=p.read(scope['input_bindings'][1]['path']);design=p.read(scope['input_bindings'][0]['path'])
    p.c.require(plan['source_gradient_rows']==formula['ordered_source_rows']==scope['source_map_rows']
        and plan['normalizer']==formula['positive_frozen_Float64_normalizer']
        and plan['current_direction_role']=='current_shared_native4_negative_rounded_sum_gradient','Exact two ordered sources and no old catalog index')
    p.c.require(plan['owner_seconds']==3600 and runtime.ORDER==['REFERENCE_CPU','Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU']
        and runtime.WORK==design['prospective_pipeline']['worker_seconds'] and runtime.WATCH==design['prospective_pipeline']['watchdog_seconds']
        and sum(runtime.WATCH.values())+300==2670,'One real shared clock and every phase/reserve matches E559')
    cb=p.bind(plan['current_gradient_contract_binding']['path'])
    texts={p.ADAPTER:build_adapter(cb),p.RUNTIME:build_runtime(),p.TARGET:build_worker(),p.SUPPORT:build_support()}
    p.check_sources(cb,texts)
    p.c.require((ROOT/p.SOURCE).read_text('utf8')==preparation()
        and (ROOT/'assets/preflight_e560_shared_gradient_v1.py').read_text('utf8')==preflight(),'Preparation source derivation reproducible')
    prefix=p.read(p.NS+'/actual_current_gradient_prefix_arithmetic_v1.json')
    p.c.require(prefix['coordinates']==262144 and prefix['bytes_read']==4194304 and prefix['prefix_only']
        and not prefix['full_raw_SHA_and_named_verified'] and prefix['original_handle_closed']
        and len(prefix['exact_coordinate_checks'])==1792 and len(prefix['exact_sum_and_rounding_checks'])==256,'Only finite original two-map prefix inspected')
    for row in prefix['exact_coordinate_checks']:
        q=lambda k:F(int(row[k]['numerator']),int(row[k]['denominator']))
        p.c.require(abs(q('exact_product')-q('expanded_product'))==q('difference'),'Independent exact arithmetic sample readback')
    for row in prefix['exact_sum_and_rounding_checks']:
        p.c.require(F(row['exact_source_sum'])==F(row['rounded_sum_exact'])+F(row['remainder_exact']),'Exact sampled two-source sum and residual')
    v=prefix['products'];limit=sum(map(F,prefix['arithmetic_allowances'][:4]),F(0))
    p.c.require(abs(F(v[0])+F(v[1])-F(v[2])-F(v[3]))<=limit,'Prefix own-case sum equals h and rounding-low adjoint')
    replay=p.read(p.NS+'/actual_two_case_analytic_replay_and_historical_native4_v1.json')
    prior=p.read(plan['prior_shared_review_binding']['path'])
    p.c.require(len(replay['cases'])==2 and len(replay['historical_native4_and_parameter_direction1_pairing'])==2
        and all(r['rejected'] for r in replay['old_anchor_rejections'])
        and replay['self_reference_is_existing_direction1_not_new_negative_gradient'],'Real historical replay, never prospective response admission')
    own=[]
    for i,(case,extra,label) in enumerate(zip(replay['cases'],replay['historical_native4_and_parameter_direction1_pairing'],('Scott','Wayne'))):
        p.c.require(case['native_signed_responses']==346 and case['physical_primitive_responses']==5985 and case['own13_current_arrays_exact']
            and extra['case_index']==i and extra['case_id']==plan['case_specs'][i]['case_id']
            and len(extra['native4_rows'])==2 and extra['stable_case_parameter_reference']==prior['products'][label+'_d1'], 'Both own historical native2/parameter pairs use actual E557 direction1 reference')
        error=abs(F(extra['actual_q_dot_JVP_exact'])-F(extra['stable_case_parameter_reference']))
        p.c.require(float(error)==extra['self_error'] and error<=F(extra['self_numeric_limit']),'Independent exact case adjoint error and limit')
        own.append(dict(case_id=extra['case_id'],exact_pairing_error=str(error),actual_limit=extra['self_numeric_limit']))
    boundary=p.read(p.NS+'/actual_GPU_startup_postcheck_and_denied_set_v1.json')
    denied=set(plan['GPU_forbidden_scoring_and_old_outputs'])
    p.c.require(boundary['all_declared_CPU_only_paths_denied'] and {r['path'] for r in boundary['denied_opens']}==denied
        and not boundary['large_parameter_or_checkpoint_content_read']
        and set(design['GPU_input_policy']['CPU_only_or_GPU_denied_paths'])<=denied
        and not denied&set(plan['allowed_GPU_binary_inputs']),'Actual full production denied set and allowed binary paths are disjoint')
    p.c.require({r['binding']['path'] for r in plan['source_gradient_rows']}<=set(plan['allowed_GPU_binary_inputs'])
        and plan['native4_array_binding']['path'] in denied,'Only mathematical source maps reach GPU, own q remains CPU-only')
    exits=[]
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        out=p.read(p.NS+'/'+phase+'_owned_outcome_v1.json')
        p.c.require(not out['errors'] and out['resources_closed'] and runtime.closed(out['owned_cleanup']),'Every attempted original process/Job/handle closed')
        proc=out['owned_cleanup']['popen_close']['original_process']
        exits.append(p.not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for mode,condition in (('STOP','FIRST_TRIPLET_SHARED_STOP'),('DEADLINE','FIRST_TRIPLET_SHARED_OWNER_DEADLINE')):
        row=p.read(p.NS+'/'+mode+'_guard_result_v1.json');token=p.read(p.NS+'/'+mode+'_guard_token_v1.json')
        p.c.require(row['condition']==condition and token['descriptor']['owner_deadline_ns']-token['descriptor']['owner_start_ns']==3600*10**9,'Actual production 3600-second cross-process guard')
    for b in plan['parent_integrity_bindings']:p.c.require(p.bind(b['path'])==b,'All parent input/source/protection hashes preserved')
    for row in plan['source_gradient_rows']:p.c.require(p.c.identity(p.c.plain(ROOT/row['binding']['path']))==row['identity'],'Both raw map identities unchanged')
    next_scope=p.bind(p.NS+'/next_reference_first_two_case_GPU_scope_v1.json')
    independent=p.save('independent_delivery_readback_v1.json',dict(status='PASS_E560_TWO_SOURCE_CPU_PIPELINE_READBACK',
        actual_prefix_bytes=prefix['bytes_read'],exact_product_samples=1792,exact_sum_samples=256,
        historical_case_adjoint_checks=own,original_process_exit_facts=exits,
        original_RK4_full_history_body_AST_preserved=True,actual3600_shared_guard_passed=True,
        full_reference_and_future_GPU_task_unconsumed=True,new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,optimizer_updates=0))
    report=['# E560：双源共享梯度响应执行器 CPU 准备完成','',
        '**双源参考先行、Scott/Wayne同方向两次JVP的执行器已实现并通过CPU预检。** 本轮0模型、0GPU、0AD、0完整新方向、0参数点或更新；新方向的真实响应仍未测。','',
        '## 本轮实际完成','',
        '- 流式参考及临时GPU物化共用同一算术函数：先按Scott、Wayne顺序Float64相加，再执行负号及冻结常数除法。两图已有原生权重，不再次加权。',
        '- 只读取每图前262144个真实坐标，共4194304字节；1792个高低乘积精确检查、256个求和舍入余项及除法比特检查通过。原路径/句柄身份保持。未扫描完整图或导出新方向。',
        '- 两案例各自重新计算346项正反原生响应及5985物理响应，与真实历史方向1记录在原预算内一致；13个原始数组逐字节相符，旧锚点对两例均被拒绝。',
        '- 新四原生复核器使用两例自身保存余切、两项独立原生余切和E557真实历史参数配对运行通过；没有把旧方向配对当成新方向参考。',
        '- 生产GPU边界下，{}项启动/末尾小文件校验、全部{}条禁读路径拒绝及{}个大输入零载荷打开/原句柄身份检查通过；GPU禁读自身评分、余切与新旧响应，父CPU保留完整性核验。'.format(boundary['startup_and_postcheck_binding_count'],len(denied),boundary['large_input_open_permissions_checked']),
        '- 统一3600秒描述的真实跨进程STOP、截止及四个CPU进程/Job/原物理句柄回收通过，独立确认退出。原RK4/完整20帧历史/噪声/时间/状态恢复执行体AST保持。','',
        '## 下一次唯一实测 E561','',
        '完整双源CPU参考 → Scott GPU/CPU → Wayne GPU/CPU → 独立读回和清理。完整参考先读取2496675584字节，验证两图原始/命名哈希及EOF，固定实际舍入方向摘要和gScott·d、gWayne·d、h·d、low·d、d·d、h·h，并复核原h平方范数。组合参考须在声明算术界下明确为负后才启动GPU；不能用理论−sqrt(norm²)替代。',
        '', '两个GPU阶段必须复现同一完整方向摘要，各800次/网络；保留原点E521、两案例13原始/9切向数组和完整生成历史。CPU分别核对四个原生单项、两个自身组合及联合伴随，再保留全部173指标/42别名、5985物理量/11970侧、1440下限、Scott两局部上界及每例7组OR/13680备选。负组合响应不代表每项改善或全合同可行，数值一致性预算也不是真实导数误差界。','',
        '完整参考420秒；每例GPU780秒、CPU120秒；独立读回及清理各预留150秒，单一3600秒owner。所有watchdog加保留合计2670秒。空闲显存须≥10240MiB，可用主存与磁盘各≥16GiB；资源不足不消费任务。只尝试一次，不自动重试，不重跑参数VJP、不求系数、不生成有限参数点或训练。','',
        '**当前质量仍是Scott173/173、Wayne75/173。下一次继续时复查资源，达标直接执行已准备的唯一E561，无需再次询问时长。**','',
        '[独立读回](independent_delivery_readback_v1.json) · [CPU预检](independent_preflight_v1.json) · [历史回放](actual_two_case_analytic_replay_and_historical_native4_v1.json) · [下一实测范围](next_reference_first_two_case_GPU_scope_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E560双源共享梯度响应执行器CPU预检通过**：双图前缀1792乘积/256舍入、两例完整历史解析及自身四原生伴随、生产读取边界和3600秒STOP/截止/四原资源关闭均通过。'
        '0模型/0GPU/0AD/0完整新方向；质量173/75保持。下一资源达标直接唯一E561双图完整参考及两例JVP，不回传/求解/新点/训练。见[执行准备]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E560双源共享梯度响应执行器CPU预检通过' not in raw.decode('utf8'),'Fresh E560 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-560 |' not in raw and raw.count(b'| E-559 |')==1,'Fresh E560 ledger row')
    row=('| E-560 | 双源共享梯度参考先行JVP执行器CPU准备 | 双图前缀/完整历史响应/两例自身余切/3600秒停止清理 | '
        '预检通过；0模型/0GPU/0AD/0完整新方向 | [执行准备](../'+p.NS+'/result_summary_zh.md) | '
        '新方向真实响应未测，质量173/75保持 | 下一资源达标唯一E561双参考/两JVP，不回传/新点/训练 |')
    path.write_bytes(raw.replace(b'| E-559 |',(row+nl).encode('utf8')+b'| E-559 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[v.relative_to(ROOT).as_posix() for v in sorted(p.OUT.rglob('*')) if v.is_file()]+[SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E560_SHARED_GRADIENT_CPU_PIPELINE_PREPARATION_DELIVERED',bindings=[p.bind(x) for x in files],
        prepared_plan_binding=done['prepared_plan_binding'],preflight_binding=done['independent_preflight_binding'],next_scope_binding=next_scope,
        independent_delivery_binding=independent,original_process_exit_facts=exits,all_original_CPU_resources_closed=True,
        actual_new_JVP_runtime_exercised=False,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,
        optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E560_DELIVERY',ready_for_later_E561=True,new_GPU_calls=0,new_AD_calls=0,broken_links=0)))


if __name__=='__main__':main()
