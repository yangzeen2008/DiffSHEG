"""Deliver CPU readiness without claiming a new direction/JVP has been run."""
from pathlib import Path
import ast,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e550_current_gradient_pipeline_v1 as p
from assets import current_gradient_runtime_e550_v1 as runtime
from assets.build_e550_current_gradient_pipeline_v1 import build_adapter,build_runtime,build_worker,build_support
SOURCE='assets/finalize_e550_current_gradient_pipeline_r2_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();p.c.require(not runtime.OUT.exists(),'Prospective real pair not consumed during CPU preparation')
    done=p.read(p.NS+'/CPU_preparation_completion_v1.json');plan=p.read(done['prepared_plan_binding']['path'])
    p.c.require(done['status']=='COMPLETE_E550_CURRENT_GRADIENT_PIPELINE_CPU_PREPARATION','Actual CPU preparation completed')
    for b in (done['prepared_plan_binding'],done['independent_preflight_binding'],done['CPU_preparation_plan_binding']):p.c.require(p.bind(b['path'])==b,'Frozen completed CPU artifact')
    replay=p.read(p.NS+'/actual_two_case_analytic_replay_and_historical_native3_v1.json')
    prefix=p.read(p.NS+'/actual_current_gradient_prefix_arithmetic_v1.json');boundary=p.read(p.NS+'/actual_GPU_startup_postcheck_and_denied_set_v1.json')
    p.c.require(prefix['prefix_only'] and not prefix['full_raw_SHA_and_named_verified'] and prefix['coordinates']==262144
        and len(prefix['exact_coordinate_checks'])==512 and prefix['original_handle_closed'],'Actual prefix evidence only, no complete direction claim')
    p.c.require(boundary['all_declared_CPU_only_paths_denied'] and sorted(r['path'] for r in boundary['denied_opens'])==sorted(plan['GPU_forbidden_scoring_and_old_outputs']), 'All exact declared denials, count derived from set')
    p.c.require(len(replay['cases'])==2 and all(r['native_signed_responses']==346 and r['physical_primitive_responses']==5985 for r in replay['cases'])
        and all(r['rejected'] for r in replay['old_anchor_rejections']) and replay['self_reference_is_existing_direction1_not_new_negative_gradient'], 'Real historical case and native3 evidence, not new JVP admission')
    cb={k:plan['current_gradient_contract_binding'][k] for k in ('path','bytes','sha256')}
    texts={p.ADAPTER:build_adapter(cb),p.RUNTIME:build_runtime(),p.TARGET:build_worker(),p.SUPPORT:build_support()};p.check_sources(cb,texts)
    exits=[]
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        row=p.read(p.NS+'/'+phase+'_owned_outcome_v1.json');p.c.require(not row['errors'] and row['resources_closed'] and runtime.closed(row['owned_cleanup']),'Every original CPU native resource closed')
        proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(p.not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for mode,condition in (('STOP','FIRST_TRIPLET_SHARED_STOP'),('DEADLINE','FIRST_TRIPLET_SHARED_OWNER_DEADLINE')):
        row=p.read(p.NS+'/'+mode+'_guard_result_v1.json');token=p.read(p.NS+'/'+mode+'_guard_token_v1.json')
        p.c.require(row['condition']==condition and token['descriptor']['owner_deadline_ns']-token['descriptor']['owner_start_ns']==2700*10**9,'Real production2700-second descriptor and exact stop condition')
    for b in plan['parent_integrity_bindings']:p.c.require(p.bind(b['path'])==b,'Original small scientific sources and protected inputs unchanged')
    next_scope=p.bind(p.NS+'/next_reference_first_two_case_GPU_scope_v1.json')
    report=['# E550：参考先行的双案例 JVP 执行器 CPU 准备完成','',
        '**当前 E521、同一数学负梯度方向的 Scott/Wayne 双案例流程已实现，真实 CPU 预检通过。** 本轮0模型、0GPU、0AD、0新参数点、0完整方向构造；完整方向参考与新JVP仍未运行。','',
        '实际执行顺序固定为：完整CPU稳定参考→Scott GPU/CPU→Wayne GPU/CPU→独立读回与原资源清理。新方向只在未来GPU阶段临时物化，不导出方向文件；两案例都必须匹配先行CPU参考的完整舍入摘要。','',
        '## 真实 CPU 验收','',
        '| 案例的真实历史方向1记录 | 原生正反响应 | 物理响应 | 原生解析最大绝对差 |','|---|---:|---:|---:|']
    for row in replay['cases']:report.append('| {} | {} | {} | {:.12g} |'.format(row['case_id'],row['native_signed_responses'],row['physical_primitive_responses'],row['maximum_native_abs_error']))
    report += ['', '以上从真实已保存输出及切向重新计算原独立SO(3)/面部解析表达式，均满足原数值限；没有调用Torch或AD。两例各13个当前原始数组一致，旧E346捕获均被两E521参考拒绝。当前新native3/固定q检查器还使用E547已准入的真实历史方向1参数配对测试，误差{:.12g}；没有把旧配对充作未来负梯度方向的参考。'.format(replay['historical_native3_and_parameter_direction1_pairing']['self_error']),'',
        '新梯度只读取262144坐标/2097152字节，512个高低乘积样本和原生binary64除法比特检查通过，原句柄关闭。共享舍入函数同时用于未来CPU完整参考及GPU物化；没有扫描完整新参考，也没有构造完整新方向。','',
        '生产隔离规则下，{}次实际GPU启动/末尾小文件校验通过，{}个完整禁读路径均在读前拒绝；27个大输入的实际打开权限及原句柄身份通过，但读取0字节，完整SHA留给未来实际读者。父CPU仍保留所有原输入完整性检查。'.format(boundary['startup_and_postcheck_binding_count'],len(boundary['denied_opens'])),'',
        '真实跨进程2700秒共享描述、STOP和截止通过；四个CPU进程、Job及原始物理句柄关闭，进程退出已独立确认。整个原JVP的RK4、完整20帧历史、噪声、时间与状态恢复执行体AST保持不变；全部入口及辅助函数的全局依赖检查通过。','',
        '## 后续执行必须满足','',
        '先完整读取原梯度图，固定稳定 `g·d_round`、方向平方范数、原始/具名摘要及实际舍入方向摘要，随后才允许任何GPU阶段。理论 `-sqrt(norm²)` 不能准入。两例各800次/网络，保存完整13原始数组与9切向数组；禁止改变已有E521参数、B1、种子、采样器及生成历史。','',
        'Wayne必须核对真实固定q、独立q、三个原生条件分别导数和参数伴随；Scott不使用Wayne余切或门槛。两例全173指标、5985物理、11970侧、1440下限、7组OR/13680备选，以及Scott两项更严格局部限制均保留。数值一致性预算不等于真实网络导数误差界。','',
        '共享45分钟，上限覆盖全部五个工作阶段、150秒独立读回及120秒清理。启动资源门槛保持空闲显存10240MiB、可用主存16GiB、磁盘16GiB；资源不足不消费任务。单次尝试，不自动重试、不扩其他案例、不做参数VJP、修正系数、有限参数点、训练或默认推理改动。','',
        '下一次继续时可先复查资源，达标后直接执行唯一E551。当前科学质量仍为Scott173/173、Wayne75/173，尚未获得负梯度方向的新响应。','',
        '[独立预检](independent_preflight_v1.json) · [真实解析重放](actual_two_case_analytic_replay_and_historical_native3_v1.json) · [生产读取边界](actual_GPU_startup_postcheck_and_denied_set_v1.json) · [唯一后续执行范围](next_reference_first_two_case_GPU_scope_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E550参考先行双案例JVP执行器CPU准备完成**：完整历史AD主体保持，真实两例解析响应/旧锚点拒绝、新梯度有限坐标、全部读取清单与禁读、2700秒STOP/截止及四CPU原资源闭通过。'
        '0模型/0GPU/0AD/0完整方向，新响应未测；下一资源达标直接唯一E551，原合同及173/75保持。见[执行准备]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E550参考先行双案例JVP执行器CPU准备完成' not in raw.decode('utf8'),'Fresh E550 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-550 |' not in raw and raw.count(b'| E-549 |')==1,'Fresh E550 row')
    row=('| E-550 | 当前负梯度参考先行双案例执行器CPU准备 | 真实两例解析重放/前缀舍入/生产隔离/2700秒原资源验收 | '
        'CPU预检通过；0模型/0GPU/0AD/0完整方向 | [执行准备](../'+p.NS+'/result_summary_zh.md) | '
        '新方向真实响应与质量变化仍未测 | 下一资源达标唯一E551/45分钟，不重试/新点/训练 |')
    path.write_bytes(raw.replace(b'| E-549 |',(row+nl).encode('utf8')+b'| E-549 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    files=[v.relative_to(ROOT).as_posix() for v in sorted(p.OUT.rglob('*')) if v.is_file()]+[SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E550_REFERENCE_FIRST_TWO_CASE_CPU_PREPARATION_DELIVERED',bindings=[p.bind(x) for x in files],
        prepared_plan_binding=done['prepared_plan_binding'],preflight_binding=done['independent_preflight_binding'],next_scope_binding=next_scope,
        original_process_exit_facts=exits,all_original_CPU_resources_closed=True,full_new_direction_or_reference_not_constructed=True,
        actual_new_JVP_runtime_exercised=False,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,
        optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E550_DELIVERY',ready_for_one_later_reference_first_two_case_run=True,new_GPU_calls=0,new_AD_calls=0,broken_links=0)))


if __name__=='__main__':main()
