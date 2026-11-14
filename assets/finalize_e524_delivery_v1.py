# -*- coding: utf-8 -*-
"""Deliver CPU-ready one-triplet runtime without consuming its actual entry."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e524_first_triplet_executor_v1 as p
from assets import triplet_runtime_e524_v1 as r
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();prep=p.read(p.NS+'/CPU_preparation_plan_v1.json');result=p.read(p.NS+'/CPU_preparation_result_v1.json')
    audit=p.read(p.NS+'/independent_first_triplet_preflight_v1.json');scope=p.read(p.NS+'/next_one_GPU_first_triplet_scope_v1.json')
    for b in prep['input_bindings']+scope['input_bindings']:p.verify(b)
    p.verify(result['prepared_plan_binding']);plan=p.read(result['prepared_plan_binding']['path'])
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.c.verify(row)
    p.c.require(audit['pipeline_ready_for_one_case'] and not audit['actual_first_triplet_runtime_exercised']
        and audit['original2100_descriptor_real_child_accepted'] and audit['real_cross_process_STOP_and_deadline_passed']
        and not r.OUT.exists() and not scope['remaining_seven_cases_authorized'],
        'CPU readiness delivered, exact first-case real entry still unconsumed')
    for k in ('actual_GPU_calls','new_model_calls','new_parameter_points','new_output_points','new_solver_calls','new_coefficients','optimizer_updates'):
        p.c.require(result[k]==0,'No current inference or extra work: '+k)
    exits=[]
    for mode in ('STOP','DEADLINE'):
        out=p.read(p.NS+'/'+mode+'_owned_outcome_v1.json');p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'All real CPU guard test resources closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    report='''# E524：首例跨片段三方法执行器与独立CPU启动检查完成

已接好固定首例 `1_wayne_0_89_89/144123/cold_start_first60` 的完整真实执行器：新B1参考→新原CFM固定点参考→CPU编译案例门槛→固定E521前向→完整CPU验收→独立读回。CPU独立启动检查通过；**本轮尚未运行这三个GPU前向**。

当前实际质量仍为旧调参案例的173/173、42/42、1440/1440、7/7 OR，不能计作新Wayne案例结果。

## 固定参数和相同真实前向

每个方法在前向之前，必须匹配已保存的数据无关完整参数/缓冲摘要。新片段只改变条件输入，不重算CFM位移、E521修正系数或步长。

| 方法 | 参数构造与验证 |
|---|---|
| B1 | 原Double E9参数与原8个B1缓冲，匹配原B1完整状态摘要 |
| 原CFM固定点 | 原Double E9加完整E296固定CFM位移，消费时完整SHA/文件身份/EOF复核，匹配原CFM完整状态摘要 |
| 固定E521 | 原已核验E470字节叠加固定13系数，全部原归一化/大图完整校验，匹配E521命名摘要和完整状态摘要 |

三个方法使用同一完整网络和原RK4/50、4个冷启动窗、各自20帧生成历史、相同原随机流和60个唯一提交帧。每个方法每网络800次场求值，三方法合计每网络2400次；不是新的参数解或训练更新。

完整模型源码独立AST对照显示，物理完整参考相对原网络只移除两处无参detach。在本次no_grad前向内，两者运算相同；不使用模拟模型或回调替身。原确定性/TF32/随机设置、模块加载、场计数和完整源对象/参数/版本/RNG恢复函数经AST复核保持。

这些是源码和旧真实参数摘要的启动约束，不能宣称已在新输入上完成运行时核验。CFM完整大图SHA将在消费时、其前向之前检查；本轮没有重新读取CFM大图或检查点。

## 新参考交接与GT隔离

GPU输入只有已验证的8个生成字段。打开新评分GT、旧Scott条件bank或旧生成输出会被拒绝；原B1归档只读取固定缓冲字段，不读取旧ordinary_B1预测。

B1和CFM必须各自完成新Wayne输入上的前向，13个输出数组持久化、源状态恢复且原进程/Job/句柄关闭后，CPU才能计算新案例的173项配对最小cap、5985物理量拓扑、11970侧、42区域、1440下限和7组OR。

新参考、GT评分域、生成输入、固定系数及案例ID共同绑定为交接收据，父进程固化其SHA；E521阶段再次验证同一收据，不能引用旧片段cap或更换候选。物理与原生浮点边界的全局等价仍未认证，因此两个门都必须验收，不能互相替代。

最后CPU计算全部原生/物理结果，独立读回再检查三方法13数组、空初始历史、生成递推/拼接、源恢复、全部173最小cap、11970精确侧、42区域/1440下限/OR和五个阶段的原资源关闭。科学不通过也会保留完整结果，不自动重求或重跑。

## 共享35分钟预算与实际CPU停止验收

从消费首例开始，五阶段和独立读回共用父进程固定的2100秒monotonic_ns截止；每个worker通过原父PID、nonce、计划SHA和同一绝对截止核验，阶段启动不会重新给35分钟。

| 阶段 | worker工作上限秒 | watchdog秒 |
|---|---:|---:|
| B1新前向 | 420 | 450 |
| 原CFM新前向 | 420 | 450 |
| 新参考合同CPU | 60 | 90 |
| 固定E521新前向 | 780 | 810 |
| 最终CPU复核 | 120 | 150 |

所有worker工作上限合计1800秒，另留150秒最终关闭/独立读回，并保留调度余地。watchdog合计1950秒，加150秒清理为2100秒；启动检查使用剩余工作预算和预留，不要求首次启动瞬间仍有完整2100秒，避免把已消耗的启动时间误判成不能启动。

真实CPU子进程以完整2100秒描述启动，读到约2099.75秒剩余，随后由另一进程写STOP，生产deadline_check确实触发共享STOP并退出。另一个真实CPU子进程以过去的测试起点、相同2100秒描述验证绝对截止触发；这只是短时CPU守卫验收，不是实际GPU预算或模型实测。

两个测试进程的Job、原Popen物理句柄及退出身份已独立核验关闭；没有修改旧900/1800秒时钟模块。全流程仍须实测，既往E521约209秒的观测不保证新三方法在预算内完成。

## 实际启动条件与下一步

单个显存/主存资源检查位于消费首例之前：空闲显存≥10240 MiB、可用主存≥16 GiB、磁盘≥2 GiB，型号/UUID必须匹配原本机4070 SUPER。未达标时不创建实际案例目录或消耗尝试。后续原单worker/GPU6 GiB分配/host RSS等守卫保持。

下一步只执行这一个已准备首例并在同一预算内完成CPU和独立读回；既有时间授权保留，不重新询问分钟数。不得自动启动其余7例、改候选、梯度回传、训练、推广检查点、改默认或读取sealed输出。

四条val存在历史开发暴露，Wayne首例通过或失败都仅作跨片段开发验证，不能冒称未见测试或泛化证明。

证据：[固定执行计划](prepared_first_triplet_execution_plan_v1.json)、[真实共享STOP](STOP_guard_result_v1.json)、[真实共享截止](DEADLINE_guard_result_v1.json)、[独立启动审核](independent_first_triplet_preflight_v1.json)、[下一首例范围](next_one_GPU_first_triplet_scope_v1.json)。
'''
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E524首例三方法真实执行器CPU启动检查完成**：B1/原CFM新参考→案例合同交接→固定E521→全CPU/独立读回已接线；'
        '三参数摘要前置、GT/旧输出隔离、完整前向/恢复AST及两处no_grad detach等价复核通过。真实CPU2100秒描述、跨进程STOP/截止及原资源关闭通过。'
        '本轮未GPU，首例未消费；下一资源达标直接执行一个Wayne/144123首例，无自动余7例/训练。旧单例173/173保持。见[执行器与启动证据]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E524首例三方法真实执行器CPU启动检查完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-524 |' not in raw and raw.count(b'| E-523 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-524 | 首例三方法真实执行器CPU准备 | 原完整前向/恢复/三参数身份与新参考交接，真实2100秒共享STOP/截止测试 | 源码/原参数摘要/独立启动审核通过，两个CPU资源闭 | '
        '[首例执行器与守卫](../'+p.NS+'/result_summary_zh.md) | 首例GPU未运行，非新片质量或泛化证明 | 下一单个Wayne/144123资源达标实测，不自动余7例 |')
    path.write_bytes(raw.replace(b'| E-523 |',(row+nl).encode('utf8')+b'| E-523 |',1))
    def command(args):
        out=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(out.returncode==0,'Delivery passed: '+args[-1]);return dict(exit_code=out.returncode,stdout=out.stdout,stderr=out.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS);p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).iterdir()) if x.is_file()]
    files+=['assets/'+n for n in ('fixed_triplet_state_e524_v1.py','triplet_runtime_e524_v1.py','build_e524_first_triplet_executor_v1.py',
        'execute_e525_first_cross_clip_triplet_v1.py','prepare_e524_first_triplet_executor_v1.py',
        'audit_e524_first_triplet_preflight_v1.py','finalize_e524_delivery_v1.py')]+DOCS
    p.c.require(not any(path.endswith('/post_delivery_check_v1.json') for path in files),'Fresh immutable E524 receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E524_FIRST_TRIPLET_EXECUTOR_AND_REAL_CPU_STOP_PREFLIGHT_DELIVERED',
        bindings=[p.c.snapshot(path)['binding'] for path in files],pipeline_ready_for_one_case=True,
        actual_first_triplet_runtime_exercised=False,actual_case_consumed=False,original_CPU_exit_facts=exits,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        actual_quality='173/173_SINGLE_TUNED_CASE_UNCHANGED',new_GPU_calls=0,new_model_calls=0,new_unique_parameter_definitions=0,
        new_output_points=0,new_solver_calls=0,new_coefficients=0,optimizer_updates=0,
        next_work='Execute exactly one fresh-resource-gated Wayne/144123 first triplet with same2100 deadline and full independent readback',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E524_DELIVERY',files=len(files),actual_case_consumed=False,original_CPU_exit_facts=exits,broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
