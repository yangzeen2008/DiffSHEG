# -*- coding: utf-8 -*-
"""Deliver numerical evidence separately from the failed GPU read protocol."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e532_stopped_Scott_capture_v1 as e
from assets.audit_e273_single_real_field_precision_v1 import not_live
p=e.p
SOURCE='assets/finalize_e532_stopped_Scott_capture_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(e.NS+'/CPU_plan_v1.json');worker=p.read(e.NS+'/CPU_worker_review_v1.json')
    for b in plan['bindings']:p.binding_check(b)
    p.binding_check(worker['details_binding']);detail=p.read(worker['details_binding']['path'])
    conflict=p.read(e.NS+'/actual_read_policy_conflict_and_partition_v1.json')
    for b in conflict['proposed_partition']['CPU_parent_before_after_integrity_bindings']:p.binding_check(b)
    p.binding_check(conflict['original_outcome_binding']);original=p.read(e.ACTUAL+'/actual_outcome_v1.json')
    p.c.require(original['status']=='STOP_COMMON_E521_DIRECTION00_NO_RETRY' and not original['completed_phases']
        and not worker['protocol_admitted'] and not worker['Wayne_JVP_executed']
        and detail['evidence_status']=='OFFLINE_NUMERIC_REVIEW_OF_STOPPED_CAPTURE_NOT_PROTOCOL_ADMISSION'
        and detail['strict_GPU_file_isolation_was_not_met'],'Keep original stopped protocol and separate numeric-only evidence')
    p.c.require(worker['exact_E521_primal_arrays']==13 and len(detail['native_rows'])==173 and len(detail['primitive_rows'])==5985
        and len(detail['physical_sides'])==11970 and len(detail['OR_alternatives'])==13680
        and detail['actual_case_decision']['passed_native173']==173,'Full saved Scott numeric response verified')
    exits=[]
    for path in (e.ACTUAL+'/Scott_GPU_owned_phase_outcome_v1.json',e.NS+'/CPU_owned_outcome_v1.json'):
        out=p.read(path);p.c.require(out['resources_closed'] and e.closed(out['owned_cleanup']),'Every attempted original resource closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    allowed={b['path'] for b in conflict['proposed_partition']['GPU_startup_binding_checks']}
    denied=set(conflict['proposed_partition']['GPU_denied_paths_preserved'])
    p.c.require(not allowed&denied and len(conflict['postcheck_denied_inputs'])==4
        and len(conflict['startup_checks_before_audit_denied_inputs'])==2,'All actual access conflicts accounted for')
    independent=e.save('independent_stopped_capture_evidence_boundary_v1.json',dict(
        status='PASS_E532_NUMERIC_REVIEW_WITH_FAILED_PROTOCOL_EXPLICITLY_PRESERVED',details_binding=worker['details_binding'],
        original_outcome_binding=conflict['original_outcome_binding'],original_process_exit_facts=exits,
        scalar_counts=dict(native_values=173,native_signed_responses=346,primitive_responses=5985,physical_sides=11970,OR_alternatives=13680),
        Scott_E521_primal_arrays_exact=13,complete_GPU_protocols=0,captured_JVP_computations=1,
        Wayne_JVPs=0,protocol_admitted=False,strict_read_boundary_repair_still_required=True,
        all_original_source_inputs_verified_by_CPU_after_stop=True,
        new_GPU_calls=0,new_network_AD_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    lines=['# E532：停止任务的Scott响应数值复核与读取边界排查', '',
        '**Scott的真实JVP捕获可通过完整离线数值复核，但E531整体执行协议仍失败，不能称双案例测量完成。Wayne尚未执行。** 原质量Scott173/173、Wayne75/173保持，本轮没有GPU重跑。', '',
        'E531在342.953秒停止，GPU原进程、Job和句柄已关闭。捕获先保存，随后原始值一致性、临时参数/缓冲及原状态恢复检查已返回；冻结源码/真实stderr显示停止在末尾输入完整性循环。没有最终GPU完成回执，因此这段执行路径证据与完整协议通过分别记录。', '',
        '## 两个实际读取边界问题', '',
        '1. GPU末尾沿用完整small_inputs清单，其中4个文件已被GPU隔离规则禁止读取。首先触发的是旧E346输出，不是数值计算失败。其余包括原混合GT缓存及旧E470/E515输出。',
        '2. GPU arm在安装隔离审计前对全部worker_bindings做哈希，实际包含两个评分GT文件。GT未传入原case_features或模型生成输入，但“GPU进程完全不读取评分GT文件”的严格约定没有满足。CPU启动审核此前遗漏了这两条实际读取路径，E530的准备通过不能覆盖它们。', '',
        '修复保持原隔离规则：GPU在读取owner/plan后立即安装拒绝打开审计，然后只哈希允许的启动/末尾清单；所有GT/旧输出的完整性由父CPU在GPU阶段前后检查。真实计划已经分区：6个仅CPU完整性文件仍全部保留，未删除科学来源、阈值或保护条件。当前仅完成分区和修复要求，尚未声称新GPU执行版本已验收。', '',
        '## 已保存捕获的CPU结果', '',
        '| 数值检查 | 结果 |','|---|---:|',
        '| 与原Scott E521逐字节相同的原始数组 | 13/13 |',
        '| 原生指标及正负向响应 | 173项、346个方向响应 |',
        '| 物理响应 | 5985/5985 |',
        '| 原物理侧 | 11970/11970 |',
        '| OR备选 | 13680/13680 |',
        '| Scott原生条件 | 173/173保持 |','',
        '切向生成历史和60帧拼接完全检查；Torch CPU输出几何与独立解析SO(3)按原数值规则比较，科学容差0。没有新网络或参数AD，只有保存输出的CPU几何复核；数值通过不消除原读取协议失败，也不允许自动据此求解参数。', '',
        '下一步只CPU制作新的版本化读取边界修复，核验GPU全部真实读取路径、父CPU完整性移交、同一模型/方向/门槛、停止和资源清理。原E531停止保留，不自动重跑GPU、不生成系数/参数点、不训练或启动其他方向/案例。', '',
        '[原实际停止](../e531_common_anchor_direction00_20261020/actual_outcome_v1.json) · [读取冲突及完整分区](actual_read_policy_conflict_and_partition_v1.json) · [Scott全部数值响应](saved_Scott_numeric_response_review_v1.json) · [独立证据边界](independent_stopped_capture_evidence_boundary_v1.json) · [下一CPU修复范围](next_CPU_strict_GPU_read_partition_repair_scope_v1.json)', '']
    with (e.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E532停止捕获数值复核及读取边界排查完成**：E531 Scott已捕获/原始值及恢复检查返回后，旧E346输出末尾校验触发隔离；arm另有2评分GT早期哈希，严格文件隔离未满足，原STOP保持。'
        '仅CPU复核实际Scott13数组/173正负响应/5985物理及全部侧OR通过，不升级协议准入；Wayne未运行、质量173/75不变。6个CPU专用完整性绑定已分区，下一CPU新版本修复真实读取路径，无GPU自动重试/求解/训练。见[停止复核与修复边界]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E532停止捕获数值复核及读取边界排查完成' not in raw.decode('utf8'),'Fresh E532 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+e.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();p.c.require(b'| E-532 |' not in raw and raw.count(b'| E-531 |')==1,'One E532 row');nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-532 | 停止Scott捕获CPU数值复核/读取边界诊断 | 保留E531 STOP，实际13数组/173正负及5985响应/原侧OR复核；全读取清单分区 | 数值复核通过，6个CPU专用绑定冲突定位，0GPU重跑 | '
        '[完整诊断](../'+e.NS+'/result_summary_zh.md) | arm评分GT曾早期哈希，非完整协议准入；Wayne未测 | 原资源闭；下一CPU新版本前置隔离+父CPU完整性，无自动重试/训练 |')
    path.write_bytes(raw.replace(b'| E-531 |',(row+nl).encode('utf8')+b'| E-531 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken links');gpu=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    for b in plan['bindings']:p.binding_check(b)
    p.binding_check(conflict['original_outcome_binding'])
    files=[x.relative_to(ROOT).as_posix() for x in sorted(e.OUT.rglob('*')) if x.is_file()]+[SOURCE,e.SOURCE,'assets/gpu_read_manifest_e532_v1.py']+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh E532 delivery receipt')
    e.save('post_delivery_check_v1.json',dict(status='PASS_E532_STOPPED_CAPTURE_NUMERIC_REVIEW_DELIVERED',bindings=[e.bind(x) for x in files],
        independent_binding=independent,original_process_exit_facts=exits,all_attempted_original_resources_closed=True,
        original_E531_STOP_preserved=True,complete_GPU_protocols=0,captured_JVP_computations=1,Wayne_JVPs=0,
        new_GPU_calls=0,new_network_AD_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        protocol_admitted=False,automatic_GPU_retries=0,training_admitted=False,default_changed=False,
        next_work='CPU versioned strict read-boundary repair, not GPU retry',
        workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=gpu))
    print(json.dumps(dict(status='PASS_E532_DELIVERY',Scott_capture_numeric_review=True,protocol_admitted=False,Wayne_JVPs=0,new_GPU_calls=0,all_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
