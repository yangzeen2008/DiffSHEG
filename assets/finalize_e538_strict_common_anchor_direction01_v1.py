# -*- coding: utf-8 -*-
"""Deliver one actual two-case existing-direction attempt, including any stop."""
from pathlib import Path
from collections import Counter
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import strict_common_anchor_runtime_e537_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/finalize_e538_strict_common_anchor_direction01_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/execution_plan_v1.json');out=p.read(p.NS+'/actual_outcome_v1.json')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.c.verify(row)
    for b in plan['worker_bindings']:p.binding_check(b)
    from assets.gpu_read_manifest_e532_v1 import partition
    split=partition(plan)
    p.c.require(plan['GPU_read_policy']=='INSTALL_DENIED_AUDIT_IN_ARM_BEFORE_SCIENTIFIC_BINDINGS_GPU_HASH_ALLOWED_ONLY_CPU_PARENT_FULL_BEFORE_AFTER', 'Strict E538 file policy')
    p.c.require({b['path'] for b in plan['parent_integrity_bindings']}=={b['path'] for b in split['CPU_parent_before_after_integrity_bindings']}, 'All parent CPU integrity inputs preserved')
    for b in plan['parent_integrity_bindings']:p.binding_check(b)
    token=p.read(p.NS+'/run_consumed_v1.json');p.binding_check(token['execution_plan_binding']);p.binding_check(token['resource_inventory_binding'])
    inventory=p.read(token['resource_inventory_binding']['path']);exits=[];phases=[]
    for phase in p.ORDER:
        path=ROOT/p.NS/(phase+'_owned_phase_outcome_v1.json')
        if not path.exists():continue
        row=p.read(path.relative_to(ROOT).as_posix());p.c.require(row['resources_closed'] and p.closed(row['owned_cleanup']),'Every attempted original phase resources closed')
        proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        phases.append(dict(phase=phase,seconds=row['phase_seconds'],peak_RSS_bytes=row['peak_RSS_bytes'],errors=row['errors']))
    complete=out['status']=='COMPLETE_TWO_CASE_COMMON_E521_DIRECTION01' and not out['errors']
    independent=None;responses=[];response_bindings=[];summary=None
    bind=lambda x:p.c.snapshot(x)['binding']
    if complete:
        p.c.require(out['completed_phases']==p.ORDER and out['new_JVPs_completed']==2 and out['owner_seconds']<2100 and out['independent_binding'] is not None,'Exactly two common-point JVPs and full owned review completed')
        p.binding_check(out['independent_binding']);independent=p.read(out['independent_binding']['path'])
        for phase in ('Scott_CPU','Wayne_CPU'):
            receipt=p.read(p.NS+'/'+phase+'/CPU_review_v1.json');p.binding_check(receipt['details_binding'])
            responses.append(p.read(receipt['details_binding']['path']));response_bindings.append(receipt['details_binding'])
        rows=[];case_summaries=[]
        for response in responses:
            native=[];physical=[]
            for orientation in ('plus','minus'):
                c=Counter('improves' if r[orientation+'_derivative']<0 else 'worsens' if r[orientation+'_derivative']>0 else 'zero' for r in response['native_rows'] if not r['passed'])
                s=Counter('improves_slack' if r[orientation+'_slack_derivative']>0 else 'worsens_slack' if r[orientation+'_slack_derivative']<0 else 'zero' for r in response['physical_sides'] if r['failed'])
                native.append(dict(orientation=orientation,raw_sign_counts_on_failed_native_metrics=dict(c)))
                physical.append(dict(orientation=orientation,raw_sign_counts_on_failed_physical_sides=dict(s)))
            case_summaries.append(dict(case_id=response['case_id'],actual_case_decision=response['actual_case_decision'],
                failed_native_directional_counts=native,failed_physical_directional_counts=physical))
        old={r['metric']:r for r in responses[0]['native_rows']};new={r['metric']:r for r in responses[1]['native_rows']}
        p.c.require(set(old)==set(new) and len(old)==173,'Same173 metric identities in actual case responses')
        for key in sorted(old):
            first,second=old[key],new[key]
            rows.append(dict(metric=key,Scott_plus=first['plus_derivative'],Scott_minus=first['minus_derivative'],
                Wayne_plus=second['plus_derivative'],Wayne_minus=second['minus_derivative'],Wayne_failed=not second['passed'],
                opposite_raw_plus_signs=first['plus_derivative']*second['plus_derivative']<0,
                opposite_raw_minus_signs=first['minus_derivative']*second['minus_derivative']<0,
                plus_helps_failed_Wayne_but_erodes_passed_Scott=not second['passed'] and second['plus_derivative']<0 and first['plus_derivative']>0,
                minus_helps_failed_Wayne_but_erodes_passed_Scott=not second['passed'] and second['minus_derivative']<0 and first['minus_derivative']>0))
        summary=dict(status='COMPLETE_TWO_CASE_RAW_DIRECTION01_SIGN_DESCRIPTION_NO_SOLVE',cases=case_summaries,all173_cross_case_response_rows=rows,
            opposite_raw_plus_sign_count=sum(r['opposite_raw_plus_signs'] for r in rows),opposite_raw_minus_sign_count=sum(r['opposite_raw_minus_signs'] for r in rows),
            raw_signs_not_certified_error_intervals=True,no_scientific_tolerance_added=True,no_finite_step_selected=True,
            positive_Scott_slack_can_allow_some_erosion_so_sign_conflict_is_not_infeasibility=True,
            joint_feasibility='UNKNOWN_DIRECTION01_NOT_YET_COMBINED_WITH_SAVED00',new_coefficients=0,new_parameter_points=0,optimizer_updates=0)
        p.save('two_case_raw_direction01_response_description_v1.json',summary)
    if complete:
        p.save('strict_input_boundary_execution_receipt_v1.json',dict(status='COMPLETE_STRICT_INPUT_BOUNDARY_TWO_CASE_ATTEMPT',
            execution_plan_binding=bind(p.NS+'/execution_plan_v1.json'),independent_binding=out['independent_binding'],
            audit_installed_before_scientific_GPU_hashes=True,CPU_only_integrity_inputs=split['CPU_only_bindings'],
            GPU_postcheck_contains_no_denied_input=True,CPU_parent_integrity_before_after_each_GPU=True,
            all_four_phases_completed=True,old_E531_STOP_not_overwritten=True))
    prior_registry=None
    if complete:
        previous='logs/e534_strict_common_anchor_direction00_20261020'
        old=p.read(previous+'/post_delivery_check_v1.json')
        for b in old['bindings']:
            if b['path'].startswith(previous+'/'):p.binding_check(b)
        old_plan=p.read(previous+'/execution_plan_v1.json');columns=[];floor=[]
        for phase,index in (('Scott_CPU',0),('Wayne_CPU',1)):
            old_receipt=p.read(previous+'/'+phase+'/CPU_review_v1.json');p.binding_check(old_receipt['details_binding'])
            current=p.read(response_bindings[index]['path']);prior=p.read(old_receipt['details_binding']['path'])
            p.c.require(current['case_id']==prior['case_id'] and current['actual_case_decision']==prior['actual_case_decision'],'Same actual values and case across saved directions0 and1')
            for label in ('Scott_GPU','Wayne_GPU'):
                new_gpu=p.read(p.NS+'/'+label+'/GPU_worker_result_v1.json');old_gpu=p.read(previous+'/'+label+'/GPU_worker_result_v1.json')
                p.c.require(new_gpu['temporary_point_hash']==old_gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521']
                    and new_gpu['construction_binding']['sha256']==old_gpu['construction_binding']['sha256'],'Both saved directions on exact same E521 definition')
            columns.append(dict(case_id=current['case_id'],direction00_response_binding=old_receipt['details_binding'],direction01_response_binding=response_bindings[index]))
            case=p.read(plan['joint_contract_binding']['path'])['cases'][index]
            for link in case['floor1440']:
                i=link['primitive_index'];value=current['primitive_rows'][i]['value']
                if value<link['original_floor']['required_raw_floor']:
                    floor.append(dict(case_id=current['case_id'],original_floor=link['original_floor'],actual_value=value,
                        direction00_plus=prior['primitive_rows'][i]['plus_derivative'],direction01_plus=current['primitive_rows'][i]['plus_derivative'],
                        raw_signs_only_not_finite_step_prediction=True))
        prior_registry=p.save('saved_direction00_01_response_registry_v1.json',dict(status='COMPLETE_SAVED_TWO_CASE_TWO_DIRECTION_BINDING_REGISTRY',
            fixed_point_state_hash=plan['expected_point_state_hashes']['fixed_E521'],columns=columns,
            direction_indices=[0,1],normalized_direction_named_digests=[old_plan['normalized_direction0_digest'],plan['normalized_direction1_digest']],
            exact_current_quality_decisions_unchanged=True,original_direction00_artifacts_unchanged=True,
            failed_original_floor_responses=floor,response_nonredundancy_not_yet_assessed=True,
            joint_feasibility='UNKNOWN_TWO_COLUMNS_NOT_YET_ANALYZED',new_GPU_calls_in_registry=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    inputs=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]
    if complete:inputs += [out['independent_binding'],bind(p.NS+'/two_case_raw_direction01_response_description_v1.json')]+response_bindings
    if prior_registry:inputs += [prior_registry]
    p.save('next_CPU_saved_direction01_analysis_scope_v1.json',dict(status='CPU_ONLY_SAVED_DIRECTION01_RESULTS_OR_STOP',input_bindings=inputs,
        scope=('CPU-only jointly examine saved direction0 and direction1 responses for both cases at identical E521. Preserve all native, physical, floor, stricter local and OR obligations. Assess response nonredundancy with explicit units/numerical scale and raw benefit/protection/floor tradeoffs before deciding information sufficiency. No solver, coefficient fitting, finite step or point, new direction, GPU/AD, training or automatic batch.' if complete else
            'CPU-only inspect the original stopped two-case attempt and its raw captured artifacts/stdout/stderr. Preserve every original stop and resource receipt. No automatic GPU retry, parameter change, coefficient fitting, other direction/case or training.'),
        new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    if complete:
        report=['# E538：双案例同E521方向1真实JVP完成', '',
            '**同一固定E521参数、同一既有方向1的两次完整历史JVP已完成，并通过逐案例CPU及独立读回。** 原质量Scott173/173、Wayne75/173保持；本次是响应测量，没有产生修正参数点或质量提升。', '',
            '两案例各执行四窗RK4/50，每个网络各800次场求值；合计每网络1600次。实际13个原始数组分别逐字节等于各自已保存E521输出，保留首窗Float32空前缀、后续Float64生成历史、全部九个切向数组与60帧拼接。参数、原B1缓冲、对象、版本、选项和RNG恢复通过。', '',
            '各例173指标的两个方向、5985物理响应、11970原侧和7组13680个OR备选均复核；Torch输出几何与独立解析SO(3)满足原误差限，科学容差仍为0。这里没有独立网络参数VJP或全空间可行性证明。', '',
            '| 案例 | 原生通过 | 原区域 | 原下限 | 物理失败侧 |', '|---|---:|---:|---:|---:|']
        for item in independent['cases']:
            report.append('| {} | {}/173 | {}/42 | {}/1440 | {} |'.format(item['case_id'],item['passed_native173'],item['passed_canonical42'],item['passed_floor1440'],item['physical_failed_sides']))
        report += ['', '## 同一方向的实际响应描述', '',
            '同名指标正向原始导数符号相反{}项，反向相反{}项。这些是二进制浮点原始符号描述，不是经过严格误差包络认证的符号，更不代表两案例约束矛盾；已通过案例的正余量可能允许部分侵蚀。'.format(summary['opposite_raw_plus_sign_count'],summary['opposite_raw_minus_sign_count']), '',
            '| 案例未通过指标 | 方向 | 一阶降低误差 | 一阶增加误差 | 原始零 |','|---|---|---:|---:|---:|']
        for item in summary['cases']:
            for row in item['failed_native_directional_counts']:
                count=row['raw_sign_counts_on_failed_native_metrics'];report.append('| {} | {} | {} | {} | {} |'.format(item['case_id'],row['orientation'],count.get('improves',0),count.get('worsens',0),count.get('zero',0)))
        report += ['', '全部173项响应、两案例完整保护侧及OR备选均保存，没有只筛选有利指标。下一步仅CPU分析这两列同方向响应和精确余量，不选有限步长、不求系数或自动扩展方向/案例。两个案例均属开发证据，单一方向不构成联合可行/不可行、泛化或训练准入。', '']
        brief='双例同E521方向1真实JVP/CPU/独立读回完成，质量173/75保持'
    else:
        report=['# E538：双案例同E521方向1尝试有界停止', '',
            '**本次真实尝试未完成，未完成的响应没有准入。** 原质量Scott173/173、Wayne75/173保持。', '',
            '已完成阶段：`'+str(out['completed_phases'])+'`。错误原件：', '', '```json',json.dumps(out['errors'],ensure_ascii=False,indent=2),'```','',
            '所有已尝试阶段原进程、Job与物理句柄已核验关闭。部分捕获和原stderr保持原样，不把局部捕获当完整响应，也没有GPU自动重试、其他方向/案例、参数修正或训练。下一步只CPU排查这次保存记录。','']
        brief='真实双例方向1尝试有界停止，未完成响应未准入，无自动重试'
    report += ['## 实际成本与资源', '',
        '本次原共享owner用时{:.3f}秒，上限2100秒。启动空闲显存{} MiB、可用主存{:.3f} GiB。'.format(out['owner_seconds'],inventory['GPU_free_MiB'],inventory['host_available_bytes']/(1<<30)), '',
        '| 已尝试阶段 | 秒 | 峰值主存MiB | 错误数 |','|---|---:|---:|---:|']
    for row in phases:report.append('| {} | {:.3f} | {:.2f} | {} |'.format(row['phase'],row['seconds'],row['peak_RSS_bytes']/(1<<20),len(row['errors'])))
    report += ['', '[实际结果](actual_outcome_v1.json) · [固定计划](execution_plan_v1.json) · [下一CPU范围](next_CPU_saved_direction01_analysis_scope_v1.json)', '']
    if complete:report += ['[独立完整读回](independent_two_case_direction01_readback_v1.json) · [两案例全部173项方向描述](two_case_raw_direction01_response_description_v1.json)', '']
    report += ['本次使用E533严格读取边界：在GPU科学输入哈希之前安装隔离审计，GPU仅校验允许文件；评分GT和旧输出完整性由父CPU在各GPU阶段前后检查。原E531停止及其Scott数值捕获记录保持，不由本次结果改写。', '']
    if complete:
        report += ['方向0的E534原记录已逐文件核验保持；方向0与1、Scott与Wayne均使用完全相同的E521参数身份。现有两方向×两案例的响应绑定已汇总，尚未评估第二列新增信息或联合可行性。下一仅CPU联合分析这四格，方向0不重跑。', '', '[两方向双案例响应目录](saved_direction00_01_response_registry_v1.json)', '']
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E538双案例方向1实际记录已归档**：'+brief+'；全部已尝试原资源闭。'
        '同一已有参数点、方向及原保护，不生成新点/系数或训练/自动后续批次。下一只CPU已有响应/停止记录分析。见[真实执行记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E538双案例方向1实际记录已归档' not in raw.decode('utf8'),'Fresh E538 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();p.c.require(b'| E-538 |' not in raw and raw.count(b'| E-537 |')==1,'One E538 row');nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-538 | 同E521方向1双案例真实尝试 | Scott GPU/CPU→Wayne GPU/CPU，2100秒、原参数/方向/原始数组 | '+brief+' | [实际记录](../'+p.NS+'/result_summary_zh.md) | 一方向与开发案例，非联合可行性/泛化/训练准入 | 原资源闭，下一仅CPU已有结果，无自动重试/其他方向 |')
    path.write_bytes(raw.replace(b'| E-537 |',(row+nl).encode('utf8')+b'| E-537 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken links');gpu=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).rglob('*')) if x.is_file()]+[SOURCE]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh E538 delivery receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E538_ACTUAL_ATTEMPT_DELIVERED',bindings=[bind(x) for x in files],
        actual_execution_complete=complete,original_process_exit_facts=exits,all_attempted_resources_closed=True,
        actual_JVPs_completed=out['new_JVPs_completed'],automatic_retries=0,new_VJPs=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        original_inputs_and_outputs_model_and_manuscript_preserved=True,quality='SCOTT173_WAYNE75_UNCHANGED',
        other_directions_or_cases_started=False,checkpoint_promoted=False,training_admitted=False,default_changed=False,
        next_work='CPU saved direction0 and1 two-case response information analysis or exact stop',workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=gpu))
    print(json.dumps(dict(status='PASS_E538_DELIVERY',actual_execution_complete=complete,actual_JVPs_completed=out['new_JVPs_completed'],all_attempted_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
