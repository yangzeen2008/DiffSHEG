"""Deliver actual same-vector two-case JVPs; no solve, update or implicit retry."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import current_gradient_runtime_e550_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.gpu_read_manifest_e532_v1 import partition
SOURCE='assets/finalize_e551_current_gradient_two_case_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
bind=lambda path:p.c.snapshot(path)['binding']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/execution_plan_v1.json');out=p.read(p.NS+'/actual_outcome_v1.json')
    p.c.require(not (p.OUT/'post_delivery_check_v1.json').exists(),'Fresh actual two-case delivery')
    for b in plan['parent_integrity_bindings']:p.binding_check(b)
    for row in plan['sources']+plan['protected']:p.c.verify(row)
    token=p.read(p.NS+'/run_consumed_v1.json');p.binding_check(token['execution_plan_binding']);p.binding_check(token['resource_inventory_binding'])
    inventory=p.read(token['resource_inventory_binding']['path']);phases=[];exits=[]
    for phase in p.ORDER:
        path=p.NS+'/'+phase+'_owned_phase_outcome_v1.json'
        if not (ROOT/path).exists():continue
        outcome=p.read(path);p.c.require(outcome['resources_closed'] and p.closed(outcome['owned_cleanup']),'Every attempted original process/Job/physical handle closed')
        proc=outcome['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        phases.append(dict(phase=phase,seconds=outcome['phase_seconds'],peak_RSS_bytes=outcome['peak_RSS_bytes'],errors=outcome['errors']))
    p.c.require(phases,'Actual owned attempt exists')
    complete=out['status']=='COMPLETE_TWO_CASE_CURRENT_GRADIENT_RESPONSE' and not out['errors']
    scientific=[];summary=None;registry=None;reference=None;responses=[]
    if complete:
        p.c.require(out['completed_phases']==p.ORDER and out['new_JVPs_completed']==2 and out['new_unique_parameter_directions']==1
            and out['owner_seconds']<2700 and out['new_parameter_VJPs']==0 and out['new_unique_parameter_points']==0,'Only named reference/two-JVP pipeline within bound')
        p.binding_check(out['independent_binding']);reference=p.require_reference_closed();scientific.append(out['independent_binding'])
        p.c.require(reference['full_raw_SHA_and_named_verified'] and reference['bytes_read']==1248337792 and reference['self_adjoint']<0,'Actual full stable self reference before either GPU')
        registry=[];case_summaries=[]
        for phase,index in (('Scott',0),('Wayne',1)):
            gpu=p.require_phase_closed(phase+'_GPU');p.binding_check(gpu['direction_binding']);direction=p.read(gpu['direction_binding']['path'])
            p.c.require(direction['rounded_direction_named_digest']==reference['rounded_direction_named_digest'] and direction['source_gradient_binding']==plan['source_gradient_row']['binding']
                and gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521'] and gpu['temporary_point_unchanged'],'Same actual vector and identical E521 in both cases')
            cpu=p.read(p.NS+'/'+phase+'_CPU/CPU_review_v1.json');p.binding_check(cpu['details_binding']);response=p.read(cpu['details_binding']['path']);responses.append(response);scientific.append(cpu['details_binding'])
            c=Counter('improves' if r['plus_derivative']<0 else 'worsens' if r['plus_derivative']>0 else 'zero' for r in response['native_rows'] if not r['passed'])
            eroded=[r['metric'] for r in response['native_rows'] if r['passed'] and r['plus_derivative']>0]
            sides=Counter('improves_slack' if r['plus_slack_derivative']>0 else 'worsens_slack' if r['plus_slack_derivative']<0 else 'zero' for r in response['physical_sides'] if r['failed'])
            case_summaries.append(dict(case_id=response['case_id'],actual_case_decision=response['actual_case_decision'],
                failed_native_raw_sign_counts=dict(c),failed_physical_raw_sign_counts=dict(sides),passed_native_eroded_count=len(eroded),passed_native_eroded_metrics=eroded,
                positive_existing_slack_not_a_failure_from_derivative_sign=True))
            columns=[]
            for oldns,label in (('logs/e534_strict_common_anchor_direction00_20261020','existing_direction0'),('logs/e538_strict_common_anchor_direction01_20261020','existing_direction1')):
                prior=p.read(oldns+'/'+phase+'_CPU/CPU_review_v1.json');p.binding_check(prior['details_binding']);oldresponse=p.read(prior['details_binding']['path'])
                oldgpu=p.read(oldns+'/'+phase+'_GPU/GPU_worker_result_v1.json')
                p.c.require(oldgpu['temporary_point_hash']==gpu['temporary_point_hash'] and oldgpu['construction_binding']['sha256']==gpu['construction_binding']['sha256']
                    and oldresponse['case_id']==response['case_id'] and oldresponse['actual_case_decision']==response['actual_case_decision'],'Existing and new response columns share exact point and original case decisions')
                columns.append(dict(column=label,response_binding=prior['details_binding']))
            columns.append(dict(column='current_Wayne_native3_negative_gradient',response_binding=cpu['details_binding'],rounded_direction_named_digest=direction['rounded_direction_named_digest']))
            registry.append(dict(case_id=response['case_id'],columns=columns))
        wayne=responses[1];native3=wayne['current_native3_adjoint'];p.c.require(native3['status']=='PASS_CURRENT_WAYNE_NATIVE3_AND_STABLE_SELF_ADJOINT','New current fixed-q/self/native3 checks passed')
        proof_path='logs/e541_two_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json';proof=p.read(proof_path)
        rows={r['metric']:r for r in wayne['native_rows']};support=[];projection=F()
        for old,weight in zip(proof['support_rows'],proof['proof_weights_exact']):
            row=rows[old['metric']];slack_derivative=-F(row['plus_derivative']);projection+=F(weight)*slack_derivative
            support.append(dict(metric=old['metric'],value=row['value'],cap=row['cap'],actual_new_native_derivative=row['plus_derivative'],
                actual_new_slack_derivative=float(slack_derivative),old_exact_proof_weight=weight))
        p.c.require(proof['column_residuals_exact']==['0','0'] and F(proof['weighted_constant_exact'])<0,'Original exact two-column obstruction preserved')
        summary=dict(status='COMPLETE_RAW_CURRENT_GRADIENT_RESPONSE_INFORMATION_NO_FINITE_STEP',cases=case_summaries,
            actual_native3_adjoint=native3,original_three_Wayne_support_responses=support,original_two_column_proof_binding=bind(proof_path),
            old_exact_weights_new_saved_column_projection_exact=str(projection),old_exact_weights_new_saved_column_projection=float(projection),
            old_weights_do_not_annihilate_new_saved_column=projection!=0,old_two_column_proof_not_rewritten=True,
            nonzero_new_projection_is_not_joint_feasibility=True,raw_signs_are_not_true_network_derivative_error_certificates=True,
            current_actual_quality='SCOTT173_WAYNE75_UNCHANGED',new_parameter_points=0,new_coefficients=0,optimizer_updates=0,training_admitted=False)
        sb=p.save('actual_new_direction_response_information_v1.json',summary);scientific.append(sb)
        rb=p.save('saved_three_column_two_case_response_registry_v1.json',dict(status='COMPLETE_SAME_E521_TWO_CASE_THREE_COLUMN_REGISTRY',
            fixed_point_state_hash=plan['expected_point_state_hashes']['fixed_E521'],cases=registry,full_current_reference_binding=bind(p.NS+'/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json'),
            old_columns_unchanged=True,no_old_anchor_derivatives_transferred=True,new_response_column_measured_in_both_cases=True,joint_feasibility='NOT_SOLVED'))
        scientific.append(rb)
    next_scope=p.save('next_CPU_three_column_information_or_stop_scope_v1.json',dict(status='CPU_ONLY_SAVED_THREE_COLUMN_INFORMATION_OR_ORIGINAL_STOP',
        input_bindings=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]+scientific,
        scope=('CPU-only analyze the actual same-E521 three response columns across Scott and Wayne, including the full original173/native/physical/floor/local/OR obligations, all individual native3 slopes and the old exact certificate projection on the new saved column. Distinguish aggregate improvement, single metrics, protection-slack erosion and finite quality. Design the smallest next bounded joint first-order check if information is sufficient. No new GPU/AD, parameter direction/point, coefficient fitting, solver, step radius, training, other case or automatic batch.' if complete else
            'CPU-only inspect the original stopped reference-first/two-case attempt, saved captures/reference, stdout/stderr and owned resource closure. Preserve all original stop and partial records. No GPU/AD retry, parameter direction/point, coefficient fitting, solver, training, other case or automatic batch.'),
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0))
    publish(plan,out,inventory,phases,exits,complete,summary,reference,next_scope)


def publish(plan,out,inventory,phases,exits,complete,summary,reference,next_scope):
    report=['# E551：当前新增方向的双案例真实响应记录','']
    if complete:
        native=summary['actual_native3_adjoint']
        report += ['**CPU完整稳定参考先行，同一E521/同一新方向的Scott和Wayne两次真实JVP、全部CPU复核及独立读回完成。** 没有更新参数或产生有限修正点，原质量Scott173/173、Wayne75/173保持。','',
            '完整参考读取1248337792字节/156042224坐标，原始及具名SHA通过，实际舍入方向摘要已固定。CPU稳定 `g·d` 为{:.17g}，方向平方范数{:.17g}；两GPU阶段均复现同一完整舍入摘要，没有使用理论值充当参考。'.format(reference['self_adjoint'],reference['rounded_direction_squared_norm']),'',
            '两例各四个RK4/50窗口、每网络800次场调用；各13原始数组精确等于本例E521参考，保留全部9切向数组、20帧生成历史、原噪声/时间路径。原模型、B1、RNG、选项、对象、版本与临时参数状态恢复通过。','',
            '## 新方向实际显示了什么','',
            'Wayne固定q与实测JVP的内积为{:.12g}，与完整参数参考绝对差{:.12g}，原数值限{:.12g}。独立余切及三个原生条件分别的配对也通过。该组合的一阶响应是测量结果；不把它当有限步质量提升。'.format(native['actual_q_dot_JVP'],native['self_error'],native['self_numeric_limit']),'',
            '| Wayne原三条件 | 当前值 | 原门槛 | 新方向原生导数 |','|---|---:|---:|---:|']
        for row in summary['original_three_Wayne_support_responses']:
            report.append('| {} | {:.12g} | {:.12g} | {:.12g} |'.format(row['metric'],row['value'],row['cap'],row['actual_new_native_derivative']))
        report += ['', '原生指标越小越好；负导数是一阶降低，正导数是一阶增加。组合降低不能替代单项或完整联合保护。','',
            '| 案例 | 未通过指标一阶降低/增加/零 | 已通过指标被侵蚀项数 |','|---|---:|---:|']
        for case in summary['cases']:
            sign=case['failed_native_raw_sign_counts'];report.append('| {} | {}/{}/{} | {} |'.format(case['case_id'],sign.get('improves',0),sign.get('worsens',0),sign.get('zero',0),case['passed_native_eroded_count']))
        report += ['', '这些是原始数值导数符号，不是经严格真实网络误差区间认证的符号。Scott仍有原有正余量，导数侵蚀不等于已失败；尚未选择步长或验证有限点。两例全173、5985物理、11970侧、1440下限和7组OR/13680备选，以及Scott两项更严格局部限制均保留。','',
            '原两列证明权重对新列的保存数值投影为{:.12g}；是否非零：{}。原精确证明和原两列不变；非零表示这组旧权重不能直接证明扩展后的三列矛盾，不代表联合条件已经可行。'.format(summary['old_exact_weights_new_saved_column_projection'],summary['old_weights_do_not_annihilate_new_saved_column']),'',
            '方向0、方向1和本次新方向在两案例的同E521响应已汇总为三列目录，没有搬用E346/E470旧参数点斜率，也没有重跑旧两方向。下一步仅CPU分析这三列的信息、保护余量与旧证明投影，再决定最小的联合检查。','']
        brief='真实完整参考及Scott/Wayne同向两JVP/全部复核完成，原状态恢复，三列同点响应已保存'
    else:
        report += ['**本次真实尝试有界停止，未完成的新方向响应没有准入，也没有自动重试。** 原质量Scott173/173、Wayne75/173保持。','',
            '已完成阶段：`'+str(out['completed_phases'])+'`。原错误：','','```json',json.dumps(out['errors'],ensure_ascii=False,indent=2),'```','',
            '原参考、部分捕获、stdout/stderr及停止记录保持原样。所有已尝试原进程、Job和物理句柄关闭并独立核验。下一步只CPU检查保存的停止记录，不以部分结果当完整响应，不自动GPU/AD重试、求解、新点或训练。','']
        brief='真实参考先行双案例尝试有界停止，未完成响应未准入，无自动重试'
    report += ['## 实际成本与资源','',
        '原共享2700秒预算实际用时{:.3f}秒；启动空闲显存{}MiB，可用主存{:.3f}GiB。'.format(out['owner_seconds'],inventory['GPU_free_MiB'],inventory['host_available_bytes']/(1<<30)),'',
        '| 阶段 | 秒 | 峰值主存MiB | 错误数 |','|---|---:|---:|---:|']
    for row in phases:report.append('| {} | {:.3f} | {:.2f} | {} |'.format(row['phase'],row['seconds'],row['peak_RSS_bytes']/(1<<20),len(row['errors'])))
    report += ['', 'GPU生成只使用各自GT-free特征；评分GT、余切及历史JVP捕获保留CPU读取，严格审计在GPU科学哈希之前安装。父CPU保留所有原输入前后完整性检查；没有修改默认推理、论文正文或推广检查点。','',
        '[原始执行结果](actual_outcome_v1.json) · [固定计划](execution_plan_v1.json) · [下一CPU范围](next_CPU_three_column_information_or_stop_scope_v1.json)','']
    if complete:report += ['[双案例新响应信息](actual_new_direction_response_information_v1.json) · [同点三列目录](saved_three_column_two_case_response_registry_v1.json) · [独立完整读回](independent_two_case_current_gradient_readback_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E551当前新增方向双案例实测已归档**：'+brief+'；全部已尝试原资源闭。'
        '同E521零更新，质量173/75保持；组合/原生/保护分别保留，下一仅CPU已有三列信息或停止分析，不新点/求解/训练。见[真实记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E551当前新增方向双案例实测已归档' not in raw.decode('utf8'),'Fresh E551 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-551 |' not in raw and raw.count(b'| E-550 |')==1,'Fresh E551 row')
    row=('| E-551 | 当前新增方向参考先行双案例真实尝试 | 完整CPU参考→Scott/Wayne各一JVP/全原合同/2700秒 | '+brief+' | [真实记录](../'+p.NS+'/result_summary_zh.md) | '
        '原始导数非有限质量保证，未完成不准入 | 下一仅CPU三列信息/停止，不重试/新点/训练 |')
    path.write_bytes(raw.replace(b'| E-550 |',(row+nl).encode('utf8')+b'| E-550 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken links');post_GPU=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[v.relative_to(ROOT).as_posix() for v in sorted(p.OUT.rglob('*')) if v.is_file()]+[SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E551_ACTUAL_REFERENCE_FIRST_TWO_CASE_ATTEMPT_DELIVERED',bindings=[bind(x) for x in files],
        actual_execution_complete=complete,new_JVPs_completed=out['new_JVPs_completed'],new_unique_parameter_directions=out['new_unique_parameter_directions'],
        full_current_reference_completed='REFERENCE_CPU' in out['completed_phases'],original_process_exit_facts=exits,all_attempted_resources_closed=True,
        new_parameter_VJPs=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0,
        quality='SCOTT173_WAYNE75_UNCHANGED',training_admitted=False,checkpoint_promoted=False,manuscript_or_default_changed=False,
        next_scope_binding=next_scope,workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=post_GPU))
    print(json.dumps(dict(status='PASS_E551_DELIVERY',actual_execution_complete=complete,new_JVPs_completed=out['new_JVPs_completed'],
        all_attempted_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
