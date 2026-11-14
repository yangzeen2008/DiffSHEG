"""Archive the single owned shared-gradient response attempt, including original stops."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import shared_gradient_runtime_e560_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/finalize_e561_shared_gradient_two_case_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
bind=lambda path:p.c.snapshot(path)['binding']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/execution_plan_v1.json');out=p.read(p.NS+'/actual_outcome_v1.json')
    p.c.require(not (p.OUT/'post_delivery_check_v1.json').exists(),'Single original E561 delivery')
    for b in plan['parent_integrity_bindings']:p.binding_check(b)
    for row in plan['sources']+plan['protected']:p.c.verify(row)
    token=p.read(p.NS+'/run_consumed_v1.json');p.binding_check(token['execution_plan_binding']);p.binding_check(token['resource_inventory_binding'])
    p.c.require(token['owner_deadline_ns']-token['owner_start_ns']==3600*10**9,'Original actual shared3600-second owner')
    phases=[];exits=[]
    for phase in p.ORDER:
        path=p.NS+'/'+phase+'_owned_phase_outcome_v1.json'
        if not (ROOT/path).exists():continue
        outcome=p.read(path)
        p.c.require(outcome['resources_closed'] and p.closed(outcome['owned_cleanup']),'Every attempted original process/Job/physical handle closed')
        proc=outcome['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        phases.append(dict(phase=phase,seconds=outcome['phase_seconds'],peak_RSS_bytes=outcome['peak_RSS_bytes'],errors=outcome['errors']))
    p.c.require(phases,'Actual attempt has an original owned phase')
    complete=out['status']=='COMPLETE_TWO_CASE_CURRENT_GRADIENT_RESPONSE' and not out['errors']
    scientific=[];summary=None;reference=None
    if complete:
        p.c.require(out['completed_phases']==p.ORDER and out['new_JVPs_completed']==2 and out['new_unique_parameter_directions']==1
            and out['owner_seconds']<3600 and out['new_parameter_VJPs']==0 and out['new_unique_parameter_points']==0,'Only bounded reference/two-case JVP pipeline')
        p.binding_check(out['independent_binding']);scientific.append(out['independent_binding']);reference=p.require_reference_closed()
        p.c.require(reference['bytes_read']==2496675584 and reference['coordinates']==156042224 and reference['full_raw_SHA_and_named_verified']
            and reference['self_adjoint']+reference['self_arithmetic_allowance']<0,'Complete actual resolved-negative combined parameter reference')
        p.c.require(abs(F(reference['case_adjoints'][0])+F(reference['case_adjoints'][1])-F(reference['rounded_sum_adjoint'])-F(reference['source_add_remainder_adjoint']))
            <=sum(map(F,reference['arithmetic_allowances'][:4]),F(0)),'Actual combined case reference preserves source-add remainder')
        design=p.read(p.read(plan['current_gradient_contract_binding']['path'])['design_binding']['path'])
        p.binding_check(design['prior_three_column_registry_binding']);old_registry=p.read(design['prior_three_column_registry_binding']['path'])
        p.binding_check(design['original_four_row_obstruction_binding']);proof=p.read(design['original_four_row_obstruction_binding']['path'])
        p.c.require(proof['column_residuals_exact']==['0','0','0'] and F(proof['weighted_constant_exact'])<0,'Original exact old-three-column obstruction unchanged')
        responses=[];case_summaries=[];registry=[];adjoints=[]
        for index,label in enumerate(('Scott','Wayne')):
            gpu=p.require_phase_closed(label+'_GPU');p.binding_check(gpu['direction_binding']);direction=p.read(gpu['direction_binding']['path'])
            p.c.require(direction['rounded_direction_named_digest']==reference['rounded_direction_named_digest']
                and direction['source_gradient_bindings']==[r['binding'] for r in plan['source_gradient_rows']]
                and gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521'] and gpu['temporary_point_unchanged'],'Identical actual vector and unchanged E521')
            cpu=p.read(p.NS+'/'+label+'_CPU/CPU_review_v1.json');p.binding_check(cpu['details_binding']);response=p.read(cpu['details_binding']['path'])
            responses.append(response);scientific.append(cpu['details_binding']);extra=response['current_native4_adjoint'];adjoints.append(extra)
            p.c.require(extra['status']=='PASS_CURRENT_CASE_NATIVE4_AND_STABLE_PARAMETER_ADJOINT'
                and extra['case_index']==index and extra['stable_case_parameter_reference']==reference['case_adjoints'][index]
                and len(extra['native4_rows'])==2,'Both own native2/actual saved-q/full parameter adjoints passed')
            counts=Counter('improves' if row['plus_derivative']<0 else 'worsens' if row['plus_derivative']>0 else 'zero' for row in response['native_rows'] if not row['passed'])
            eroded=[row['metric'] for row in response['native_rows'] if row['passed'] and row['plus_derivative']>0]
            sides=Counter('improves_slack' if row['plus_slack_derivative']>0 else 'worsens_slack' if row['plus_slack_derivative']<0 else 'zero' for row in response['physical_sides'] if row['failed'])
            case_summaries.append(dict(case_id=response['case_id'],actual_case_decision=response['actual_case_decision'],
                failed_native_raw_sign_counts=dict(counts),failed_physical_raw_sign_counts=dict(sides),
                passed_native_eroded_count=len(eroded),passed_native_eroded_metrics=eroded,derivative_erosion_is_not_current_failure=True))
            prior=old_registry['cases'][index];p.c.require(prior['case_id']==response['case_id'],'Own case old-three-column registry')
            for column in prior['columns']:
                p.binding_check(column['response_binding']);old=p.read(column['response_binding']['path'])
                p.c.require(old['case_id']==response['case_id'] and old['actual_case_decision']==response['actual_case_decision'],'Original point quality and old columns preserved')
            columns=prior['columns']+[dict(column=plan['current_direction_role'],response_binding=cpu['details_binding'],rounded_direction_named_digest=direction['rounded_direction_named_digest'])]
            p.c.require(len(columns)==4,'Three original columns plus one measured shared column')
            registry.append(dict(case_id=response['case_id'],columns=columns))
        combined=p.read(p.NS+'/two_case_native4_combined_adjoint_v1.json');actual=sum((F(r['actual_q_dot_JVP_exact']) for r in adjoints),F(0))
        p.c.require(F(combined['actual_output_product_exact'])==actual and abs(actual-F(reference['self_adjoint']))<=F(combined['numeric_limit']),'Independent exact combined output/reference pairing')
        support=[];projection=F(0)
        for source,weight in zip(proof['support_rows'],proof['proof_weights_exact']):
            row=next(r for r in responses[source['case_index']]['native_rows'] if r['metric']==source['metric'])
            slack=-F(row['plus_derivative']);projection+=F(weight)*slack
            support.append(dict(case_index=source['case_index'],case_id=responses[source['case_index']]['case_id'],metric=source['metric'],
                value=row['value'],cap=row['cap'],actual_native_plus_derivative=row['plus_derivative'],actual_native_minus_derivative=row['minus_derivative'],
                old_exact_proof_weight=weight,new_slack_derivative_exact=str(slack)))
        summary=dict(status='COMPLETE_TWO_CASE_SHARED_NATIVE4_RESPONSE_INFORMATION_NO_FINITE_STEP',cases=case_summaries,
            own_case_adjoints=adjoints,combined_adjoint=combined,original_four_support_responses=support,
            original_exact_three_column_proof_binding=design['original_four_row_obstruction_binding'],
            old_exact_weights_new_column_projection_exact=str(projection),old_exact_weights_new_column_projection=float(projection),
            old_weights_do_not_annihilate_new_saved_column=projection!=0,original_proof_and_old_columns_unchanged=True,
            nonzero_projection_is_not_joint_feasibility=True,raw_signs_are_not_true_network_error_certificates=True,
            quality='SCOTT173_WAYNE75_UNCHANGED',new_parameter_points=0,new_coefficients=0,optimizer_updates=0,training_admitted=False)
        scientific.append(p.save('actual_shared_direction_response_information_v1.json',summary))
        scientific.append(p.save('saved_four_column_two_case_response_registry_v1.json',dict(status='COMPLETE_SAME_E521_TWO_CASE_FOUR_COLUMN_REGISTRY',
            fixed_point_state_hash=plan['expected_point_state_hashes']['fixed_E521'],cases=registry,
            original_registry_binding=design['prior_three_column_registry_binding'],
            full_shared_reference_binding=bind(p.NS+'/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json'),
            old_columns_unchanged=True,no_old_anchor_slopes_transferred=True,joint_feasibility='NOT_SOLVED')))
    scope=p.save('next_CPU_four_column_information_or_stop_scope_v1.json',dict(status='CPU_ONLY_SAVED_FOUR_COLUMN_INFORMATION_OR_ORIGINAL_STOP',
        input_bindings=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]+scientific,
        scope=('CPU-only analyze saved four same-E521 response columns across both original cases, retaining full173/native/physical/floor/local/OR obligations, four individual native slopes, own and combined adjoints and old exact certificate new-column projection. Distinguish aggregate descent, individual metrics, erosion and finite quality. Design smallest next bounded joint first-order check only. No GPU/AD, direction/point generation, coefficient fitting, solver, step radius, training, new case, retry or later batch.' if complete else
            'CPU-only inspect this original stopped attempt and saved reference/captures/stdout/stderr, verify resource closure and identify root cause. Preserve every stop/partial record. No GPU/AD retry, new direction/point, coefficient fitting, solver, training, new case or automatic batch.'),
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0))
    publish(plan,out,phases,exits,complete,summary,reference,scope)


def publish(plan,out,phases,exits,complete,summary,reference,scope):
    report=['# E561：共享梯度方向的双案例真实响应记录','']
    if complete:
        report+=['**完整双图参考、两例真实JVP、原完整合同CPU复核及独立读回通过。** 同E521零更新，原质量Scott173/173、Wayne75/173保持。','',
            'CPU先完整读取2496675584字节，复核两图原始/命名摘要、552参数/156042224坐标、原路径/句柄身份及EOF；先加后负除的实际方向摘要为 `{}`。组合完整参数参考{:.17g}，实际方向平方范数{:.17g}。两GPU阶段均复现相同摘要，未使用理论范数替代参考。'.format(reference['rounded_direction_named_digest'],reference['self_adjoint'],reference['rounded_direction_squared_norm']),'',
            '每例四个RK4/50窗口、每网络800次场调用，13原始数组与各自原参考逐字节相同，9切向/完整20帧生成历史保留；原模型、B1、RNG、选项、对象、版本及临时状态恢复通过。','',
            '| 案例 | 完整参数参考 | 实测q·JVP | 绝对差 | 原数值限 |','|---|---:|---:|---:|---:|']
        for row in summary['own_case_adjoints']:
            report.append('| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(row['case_id'],row['stable_case_parameter_reference'],row['actual_q_dot_JVP'],row['self_error'],row['self_numeric_limit']))
        report+=['','联合实测q·JVP = {:.12g}；与完整联合参考在继承预算内一致。独立自身余切、两项自身原生与正反导数分别核对通过。'.format(summary['combined_adjoint']['actual_output_product']),'',
            '| 四个原生支持条件 | 当前值 | 原门槛 | 新方向导数 |','|---|---:|---:|---:|']
        for row in summary['original_four_support_responses']:
            report.append('| {} · {} | {:.12g} | {:.12g} | {:.12g} |'.format(('Scott','Wayne')[row['case_index']],row['metric'],row['value'],row['cap'],row['actual_native_plus_derivative']))
        report+=['','原生指标越小越好，负导数表示保存一阶模型下降。组合下降不能替代单项、完整保护或有限质量验证。','',
            '| 案例 | 未通过原生降低/增加/零 | 已通过原生被侵蚀数 |','|---|---:|---:|']
        for row in summary['cases']:
            counts=row['failed_native_raw_sign_counts'];report.append('| {} | {}/{}/{} | {} |'.format(row['case_id'],counts.get('improves',0),counts.get('worsens',0),counts.get('zero',0),row['passed_native_eroded_count']))
        report+=['','全部原173指标/42别名、5985物理量/11970侧、1440下限、Scott两严格局部上界和每例7组OR/13680备选均保留。以上符号未经严格真实网络导数误差区间认证；保护被侵蚀不等于已有正余量耗尽。未选择步长或验证有限点。','',
            '原三列精确矛盾权重对新保存列的精确投影为 `{}`（约{:.12g}）。旧权重是否不再消去新列：{}；旧证明不改写，这不等于四列联合可行。两例原三列与本次同点新列已登记，下一仅CPU分析已有四列信息。'.format(summary['old_exact_weights_new_column_projection_exact'],summary['old_exact_weights_new_column_projection'],summary['old_weights_do_not_annihilate_new_saved_column']),'']
        brief='完整双图参考/两例同向真实JVP及全部复核通过，原状态恢复、四列同点响应已保存'
    else:
        report+=['**本次原始尝试已停止，保留停止与部分记录，不自动重试；未完成的响应不准入。**','',
            '已完成阶段：{}。原始错误：`{}`。'.format(', '.join(out['completed_phases']),json.dumps(out['errors'],ensure_ascii=False)),'']
        brief='原始尝试停止，完成阶段{}，部分结果不准入且不自动重试'.format(','.join(out['completed_phases']))
    report+=['## 资源与边界','',
        '原共享owner实际{:.3f}秒（{:.2f}分钟），上限3600秒。所有已尝试原进程/Job/物理句柄已清理，并独立确认退出。'.format(out['owner_seconds'],out['owner_seconds']/60),'',
        '| 阶段 | 实际秒 | 峰值RSS MiB | 错误数 |','|---|---:|---:|---:|']
    for row in phases:report.append('| {} | {:.3f} | {:.1f} | {} |'.format(row['phase'],row['seconds'],row['peak_RSS_bytes']/(1<<20),len(row['errors'])))
    report+=['','本次没有新参数VJP、系数拟合、求解器、有限参数点、优化器更新、训练、默认推理更改或后续批次。科学质量仍173/75；诊断完成不代表论文质量提升。','',
        '[原始执行结果](actual_outcome_v1.json) · [固定计划](execution_plan_v1.json) · [下一CPU范围](next_CPU_four_column_information_or_stop_scope_v1.json)','']
    if complete:report+=['[新响应信息](actual_shared_direction_response_information_v1.json) · [四列目录](saved_four_column_two_case_response_registry_v1.json) · [独立读回](independent_two_case_current_gradient_readback_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E561共享方向双案例真实尝试已归档**：'+brief+'；全部已尝试原资源闭。零更新、质量173/75保持；下一仅CPU已有四列信息或原停止分析，不新GPU/求解/参数点/训练。见[真实记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E561共享方向双案例真实尝试已归档' not in raw.decode('utf8'),'Fresh E561 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-561 |' not in raw and raw.count(b'| E-560 |')==1,'Fresh E561 row')
    row=('| E-561 | 共享方向双案例真实尝试 | 完整双图参考/两JVP/全部原合同/3600秒 | '+brief+' | [真实记录](../'+p.NS+'/result_summary_zh.md) | 原始导数非有限质量保证；未完成不准入 | 下一仅CPU四列信息/原停止分析，不重试/新点/训练 |')
    path.write_bytes(raw.replace(b'| E-560 |',(row+nl).encode('utf8')+b'| E-560 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    post=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[v.relative_to(ROOT).as_posix() for v in sorted(p.OUT.rglob('*')) if v.is_file()]+[SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E561_ACTUAL_SHARED_GRADIENT_TWO_CASE_ATTEMPT_DELIVERED',bindings=[bind(x) for x in files],
        actual_execution_complete=complete,new_JVPs_completed=out['new_JVPs_completed'],new_unique_parameter_directions=out['new_unique_parameter_directions'],
        full_shared_reference_completed='REFERENCE_CPU' in out['completed_phases'],original_process_exit_facts=exits,all_attempted_resources_closed=True,
        new_parameter_VJPs=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0,training_admitted=False,
        quality='SCOTT173_WAYNE75_UNCHANGED',checkpoint_promoted=False,manuscript_or_default_changed=False,
        next_scope_binding=scope,workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=post))
    print(json.dumps(dict(status='PASS_E561_DELIVERY',actual_execution_complete=complete,new_JVPs_completed=out['new_JVPs_completed'],all_attempted_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
