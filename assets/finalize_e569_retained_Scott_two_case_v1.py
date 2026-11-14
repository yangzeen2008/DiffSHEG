"""Preserve the one actual retained-map attempt, including any original stop."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import retained_Scott_runtime_e568_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/finalize_e569_retained_Scott_two_case_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
bind=lambda path:p.c.snapshot(path)['binding']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/execution_plan_v1.json');out=p.read(p.NS+'/actual_outcome_v1.json')
    p.c.require(not (p.OUT/'post_delivery_check_v1.json').exists(),'Single original E569 delivery')
    for b in plan['parent_integrity_bindings']:p.binding_check(b)
    for row in plan['sources']+plan['protected']:p.c.verify(row)
    token=p.read(p.NS+'/run_consumed_v1.json');p.binding_check(token['execution_plan_binding']);p.binding_check(token['resource_inventory_binding'])
    p.c.require(token['owner_deadline_ns']-token['owner_start_ns']==3600*10**9,'Original shared3600-second owner')
    phases=[];exits=[]
    for phase in p.ORDER:
        path=p.NS+'/'+phase+'_owned_phase_outcome_v1.json'
        if not (ROOT/path).exists():continue
        row=p.read(path);p.c.require(row['resources_closed'] and p.closed(row['owned_cleanup']),'Every attempted original process/Job/handle closed')
        proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        phases.append(dict(phase=phase,seconds=row['phase_seconds'],peak_RSS_bytes=row['peak_RSS_bytes'],errors=row['errors']))
    p.c.require(phases,'Original actual attempt has owned phase records')
    complete=out['status']=='COMPLETE_TWO_CASE_CURRENT_GRADIENT_RESPONSE' and not out['errors'];summary=reference=None;scientific=[]
    if complete:
        p.c.require(out['completed_phases']==p.ORDER and out['new_JVPs_completed']==2 and out['new_unique_parameter_directions']==1 and out['owner_seconds']<3600
            and out['new_parameter_VJPs']==out['new_unique_parameter_points']==out['new_coefficients']==out['optimizer_updates']==0,'Only one rounded direction and two same-point JVPs')
        p.binding_check(out['independent_binding']);scientific.append(out['independent_binding']);reference=p.require_reference_closed()
        p.c.require(reference['bytes_read']==2496675584 and reference['coordinates']==156042224 and reference['full_raw_SHA_and_named_verified']
            and reference['case_adjoints'][0]+reference['case_arithmetic_allowances'][0]<0 and reference['direction_source_bindings']==[plan['source_gradient_rows'][0]['binding']],'Full two-map reference, actual Scott-only direction and negative own pairing')
        prior=p.read(plan['prior_shared_review_binding']['path'])
        for i,key in enumerate(('Scott_norm2','Wayne_norm2')):
            p.c.require(abs(F(reference['source_squared_norms'][i])-F(prior['products'][key]))<=F(reference['source_norm_arithmetic_allowances'][i])+F(prior['arithmetic_allowances'][key]),'Both original full norms reconcile')
        p.c.require(abs(F(reference['source_cross'])-F(prior['products']['cross']))<=F(reference['source_cross_arithmetic_allowance'])+F(prior['arithmetic_allowances']['cross']),'Original full cross reconciles')
        design=p.read(p.read(plan['current_gradient_contract_binding']['path'])['design_binding']['path'])
        old_registry=p.read(design['original_four_column_registry_binding']['path']);proof=p.read(design['original_exact_four_column_proof_binding']['path'])
        p.binding_check(design['original_four_column_registry_binding']);p.binding_check(design['original_exact_four_column_proof_binding'])
        p.c.require(proof['column_residuals_exact']==['0']*4 and F(proof['weighted_constant_exact'])<0,'Original four-column exact obstruction unchanged')
        responses=[];registry=[];cases=[];old_adjoints=[];mixed_rows=[]
        for index,label in enumerate(('Scott','Wayne')):
            gpu=p.require_phase_closed(label+'_GPU');p.binding_check(gpu['direction_binding']);direction=p.read(gpu['direction_binding']['path'])
            p.c.require(direction['rounded_direction_named_digest']==reference['rounded_direction_named_digest']
                and direction['source_gradient_bindings']==reference['direction_source_bindings'] and not direction['paired_Wayne_map_read']
                and gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521'] and gpu['temporary_point_unchanged'],'Both actual GPU tangents are identical Scott-only vectors at E521')
            cpu=p.read(p.NS+'/'+label+'_CPU/CPU_review_v1.json');p.binding_check(cpu['details_binding']);r=p.read(cpu['details_binding']['path'])
            scientific.append(cpu['details_binding']);responses.append(r);old=r['current_native4_adjoint'];mixed=r['current_mixed5_response']
            p.c.require(old['status']=='PASS_CURRENT_CASE_NATIVE4_AND_STABLE_PARAMETER_ADJOINT' and old['case_index']==index
                and old['stable_case_parameter_reference']==reference['case_adjoints'][index] and len(old['native4_rows'])==2,'Old native4 own original parameter adjoints')
            p.c.require(mixed['status']=='PASS_CASE_MIXED5_OUTPUT_RESPONSE_NOT_PARAMETER_ADJOINT' and mixed['case_index']==index
                and len(mixed['primitive_rows'])==(2,3)[index] and not mixed['new_mixed_parameter_reference_exists'],'New mixed5 response separately measured, no new parameter reference')
            old_adjoints.append(old);mixed_rows.append(mixed)
            failed=Counter('improves' if x['plus_derivative']<0 else 'worsens' if x['plus_derivative']>0 else 'zero' for x in r['native_rows'] if not x['passed'])
            sides=Counter('improves_slack' if x['plus_slack_derivative']>0 else 'worsens_slack' if x['plus_slack_derivative']<0 else 'zero' for x in r['physical_sides'] if x['failed'])
            cases.append(dict(case_id=r['case_id'],actual_case_decision=r['actual_case_decision'],failed_native_raw_sign_counts=dict(failed),failed_physical_raw_sign_counts=dict(sides),
                passed_native_eroded_count=sum(x['passed'] and x['plus_derivative']>0 for x in r['native_rows']),raw_signs_are_not_true_derivative_certificates=True))
            original=old_registry['cases'][index];p.c.require(original['case_id']==r['case_id'] and len(original['columns'])==4,'Original own four-column registry')
            for column in original['columns']:
                p.binding_check(column['response_binding']);oldresponse=p.read(column['response_binding']['path'])
                p.c.require(oldresponse['case_id']==r['case_id'] and oldresponse['actual_case_decision']==r['actual_case_decision'],'Same original point decisions and all four original columns')
            registry.append(dict(case_id=r['case_id'],columns=original['columns']+[dict(column=plan['current_direction_role'],response_binding=cpu['details_binding'],rounded_direction_named_digest=direction['rounded_direction_named_digest'])]))
        old_combined=p.read(p.NS+'/two_case_native4_combined_adjoint_v1.json');total=sum((F(x['actual_q_dot_JVP_exact']) for x in old_adjoints),F(0))
        p.c.require(F(old_combined['actual_output_product_exact'])==total and abs(total-F(reference['self_adjoint']))<=F(old_combined['numeric_limit']),'Old combined actual output/reference consistency')
        from assets.retained_Scott_reference_e568_v1 import combine_mixed5
        mixed=combine_mixed5(mixed_rows,p.c.require);p.c.require(mixed==p.read(p.NS+'/two_case_mixed5_information_response_v1.json'),'Recompute new target composite independently from admitted case responses')
        independent=p.read(p.NS+'/independent_two_case_mixed5_original_array_readback_v1.json')
        p.c.require(independent['no_Torch_or_AD'] and len(independent['cases'])==2 and all(r['independent_full_raw_readback'] for r in independent['cases']),'Fresh original-array mixed5 independent readback completed')
        projection=F(0);rounded=F(0);support=[]
        for original,weight in zip(proof['support_rows'],proof['proof_weights_exact']):
            r=responses[original['case_index']]
            if original['kind']=='native':
                row=next(x for x in r['native_rows'] if x['metric']==original['metric']);slack=-F(row['plus_derivative']);key=original['metric']
            else:
                row=r['physical_sides'][original['original_side_index']];slack=F(row['plus_slack_derivative']);key=original['primitive_key']
            projection+=F(weight)*slack;rounded+=F(float(F(weight)))*slack
            support.append(dict(case_index=original['case_index'],kind=original['kind'],key=key,row_id=original['row_id'],actual_slack_plus_exact=str(slack),old_exact_positive_weight=weight))
        p.c.require(projection==F(mixed['exact_proof_projection']) and rounded==F(mixed['rounded_proof_projection']),'Original five-row exact and rounded new-column projections')
        summary=dict(status='COMPLETE_RETAINED_SCOTT_TWO_CASE_RESPONSE_NO_FINITE_STEP',cases=cases,old_native4_case_adjoints=old_adjoints,old_native4_combined_adjoint=old_combined,
            mixed5_cases=mixed_rows,mixed5_combined=mixed,original_five_support_responses=support,original_four_column_proof_binding=design['original_exact_four_column_proof_binding'],
            nonzero_projection_is_not_joint_feasibility=True,quality='SCOTT173_WAYNE75_UNCHANGED',finite_quality_improvement_unknown=True,
            reuse_branch_has_resolved_target_response=mixed['output_response_exceeds_original_agreement_scale'] and mixed['exact_projection_exceeds_original_agreement_scale'],
            no_automatic_next_candidate_or_VJP_batch=True,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,training_admitted=False)
        scientific.append(p.save('actual_retained_Scott_response_information_v1.json',summary))
        scientific.append(p.save('saved_five_column_two_case_response_registry_v1.json',dict(status='COMPLETE_SAME_E521_TWO_CASE_FIVE_COLUMN_REGISTRY',cases=registry,
            fixed_point_state_hash=plan['expected_point_state_hashes']['fixed_E521'],original_registry_binding=design['original_four_column_registry_binding'],
            full_retained_reference_binding=bind(p.NS+'/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json'),old_columns_unchanged=True,joint_feasibility='NOT_SOLVED')))
        scientific += [bind(p.NS+'/two_case_mixed5_information_response_v1.json'),bind(p.NS+'/independent_two_case_mixed5_original_array_readback_v1.json')]
    next_scope=p.save('next_CPU_retained_response_information_or_stop_scope_v1.json',dict(status='CPU_ONLY_SAVED_RETAINED_RESPONSE_INFORMATION_OR_ORIGINAL_STOP',
        input_bindings=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]+scientific,
        scope=('CPU-only assess actual saved five-column same-E521 original full responses, old native4 adjoints and separate mixed5 five-support/combined/exact-versus-rounded proof projections at fixed original agreement scales. If new target response unresolved/no useful response, stop this one reuse branch and assess information/cost anew; no automatic other candidate or new mixed5 VJP. If resolved, design smallest bounded next CPU information check while preserving full native/physical/floor/local/OR constraints. No GPU/AD/retry/new direction/point/coefficient fitting/solver/step/training/new case/automatic batch.' if complete else
            'CPU-only inspect this original stopped E569 attempt and preserve every original reference/capture/stdout/stderr/error/resource record. Identify root cause, no automatic GPU/AD retry, new direction/point/coefficients/solver/training/other case or batch.'),
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0))
    publish(plan,out,phases,exits,complete,summary,reference,next_scope)


def publish(plan,out,phases,exits,complete,summary,reference,next_scope):
    lines=['# E569：保留Scott梯度的双案例真实响应记录','']
    if complete:
        mixed=summary['mixed5_combined'];brief='完整双图参考、两例同向JVP、旧native4伴随/新mixed5响应及全部原保护复核通过'
        lines+=['**'+brief+'。** 原质量Scott173/173、Wayne75/173保持；未执行参数更新或有限点。','',
            '完整CPU参考实际读取2,496,675,584字节，核验552参数/156042224坐标的两图SHA/命名顺序/EOF/原句柄身份。方向只由Scott图负归一化得到，Wayne图仅作CPU伴随参考；两GPU均复现同一实际舍入方向摘要`{}`，方向平方范数{:.17g}。'.format(reference['rounded_direction_named_digest'],reference['rounded_direction_squared_norm']),'',
            '每例原RK4/50四窗口、每网络800次场调用；13原始数组逐字节相符，9切向及20帧生成历史完整。原模型、RNG、B1、选项、对象、版本与临时状态恢复通过。','',
            '| 案例 | 旧native4完整参数参考 | 实测旧q·JVP | 原预算内绝对差 |','|---|---:|---:|---:|']
        for row in summary['old_native4_case_adjoints']:lines.append('| {} | {:.12g} | {:.12g} | {:.12g} |'.format(row['case_id'],row['stable_case_parameter_reference'],row['actual_q_dot_JVP'],row['self_error']))
        lines+=['','## 新mixed5目标的真实响应','',
            '联合实测新q·JVP为 **{:.12g}**，预先固定的一致性尺度为{:.12g}；是否超过该尺度：**{}**。原精确五行证明在新列的投影为{:.12g}，是否超过原证明配对尺度：**{}**。'.format(float(F(mixed['actual_joint_q_dot_JVP_exact'])),mixed['joint_agreement_limit'],mixed['output_response_exceeds_original_agreement_scale'],float(F(mixed['exact_proof_projection'])),mixed['exact_projection_exceeds_original_agreement_scale']),
            '原精确权重投影与Float64舍入权重投影分别保存；新实际q配对对应后者的负号，舍入残差未填零。新mixed5没有新参数梯度参考，旧native4伴随成功不替代这项新目标测量。','',
            '| 案例 | 未通过原生降低/增加/零 | 已通过原生导数趋差数 |','|---|---:|---:|']
        for row in summary['cases']:
            counts=row['failed_native_raw_sign_counts'];lines.append('| {} | {}/{}/{} | {} |'.format(row['case_id'],counts.get('improves',0),counts.get('worsens',0),counts.get('zero',0),row['passed_native_eroded_count']))
        lines+=['','所有原173指标/42别名、5985物理/11970侧界、1440下限、Scott原局部上界及每例7OR/13680备选均复核。旧四列未改写，同点第五响应列保存。上述符号和一致性尺度不是真实网络导数误差证书；单个非零旧证明投影也不等于完整合同可行或有限质量提升。',
            '下一仅CPU分析已有响应；若这个唯一复用候选的新目标响应不明确，则停止该分支重新评估成本，不自动轮换图或追加回传。','',
            '[真实响应信息](actual_retained_Scott_response_information_v1.json) · [五列目录](saved_five_column_two_case_response_registry_v1.json) · [独立原数组读回](independent_two_case_mixed5_original_array_readback_v1.json)','']
    else:
        brief='原始尝试停止，部分响应不准入，不自动重试'
        lines+=['**'+brief+'。**','',
            '已完成阶段：{}。原始错误：`{}`。'.format(', '.join(out['completed_phases']),json.dumps(out['errors'],ensure_ascii=False)),'']
        for row in phases:
            if row['errors']:
                stderr=p.OUT/(row['phase']+'_stderr.txt')
                if stderr.exists():lines+=['原阶段stderr尾部：','```text',stderr.read_text('utf8')[-3000:],'```','']
    lines+=['## 资源与边界','',
        '共享owner实际{:.3f}秒（约{:.2f}分钟），上限3600秒。所有已尝试原进程/Job/物理句柄均已回收并独立确认退出。'.format(out['owner_seconds'],out['owner_seconds']/60),'',
        '| 阶段 | 秒 | 峰值RSS MiB | 错误数 |','|---|---:|---:|---:|']
    for row in phases:lines.append('| {} | {:.3f} | {:.1f} | {} |'.format(row['phase'],row['seconds'],row['peak_RSS_bytes']/(1<<20),len(row['errors'])))
    lines+=['','本次无新参数VJP、系数拟合、求解、有限参数点、优化器更新、训练或默认推理修改。质量仍Scott173/173、Wayne75/173。','',
        '[原始结果](actual_outcome_v1.json) · [固定计划](execution_plan_v1.json) · [下一CPU范围](next_CPU_retained_response_information_or_stop_scope_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E569保留Scott方向真实尝试已归档**：'+brief+'；全部已尝试原资源闭。零更新、质量173/75保持；下一仅CPU已有响应信息或原停止分析，不自动GPU/回传/新点/训练。见[真实记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E569保留Scott方向真实尝试已归档' not in raw.decode('utf8'),'Fresh E569 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';p.c.require(b'| E-569 |' not in raw and raw.count(b'| E-568 |')==1,'Fresh E569 ledger')
    row=('| E-569 | 保留Scott方向双案例真实尝试 | 完整双图参考/2JVP/旧native4与新mixed5分离/全保护 | '+brief+' | [真实记录](../'+p.NS+'/result_summary_zh.md) | 原导数非有限质量保证；未完成不准入 | 下一仅CPU已有信息或原停止分析，不自动重试/批次 |')
    path.write_bytes(raw.replace(b'| E-568 |',(row+nl).encode('utf8')+b'| E-568 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[SOURCE]);p.c.require('broken links     : 0' in update['stdout'],'Workbench no broken links')
    post=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[x.relative_to(ROOT).as_posix() for x in sorted(p.OUT.rglob('*')) if x.is_file()]+[SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E569_RETAINED_SCOTT_ACTUAL_ATTEMPT_DELIVERED',bindings=[bind(x) for x in files],actual_execution_complete=complete,
        new_JVPs_completed=out['new_JVPs_completed'],new_unique_parameter_directions=out['new_unique_parameter_directions'],full_reference_completed='REFERENCE_CPU' in out['completed_phases'],
        original_process_exit_facts=exits,all_attempted_resources_closed=True,new_parameter_VJPs=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0,
        quality='SCOTT173_WAYNE75_UNCHANGED',checkpoint_promoted=False,training_admitted=False,manuscript_or_default_changed=False,next_scope_binding=next_scope,
        workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=post))
    print(json.dumps(dict(status='PASS_E569_DELIVERY',actual_execution_complete=complete,new_JVPs_completed=out['new_JVPs_completed'],all_attempted_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
