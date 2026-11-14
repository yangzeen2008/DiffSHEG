# -*- coding: utf-8 -*-
"""Publish the bounded CPU certificate extension and preserved quality boundary."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import check_e331_jerk_constraint_extension_v1 as p

def main():
    plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');ind=p.load('independent_certificate_review_v1.json')
    p.c.require(o['status']=='PASS_CPU_50_CONSTRAINT_ANALYSIS_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Original CPU case complete and handle closed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('certificate_binding','independent_review_binding'):p.c.require(p.c.snapshot(a[key]['path'])['binding']==a[key],'Published certificate bytes')
    prior=p.read('logs/e325_full42_bounded_correction_20261018/author_review_v1.json');finite=p.read(plan['inputs']['old_point_review']['binding']['path']);new=p.read(plan['inputs']['new_review']['binding']['path'])
    p.c.require(prior['solution_binding']==plan['inputs']['old_solution']['binding'] and finite['consumed_candidate_binding']==prior['candidate_binding'] and prior['anchor_hash']==new['anchor_hash'] and prior['B1_hash']==new['B1_hash'],'Old saved candidate, coefficients and current gradient use the same real anchor/B1')
    lineage=p.save('previous_candidate_lineage_check_v1.json',dict(status='PASS_EXISTING_COEFFICIENT_TO_FINITE_CANDIDATE_LINEAGE',materialized_candidate_review_binding=p.c.snapshot('logs/e325_full42_bounded_correction_20261018/author_review_v1.json')['binding'],finite_review_binding=plan['inputs']['old_point_review']['binding'],coefficient_binding=prior['solution_binding'],consumed_candidate_binding=finite['consumed_candidate_binding'],same_anchor_and_B1=True,new_model_runs=0))
    summary=dict(a,status='PASS_50_LINEAR_CONDITIONS_CERTIFIED_BY_EXISTING_MINIMUM_NORM_WITNESS',review_binding=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],outcome_binding=p.c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],previous_candidate_lineage_binding=lineage,parent_seconds=o['whole_seconds'],original_CPU_handle_closed=True,
        independent_raw_unit_certificate=ind,next_step='Prioritize the remaining123 original constraints using existing cached endpoints and output-cotangent dependencies. Do not materialize or execute this partial witness until the intended finite-validation scope is fixed; no automatic GPU batches or training.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];comp=a['previous_candidate_jerk']
    notice=f'> **2026-10-18 E331口颌接缝jerk与活动要求CPU联合分析完成**：原49项最小范数见证无需新求解，即满足新增jerk线性条件，共50项；归一化与原物理单位KKT独立复核通过。修正范数{a["reused_witness_minimum_norm"]:.8f}<原上限{a["original_correction_norm_bound"]:.8f}；jerk预测{a["jerk_linear_prediction"]:.2f}<原上限{a["original_jerk_cap"]:.2f}，余量{a["jerk_linear_slack"]:.2f}。新梯度预测旧候选jerk{comp["linear_prediction"]:.2f}，已有真实值{comp["saved_actual_value"]:.2f}，均超过原上限；其差{comp["actual_minus_linear"]:.2f}不作为新点误差界。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭；123项仍未核验，质量STOP保持。无新求解、完整参数文件、GPU、参数点、训练或论文修改。见[50项证书与真实旧点对照]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.c.require('E331口颌接缝jerk与活动要求CPU联合分析完成' not in text,'Unique operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 以真实43项梯度核验50项局部条件，复用原49项最小范数证书并独立复核，解释旧候选jerk退化；无新求解、参数点、GPU、训练或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.c.require(not any(x.startswith('| E-331 |') for x in lines),'Unique experiment');i=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(i+1,f'| E-331 | 真实jerk约束与49活动条件联合复核 | CPU复用43参数Gram及原最优性证书，不重新求解 | 50线性条件兼容；同一最小范数{a["reused_witness_minimum_norm"]:.8f}，jerk线性余量{a["jerk_linear_slack"]:.2f}；旧候选线性/真实均失败 | [50项证书与旧点对照](../{target}) | 独立原单位KKT及原半径重算通过，原CPU句柄关闭 | 其余123条件与新见证真实质量未核验；无GPU、新点、求解、训练或论文修改 |')
    f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_CPU_50_CONSTRAINT_CERTIFICATE_AND_PRESERVATION',summary_binding=binding,operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_CPU_handle_closed=True,full173_admitted=False,finite_quality_certified=False,new_QP_solves=0,new_full_parameter_files=0,new_GPU_calls=0,new_updates=0,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=final,known_conditions=50,unverified_conditions=123,jerk_margin=a['jerk_linear_slack'])),flush=True)

if __name__=='__main__':main()
