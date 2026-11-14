# -*- coding: utf-8 -*-
"""Publish the pending-constraint inventory and one prospective bounded next case."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import plan_e332_remaining_constraint_priority_v1 as p

def main():
    plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');inventory=p.load('remaining123_priority_inventory_v1.json');basis=p.load('prospective_first_priority_output_basis_v1.json')
    p.c.require(o['status']=='PASS_CPU_PRIORITY_ANALYSIS_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU completion with original handle closed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('inventory_binding','prospective_basis_binding','recovery_binding','independent_review_binding'):p.c.require(p.c.snapshot(a[key]['path'])['binding']==a[key],'All completed priority artifacts unchanged')
    selected=set(basis['selected_metric_order']);execution_order=[r for r in inventory['records'] if r['tier']=='candidate_failure' and r['metric'] in selected]
    p.c.require(len(execution_order)==19,'Actual selected first-tier metric order')
    first=execution_order[0];manifest=p.read(plan['inputs']['output_manifest']['binding']['path']);expression=next(r for r in manifest['constraints'] if r['metric']==first['metric']);coefficient_row=next(i for i,r in enumerate(manifest['constraints']) if r['metric']==first['metric'])
    proposal=p.save('recommended_next_single_case_v1.json',dict(status='PROSPECTIVE_SINGLE_METRIC_PREPARATION_NO_GPU_STARTED',metric=first['metric'],priority_record=first,representation=expression['representation'],constraint_expression=expression,coefficient_bank_binding=manifest['coefficient_binding'],coefficient_row_index=coefficient_row,cotangent_bank_binding=manifest['cotangent_bank_binding'],anchor_hash=manifest['anchor_hash'],B1_hash=manifest['B1_hash'],
        recommended_scope='One complete-reference real parameter VJP of this fixed physical energy covector, cached real parameter-point derivative checks if applicable, and all-coordinate old43-span review; no training, new model point, solve or automatic next metric.',proposed_total_seconds=600,proposed_field_cap=2400,maximum_new_parameter_VJPs=1,maximum_new_parameter_points=0,requires_new_case_source_and_CPU_preflight=True,actual_new_GPU_calls=0,GPU_execution_started=False,first_tier_execution_order=[r['metric'] for r in execution_order],
        cost_note='600 seconds is a proposed cap, not a measured cost for this metric or the19-direction set. Parameter-space rank is not inferred from output rank.'))
    summary=dict(a,status='PASS_REMAINING123_CPU_PRIORITY_WITH_FIRST19_OUTPUT_BASIS_DESIGN',review_binding=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],outcome_binding=p.c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],recommended_next_single_case_binding=proposal,next_priority_metric=first['metric'],first_priority_candidate_relative_excess=first['candidate_relative_excess'],original_CPU_handle_closed=True,parent_seconds=o['whole_seconds'],
        next_step='Prepare and preflight one bounded real parameter-pullback case for the first-ranked whole-body10:20 energy covector, then measure exactly that metric with CPU review and resource stop. Do not start the19-metric set automatically.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E332剩余123项CPU优先级与输出依赖分析完成**：旧真实修正点仍失败22项、仅原起点失败42项、两处均通过59项；分层新增输出方向19/27/28，合计74，所有123项仍保留。原50项参数表达不变，独立117维坐标秩与逐坐标恢复通过，最大相对误差{a["max_reconstruction_relative_error"]:.2e}。首批19方向可表达22个已失败条件，但不代表19次必要参数VJP或已测成本；第一优先为全身10:20幅度（旧点相对超标{first["candidate_relative_excess"]:.2%}）。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭；只保存单项后续建议，未启动GPU/回传/新点/求解/训练，论文及质量STOP保持。见[123项分层与首项建议]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.c.require('E332剩余123项CPU优先级与输出依赖分析完成' not in text,'Unique operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 按真实端点为剩余123项分层，核验19/27/28输出方向及全部恢复，保存首批19方向与第一项有界实测建议；无GPU、新求解、参数点、训练或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.c.require(not any(x.startswith('| E-332 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(i+1,f'| E-332 | 剩余123质量条件优先级与分层输出复用 | CPU固定真实锚点/旧修正点，复用原117输出表达 | 三层22/42/59条件，对应新增输出秩19/27/28；最大恢复误差{a["max_reconstruction_relative_error"]:.2e} | [优先级、恢复与首项建议](../{target}) | 独立秩/346端点值对照与逐坐标恢复通过，原CPU句柄关闭 | 不推断必要参数VJP数量或成本；无GPU、回传、新点、求解、训练或论文修改 |')
    f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_CPU_PENDING123_PRIORITY_AND_SCOPE_PRESERVATION',summary_binding=binding,prospective_single_case_binding=proposal,operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_CPU_handle_closed=True,new_GPU_calls=0,new_parameter_VJPs=0,new_QP_solves=0,new_updates=0,paper_files_edited=False,full173_admitted=False))
    print(json.dumps(dict(status=summary['status'],binding=final,first_tier_directions=19,next_metric=first['metric'])),flush=True)

if __name__=='__main__':main()
