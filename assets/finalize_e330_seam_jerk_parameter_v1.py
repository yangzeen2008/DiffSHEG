# -*- coding: utf-8 -*-
"""Publish the one completed real parameter VJP without expanding execution."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e330_seam_jerk_parameter_v1 as p


def main():
    a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');c=p.load('coordinator_result_v1.json');protocol=p.load('protocol_v1.json')
    p.require(c['status']=='PASS_SINGLE_JERK_PARAMETER_GPU_AND_CPU_IN_ORIGINAL_BUDGET' and not c['errors'] and c['total_seconds']<600,'Actual GPU/CPU case completed within original10min')
    p.require(a['status']=='PASS_ONE_REAL_JERK_PARAMETER_VJP_NUMERICS_COST_AND_42_SPAN' and a['passed_checks']==3 and a['all44_full_input_SHAs_verified'],'Complete new map and original42 verified')
    p.require(o['owned_cleanup']['job_empty'] and o['owned_cleanup']['job_close']['closed'] and a['original_source_state_and_objects_restored'],'Original GPU Job closed and model restored')
    p.require({x['stage'] for x in c['coordinator_owned_handle_closures']}=={'GPU_parent','CPU'} and all(x['result']['physical_handle_closed'] and x['result']['primary_failure'] is None for x in c['coordinator_owned_handle_closures']),'Original GPU parent and CPU handles closed')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    p.require(p.snapshot(a['gradient_map']['binding']['path'])['binding']==a['gradient_map']['binding'],'Complete published map unchanged')
    old_path='logs/e323_sixth_basis_batch_20261018/complete42_parameter_basis_manifest_v1.json';old=json.loads((ROOT/old_path).read_bytes())
    p.require(old['named_layout']==a['named_layout'] and old['anchor_hash']==a['anchor_hash'],'Same complete original basis and anchor')
    manifest=p.save('augmented43_parameter_information_manifest_v1.json',dict(status='VERIFIED_OLD42_PLUS_ONE_REAL_JERK_GRADIENT',old42_manifest_binding=p.snapshot(old_path)['binding'],additional_metric=a['metric'],additional_map=a['gradient_map'],anchor_hash=a['anchor_hash'],B1_hash=a['B1_hash'],named_layout=a['named_layout'],old42_cross_products=a['old42_parameter_cross_products'],new_gradient_squared_norm=a['parameter_squared_norm'],outside_old42_squared_norm_fraction=a['outside_old42_squared_norm_fraction'],augmented43_rank_sensitivity=a['augmented43_rank_sensitivity'],remaining_unmeasured_selected_output_directions=74,complete173_parameter_constraints_available=False,finite_quality_certified=False,training_authorized=False))
    summary=dict(status='PASS_ONE_REAL_SEAM_JERK_PARAMETER_VJP_AND_CPU_REVIEW',metric=a['metric'],review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],parameter_information_manifest_binding=manifest,
        real_complete_parameter_coordinates=a['complete_parameter_coordinates'],named_parameter_tensors=len(a['named_layout']),gradient_map_binding=a['gradient_map']['binding'],passed_numeric_checks=a['passed_checks'],total_numeric_checks=a['total_checks'],parameter_directional_product=a['parameter_directional_product'],
        outside_old42_squared_norm_fraction=a['outside_old42_squared_norm_fraction'],augmented43_rank_sensitivity=a['augmented43_rank_sensitivity'],new_independent_parameter_direction_verified=a['new_independent_parameter_direction_verified'],
        actual_stage_costs=a['actual_stage_costs'],GPU_parent_seconds=a['GPU_parent_seconds'],CPU_seconds=a['CPU_seconds'],whole_case_seconds=c['total_seconds'],GPU_peak_allocated_bytes=a['GPU_peak_allocated_bytes'],CPU_peak_RSS_bytes=a['CPU_peak_RSS_bytes'],fully_read_input_bytes=a['fully_read_input_bytes'],
        original_GPU_job_closed=True,original_process_handles_closed=True,original_model_state_and_objects_restored=True,actual_new_parameter_VJPs=1,actual_field_calls_per_network=2400,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,
        remaining_unmeasured_selected_output_directions=74,other_direction_or_batch_costs_not_measured=True,next_step='Use the verified43-row information for a bounded CPU assessment of the mouth/jaw seam-jerk constraint with the original activity requirements. Full173 parameter coverage and finite quality remain unverified; no automatic GPU batches or training.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];fraction=a['outside_old42_squared_norm_fraction'];rank='/'.join(str(x) for x in a['augmented43_rank_sensitivity'].values())
    notice=f'> **2026-10-18 E330单项口颌接缝jerk真实参数回传完成**：一个完整156042224坐标/552张量梯度已导出，3/3已有真实参数微扰数值检查通过；新梯度在原42张成空间之外的平方范数占比{fraction:.2%}，增广43行秩敏感性{rank}。实际2400次场求值、总{c["total_seconds"]:.2f}秒（CPU{a["CPU_seconds"]:.2f}秒），44份完整输入SHA通过；原模型状态/对象恢复，GPU Job与原GPU父进程/CPU句柄关闭。仅这一项实测，另74个所选输出方向的参数信息及完整173条件仍未核验；无新参数点、求解、训练或论文修改，质量STOP保持。见[真实梯度与成本](logs/e330_seam_jerk_parameter_20261018/execution_summary_20261018_v1.json)。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.require('E330单项口颌接缝jerk真实参数回传完成' not in text,'Unique operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 完成一项真实口颌接缝jerk参数VJP、完整坐标数值与旧42空间复核，记录实际成本及资源关闭；未追加GPU批次、求解、训练或论文修改。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.require(not any(x.startswith('| E-330 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'))
    lines.insert(i+1,f'| E-330 | 单项口颌接缝jerk真实参数VJP及原42空间复核 | 原始完整参考图/theta1/B1，固定E329输出梯度；一次回传 | 3/3真实参数差分检查；空间外平方范数{fraction:.2%}，43行秩敏感性{rank}；总{c["total_seconds"]:.2f}秒 | [真实梯度、成本和关闭凭证](../{target}) | 全156042224坐标及44份SHA通过，GPU Job和原进程句柄关闭 | 其余74方向/完整173参数条件未验收；无新点、求解、训练或论文修改 |')
    f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in protocol['protected']:p.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_ONE_REAL_PARAMETER_VJP_WITH_RESOURCES_CLOSED_AND_QUALITY_STOP',summary_binding=binding,parameter_information_manifest_binding=manifest,operational_bindings=[p.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in protocol['protected']],original_GPU_resources_closed=True,original_process_handles_closed=True,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=final,outside_fraction=fraction,seconds=c['total_seconds'])),flush=True)


if __name__=='__main__':main()
