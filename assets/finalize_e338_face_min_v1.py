# -*- coding: utf-8 -*-
"""Publish local min derivative validity and the explicit finite range obligations."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import preflight_e338_face_min_v1 as p

def main():
    plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');floors=p.load('exact_face_min_floor_obligations_v1.json');branch=p.load('active_min_branch_review_v1.json')
    p.c.require(o['status']=='PASS_CPU_FACE_MIN_PREFLIGHT_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU preflight completed and original handle closed')
    p.c.require(a['passed_output_checks']==8 and a['passed_scalar_checks']==12 and a['all11520_primary_cotangent_max_error']==a['all11520_alias_cotangent_max_error']==0 and not a['CUDA_initialized'] and a['new_parameter_VJPs']==0,'Every original metric/alias output check passed without parameter or CUDA execution')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('cotangent_binding','floor_manifest_binding','branch_review_binding','cached_numeric_binding'):p.c.require(p.c.snapshot(a[key]['path'])['binding']==a[key],'Completed branch/floor/covector artifacts unchanged')
    p.c.require(len(floors['all_lower_floor_records'])==1440 and len(floors['currently_violating_cells'])==3 and not floors['current_minimum_only_output_illustration']['passes_original_gate'] and branch['exact_local_alias'],'Original range gate and finite min-switch issue retained')
    original_plan=p.read('logs/e329_real_output_cotangents_20261018/CPU_plan_v1.json')
    for key in ('anchor_raw','candidate_raw','bank','native_metrics'):p.c.require(plan['inputs'][key]['binding']==original_plan['inputs'][key]['binding'],'Same already executed outputs and native metric inputs')
    preparation=p.save('next_three_floor_parameter_preparation_v1.json',dict(status='CPU_PREPARATION_REQUIREMENTS_ONLY_NO_GPU_AUTHORIZATION',physical_floor_metric=p.METRIC,critical_cells=floors['currently_violating_cells'],critical_output_covector_binding=a['cotangent_binding'],critical_array_key='critical_floor_normals',full_floor_obligations_binding=a['floor_manifest_binding'],current_min_error_is_negative_first_cell_normal=True,whole_face_min_alias_at_this_anchor=p.ALIAS,
        must_check='Reproduce each of the three physical coefficient scalars and its actual CPU output derivative; verify saved true parameter-point derivatives; freeze one complete-reference acquisition plan with explicit field/map/time limits and original resource stop before any GPU execution.',
        preserve_all1440_lower_floors=True,preserve_existential_min_upper_guard=True,do_not_claim_three_VJPs_are_necessary_or_sufficient_for_finite_range_quality=True,known_original_parameter_conditions=52,remaining_original_parameter_conditions=121,GPU_started=False,new_parameter_points=0,new_updates=0))
    summary=dict(a,status='PASS_LOCAL_FACE_MIN_DERIVATIVES_WITH_FINITE_FLOOR_REPAIR_PENDING',review_binding=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],outcome_binding=p.c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],next_CPU_preparation_binding=preparation,original_CPU_handle_closed=True,parent_seconds=o['whole_seconds'],whole_face_min_and_other_face_min_are_only_local_gradient_aliases=True,finite_range_repair_certified=False,
        next_step='CPU-only preflight and prepare a bounded real-parameter acquisition protocol for the three currently violated physical floor coordinates. Reuse the current-min derivative sign relation, preserve the original full floor/upper guards, and freeze resource limits before any GPU task. Do not automatically run GPU, materialize a correction or train.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E338非口颌面部最小值CPU预检完成**：真实物理公式重算两个原始范围指标，双方11520输出梯度与缓存/闭式导数逐一相等；8/8输出差分、12/12指标对照、28分支观察和两步长参数微扰一致性通过。全部既有输出的最小值/误差符号稳定在27帧eyeLookDownRight，但原门下有3个坐标违规（另为5/1帧eyeBlinkRight）。完整1440下界及存在性上界已保存；仅抬升当前最低坐标的纯输出代数例仍失败，不能把一个最小值梯度当成有限范围修复证据。3个违规坐标输出方向独立，尚无对应参数梯度/秩或批次成本。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭；未初始化CUDA、模型/参数VJP/新点/求解/训练0，原52条件/余121项及论文保持，质量STOP保持。见[分支、3处违规与完整原门]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.c.require('E338非口颌面部最小值CPU预检完成' not in text,'Unique operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 复核面部最小值及局部别名的真实输出梯度、8差分/12指标/28分支观察，登记3处违规与全部1440下界/上界原门；无GPU、参数回传、新点、求解或训练。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.c.require(not any(x.startswith('| E-338 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'));lines.insert(i+1,f'| E-338 | 面部最小值分支与完整范围门CPU预检 | 原物理公式/真实已保存输出；无模型运行 | 两个原指标输出梯度零差，8差分/12指标/28分支检查通过；3处下界违规 | [CPU分支及1440原下界](../{target}) | 最小值局部别名与3坐标闭式方向通过，CPU原句柄关闭 | 单一最低点修复不能证明完整范围合格；尚无参数回传或批次成本，无GPU/训练/论文修改 |');f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_CPU_LOCAL_MIN_BRANCH_WITH_FULL_RANGE_GUARDS_PRESERVED',summary_binding=binding,next_CPU_preparation_binding=preparation,operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_CPU_handle_closed=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,finite_range_quality_certified=False));print(json.dumps(dict(status=summary['status'],binding=final,violating_floor_cells=3)),flush=True)

if __name__=='__main__':main()
