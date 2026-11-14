# -*- coding: utf-8 -*-
"""Publish CPU-only native pose preflight; preserve parameter/GPU evidence gaps."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import preflight_e335_left_arm_seam_pose_v1 as p

def main():
    plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');proposal=p.load('prospective_single_parameter_case_v1.json')
    p.c.require(o['status']=='PASS_CPU_POSE_PREFLIGHT_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU completion and original process handle closed')
    p.c.require(a['passed_output_checks']==4 and a['passed_scalar_checks']==6 and a['all11520_cotangent_max_error']==0 and not a['CUDA_initialized'] and a['new_parameter_VJPs']==0,'All real output/scalar checks passed with no parameter or CUDA execution')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('proposal_binding','cotangent_binding','cached_numeric_binding'):p.c.require(p.c.snapshot(a[key]['path'])['binding']==a[key],'Saved cotangent and prospective numeric inputs unchanged')
    p.c.require(proposal['proposed_total_seconds']==600 and proposal['proposed_field_cap']==2400 and proposal['maximum_new_parameter_VJPs']==1 and proposal['maximum_new_parameter_points']==0 and not proposal['GPU_started'] and proposal['GPU_executor_preflight_not_yet_completed'],'Only a prospective one-metric10min case; runtime preflight remains pending')
    prior=p.read('logs/e329_real_output_cotangents_20261018/CPU_plan_v1.json')
    for key in ('anchor_raw','candidate_raw','bank','native_metrics'):p.c.require(plan['inputs'][key]['binding']==prior['inputs'][key]['binding'],'Exact original output and metric input lineage')
    summary=dict(a,status='PASS_NATIVE_POSE_CPU_PREFLIGHT_PARAMETER_PULLBACK_PENDING',review_binding=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],outcome_binding=p.c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],original_CPU_handle_closed=True,parent_seconds=o['whole_seconds'],GPU_executor_preflight_completed=False,
        next_step='Prepare the complete-reference one-metric GPU collector and CPU all-coordinate reviewer, bind these saved cotangent/numeric inputs, pass startup checks, then execute only this native left-arm seam-pose parameter VJP under a shared600sec/2400-field cap. No new parameter point, solve, training or automatic further metric.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];fraction=a['output_residual_squared_fraction_outside_known44']
    notice=f'> **2026-10-18 E335左臂接缝姿态CPU预检通过**：原真实评估函数重新求导，11520输出坐标与已核验缓存逐一相等；4/4独立SciPy输出差分、6/6既有真实输出指标值对照及两步长参数微扰一致性通过（导数{a["cached_parameter_derivatives"]["h"]:.10f}/{a["cached_parameter_derivatives"]["half_h"]:.10f}）。仅30/40/50帧的LShoulder/LArm/LArm1/LHand，36坐标支持；新输出梯度在已知44输出空间外的平方范数占比{fraction:.2%}，输出秩45不代表参数秩45。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭，未初始化CUDA、未运行模型或参数VJP；既有51参数条件/余122项状态保持。仅保存单项10分钟/2400场后续草案，完整GPU执行器启动前检查尚未完成；无新点、求解、训练或论文修改，质量STOP保持。见[CPU预检与真实回传缺口]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.c.require('E335左臂接缝姿态CPU预检通过' not in text,'Unique operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 单项CPU重算真实左臂接缝姿态输出梯度，完成4输出差分/6指标值与已有参数微扰一致性检查、44输出方向跨度检查；保存后续单项草案，无GPU或参数回传。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.c.require(not any(x.startswith('| E-335 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'));lines.insert(i+1,f'| E-335 | 左臂接缝姿态单项CPU预检 | 原真实指标/同一锚点和四个已执行参数微扰；无模型运行 | 全11520输出梯度零差，4输出差分/6指标值对照通过；输出空间外平方范数{fraction:.2%} | [CPU预检及参数缺口](../{target}) | 原关节/帧支持与两步长核对通过，CPU原句柄关闭 | 尚无新参数VJP、参数秩或真实成本结果；无GPU、训练或论文修改 |');f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_CPU_NATIVE_POSE_PREFLIGHT_WITH_PARAMETER_AND_QUALITY_GATES_HELD',summary_binding=binding,operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_CPU_handle_closed=True,new_GPU_calls=0,new_parameter_VJPs=0,new_model_calls=0,new_parameter_points=0,new_updates=0,paper_files_edited=False));print(json.dumps(dict(status=summary['status'],binding=final,output_residual_fraction=fraction)),flush=True)

if __name__=='__main__':main()
