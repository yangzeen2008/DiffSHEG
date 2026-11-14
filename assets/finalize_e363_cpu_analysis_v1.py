# -*- coding: utf-8 -*-
"""Deliver right-arm conflicts and unchanged guard obligations."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e363_right_arm_interaction_v1 as p
SOURCE='assets/finalize_e363_cpu_analysis_v1.py'

def main():
    p.c.framework_free();s=p.read(p.NS+'/execution_summary_20261018_v1.json')
    for row in s['input_snapshots']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed CPU analysis source unchanged')
    for key in ('interaction_binding','support_review_binding','coverage_binding','independent_CPU_review_binding','next_CPU_preparation_requirements_binding'):p.c.require(p.c.snapshot(s[key]['path'])['binding']==s[key],'Reviewed metadata exact bindings')
    r=p.read(s['independent_CPU_review_binding']['path']);a=p.read(s['interaction_binding']['path']);support=p.read(s['support_review_binding']['path']);coverage=p.read(s['coverage_binding']['path']);next_=p.read(s['next_CPU_preparation_requirements_binding']['path']);protocol=p.read(p.PRE+'protocol_v1.json')
    p.c.require(r['status']=='PASS_E363_DECIMAL190_ANGLES_380_NATIVE_SLOPES_20_CAP_SCALES' and r['actual_pair_angle_count']==190 and r['native_directional_slope_count']==380 and r['cap_relative_gradient_norm_count']==20 and r['pair_cosine_max_abs_difference']<1e-13 and r['native_slope_max_relative_difference']<1e-12 and r['cap_relative_norm_max_relative_difference']<1e-12,'Independent Decimal60 geometry/native slopes/20 scales passed')
    focus=a['right_arm_against_other17'];mouth=[x for x in focus if x['other_metric'].startswith('component_mse/face_reconstruction/')];other=[x for x in focus if x not in mouth]
    p.c.require(len(focus)==51 and len(mouth)==9 and len(other)==42 and all(x['cosine']>0 and x['other_native_slope_along_negative_unit_right_arm_gradient']<0 for x in mouth) and all(x['cosine']<0 and x['other_native_slope_along_negative_unit_right_arm_gradient']>0 for x in other) and not any(x['finite_step_guarantee'] for x in focus),'Nine mouth alignments and42 motion/amplitude oppositions at fixed anchor; no finite-step result')
    conflict=s['most_negative_measured_pair'];p.c.require(conflict['first']=='component_mse/gesture_pose/seam/left_fingers' and conflict['second']=='component_mse/gesture_pose/interior/right_arm' and conflict['cosine']<0,'Strongest currently measured conflict is preserved')
    p.c.require(support['left_finger_amplitude_derivative_available'] is False and support['lower_jerk_does_not_certify_motion_quality_or_amplitude'] and len(support['checks'])==6 and coverage['actual_metric_derivative_coverage']==20 and coverage['unmeasured_failed']==7 and coverage['unmeasured_passing']==146 and coverage['remaining_prepared_direct_scalar_count']==6,'20 measured derivatives,153 gaps, no inference on unmeasured left amplitude')
    arm_full=next(x for x in support['checks'] if x['metric']=='component_mse/gesture_pose/full/right_arm');jerk_full=next(x for x in support['checks'] if x['metric']=='component_mse/gesture_jerk/full/right_fingers');p.c.require([x['weight'] for x in arm_full['terms']]==[.05,.95] and [x['weight'] for x in jerk_full['terms']]==[3/19,16/19],'Pose and jerk retain their separate original support weights')
    priority=next_['descriptive_priority'];p.c.require(priority['direct_metrics']==['component_mse/gesture_acceleration/seam/right_fingers','component_mse/gesture_acceleration/interior/right_fingers'] and priority['additional_failed']==3 and not next_['new_GPU_authorized'] and not next_['new_parameter_VJP_authorized'],'Next named scope only right-finger acceleration CPU preparation')
    for row in protocol['protected']:p.c.verify(row)
    target=p.NS+'/execution_summary_20261018_v1.json';arm_cos=a['right_arm_support_cosines']
    notice=f'> **2026-10-18 E363右臂姿态与手指CPU交互分析完成**：右臂姿态接缝/内部/整段负单位梯度，对已测左右手指姿态、双手jerk、右手0:10过大幅度误差和全身姿态共42焦点关系均反向（一阶斜率不利），嘴部重建9关系则局部同向。20项最负相关为左手指接缝姿态/右臂内部姿态{conflict["cosine"]:.6f}，不能单独压低右臂损失或宣称已找到全门共同下降方向；原左jerk/右姿态等冲突并未消失。右臂接缝/内部余弦{arm_cos["seam_interior"]:.6f}，整段/内部{arm_cos["full_interior"]:.6f}，整段不替代两项独立门，原.05/.95恢复及其他五恢复（含jerk原权重）通过。按原生链式法则和原门限归一化，17焦点梯度范数比{s["focus_cap_relative_norm_ratio"]:.3f}，未选优化权重。Decimal60独立190夹角/380原生斜率/20尺度与六恢复/173原谓词复核通过，CPU{s["CPU_seconds"]:.3f}秒，无全图重读。当前20导数（19失败/1通过），仍缺7失败/146通过；余6预备标量+2支持恢复仅条件覆盖剩余失败。下一CPU准备优先右手指加速度接缝/内部，家族最大原门超限{priority["max_cap_relative_excess"]*100:.3f}%，非自动采集或最优性证明。无左手幅度导数或有限步保证，本轮无GPU、新回传、组合权重/向量、求解、新点、更新、训练或论文修改，质量仍147/173。见[右臂方向冲突与独立复核]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.c.require('E363右臂姿态与手指CPU交互分析完成' not in text,'Unique E363 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E363右臂姿态与手指/jerk/幅度CPU交互分析；190夹角/380斜率/20尺度独立复核通过，明确42反向关系、六支持和153缺口，无GPU或模型变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.c.require('| E-363 |' not in text,'Unique E363 experiment');i=text.index('| E-362 |');row=f'| E-363 | 右臂姿态与手指/jerk/幅度CPU交互 | 14直接+6恢复；190夹角/380斜率/20尺度独立复核 | 42运动/幅度关系局部反向，9嘴部同向；最负-0.361；右臂接缝内部0.956 | [方向冲突与原门复核](../{target}) | 当前20导数，153项仍缺；下一CPU准备右手指加速度两支持（超限2.877%） | 无GPU/权重/新点/求解/更新/训练/论文修改，质量147/173 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.c.require(result.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.c.require('27 open / 344 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU analysis task recorded, no broken links');p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only known warnings')
    for row in s['input_snapshots']:p.c.verify(row)
    for row in protocol['protected']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed source unchanged after delivery')
    binding=p.save('post_delivery_checks_v1.json',dict(status='PASS_E363_CPU_RIGHT_ARM_INTERACTION_DELIVERED',summary_binding=p.c.snapshot(target)['binding'],independent_CPU_review_binding=s['independent_CPU_review_binding'],finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_and_protected_files_unchanged=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,automatic_later_batches=False,training_authorized=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E363_DELIVERY',binding=binding)),flush=True)

if __name__=='__main__':main()
