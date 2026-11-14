# -*- coding: utf-8 -*-
"""Publish reviewed local interactions; retain all original quality gates."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e357_all_pose_interaction_v1 as p
SOURCE='assets/finalize_e357_cpu_analysis_v1.py'

def main():
    p.c.framework_free();s=p.read(p.NS+'/execution_summary_20261018_v1.json')
    for row in s['input_snapshots']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed analysis source unchanged')
    for key in ('interaction_binding','support_review_binding','coverage_binding','independent_CPU_review_binding','next_CPU_preparation_requirements_binding'):p.c.require(p.c.snapshot(s[key]['path'])['binding']==s[key],'Reviewed metadata binding unchanged')
    review=p.read(s['independent_CPU_review_binding']['path']);interaction=p.read(s['interaction_binding']['path']);support=p.read(s['support_review_binding']['path']);coverage=p.read(s['coverage_binding']['path']);next_=p.read(s['next_CPU_preparation_requirements_binding']['path']);protocol=p.read(p.PRE+'protocol_v1.json')
    p.c.require(review['status']=='PASS_E357_DECIMAL78_ANGLES_156_NATIVE_SLOPES_13_CAP_SCALES' and review['actual_pair_angle_count']==78 and review['native_directional_slope_count']==156 and review['cap_relative_gradient_norm_count']==13 and review['pair_cosine_max_abs_difference']<1e-13 and review['native_slope_max_abs_difference']<1e-11 and review['cap_relative_norm_max_abs_difference']<1e-11,'Independent Decimal60 geometry, native chain rule and scaling passed')
    focus=interaction['all_pose_finger_focus'];p.c.require(len(focus)==21 and all(r['cosine']>0 and r['other_native_slope_along_negative_unit_all_pose_gradient']<0 and r['all_pose_native_slope_along_negative_unit_other_gradient']<0 and not r['finite_step_guarantee'] for r in focus),'Twenty-one local all-pose/finger relations align; no finite-step guarantee')
    p.c.require(s['most_negative_measured_pair']['cosine']<0 and support['all_original_independent_caps_retained'] and coverage['actual_metric_derivative_coverage']==13 and coverage['unmeasured_failed']==14 and coverage['unmeasured_passing']==146 and coverage['remaining_prepared_direct_scalar_count']==11,'Retain negative left/right seam interaction and160 derivative gaps')
    priority=next_['descriptive_priority'];p.c.require(priority['direct_metrics']==['component_mse/gesture_jerk/interior/left_fingers'] and priority['additional_failed']==1 and not next_['new_GPU_authorized'] and not next_['new_parameter_VJP_authorized'],'Next named scope only CPU preparation, no real backward execution')
    for row in protocol['protected']:p.c.verify(row)
    target=p.NS+'/execution_summary_20261018_v1.json';amp='/'.join(f'{v:.6f}' for v in s['all_pose_amplitude_cosines'])
    notice=f'> **2026-10-18 E357全身姿态与手指CPU交互分析完成**：全身姿态接缝/内部/整段与右手幅度误差余弦{amp}；与六项左右手姿态及幅度共21关系均局部同向，最低{s["all_pose_finger_focus_min_cosine"]:.6f}。这仅说明当前点负单位梯度的相关原生指标一阶斜率为负，未生成共同下降组合或证明有限步安全。全身接缝/内部余弦{s["all_pose_seam_interior_cosine"]:.6f}，整段/内部{s["all_pose_full_interior_cosine"]:.6f}；整段不能替代独立接缝门，门限归一化后十项焦点范数比{s["focus_cap_relative_gradient_norm_ratio"]:.3f}。十三项最负相关仍为左右手姿态接缝{s["most_negative_measured_pair"]["cosine"]:.6f}，不能宣称全指标同向。Decimal60独立78夹角/156原生斜率/13门限尺度及原173谓词复核通过，CPU{s["CPU_seconds"]:.3f}秒，无全图重读。当前13项导数（12失败/1通过），仍缺14失败/146通过；余11预备标量及4支持恢复仅条件覆盖剩余失败，不是全173覆盖或最小性证明。下一CPU准备优先左手指内部jerk，当前相对原门超限{priority["max_cap_relative_excess"]*100:.3f}%，只涉及一个标量。无GPU、新回传、权重选择、求解、新点、更新、训练或论文修改，质量仍147/173。见[交互分析与独立复核]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.c.require('E357全身姿态与手指CPU交互分析完成' not in text,'Unique E357 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E357全身姿态/手指姿态/幅度局部交互CPU分析；78角度、156原生斜率、13门限尺度独立复核通过，保留左右接缝冲突与160导数缺口，无GPU或参数变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.c.require('| E-357 |' not in text,'Unique E357 experiment');i=text.index('| E-356 |')
    row=f'| E-357 | 全身姿态/手指/幅度CPU局部交互 | 9直接+4恢复，小矩阵及原生链式法则 | 21焦点关系同向，最低0.357；左右接缝-0.052；78夹角/156斜率/13尺度复核通过 | [局部关系及原门复核](../{target}) | 13导数，仍160缺口；下一CPU准备左指内部jerk（超限5.021%） | 无GPU/新点/求解/更新/训练/论文修改，质量147/173 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.c.require(r.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.c.require('27 open / 335 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU analysis task recorded, no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in s['input_snapshots']:p.c.verify(row)
    for row in protocol['protected']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed source unchanged after delivery')
    binding=p.save('post_delivery_checks_v1.json',dict(status='PASS_E357_CPU_ALL_POSE_FINGER_INTERACTION_DELIVERED',summary_binding=p.c.snapshot(target)['binding'],independent_CPU_review_binding=s['independent_CPU_review_binding'],finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_and_protected_files_unchanged=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,automatic_later_batches=False,training_authorized=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E357_DELIVERY',binding=binding)),flush=True)

if __name__=='__main__':main()
