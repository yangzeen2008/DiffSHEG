# -*- coding: utf-8 -*-
"""Deliver actual bilateral jerk geometry, without constructing a correction."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e361_bilateral_jerk_interaction_v1 as p
SOURCE='assets/finalize_e361_cpu_analysis_v1.py'

def main():
    p.c.framework_free();s=p.read(p.NS+'/execution_summary_20261018_v1.json')
    for row in s['input_snapshots']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed analysis source unchanged')
    for key in ('interaction_binding','support_review_binding','coverage_binding','independent_CPU_review_binding','next_CPU_preparation_requirements_binding'):p.c.require(p.c.snapshot(s[key]['path'])['binding']==s[key],'Reviewed metadata bindings unchanged')
    r=p.read(s['independent_CPU_review_binding']['path']);a=p.read(s['interaction_binding']['path']);support=p.read(s['support_review_binding']['path']);coverage=p.read(s['coverage_binding']['path']);next_=p.read(s['next_CPU_preparation_requirements_binding']['path']);protocol=p.read(p.PRE+'protocol_v1.json')
    p.c.require(r['status']=='PASS_E361_DECIMAL136_ANGLES_272_NATIVE_SLOPES_17_CAP_SCALES' and r['actual_pair_angle_count']==136 and r['native_directional_slope_count']==272 and r['cap_relative_gradient_norm_count']==17 and r['pair_cosine_max_abs_difference']<1e-13 and r['native_slope_max_relative_difference']<1e-12 and r['cap_relative_norm_max_relative_difference']<1e-12,'Independent Decimal60 geometry/native slopes/scales passed')
    focus=a['right_jerk_against_other14'];mouth=[x for x in focus if x['other_metric'].startswith('component_mse/face_reconstruction/')];other=[x for x in focus if x not in mouth]
    p.c.require(len(focus)==42 and len(mouth)==9 and len(other)==33 and all(x['cosine']<0 and x['other_native_slope_along_negative_unit_right_jerk_gradient']>0 for x in mouth) and all(x['cosine']>0 and x['other_native_slope_along_negative_unit_right_jerk_gradient']<0 for x in other) and not any(x['finite_step_guarantee'] for x in focus),'33 locally aligned relations and9 opposing mouth relations, without finite-step claim')
    bilateral=a['bilateral_jerk_relations'];p.c.require(len(bilateral)==3 and all(x['cosine']>0 and x['left_jerk_native_slope_along_negative_unit_right_jerk_gradient']<0 for x in bilateral),'Right-jerk negative-unit directions also locally reduce measured left jerk')
    old_conflict=s['most_negative_measured_pair'];p.c.require(old_conflict['first']=='component_mse/gesture_pose/seam/right_fingers' and old_conflict['second']=='component_mse/gesture_jerk/interior/left_fingers' and old_conflict['cosine']<0,'Earlier left-jerk/right-pose conflict remains, not removed by acquisition')
    p.c.require(support['left_finger_amplitude_derivative_available'] is False and support['lower_jerk_does_not_certify_motion_quality_or_amplitude'] and len(support['checks'])==5 and coverage['actual_metric_derivative_coverage']==17 and coverage['unmeasured_failed']==10 and coverage['unmeasured_passing']==146 and coverage['remaining_prepared_direct_scalar_count']==8,'17 measured derivatives,156 unmeasured original guards, no left-amplitude inference')
    jerk_full=next(x for x in support['checks'] if x['metric']=='component_mse/gesture_jerk/full/right_fingers');p.c.require([x['weight'] for x in jerk_full['terms']]==[3/19,16/19],'Original right-jerk support weights retained')
    priority=next_['descriptive_priority'];p.c.require(priority['direct_metrics']==['component_mse/gesture_pose/seam/right_arm','component_mse/gesture_pose/interior/right_arm'] and priority['additional_failed']==3 and not next_['new_GPU_authorized'] and not next_['new_parameter_VJP_authorized'],'Next named scope only right-arm pose CPU preparation')
    for row in protocol['protected']:p.c.verify(row)
    target=p.NS+'/execution_summary_20261018_v1.json';bilateral_text='/'.join(f'{x["cosine"]:.6f}' for x in bilateral);support_cos=a['right_jerk_support_cosines']
    notice=f'> **2026-10-18 E361双手jerk与姿态CPU交互分析完成**：右指jerk接缝/内部/整段与左指内部jerk余弦{bilateral_text}，沿三右指负单位梯度均有利于左指jerk；与左手jerk、左右手姿态、全身姿态和右手0:10过大幅度误差合计33焦点关系均局部同向。嘴部重建9关系仍轻微反向（约-0.0017至-0.0052），包括通过中的嘴部接缝，不能宣称全门共同改善；原左jerk/右姿态接缝冲突{old_conflict["cosine"]:.6f}保持。右jerk接缝/内部余弦{support_cos["seam_interior"]:.6f}，整段/内部{support_cos["full_interior"]:.6f}，两项独立门均保留，整段按3/19、16/19恢复。原门限归一化后14焦点梯度范数比{s["focus_cap_relative_norm_ratio"]:.3f}，未选组合权重或生成参数方向。Decimal60独立136夹角/272原生斜率/17门限尺度及五支持恢复/173原谓词复核通过，CPU{s["CPU_seconds"]:.3f}秒，无全图重读。当前17导数（16失败/1通过），仍缺10失败/146通过；余8预备标量+3支持恢复仅条件覆盖剩余失败。下一CPU准备优先右臂姿态接缝/内部，家族当前最大超限{priority["max_cap_relative_excess"]*100:.3f}%，非自动采集或最优性结论。无左手幅度导数或有限步保证，本轮无GPU、新回传、优化权重/组合向量、求解、新点、更新、训练或论文修改，质量仍147/173。见[双手局部关系与独立复核]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.c.require('E361双手jerk与姿态CPU交互分析完成' not in text,'Unique E361 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E361双手jerk/姿态/幅度CPU交互分析；136夹角/272斜率/17尺度独立复核通过，保留嘴部反向、原左jerk右姿态冲突与156缺口，无GPU或模型变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.c.require('| E-361 |' not in text,'Unique E361 experiment');i=text.index('| E-360 |');row=f'| E-361 | 双手jerk与姿态/幅度CPU交互 | 12直接+5恢复；136夹角/272斜率/17尺度独立复核 | 双手jerk余弦0.503/0.583/0.621；右jerk与姿态/幅度局部同向，嘴部反向；接缝内部0.497 | [局部关系与原门复核](../{target}) | 当前17导数，156项仍缺；下一CPU准备右臂姿态两支持（超限3.050%） | 无GPU/权重/新点/求解/更新/训练/论文修改，质量147/173 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.c.require(result.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.c.require('27 open / 341 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One actual CPU analysis task recorded and no broken links');p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only known workbench warnings')
    for row in s['input_snapshots']:p.c.verify(row)
    for row in protocol['protected']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed source unchanged after delivery')
    binding=p.save('post_delivery_checks_v1.json',dict(status='PASS_E361_CPU_BILATERAL_JERK_INTERACTION_DELIVERED',summary_binding=p.c.snapshot(target)['binding'],independent_CPU_review_binding=s['independent_CPU_review_binding'],finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_and_protected_files_unchanged=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,automatic_later_batches=False,training_authorized=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E361_DELIVERY',binding=binding)),flush=True)

if __name__=='__main__':main()
