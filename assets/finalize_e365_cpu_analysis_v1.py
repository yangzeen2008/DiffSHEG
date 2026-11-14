# -*- coding: utf-8 -*-
"""Publish reviewed acceleration interactions and exact remaining obligations."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e365_right_acceleration_interaction_v1 as p
SOURCE='assets/finalize_e365_cpu_analysis_v1.py'

def main():
    p.c.framework_free();s=p.read(p.NS+'/execution_summary_20261018_v1.json')
    for row in s['input_snapshots']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed analysis source unchanged')
    for key in ('interaction_binding','support_review_binding','coverage_binding','independent_CPU_review_binding','next_CPU_preparation_requirements_binding'):p.c.require(p.c.snapshot(s[key]['path'])['binding']==s[key],'Reviewed metadata bindings unchanged')
    r=p.read(s['independent_CPU_review_binding']['path']);a=p.read(s['interaction_binding']['path']);support=p.read(s['support_review_binding']['path']);coverage=p.read(s['coverage_binding']['path']);next_=p.read(s['next_CPU_preparation_requirements_binding']['path']);protocol=p.read(p.PRE+'protocol_v1.json')
    p.c.require(r['status']=='PASS_E365_DECIMAL253_ANGLES_506_NATIVE_SLOPES_23_CAP_SCALES' and r['actual_pair_angle_count']==253 and r['native_directional_slope_count']==506 and r['cap_relative_gradient_norm_count']==23 and r['pair_cosine_max_abs_difference']<1e-13 and r['native_slope_max_relative_difference']<1e-12 and r['cap_relative_norm_max_relative_difference']<1e-12,'Independent Decimal60 geometry/native slopes/scales passed')
    focus=a['right_acceleration_against_other20'];opposing=[x for x in focus if x['other_metric'].startswith('component_mse/face_reconstruction/') or x['other_metric'].endswith('/right_arm')];aligned=[x for x in focus if x not in opposing]
    p.c.require(len(focus)==60 and len(opposing)==18 and len(aligned)==42 and all(x['cosine']<0 and x['other_native_slope_along_negative_unit_acceleration_gradient']>0 for x in opposing) and all(x['cosine']>0 and x['other_native_slope_along_negative_unit_acceleration_gradient']<0 for x in aligned) and not any(x['finite_step_guarantee'] for x in focus),'42 measured local alignments and18 mouth/right-arm oppositions; no finite-step result')
    by={(x['acceleration_metric'],x['other_metric']):x for x in focus};paired=[by[('component_mse/gesture_acceleration/'+part+'/right_fingers','component_mse/gesture_jerk/'+part+'/right_fingers')]['cosine'] for part in ('seam','interior','full')]
    p.c.require(paired[0]>.96 and paired[1]>.99 and paired[2]>.99,'Corresponding measured acceleration/jerk supports closely align locally')
    conflict=s['most_negative_measured_pair'];p.c.require(conflict['first']=='component_mse/gesture_pose/seam/left_fingers' and conflict['second']=='component_mse/gesture_pose/interior/right_arm' and conflict['cosine']<0,'Prior strongest right-arm/left-finger conflict preserved')
    p.c.require(support['left_finger_amplitude_derivative_available'] is False and len(support['checks'])==7 and coverage['actual_metric_derivative_coverage']==23 and coverage['unmeasured_failed']==4 and coverage['unmeasured_passing']==146 and coverage['remaining_prepared_direct_scalar_count']==4,'23 measured rows,150 unmeasured derivative guards, no left-amplitude inference')
    full=next(x for x in support['checks'] if x['metric']=='component_mse/gesture_acceleration/full/right_fingers');p.c.require([x['weight'] for x in full['terms']]==[3/29,26/29],'Acceleration full row uses original own weights')
    missing=[x for x in coverage['rows'] if not x['current_passed'] and not x['parameter_gradient_at_E346_available']]
    p.c.require({x['metric'] for x in missing}=={'component_mse/gesture_acceleration/interior/left_fingers','component_mse/gesture_jerk/interior/all','component_mse/gesture_velocity/full/right_fingers','component_mse/gesture_velocity/interior/right_fingers'},'Four missing failing derivatives explicitly identified')
    priority=next_['descriptive_priority'];p.c.require(priority['direct_metrics']==['component_mse/gesture_acceleration/interior/left_fingers'] and priority['additional_failed']==1 and not next_['new_GPU_authorized'] and not next_['new_parameter_VJP_authorized'],'Next named scope only one left-finger acceleration CPU preparation')
    for row in protocol['protected']:p.c.verify(row)
    target=p.NS+'/execution_summary_20261018_v1.json';support_cos=a['right_acceleration_support_cosines'];paired_text='/'.join(f'{x:.6f}' for x in paired)
    notice=f'> **2026-10-18 E365右手指加速度与jerk/姿态CPU交互分析完成**：加速度接缝/内部/整段与对应右手jerk余弦{paired_text}，当前局部梯度高度同向，不能据此视为全局重复指标或撤销原门。加速度三方向与已测手指姿态、双手jerk、右手0:10过大幅度误差及全身姿态共42关系同向，右臂姿态及嘴部重建18关系反向，包括通过中的嘴部接缝；最强既有右臂内部/左指接缝姿态冲突{conflict["cosine"]:.6f}保留。加速度接缝/内部余弦{support_cos["seam_interior"]:.6f}，整段/内部{support_cos["full_interior"]:.6f}，两项独立门和3/29、26/29整段恢复保留。Decimal60独立253夹角/506原生斜率/23门限尺度及七恢复/173原谓词通过，CPU{s["CPU_seconds"]:.3f}秒，无全图重读或参数方向构造。当前23导数（22失败/1通过），仍缺4失败/146通过；失败缺口明确为左指内部加速度、全身内部jerk、右指内部速度及整段速度。余4预备标量包含通过中的右指速度接缝，其与内部合成整段；加1支持恢复仅条件覆盖剩余失败，仍非全173导数或最小性证明。下一CPU准备优先左指内部加速度单项（原门超限{priority["max_cap_relative_excess"]*100:.3f}%）。无左手幅度导数或有限步保证，本轮无GPU、新回传、权重/组合向量、求解、新点、更新、训练或论文修改，质量仍147/173。见[局部关系与明确剩余缺口]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.c.require('E365右手指加速度与jerk/姿态CPU交互分析完成' not in text,'Unique E365 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E365加速度与jerk/姿态/幅度CPU交互分析；253夹角/506斜率/23尺度独立复核通过，保留18反向关系并明确4失败导数缺口，无GPU或模型变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.c.require('| E-365 |' not in text,'Unique E365 experiment');i=text.index('| E-364 |');row=f'| E-365 | 右手指加速度与jerk/姿态CPU交互 | 16直接+7恢复；253夹角/506斜率/23尺度独立复核 | 对应jerk余弦0.968/0.995/0.996；42同向、右臂/嘴部18反向；接缝内部0.448 | [局部关系与明确缺口](../{target}) | 当前23导数，150项仍缺；下一CPU准备左指内部加速度（超限2.813%） | 无GPU/权重/新点/求解/更新/训练/论文修改，质量147/173 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.c.require(result.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.c.require('27 open / 347 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU analysis task delivered, no broken links');p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in s['input_snapshots']:p.c.verify(row)
    for row in protocol['protected']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed source unchanged after delivery')
    binding=p.save('post_delivery_checks_v1.json',dict(status='PASS_E365_CPU_ACCELERATION_INTERACTION_DELIVERED',summary_binding=p.c.snapshot(target)['binding'],independent_CPU_review_binding=s['independent_CPU_review_binding'],finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_and_protected_files_unchanged=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,automatic_later_batches=False,training_authorized=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E365_DELIVERY',binding=binding)),flush=True)

if __name__=='__main__':main()
