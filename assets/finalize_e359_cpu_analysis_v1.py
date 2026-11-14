# -*- coding: utf-8 -*-
"""Deliver measured jerk conflicts, preserving exact quality and evidence scope."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e359_left_jerk_interaction_v1 as p
SOURCE='assets/finalize_e359_cpu_analysis_v1.py'

def main():
    p.c.framework_free();s=p.read(p.NS+'/execution_summary_20261018_v1.json')
    for row in s['input_snapshots']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed analysis source unchanged')
    for key in ('interaction_binding','support_review_binding','coverage_binding','independent_CPU_review_binding','next_CPU_preparation_requirements_binding'):p.c.require(p.c.snapshot(s[key]['path'])['binding']==s[key],'Accepted metadata exact bindings')
    r=p.read(s['independent_CPU_review_binding']['path']);a=p.read(s['interaction_binding']['path']);support=p.read(s['support_review_binding']['path']);coverage=p.read(s['coverage_binding']['path']);next_=p.read(s['next_CPU_preparation_requirements_binding']['path']);protocol=p.read(p.PRE+'protocol_v1.json')
    p.c.require(r['status']=='PASS_E359_DECIMAL91_ANGLES_182_NATIVE_SLOPES_14_CAP_SCALES' and r['actual_pair_angle_count']==91 and r['native_directional_slope_count']==182 and r['cap_relative_gradient_norm_count']==14 and r['pair_cosine_max_abs_difference']<1e-13 and r['native_slope_max_relative_difference']<1e-12 and r['cap_relative_norm_max_relative_difference']<1e-12,'Independent Decimal60 pair geometry/native slopes/scales passed')
    focus=a['left_jerk_against_other13'];right=[x for x in focus if x['other_metric'].startswith('component_mse/gesture_pose/') and x['other_metric'].endswith('/right_fingers')];mouth=[x for x in focus if x['other_metric'].startswith('component_mse/face_reconstruction/')];aligned=[x for x in focus if x not in right+mouth]
    p.c.require(len(focus)==13 and len(right)==len(mouth)==3 and len(aligned)==7 and all(x['cosine']<0 and x['other_native_slope_along_negative_unit_jerk_gradient']>0 for x in right+mouth) and all(x['cosine']>0 and x['other_native_slope_along_negative_unit_jerk_gradient']<0 for x in aligned) and not any(x['finite_step_guarantee'] for x in focus),'Preserve six opposing and seven aligned local relations; no finite-step claim')
    p.c.require(support['left_finger_amplitude_derivative_available'] is False and support['lower_jerk_does_not_certify_motion_quality_or_amplitude'] and len(support['checks'])==4 and coverage['actual_metric_derivative_coverage']==14 and coverage['unmeasured_failed']==13 and coverage['unmeasured_passing']==146 and coverage['remaining_prepared_direct_scalar_count']==10,'No inference about unmeasured left amplitude;14 rows,159 gaps')
    priority=next_['descriptive_priority'];p.c.require(priority['direct_metrics']==['component_mse/gesture_jerk/seam/right_fingers','component_mse/gesture_jerk/interior/right_fingers'] and priority['additional_failed']==3 and not next_['new_GPU_authorized'] and not next_['new_parameter_VJP_authorized'],'Next scope only CPU preparation of named right jerk pair')
    for row in protocol['protected']:p.c.verify(row)
    target=p.NS+'/execution_summary_20261018_v1.json';by={x['other_metric']:x for x in focus};right_cos=[by['component_mse/gesture_pose/'+part+'/right_fingers']['cosine'] for part in ('seam','interior','full')];right_text='/'.join(f'{v:.6f}' for v in right_cos)
    notice=f'> **2026-10-18 E359左手指jerk与姿态CPU交互分析完成**：沿左指内部jerk负单位梯度，已测左指姿态、全身姿态和右手0:10过大幅度误差共7项的一阶斜率有利；右指姿态接缝/内部/整段却相反，余弦{right_text}，其中接缝是14项中最负关系；嘴部重建三项也轻微反向（约-0.005至-0.007），保留通过中的嘴部接缝保护。单独降低jerk不能视为全指标改进，也没有左手幅度导数或有限步保证。原始单位焦点梯度范数比约{s["focus_raw_scalar_norm_ratio"]:.0f}，按原生指标链式法则及原门限归一化后为{s["focus_cap_relative_norm_ratio"]:.3f}，未选优化权重。Decimal60独立91夹角/182原生斜率/14门限尺度及四支持恢复/173原谓词复核通过，CPU{s["CPU_seconds"]:.3f}秒，无全图重读。当前14导数（13失败/1通过），仍缺13失败/146通过；余10预备标量+4支持恢复仅条件覆盖剩余失败。下一CPU准备优先右指jerk接缝/内部及整段恢复，当前家族最大超限{priority["max_cap_relative_excess"]*100:.3f}%，未授权GPU或后续采集。本轮无GPU、新回传、组合向量、求解、新点、更新、训练或论文修改，质量仍147/173。见[实际冲突与独立复核]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.c.require('E359左手指jerk与姿态CPU交互分析完成' not in text,'Unique E359 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E359左手指jerk与姿态/幅度CPU局部交互分析；91夹角/182原生斜率/14门限尺度独立复核通过，明确右手姿态和嘴部反向关系，保留159导数缺口，无GPU或参数变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.c.require('| E-359 |' not in text,'Unique E359 experiment');i=text.index('| E-358 |');row=f'| E-359 | 左手指jerk与姿态/幅度CPU交互 | 10直接+4恢复；91夹角/182斜率/14门限尺度独立复核 | 7局部同向、右姿态及嘴部6项反向；最负-0.232；门限归一化焦点范数比2.478 | [实际冲突及原门复核](../{target}) | 14导数，159项仍缺；下一CPU准备右指jerk两支持 | 无GPU/权重选择/新点/求解/更新/训练/论文修改，质量147/173 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.c.require(result.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.c.require('27 open / 338 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU analysis task recorded and no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only known workbench warnings')
    for row in s['input_snapshots']:p.c.verify(row)
    for row in protocol['protected']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed source unchanged after delivery')
    binding=p.save('post_delivery_checks_v1.json',dict(status='PASS_E359_CPU_LEFT_JERK_INTERACTION_DELIVERED',summary_binding=p.c.snapshot(target)['binding'],independent_CPU_review_binding=s['independent_CPU_review_binding'],finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_and_protected_files_unchanged=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,automatic_later_batches=False,training_authorized=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E359_DELIVERY',binding=binding)),flush=True)

if __name__=='__main__':main()
