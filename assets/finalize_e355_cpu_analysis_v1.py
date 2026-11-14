# -*- coding: utf-8 -*-
"""Deliver reviewed right-pose/amplitude metadata without a model change."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e355_right_pose_amplitude_v1 as p
SOURCE='assets/finalize_e355_cpu_analysis_v1.py'

def main():
    p.c.framework_free();s=p.read(p.NS+'/execution_summary_20261018_v1.json')
    for row in s['input_snapshots']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Actual analysis source unchanged')
    for key in ('interaction_binding','support_review_binding','coverage_binding','independent_CPU_review_binding','next_CPU_preparation_requirements_binding'):p.c.require(p.c.snapshot(s[key]['path'])['binding']==s[key],'Reviewed metadata binding unchanged')
    review=p.read(s['independent_CPU_review_binding']['path']);interaction=p.read(s['interaction_binding']['path']);support=p.read(s['support_review_binding']['path']);coverage=p.read(s['coverage_binding']['path']);next_=p.read(s['next_CPU_preparation_requirements_binding']['path']);protocol=p.read(p.PRE+'protocol_v1.json')
    p.c.require(review['status']=='PASS_E355_DECIMAL45_ANGLES_NATIVE_SLOPES_AND_ORIGINAL173_CAPS' and review['actual_pair_angle_count']==45 and review['pair_cosine_max_abs_difference']<1e-13 and review['native_amplitude_slope_max_abs_difference']<1e-12,'Independent Decimal60 all45 angles and native amplitude slopes passed')
    p.c.require(len(interaction['right_pose_amplitude_focus'])==3 and all(row['cosine']>0 and row['native_amplitude_error_slope_along_negative_unit_pose_gradient']<0 and not row['finite_step_guarantee'] for row in interaction['right_pose_amplitude_focus']),'Only actual local aligned pose/amplitude interactions, no finite-step guarantee')
    p.c.require(support['seam_interior_cosine']>0 and support['seam_interior_full_original_caps_all_retained'] and coverage['actual_metric_derivative_coverage']==10 and coverage['unmeasured_failed']==17 and coverage['unmeasured_passing']==146 and coverage['remaining_prepared_direct_scalar_count']==13,'Ten actual metric derivatives;17 failed plus146 passing derivative gaps remain')
    p.c.require(next_['metrics']==['component_mse/gesture_pose/seam/all','component_mse/gesture_pose/interior/all'] and next_['conditional_coverage_after_two']==13 and not next_['new_GPU_authorized'],'Next scope only CPU preparation of two all-pose supports')
    for row in protocol['protected']:p.c.verify(row)
    target=p.NS+'/execution_summary_20261018_v1.json';notice=f'> **2026-10-18 E355右手指姿态与幅度CPU交互分析完成**：姿态接缝/内部/整段与过大幅度误差梯度余弦0.392876/0.431805/0.428940；当前点沿姿态负单位梯度的原生幅度误差一阶导数为负，未发现这两个目标的局部方向对立，不推断有限修正安全。右姿态接缝/内部余弦0.987910，整段仍近内部；原门限归一化后四项梯度范数比1.202。十项已测最负相关为左右手接缝-0.051622，所有原门保持，不能宣称全指标同向。Decimal60独立复核45夹角与原生链式换算/方向导数、整段支持及173门通过，CPU{s["CPU_seconds"]:.3f}秒，无完整图重读。当前10项导数（9失败/1通过），仍缺17失败/146通过；余13预备标量+5支持恢复可条件覆盖全部剩余失败，非已采集或全局最小结论。下一CPU准备优先全身姿态接缝/内部两项，可条件增加3失败项；本轮无GPU/新回传/优化权重/求解/新点/更新/训练或论文修改，真实质量仍147/173。见[真实姿态/幅度方向关系与原门复核]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.c.require('E355右手指姿态与幅度CPU交互分析完成' not in text,'Unique E355 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E355右手指姿态与幅度、接缝/内部/整段梯度CPU交互分析；独立45角度/原生链式斜率复核通过，保留左右接缝负相关和163缺口，无GPU或参数变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.c.require('| E-355 |' not in text,'Unique E355 experiment');i=text.index('| E-354 |');row=f'| E-355 | 右手指姿态/幅度CPU局部交互 | 已测7直接+3恢复，小矩阵及原生单位链式法则 | 三姿态/幅度余弦0.393/0.432/0.429，右接缝内部0.988；左右接缝-0.052；仍163导数缺口 | [局部关系与45夹角/原门复核](../{target}) | 局部同向不能替代所有原门或有限修正实测；余13标量仅预备 | CPU独立复核通过；无GPU/新点/求解/更新/训练/论文修改，质量147/173 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.c.require(r.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.c.require('27 open / 332 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One actual CPU analysis completed, no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only known workbench warnings')
    for row in s['input_snapshots']:p.c.verify(row)
    for row in protocol['protected']:p.c.verify(row)
    p.c.require(p.c.snapshot(p.SOURCE)['binding']==s['source_binding'],'Executed source still unchanged')
    b=p.save('post_delivery_checks_v1.json',dict(status='PASS_E355_CPU_RIGHT_POSE_AMPLITUDE_ANALYSIS_DELIVERED',summary_binding=p.c.snapshot(target)['binding'],independent_CPU_review_binding=s['independent_CPU_review_binding'],finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_and_protected_files_unchanged=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_vectors_constructed=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,no_optimizer_weights_selected=True,automatic_later_batches=False,training_authorized=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E355_DELIVERY',binding=b)),flush=True)

if __name__=='__main__':main()
