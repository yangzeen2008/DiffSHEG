# -*- coding: utf-8 -*-
"""Publish the completed CPU information review without changing the paper."""
import sys,pathlib,json,subprocess
root=pathlib.Path(__file__).absolute().parents[1];sys.path.insert(0,str(root))
from assets import analyze_e350_current_gradient_information_v1 as p
from assets import probe_e250_cold_sampling_cost_v2 as common
s=p.load(p.NS+'/execution_summary_20261018_v1.json');review=p.load(p.NS+'/CPU_review_v1.json')
common.require(review['status']=='PASS_E350_METADATA_NUMERICAL_AND_COVERAGE_REVIEW','Reviewed actual CPU analysis')
result=p.NS+'/execution_summary_20261018_v1.json'
notice='> **2026-10-18 E350三项当前梯度CPU分析完成**：三项两两余弦（右手指/口部、右手指/左手指、口部/左手指）为-0.002856、0.198431、-0.011380，未显示两两强对抗；不等于全约束可行。原始导出梯度范数最大/最小143.33倍，右幅度能量按精确局部链式法则换回原生误差并按原门限归一化后仅1.512倍，单位校正不能当作已选优化权重。旧48空间外平方范数2.66%/33.90%/9.40%独立重算通过，旧48仍仅参考向量。当前仅3/173项有E346参数导数，失败项尚缺23项、通过项尚缺147项；17个预备标量未采集。补口部接缝及左手指姿态接缝后可条件恢复两个full支持，覆盖将为7项（6失败/1通过），尚未采集或授权执行。CPU元数据分析0.156秒，Decimal60角度/Cholesky投影/173原门复核通过；无大图重读、GPU、求解、新点、更新、训练或论文修改，真实质量仍147/173。见[局部冲突、尺度与完整导数缺口]('+result+')。'
changes={}
for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
    text=(root/name).read_text('utf8');common.require('E350三项当前梯度CPU分析完成' not in text,'Unique E350 operational update')
    local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
    pos=0 if name=='PROGRESS.md' else text.index('\n')+1
    insert='\n'+local+'\n\n'
    if name.endswith('tasks.md'):insert+='- [x] P1 完成E350已采三项真实梯度的本地CPU冲突、尺度、固定空间外信息和173项导数覆盖分析；独立数值复核通过，无GPU或参数变更。\n\n'
    changes[name]=text[:pos]+insert+text[pos:]
name='paper-workbench/experiments.md';text=(root/name).read_text('utf8');common.require('| E-350 |' not in text,'Unique E350 experiment')
row='| E-350 | E349三项当前梯度CPU局部信息分析 | 保存的3x48内积与3x3 Gram；旧48为独立锚点参考 | 三项无两两强对抗；原生门限归一化范数比1.512；3/173有当前导数，缺23失败/147通过 | [冲突、尺度和覆盖复核](../'+result+') | 补信息与原门保护缺口，不能证明全约束可行或新点质量 | 纯CPU，无采集/新点/求解/更新/训练/论文修改，质量仍147/173 |\n'
needle='| E-349 |';pos=text.index(needle);changes[name]=text[:pos]+row+text[pos:]
for name,text in changes.items():(root/name).write_text(text,'utf8')
commands=[]
for action in ('update','check'):
    r=subprocess.run([str(root/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(root/'paper-workbench/tools/workbench.py'),action],cwd=root,capture_output=True,text=True,encoding='utf8',timeout=60)
    commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));common.require(r.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False))
common.require('27 open / 325 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Only one completed CPU analysis task and no broken links')
common.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only established workbench warnings')
for x in s['input_snapshots']:common.verify(x)
for x in p.load('logs/e349_three_scalar_pilot_20261018/protocol_v1.json')['protected']:common.verify(x)
common.require(common.snapshot(p.SOURCE)['binding']==s['source_binding'],'Analysis source unchanged')
b=p.save('post_delivery_checks_v1.json',dict(status='PASS_E350_CPU_ANALYSIS_DELIVERED',analysis_summary_binding=common.snapshot(result)['binding'],independent_CPU_review_binding=common.snapshot(p.NS+'/CPU_review_v1.json')['binding'],delivery_source_binding=common.snapshot('assets/finalize_e350_current_gradient_information_v1.py')['binding'],workbench_commands=commands,operational_bindings=[common.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_unchanged=True,protected_source_and_paper_files_unchanged=True,current_actual_quality='147/173',new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_correction_solves=0,new_updates=0,no_large_gradient_map_reread=True,automatic_later_batches=False,training_authorized=False,paper_files_edited=False))
print(json.dumps(dict(status='PASS_DELIVERY',binding=b)))
