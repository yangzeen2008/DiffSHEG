# -*- coding: utf-8 -*-
"""Independent small-matrix review and operational delivery of E352."""
from pathlib import Path
import decimal,itertools,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e352_seven_current_gradients_v1 as p
SOURCE='assets/finalize_e352_cpu_analysis_v1.py'

def main():
    p.common.framework_free();started=time.monotonic();s=p.read(p.NS+'/execution_summary_20261018_v1.json')
    for row in s['input_snapshots']:p.common.verify(row)
    p.common.require(p.common.snapshot(p.SOURCE)['binding']==s['source_binding'],'Actual analysis source unchanged')
    for key in ('conflict_and_scaling_binding','support_family_review_binding','incremental_information_binding','coverage_binding'):p.common.require(p.common.snapshot(s[key]['path'])['binding']==s[key],'Analysis artifact exact binding')
    conflict=p.read(s['conflict_and_scaling_binding']['path']);families=p.read(s['support_family_review_binding']['path']);coverage=p.read(s['coverage_binding']['path']);novelty=p.read(s['incremental_information_binding']['path']);request=p.read(p.PRE+'next_CPU_seven_metric_analysis_requirements_v1.json');m=p.read(request['parameter_information_manifest_binding']['path']);protocol=p.read(p.PRE+'protocol_v1.json');materials={x['role']:x['binding']['path'] for x in protocol['materials']}
    # Rebuild all21 pair angles with Decimal60 directly from the five measured
    # covectors and fixed support coefficients, not the analyzed7x7 output.
    decimal.getcontext().prec=60;D=decimal.Decimal;H=[[D(str(v)) for v in row] for row in m['current5_Gram']];W=[[D(str(v)) for v in row] for row in m['recovery7_from_current5']]
    J=[[sum((W[i][a]*H[a][b]*W[j][b] for a in range(5) for b in range(5)),D(0)) for j in range(7)] for i in range(7)]
    metrics=m['current7_metrics'];errors=[]
    for pair in conflict['pairs']:
        i=metrics.index(pair['first']);j=metrics.index(pair['second']);value=J[i][j]/(J[i][i]*J[j][j]).sqrt();errors.append(abs(float(value)-pair['cosine']))
    p.common.require(len(errors)==21 and max(errors)<1e-13,'Decimal60 independent angles for every actual pair')
    for family in families['families']:
        seam=metrics.index(family['seam_metric']);interior=metrics.index(family['interior_metric']);full=metrics.index(family['full_metric']);fraction=D('.05')*J[seam][full]/J[full][full]
        p.common.require(abs(float(fraction)-family['signed_seam_projection_fraction_of_full_squared_norm'])<1e-13 and family['negative_unit_full_gradient_seam_slope']<0 and family['negative_unit_full_gradient_interior_slope']<0,'Both full gradients locally reduce their own two supports; independently recomputed seam contribution')
    original=p.read(materials['quality_requirements']);caps={x['metric']:x['required_maximum'] for x in original['requirements']}
    p.common.require(len(coverage['rows'])==173 and len({x['metric'] for x in coverage['rows']})==173 and all(x['original_cap']==caps[x['metric']] and x['current_passed']==(x['current_value']<=x['original_cap']) and x['mandatory_actual_acceptance'] for x in coverage['rows']),'All173 unique original strict predicates unchanged')
    covered={x['metric'] for x in coverage['rows'] if x['parameter_gradient_at_E346_available']};p.common.require(covered==set(metrics) and coverage['current_failed_with_derivatives']==6 and coverage['current_passing_with_derivatives']==1 and coverage['unmeasured_failed']==20 and coverage['unmeasured_passing']==146,'Actual7 coverage and166 derivative gaps unchanged')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    known=p.read(materials['known48']);G=np.array(known['parameter_Gram48']);C=np.array(m['fixed48_to_current5_inner_products']);h=np.array(m['current5_Gram']);d=np.sqrt(G.diagonal());e=np.sqrt(h.diagonal());R=G/np.outer(d,d);K=C/np.outer(d,e);T=h/np.outer(e,e);big=np.block([[R,K],[K.T,T]])
    values,vectors=np.linalg.eigh(big[:51,:51]);p.common.require(min(values)>0,'Already measured51 coordinate span is full numerical rank');rotated=vectors.T@big[:51,51:53];residual=big[51:53,51:53]-rotated.T@(rotated/values[:,None]);projection_error=float(np.max(np.abs(residual-np.array(novelty['normalized_incremental_residual_Gram']))));p.common.require(projection_error<1e-9,'Independent spectral span projection agrees with Cholesky/direct solves')
    for row in protocol['protected']:p.common.verify(row)
    p.common.require('torch' not in sys.modules,'CPU small matrices only, no framework loaded')
    review=p.save('CPU_review_v1.json',dict(status='PASS_E352_INDEPENDENT_DECIMAL_SUPPORT_CAP_AND_SPECTRAL_REVIEW',analysis_summary_binding=p.common.snapshot(p.NS+'/execution_summary_20261018_v1.json')['binding'],pair_cosines_checked=21,Decimal_precision=60,pair_cosine_max_abs_difference=max(errors),support_families_checked=2,all173_original_native_predicates_checked=True,covered_metric_count=7,uncovered_metric_count=166,spectral_projection_max_abs_difference=projection_error,CPU_seconds=time.monotonic()-started,no_parameter_vectors_read_or_constructed=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0))
    target=p.NS+'/execution_summary_20261018_v1.json';notice=f'> **2026-10-18 E352七项当前梯度CPU分析完成**：口部与左手指接缝/内部梯度余弦分别0.794039/0.987225，两个部位在当前点未显示方向对立；整段/内部余弦0.999194/0.999915，仍必须独立保留5%接缝的原门限。七项最负余弦仅-0.012831，按原门限归一化后梯度范数比1.856；这些局部关系不能证明全约束可行或有限步长安全。新增接缝在固定旧48加已采当前3空间之外的平方范数比例为26.351%/0.828%，说明口部接缝带来额外信息，旧48不改标为当前梯度。真实5份直接梯度+2支持恢复仍覆盖7项（6失败/1通过），余20失败/146通过项缺当前导数，15预备标量未采集；全部173原门/1440下界/上界保持。CPU元数据分析{s["CPU_seconds"]:.3f}秒，Decimal60核对全部21夹角、两支持族、173原门及独立谱投影通过，无大图重读/GPU/新回传/求解/新点/更新/训练或论文修改，质量仍147/173。见[接缝、内部、整段的真实梯度关系与覆盖缺口]({target})。'
    changes={}
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        text=(ROOT/name).read_text('utf8');p.common.require('E352七项当前梯度CPU分析完成' not in text,'Unique E352 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E352七项当前梯度的接缝/内部/整段冲突、门限尺度、两新增方向及166缺口CPU分析；独立21夹角/支持/原门/谱投影复核通过，无GPU或参数变更。\n\n'
        changes[name]=text[:pos]+add+text[pos:]
    name='paper-workbench/experiments.md';text=(ROOT/name).read_text('utf8');p.common.require('| E-352 |' not in text,'Unique E352 experiment');i=text.index('| E-351 |');row=f'| E-352 | 七项当前梯度CPU关系分析 | 5直接+2支持恢复的实际小矩阵，无完整图重读 | 口部/左手接缝内部余弦0.794/0.987；无同部位局部对立；整段仍偏内部；166原门无当前导数 | [冲突、尺度、空间外信息及原门复核](../{target}) | 局部诊断不能证明全约束可行或有限步长质量 | 纯CPU，独立复核通过；无GPU/新点/求解/更新/训练/论文修改，质量147/173 |\n';changes[name]=text[:i]+row+text[i:]
    for name,text in changes.items():(ROOT/name).write_text(text,'utf8')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.common.require(r.returncode==0,'Workbench command completes');print(json.dumps(commands[-1],ensure_ascii=False),flush=True)
    p.common.require('27 open / 328 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One actual CPU analysis completed and no broken links')
    p.common.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only known workbench warnings')
    for row in s['input_snapshots']:p.common.verify(row)
    for row in protocol['protected']:p.common.verify(row)
    p.common.require(p.common.snapshot(p.SOURCE)['binding']==s['source_binding'],'Analysis source unchanged after delivery')
    b=p.save('post_delivery_checks_v1.json',dict(status='PASS_E352_SEVEN_CURRENT_GRADIENT_CPU_ANALYSIS_DELIVERED',summary_binding=p.common.snapshot(target)['binding'],independent_CPU_review_binding=review,finalizer_binding=p.common.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[p.common.snapshot(x)['binding'] for x in (*changes.keys(),'paper-workbench/DASHBOARD.md')],all_small_inputs_unchanged=True,all_protected_source_and_paper_files_unchanged=True,new_GPU_calls=0,new_network_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_vectors_constructed=0,new_correction_solves=0,new_updates=0,no_full_map_reread=True,automatic_later_batches=False,quality='LOCAL_REGRESSION_STOP',paper_files_edited=False,training_authorized=False))
    print(json.dumps(dict(status='PASS_E352_DELIVERY',binding=b)),flush=True)

if __name__=='__main__':main()
