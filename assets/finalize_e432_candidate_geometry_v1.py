# coding: utf-8
"""Deliver the completed read-only audit and freeze a CPU preparation scope."""
from pathlib import Path
import json, subprocess, sys, time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e432_candidate_geometry_v1 as p
from assets import assess_e431_screen23_v1 as prior
from assets.finalize_e431_screen23_v1 import returned_point, closed
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c
SOURCE='assets/finalize_e432_candidate_geometry_v1.py'

def main():
    began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E432_CPU_AUDIT_AND_RESOURCES_CLOSED' and not out['errors'] and review['CPU_seconds']<90 and out['parent_seconds']<110,'Completed bounded actual audit')
    exited=closed(out['owned_cleanup']);c.require(exited,'Original worker exited')
    for row in plan['sources']+plan['protected']+plan['inputs']:c.verify(row)
    scope=p.read(p.PRE+'next_CPU_screen23_information_scope_v1.json');model=p.read(scope['model_binding']['path']);subset=p.read(scope['subset_binding']['path'])
    data=arrays(scope['arrays_binding']['path'])
    independent=returned_point(prior.load('CPU_plan_v1.json'),prior.load('CPU_review_v1.json'),model,subset,data)
    c.require(independent['retained_side_violation_count']==len(review['boundary_rows'])==9 and independent['negative_primitive_prediction_count']==len(review['negative_transition_rows'])==9 and independent['OR_passed'] and review['actual_report_slopes_rechecked']==414 and review['parameter_map_open_attempts']==[],'Independent exact counts and genuine report checks')
    captures=[];registry=p.read(scope['admitted23_registry_binding']['path'])
    for entry in registry['original_column_reports']:
        report=p.read(entry['binding']['path']);b=report.get('original_raw_capture_binding',report.get('original_capture_binding'))
        c.require(b is not None and c.snapshot(b['path'])['binding']==b,'Existing genuine output tangent capture SHA')
        captures.append(dict(index=entry['index'],binding=b))
    c.require(len(captures)==23 and sum(x['binding']['bytes'] for x in captures)==22990432,'All23 small output captures available')
    receipt=p.save('independent_review_v1.json',dict(status='PASS_E432_INDEPENDENT_EXACT_COUNTS_AND23_ARCHIVE_INVENTORY',finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exited=exited,independent_exact_review=independent,existing_output_capture_count=23,existing_output_capture_bytes=22990432,new_GPU_calls=0,new_LP_calls=0,new_parameter_points=0,CPU_seconds=time.monotonic()-began))
    nextscope=p.save('next_CPU_saved_output_proxy_preparation_scope_v1.json',dict(status='PREPARED_CPU_ONLY_EXECUTOR_PREPARATION_NOT_PROXY_EXECUTION',candidate_binding=c.snapshot(p.PRE+'LP_1_result_v1.json')['binding'],model_binding=scope['model_binding'],existing_actual23_output_captures=captures,audit_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],scope='Prepare and verify a CPU-only executor for ONE fixed saved-coefficient output proxy from the23 genuine JVP tangents at their common unchanged anchor. First prove matching anchor/generated-history, shapes, parameter/provenance and direction ordering; recover exact array keys and original physical/native evaluator from existing source. If any capture is unavailable or lineage mismatches, stop without substitution. Future proxy execution must evaluate original173/42/5985 primitives/1440 floor/7 OR alternatives, compare full nonlinear physical output metrics with affine estimates, and separately preserve the9 exact coefficient-side failures. No coefficient repair, LP, search, radius/step scan, parameter tensor/point, parameter-map reads, network/AD/GPU/update/training/holdout. This is output-surrogate fidelity only, never a real network/parameter quality or feasibility admission. Current scope prepares executor only; it does not construct an output proxy point.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_proxy_points_this_stage=0,new_LP_calls=0,new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,automatic_retries=0,training_authorized=False))
    low=min(r['relative_first_order_decrease'] for r in review['negative_transition_rows']);high=max(r['relative_first_order_decrease'] for r in review['negative_transition_rows'])
    lines=['# E432 已保存候选的物理来源和线性化限制复核','',
        '18个相关原子量在23份真实JVP报告中的414个斜率及基值逐位一致。未发现这批候选限制由报告丢失、列错位或斜率抄录错误造成；这不是整个执行链无误的证明。','',
        '9处保留侧超界的物理界值和原RHS已独立重建，全部精确残差重现，最大1.968037012570875e-17。部分残差跨越多个RHS的浮点间隔；不能简单归为最后一位四舍五入，也未证明具体数值误差来源。未放宽零科学容差，候选仍未通过精确验收。','',
        f'另外9项过渡能量的基值均为正，线性降幅为基值的{low*100:.2f}%至{high*100:.2f}%。这说明当前系数下，一阶表达已跨过这些非负量的零值；它既不是实际负物理能量，也不足以证明真实参数点违规或需要更多梯度。','',
        '逐项保存了原关节/时间/保护上限，以及实际有限能量若要落在[0,原上限]内，遗漏余项必须满足的精确区间[-仿射预测,原上限-仿射预测]。这些区间均非空；未测量余项，非空也不证明真实余项落在其中。','',
        '本轮全量重放原11970侧符号、9086保留侧和7组OR/13680候选。7组OR仍通过；原173指标、42区域、1440面部下限、原上界均未放宽。','',
        '真正尚缺的是固定候选的非线性保真信息，而不是本轮已经证实的新增梯度需求。现有23份输出与切向归档合计22,990,432字节，SHA已核对，可先准备一次小规模CPU输出代理复核。代理即使通过也不代替真实参数点或质量验收；精确边界失败必须另行处理。','',
        f'实际CPU{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，原进程/Job/物理句柄关闭。无LP/AD/GPU/参数点/训练，质量147/173未重测。下一仅准备CPU单固定输出代理的执行器，不构造代理或参数点。','',
        '| 原子量 | 原能量 | 仿射预测 | 线性降幅/原能量 |','|---|---:|---:|---:|']
    for r in review['negative_transition_rows']:lines.append(f'| {r["key"]} ({r["joint_name"]}) | {r["base_float"]:.9g} | {r["affine_prediction_float"]:.9g} | {100*r["relative_first_order_decrease"]:.2f}% |')
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E432_CANDIDATE_INFORMATION_AUDIT_DELIVERED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=receipt,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],next_CPU_scope_binding=nextscope,actual_report_slopes_rechecked=414,boundary_failures_still9=True,negative_transition_predictions9=True,nonlinear_remainder_observed=False,no_missing_gradient_need_proved=True,all7_OR_groups_passed=True,original_quality='147/173',quality_reevaluated=False,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    notice=('> **2026-10-18 E432候选来源与线性化限制复核完成**：18原子×23真实报告共414斜率及基值逐位一致；原界值/RHS重建、9精确残差及9负过渡预测重现，7 OR全通过。负预测的线性降幅为原能量103%～318%，有限非线性余项尚未观测，不能据此判真实违规或追加梯度。23份小型输出切向归档22.99MB完整SHA可用；下一仅CPU准备单固定输出代理执行器，精确边界失败仍保留。无LP/AD/GPU/参数点/训练，质量147/173未重测。见[物理来源与下一步](logs/e432_candidate_geometry_audit_20261018/result_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E432候选来源与线性化限制复核完成' not in body,'Unique delivery')
        pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-432 |' not in body,'Unique ledger');pos=body.index('| E-431 |')
    row='| E-432 | 固定23系数候选限制来源审查 | 18原子/23真报告/414斜率/原界值/精确重放 | 来源匹配；9边界仍失败、非线性余项未知 | [复核结果](../logs/e432_candidate_geometry_audit_20261018/result_summary_zh.md) | 质量147/173未重测，无GPU/求解/点/训练 | 下一只CPU准备固定输出代理执行器 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ['update','check']:
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(r.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in plan['sources']+plan['protected']+plan['inputs']:c.verify(row)
    post=p.save('post_delivery_checks_v1.json',dict(status='PASS_E432_WORKBENCH_AND_PROTECTED_FILES',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_sources_and_manuscripts_unchanged=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E432_DELIVERED',post_delivery_binding=post)),flush=True)

if __name__=='__main__':main()
