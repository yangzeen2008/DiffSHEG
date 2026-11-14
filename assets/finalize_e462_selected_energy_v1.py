# coding: utf-8
"""Publish independent local passage; prepare, never construct, a physical proxy."""
from pathlib import Path
import ast,json,math,subprocess,sys
from fractions import Fraction as F
from decimal import Decimal as D
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import verify_e462_selected_energy_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e462_selected_energy_v1.py'
EXECUTOR='assets/execute_e463_selected_physical_proxy_v1.py'
ORIGINAL_PLAN='logs/e454_saved_physical_proxy_20261019/CPU_plan_v1.json'


def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');request=p.read(p.SCOPE);origin=p.read(request['original_scope_binding']['path'])
    scope=dict(origin,selected_candidate_binding=request['selected_coefficient_binding'],selected_exact_review_binding=request['selected_exact_review_binding'])
    c.require(review['status']=='PASS_E462_INDEPENDENT_SELECTED_ENERGIES_AND_ORIGINAL_GATES_REPRODUCED' and out['status']=='PASS_E462_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'Actual independent energy task and native cleanup passed')
    c.require(review['CPU_seconds']<180 and out['parent_seconds']<210 and review['CPU_peak_RSS_bytes']<2<<30,'Frozen independent CPU budgets')
    for key in ['new_coefficients','new_solver_calls','new_proxy_points','new_parameter_points','new_GPU_calls','new_AD_calls','new_updates']:c.require(review[key]==0,'No optimization/new point/network/training')
    coverage=review['coverage'];c.require(coverage['primitive_values']==5985 and coverage['factor_rows']==83 and coverage['factor_residual_coordinates']==321198 and not coverage['old_energies_or_slacks_used'] and coverage['centered_differences_exact'] and review['parameter_map_open_attempts']==[],'Direct integer energy recomputation covers original factors and no old energy cache')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    for key in ['full_exact_values_binding','independent_exact_review_binding','independent_slack_review_binding']:
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Independent runtime artifact digest')
    full=p.read(review['full_exact_values_binding']['path']);slacks=p.read(review['independent_slack_review_binding']['path']);exact=p.read(review['independent_exact_review_binding']['path']);candidate=p.read(request['selected_coefficient_binding']['path']);primary=p.read(request['selected_exact_review_binding']['path']);prior_cert=p.read(request['slack_certificate_binding']['path']);model=p.read(scope['original_full_model_binding']['path'])
    c.require(full['coefficients']==slacks['coefficients']==exact['coefficients']==candidate['coefficients'] and exact==primary,'Exactly the one unchanged E461 vector and full native/exact decisions')
    def unpack(q):return F(int(q['numerator']),int(q['denominator']))
    values=[unpack(g['exact_value']) for g in full['primitive_rows']];margins=[unpack(g['exact_scaled_slack']) for g in slacks['all_original_slacks']]
    c.require(len(values)==5985 and len(margins)==11977 and all(g['primitive_index']==i and g['key']==model['primitive_rows'][i]['key'] for i,g in enumerate(full['primitive_rows'])),'Every independently recomputed primitive identity')
    from assets.finalize_e400_composite_output_v1 import arrays
    scale_archive=arrays(scope['original_scale_arrays_binding']['path']);scales=scale_archive['primitive_binary_scales'][1];ORscales=scale_archive['OR_binary_scales'][1]
    for i,row in enumerate(model['primitive_rows']):
        scale=F(float(scales[i]));c.require(margins[2*i]==(F(D(row['upper_exact']))-values[i])*scale and margins[2*i+1]==(values[i]-F(D(row['lower_exact'])))*scale,'All11970 original exact sides match direct integer energies')
    for k,g in enumerate(model['existential_obligations']):
        ge=g['operator']=='some_cell_ge';extreme=(max if ge else min)(values[i] for i in g['candidate_primitive_indices']);bound=F(D(g['bound_exact']))
        c.require(margins[11970+k]==(extreme-bound if ge else bound-extreme)*F(float(ORscales[k])),'All7 original OR extrema independently read back')
    c.require(all(s==unpack(g['exact_scaled_slack']) for s,g in zip(margins,prior_cert['all11977_slacks'])),'Every original E461 exact margin independently reproduced')
    t=F(candidate['auxiliary_t']);minimum=min(margins);failed=[i for i,v in enumerate(margins) if v<t];strict=t>0 and not failed and exact['exact_mixed_surrogate_passed']
    c.require(failed==slacks['failed_epigraph_rows']==review['failed_epigraph_rows']==prior_cert['failed_epigraph_rows'] and strict==review['strict_common_slack_certificate']==prior_cert['strict_local_interior'] and minimum==unpack(slacks['minimum_original_exact_slack']),'Unchanged t comparison reproduces all eight failed epigraph rows')
    c.require(exact['exact_mixed_surrogate_passed'] and not exact['violations'] and review['passed_native173']==173 and review['passed_canonical42']==42 and review['passed_floor1440']==1440 and review['OR_groups_passed']==7 and review['OR_alternatives_checked']==13680,'Original local gates independently pass before physical preparation')
    c.require(not (ROOT/'logs/e463_selected_physical_proxy_20261019').exists(),'Preparation does not launch next physical stage')
    readback=p.save('independent_energy_delivery_readback_v1.json',dict(status='PASS_E462_DIRECT_INTEGER_ENERGIES_AND_ALL_ORIGINAL_MARGIN_DECISIONS',all5985_integer_energies_read_back=True,all11977_exact_margins_reproduced=True,all_original_native_decisions_equal=True,strict_common_slack_certificate=strict,failed_epigraph_rows=failed,scientific_tolerance=0,physical_proxy_evaluated=False,real_quality_evaluated=False))
    original=p.read(ORIGINAL_PLAN)
    for snap in original['sources']+original['protected']+list(original['inputs'].values()):c.verify(snap)
    c.require(original['inputs']['model']['binding']==scope['original_full_model_binding'] and original['inputs']['arrays']['binding']==scope['original_full_arrays_binding'],'Same original physical model/columns')
    registry=p.read(original['inputs']['registry']['binding']['path']);model=p.read(scope['original_full_model_binding']['path']);anchor_protocol=p.read(original['inputs']['original_protocol']['binding']['path'])
    c.require(len(original['captures'])==len(registry['original_column_reports'])==len(model['direction_order'])==23,'Complete ordered23 saved genuine JVP captures')
    aliases={21:'negative_admitted22_term_composite_gradient',22:'negative_admitted23_term_composite_gradient'}
    capture_checks=[]
    for j,entry in enumerate(original['captures']):
        for key in ('capture','report','protocol'):c.verify(entry[key])
        report=p.read(entry['report']['binding']['path']);protocol=p.read(entry['protocol']['binding']['path'])
        c.require(entry['index']==j and registry['original_column_reports'][j]['binding']==entry['report']['binding'],'Original direction/capture/report order')
        c.require(report.get('original_raw_capture_binding',report.get('original_capture_binding'))==entry['capture']['binding'],'Report binds exact genuine output capture')
        c.require(protocol['direction_index']==j and protocol['direction_metric']==aliases.get(j,model['direction_order'][j]),'Original physical direction index and label')
        for key in ('temporary_anchor_hash','B1_hash','derived_encoder_hash'):c.require(protocol[key]==anchor_protocol[key],'Original common anchor/B1/encoder')
        capture_checks.append(dict(index=j,capture_binding=entry['capture']['binding'],report_binding=entry['report']['binding'],protocol_binding=entry['protocol']['binding']))
    for source in [p.SOURCE,SOURCE,EXECUTOR]:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/EXECUTOR).read_text('utf8'));functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)};calls=[n for n in ast.walk(functions['worker']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    c.require(sum(n.func.id=='fixed_proxy' for n in calls)==1 and sum(n.func.id=='evaluate' for n in calls)==1 and sum(n.func.id=='primitive_values' for n in calls)==1,'One physical proxy construction and full native/physical evaluation')
    c.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step','linprog','Adam','SGD') for n in ast.walk(tree)),'No AD, optimizer or training call')
    static=p.save('physical_proxy_preparation_and_capture_readiness_v1.json',dict(status='PASS_ONE_CPU_PHYSICAL_PROXY_PREPARATION_ONLY',original_material_plan_binding=c.snapshot(ORIGINAL_PLAN)['binding'],candidate_binding=scope['selected_candidate_binding'],independent_review_binding=review['independent_exact_review_binding'],executor_binding=c.snapshot(EXECUTOR)['binding'],captures=capture_checks,total_capture_bytes=sum(e['capture']['binding']['bytes'] for e in original['captures']),all_captures_reports_protocols_hash_and_identity_verified=True,all_common_anchor_B1_encoder_hashes_verified=True,executor_compile_and_static_check_passed=True,proxy_construction_calls_in_worker=1,original_native173_and_physical11970_required=True,physical_geometry_includes_SO3_recomputation=True,runtime_proxy_construction_exercised=False,scipy_geometry_allowed=True,optimizer_calls_allowed=False,new_proxy_points=0,new_coefficients=0,new_GPU_calls=0,local_exact_margin_does_not_guarantee_Float64_physical_pass=True))
    inputs=dict(original['inputs']);inputs.pop('scope',None)
    inputs.update(candidate=c.snapshot(scope['selected_candidate_binding']['path']),exact_candidate=c.snapshot(scope['selected_exact_review_binding']['path']),independent_exact=c.snapshot(review['independent_exact_review_binding']['path']),independent_scope=c.snapshot(p.SCOPE),independent_CPU_review=c.snapshot(p.NS+'/CPU_review_v1.json'),independent_CPU_outcome=c.snapshot(p.NS+'/CPU_outcome_v1.json'))
    staged=p.save('prepared_physical_proxy_CPU_plan_v1.json',dict(status='FROZEN_E463_ONE_PHYSICAL_PROXY_AND_FULL_NATIVE_REVIEW',inputs=inputs,sources=original['sources']+[c.snapshot(p.SOURCE),c.snapshot(SOURCE),c.snapshot(EXECUTOR)],protected=original['protected'],captures=original['captures'],platform_binding=original['platform_binding'],worker_seconds=300,parent_seconds=330,CPU_RSS_bytes=2<<30,output_bytes=32<<20,output_proxy_points=1,new_coefficients=0,new_solver_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,physical_leaf_protocol_binding=original['physical_leaf_protocol_binding']))
    future=p.save('next_one_CPU_physical_proxy_execution_scope_v1.json',dict(status='PREPARED_ONE_FIXED_E461_OUTPUT_PROXY_EXECUTION_NOT_RUN',candidate_binding=scope['selected_candidate_binding'],primary_local_exact_binding=scope['selected_exact_review_binding'],independent_local_exact_binding=review['independent_exact_review_binding'],independent_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],independent_CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],prepared_CPU_plan_binding=staged,executor_binding=c.snapshot(EXECUTOR)['binding'],preflight_binding=static,original_physical_materials_plan_binding=c.snapshot(ORIGINAL_PLAN)['binding'],worker_seconds=300,parent_seconds=330,CPU_RSS_bytes=2<<30,output_bytes=32<<20,output_proxy_points=1,new_coefficients=0,new_solver_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,scope='Construct exactly ONE CPU Float64 saved-output proxy y=original anchor plus fixed23 archived genuine output-JVP tangents times the unchanged archived E461 coefficients, using original fixed-order products/fsum/anchor addition. Validate all original primals/history/masks/commit stitching and137655 row/report column bits before one construction. Persist output before full evaluation. Recompute original physical SO3/face leaves, native173/canonical42/floors1440 and all11970 physical sides/7OR/13680 alternatives with original evaluator/bounds, never substitute83 local energies or old-point derivatives. Preserve the distinction between local residual energies and physical geometry, and every failure. Any failure remains a failed proxy; no coefficient/radius/margin/coordinate/weight search or retry, no parameter point/maps/network/GPU/AD/update/training/holdout, no automatic later stage. Successful CPU execution is not scientific passage; even physical-output proxy passage does not establish real network/parameter quality. Real quality147/173 remains not reevaluated. E462 prepares this scope only and must not execute it. Legitimate scipy.spatial geometry is allowed as required by original independent native parity; no optimizer calls are allowed. Preserve original E454 stop and E455 review without retrying or modifying their source/artifacts.'))

    text='\n'.join(['# E462 独立精确能量复算与物理输出验收准备','',
        '**独立整数算术复算确认：同一E461存档候选的原局部模型全部通过；尚未构建新的物理输出。**','',
        '- 直接读取83组残差因子321198个坐标，在精确二进制整数格上累加残差及平方，再约分得到5985个精确量。使用binary64.as_integer_ratio和整数移位，独立于上一轮逐项Fraction求和实现；没有从旧余量反推能量或读取求解缓存。左臂第44行采用原b+G*(c-c_center)，系数差保持精确，不改写舍入截距。',
        '- 全部11977精确原余量与上一轮逐项相等；原11970侧零失败，173/173指标、42/42区域、1440/1440原下限、7/7 OR通过，全部13680替代项已复核。全量原生验收JSON与E461逐字节相同，原界/单位/科学容差0不变。',
        f'- 最小精确原余量{float(minimum):.17g}；原辅助t={float(t):.17g}，同八条未达t的约束已复现。严格共同余量证书仍未通过，没有修改t或系数，也未重跑求解。',
        f'- 实际独立能量计算{review["independent_energy_seconds"]:.3f}秒、完整worker{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒、峰值RSS{review["CPU_peak_RSS_bytes"]}字节，资源全部关闭。',
        '- 下一次CPU执行器和固定材料已准备：同一E46123系数、原锚点及23份真实输出JVP；23份报告/协议的摘要、文件身份、共同anchor/B1/encoder与方向顺序已核验。执行时先核对全部137655个原列/报告数值和完整primal/history/mask/拼接，再只构建一个固定Float64输出代理。',
        '- 输出保存后，原评估器重新计算SO3/面部物理量、完整173/42/1440、11970物理侧和7OR。允许原评估器必需的SciPy空间几何导入；原E454的停止源码/产物及E455结果均保留。新执行器单worker300秒、父监督330秒、2GiB、输出32MiB；成员数/RSS/时钟分别记录，任何失败保留，不修正或重试。',
        '- 本轮只做独立复算和执行准备，没有新系数/物理代理/参数点、GPU、AD、训练或holdout；论文正文未修改。既有物理代理仍172/173、41/42，新候选尚未物理验收；真实网络147/173未重测。','',
        '下一阶段：执行已固定的一次CPU物理输出代理及全部原始物理/原生守卫检查；暂不需要GPU。',''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E462_INDEPENDENT_LOCAL_PASS_AND_FIXED_PHYSICAL_SCREEN_PREPARED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_exact_binding=review['independent_exact_review_binding'],independent_energy_binding=review['full_exact_values_binding'],readback_binding=readback,candidate_binding=request['selected_coefficient_binding'],physical_preflight_binding=static,prepared_physical_plan_binding=staged,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],independent_local_passed=True,exact_failed_sides=0,strict_common_slack_certificate=strict,failed_epigraph_rows=failed,real_parameter_admitted=False,real_quality_reevaluated=False,real_quality='147/173',new_coefficients=0,new_proxy_points=0,new_GPU_calls=0,new_updates=0,paper_files_edited=False))
    notice='> **2026-10-19 E462独立整数能量复算及CPU物理验收准备完成**：直接重算83因子/321198坐标/5985量，11977精确余量逐项一致；原界零失败，局部173/173、42/42、1440/1440、7/7 OR通过，同八条未达t仍保留。完整worker'+f'{review["CPU_seconds"]:.3f}'+'秒、资源闭。已核验23真实JVP/报告/协议并准备同一E461系数的一次CPU物理执行器，尚未构建输出；原E454停止保留，SciPy几何导入明确允许。无GPU/训练，真实147/173未重测。见[独立复算与物理验收准备](logs/e462_independent_selected_energy_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E462独立整数能量复算及CPU物理验收准备完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-462 |' not in body,'Unique experiment');pos=body.index('| E-461 |')
    row='| E-462 | 独立整数能量复算及物理验收准备 | 83因子/321198坐标/5985量与11977原余量，23真实JVP材料 | 精确原界零失败，局部173/173、42/42；同八条未达t保留，资源闭 | [独立证据与物理执行准备](../logs/e462_independent_selected_energy_20261019/result_summary_zh.md) | 尚无新物理输出，真实147/173未重测，无GPU/训练 | 一次固定E461系数CPU物理输出及原生守卫验收 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for snap in plan['inputs']+plan['sources']+plan['protected']+original['sources']+original['protected']+list(original['inputs'].values()):c.verify(snap)
    for entry in original['captures']:
        for key in ('capture','report','protocol'):c.verify(entry[key])
    c.require(c.snapshot(EXECUTOR)['binding']==p.read(future['path'])['executor_binding'] and not (ROOT/'logs/e463_selected_physical_proxy_20261019').exists(),'Future executor unchanged and never launched')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E462_INDEPENDENT_ENERGY_AND_FIXED_PHYSICAL_EXECUTOR_PREPARATION_DELIVERED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],prior_models_factors_captures_coefficients_STOP_records_and_manuscripts_unchanged=True,actual_proxy_not_constructed_or_executed=True))
    c.framework_free();print(json.dumps(dict(status='E462_DELIVERED',local_exact_passed=True,physical_proxy_prepared_only=True,receipt=receipt)),flush=True)

if __name__=='__main__':main()
