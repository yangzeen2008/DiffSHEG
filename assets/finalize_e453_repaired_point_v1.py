# coding: utf-8
"""Publish independent local passage; prepare, never construct, a physical proxy."""
from pathlib import Path
import ast,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import verify_e453_repaired_point_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e453_repaired_point_v1.py'
EXECUTOR='assets/execute_e454_saved_physical_proxy_v1.py'
ORIGINAL_PLAN='logs/e433_saved_output_proxy_preparation_20261019/CPU_plan_v1.json'

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(review['status']=='PASS_E453_INDEPENDENT_REPAIRED_POINT_REVIEW' and out['status']=='PASS_E453_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'Independent exact review and actual resource cleanup passed')
    c.require(review['CPU_seconds']<180 and out['parent_seconds']<210 and review['CPU_peak_RSS_bytes']<2<<30,'Frozen independent budgets')
    c.require(review['exact_passed'] and review['exact_failed_sides']==0 and review['passed_native173']==173 and review['passed_canonical42']==42 and review['passed_floor1440']==1440 and review['passed_OR_groups']==7 and review['OR_alternatives']==13680 and review['factor_coordinates']==321198,'Independent complete original local gates pass')
    for key in ['new_coefficients','new_solver_calls','new_proxy_points','new_parameter_points','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(review[key]==0,'No new candidate/proxy/optimization/network')
    c.require(not review['old_point_values_or_derivatives_reused'] and review['parameter_map_open_attempts']==[],'New-point fractions independently recomputed')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    c.require(c.snapshot(review['full_review_binding']['path'])['binding']==review['full_review_binding'],'Actual independent evidence digest')
    exact=p.read(review['full_review_binding']['path']);candidate=p.read(scope['selected_candidate_binding']['path'])
    c.require(exact['coefficients']==candidate['coefficients'] and exact['scientific_tolerance']==0 and exact['all11970_sides_checked'],'Same unchanged archived E452 vector and exact original bounds')
    c.require(not (ROOT/'logs/e454_saved_physical_proxy_20261019').exists(),'Preparation does not run proxy executor')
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
    static=p.save('physical_proxy_preparation_and_capture_readiness_v1.json',dict(status='PASS_ONE_CPU_PHYSICAL_PROXY_PREPARATION_ONLY',original_material_plan_binding=c.snapshot(ORIGINAL_PLAN)['binding'],candidate_binding=scope['selected_candidate_binding'],independent_review_binding=review['full_review_binding'],executor_binding=c.snapshot(EXECUTOR)['binding'],captures=capture_checks,total_capture_bytes=sum(e['capture']['binding']['bytes'] for e in original['captures']),all_captures_reports_protocols_hash_and_identity_verified=True,all_common_anchor_B1_encoder_hashes_verified=True,executor_compile_and_static_check_passed=True,proxy_construction_calls_in_worker=1,original_native173_and_physical11970_required=True,physical_geometry_includes_SO3_recomputation=True,runtime_proxy_construction_exercised=False,new_proxy_points=0,new_coefficients=0,new_GPU_calls=0,thin_exact_face_margin_does_not_guarantee_Float64_physical_pass=True))
    inputs=dict(original['inputs']);inputs.pop('scope',None)
    inputs.update(candidate=c.snapshot(scope['selected_candidate_binding']['path']),exact_candidate=c.snapshot(scope['selected_exact_review_binding']['path']),independent_exact=c.snapshot(review['full_review_binding']['path']),independent_scope=c.snapshot(p.SCOPE),independent_CPU_review=c.snapshot(p.NS+'/CPU_review_v1.json'),independent_CPU_outcome=c.snapshot(p.NS+'/CPU_outcome_v1.json'))
    staged=p.save('prepared_physical_proxy_CPU_plan_v1.json',dict(status='FROZEN_E454_ONE_PHYSICAL_PROXY_AND_FULL_NATIVE_REVIEW',inputs=inputs,sources=original['sources']+[c.snapshot(p.SOURCE),c.snapshot(SOURCE),c.snapshot(EXECUTOR)],protected=original['protected'],captures=original['captures'],platform_binding=original['platform_binding'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,output_proxy_points=1,new_coefficients=0,new_solver_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,physical_leaf_protocol_binding=original['physical_leaf_protocol_binding']))
    future=p.save('next_one_CPU_physical_proxy_execution_scope_v1.json',dict(status='PREPARED_ONE_FIXED_E452_OUTPUT_PROXY_EXECUTION_NOT_RUN',candidate_binding=scope['selected_candidate_binding'],primary_local_exact_binding=scope['selected_exact_review_binding'],independent_local_exact_binding=review['full_review_binding'],independent_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],independent_CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],prepared_CPU_plan_binding=staged,executor_binding=c.snapshot(EXECUTOR)['binding'],preflight_binding=static,original_physical_materials_plan_binding=c.snapshot(ORIGINAL_PLAN)['binding'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,output_proxy_points=1,new_coefficients=0,new_solver_calls=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,scope='Construct exactly ONE CPU Float64 saved-output proxy y=original anchor plus fixed23 archived genuine output-JVP tangents times the unchanged archived E452 coefficients, using original fixed-order products/fsum/anchor addition. Validate all original primals/history/masks/commit stitching and137655 row/report column bits before one construction. Persist output before full evaluation. Recompute original physical SO3/face leaves, native173/canonical42/floors1440 and all11970 physical sides/7OR/13680 alternatives with original evaluator/bounds, never substitute83 local energies or old-point derivatives. Preserve thin face-margin risk and every failure. Any failure remains a failed proxy; no coefficient/radius/margin/coordinate/weight search or retry, no parameter point/maps/network/GPU/AD/update/training/holdout, no automatic later stage. Successful CPU execution is not scientific passage; even physical-output proxy passage does not establish real network/parameter quality. Real quality147/173 remains not reevaluated. E453 prepares this scope only and must not execute it.'))
    face_slack=exact['raw_face_27_11_floor_slack_exact']['float_diagnostic']
    text='\n'.join(['# E453 修补点独立精确复核与物理输出复核准备','',
        '**独立实现确认：同一E452存档点的全部局部模型原约束通过。下一步检查实际物理几何输出代理。**','',
        f'- 用独立代码重新进行精确分数计算，完整读取83组残差因子321198个坐标，重新计算5985个量及11970侧，不使用E450/E451旧点值或旧点导数。精确失败0；173/173、42/42、1440/1440和7/7 OR通过，全部13680替代项已检查。与E452原结果的逐守卫决定、数值诊断完全一致；科学容差仍0。',
        '- 从原E449坐标/二进制单位核对唯一变动坐标1，并独立确认所选浮点满足眼部下限、朝旧点的相邻浮点仍失败；没有重构或修改系数向量。',
        f'- 眼部下限精确余量仅{face_slack:.12g}，这不保证Float64物理输出计算仍通过。局部平方残差、SO3几何、完整原生指标和真实网络是不同证据层级。',
        '- 已核验原锚点、23份真实输出JVP、23份报告及协议的摘要/文件身份和共同anchor/B1/encoder，并固定原方向顺序。新CPU物理输出执行器已编译及静态检查；绑定的是E452修补点，不再引用E431旧失败系数。',
        '- 下一次只构造一个固定输出代理并保存，再调用原Float64物理/原生评估器，覆盖173指标、42区域、1440下限、11970物理侧及7OR/13680项。CPU最长180秒、父监督210秒、2GiB、输出32MiB；任一失败如实保留，无修正/重试。本轮没有构造该代理或启动后续执行。',
        f'- 本次独立复核CPU{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒、峰值RSS{review["CPU_peak_RSS_bytes"]}字节；原进程、Job和物理句柄均关闭。',
        '- 没有新系数、物理代理、真实参数点、GPU、AD或训练，论文正文未修改。真实网络质量仍147/173、未重测。','',
        '下一阶段：执行一次已固定的CPU物理输出代理及全部原生/物理守卫复核；暂不需要GPU。',''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E453_INDEPENDENT_LOCAL83_PASS_AND_ONE_PHYSICAL_PROXY_PREPARATION_COMPLETE',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_exact_binding=review['full_review_binding'],candidate_binding=scope['selected_candidate_binding'],physical_preflight_binding=static,prepared_physical_plan_binding=staged,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],independent_local_passed=True,exact_failed_sides=0,real_parameter_admitted=False,real_quality_reevaluated=False,real_quality='147/173',new_coefficients=0,new_proxy_points=0,new_GPU_calls=0,new_updates=0,paper_files_edited=False))
    notice='> **2026-10-19 E453修补点独立精确复核完成**：独立重算83因子/5985量/11970侧，精确失败0，局部代理173/173、42/42、1440/1440、7/7 OR全部通过；原点相邻浮点边界独立核对，资源闭。已核验23份真实JVP及报告/协议，准备一次固定E452系数的CPU物理输出/原生指标复核，尚未构造代理；无GPU/训练，真实147/173未重测。见[独立结果与物理复核准备](logs/e453_independent_repair_review_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E453修补点独立精确复核完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-453 |' not in body,'Unique experiment');pos=body.index('| E-452 |')
    row=f'| E-453 | 修补点独立全量精确复核及物理输出准备 | 独立83因子/11970侧/173/42/1440/7OR及23真实JVP摘要 | 0精确失败；局部代理全部通过；CPU{review["CPU_seconds"]:.3f}秒、资源闭 | [独立证据与物理复核准备](../logs/e453_independent_repair_review_20261019/result_summary_zh.md) | 尚无物理代理或真实网络验收，真实147/173未重测 | 一次固定系数CPU物理输出及原生指标复核 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for snap in plan['inputs']+plan['sources']+plan['protected']+original['sources']+original['protected']+list(original['inputs'].values()):c.verify(snap)
    for entry in original['captures']:
        for key in ('capture','report','protocol'):c.verify(entry[key])
    c.require(c.snapshot(EXECUTOR)['binding']==p.read(future['path'])['executor_binding'],'Prepared physical executor source unchanged')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E453_INDEPENDENT_LOCAL_PASS_AND_PHYSICAL_EXECUTOR_PREPARATION_DELIVERED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],prior_models_factors_captures_coefficients_STOP_records_and_manuscripts_unchanged=True,actual_proxy_not_constructed_or_executed=True))
    c.framework_free();print(json.dumps(dict(status='E453_DELIVERED',local_exact_passed=True,physical_proxy_prepared_only=True,receipt=receipt)),flush=True)

if __name__=='__main__':main()
