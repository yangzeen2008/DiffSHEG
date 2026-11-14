# coding: utf-8
"""Publish exact geometry error attribution; prepare one local centered row only."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e456_left_arm_geometry_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e456_left_arm_geometry_v1.py'
EXECUTOR='assets/prepare_e457_recenter_left_arm_v1.py'
ANALYTIC='assets/saved_direction_protection_e383_v2.py'
def unpack(v):return F(int(v['numerator']),int(v['denominator']))

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(review['status']=='PASS_E456_READ_ONLY_LEFT_ARM_GEOMETRY_AUDIT' and out['status']=='PASS_E456_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'Actual geometry readback and native cleanup completed')
    c.require(review['CPU_seconds']<180 and out['parent_seconds']<210 and review['CPU_peak_RSS_bytes']<2<<30,'Original geometry budgets')
    for key in ['new_coefficients','new_directions','new_output_proxy_points','new_parameter_points','new_solver_calls','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(review[key]==0,'Value-only same-point audit')
    c.require(review['parameter_map_open_attempts']==[] and review['all1200_anchor_residuals_bit_equal'] and review['endpoint_coordinate_parity_checks']==2400 and review['full5985_physical_values_bit_equal'] and review['full173_native_review_exactly_reproduced'],'All original endpoint/layout/full guard readbacks')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    for key in ['identity_binding','raw_residual_binding']:
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual exact residual audit artifact digest')
    identity=p.read(review['identity_binding']['path']);cross=unpack(identity['twice_model_residual_dot_prediction_error_exact']);square=unpack(identity['residual_prediction_error_squared_exact']);rounding=unpack(identity['physical_energy_reduction_rounding_shift_exact']);gap=unpack(identity['physical_minus_local_energy_exact'])
    c.require(cross+square+rounding==gap and gap>0 and cross>0 and square>0,'Exact serialized residual error partition')
    c.require(identity['pair_layout']==[10,10,4,3] and identity['normalization_denominator']==400 and identity['anchor_factor_all1200_bytes_equal'] and not identity['absolute_error_endpoint_branch_changed'] and min(identity['principal_log_pi_endpoint_margins'].values())>1e-8,'Same layout, normalization and endpoint abs/principal-log branches')
    cross_share=float(cross/gap);square_share=float(square/gap);rounding_share=float(rounding/gap)
    conclusion=p.save('same_point_geometric_error_conclusion_v1.json',dict(status='SERIALIZED_GEOMETRY_ERROR_EXPLAINS_CURRENT_PROXY_FAILURE',named_primitive_index=44,original_side_index=88,key=identity['key'],left_arm_joint_indices=identity['original_left_arm_joint_indices'],correct_layout=[10,10,4,3],correct_normalization_denominator=400,stored_anchor_factor_bit_equal=True,endpoint_Torch_SciPy_max_coordinate_error=max(g['maximum_abs_coordinate_error'] for g in identity['Torch_SciPy_endpoint_parity']),nonlinear_residual_cross_term_fraction=cross_share,residual_error_squared_fraction=square_share,scalar_reduction_rounding_fraction=rounding_share,energy_gap=float(gap),local_upper_slack=identity['local_upper_slack_exact']['float_diagnostic'],physical_upper_excess=identity['physical_upper_excess_exact']['float_diagnostic'],cross_term_explains_percent=100*cross_share,endpoint_abs_sign_unchanged=True,endpoint_principal_log_pi_margins=identity['principal_log_pi_endpoint_margins'],continuous_path_not_observed=True,not_proof_of_a_unique_global_cause=True,not_real_network_or_parameter_nonlinearity_measurement=True,no_new_point_or_direction=True,scientific_tolerance=0))
    c.require(not (ROOT/'logs/e457_left_arm_centered_factor_20261019').exists(),'Next centered-factor execution not run in read-only audit')
    for source in [p.SOURCE,SOURCE,EXECUTOR]:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/EXECUTOR).read_text('utf8'));functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    c.require({'worker','run'}<=set(functions),'Concrete owned centered-factor worker')
    forbidden={'fixed_proxy','construct_once','linprog','minimize','solve','lstsq','backward','make_dual','dual_level','step'}
    c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in forbidden) or (isinstance(n.func,ast.Attribute) and n.func.attr in forbidden)) for n in ast.walk(tree)),'Prepared worker has no constructor, optimizer, solve or AD path')
    geometry_calls=[n for n in ast.walk(functions['worker']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='scipy_geometry'];c.require(len(geometry_calls)==1,'Single analytic geometry call inside original23 capture loop')
    prior=p.read(scope['original_physical_plan_binding']['path'])
    for entry in prior['captures']:
        for key in ('capture','report','protocol'):c.verify(entry[key])
    analytic_snapshot=c.snapshot(ANALYTIC)
    static=p.save('one_centered_row_executor_preparation_v1.json',dict(status='PASS_ONE_CENTERED_ROW_STATIC_PREPARATION_ONLY',executor_binding=c.snapshot(EXECUTOR)['binding'],analytic_geometry_binding=analytic_snapshot['binding'],coefficient_binding=scope['coefficient_binding'],saved_proxy_binding=scope['saved_proxy_binding'],existing_capture_count=len(prior['captures']),all23_original_capture_report_protocol_snapshots_verified=True,center='existing E452 coefficients/E454 saved output',row_to_prepare=44,pair_layout=[10,10,4,3],normalization_denominator=400,coefficient_columns=23,formula='r(c)=r_saved_proxy+G_saved_proxy*(c-c_saved); E(c)=sum_k r_k(c)^2/400',analytic_geometry_recenter_without_network_differentiation=True,original_remaining82_factors_untouched=True,new_centered_models_in_this_preparation=0,new_coefficients=0,new_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,runtime_centered_factor_not_built=True,no_Gram_Hessian_or_refit=True,full_original_guards_required_after_any_later_correction=True))
    common={key:scope[key] for key in ['coefficient_binding','saved_proxy_binding','actual83_model_binding','existing69_factor_binding','new14_factor_binding','original_full_model_binding','original_full_arrays_binding','original_physical_plan_binding','physical_details_binding','independent_local_exact_binding']}
    future=p.save('next_CPU_one_row_centered_geometry_factor_scope_v1.json',dict(status='PREPARED_ONE_CPU_CENTERED_LEFT_ARM_FACTOR_NO_CANDIDATE',**common,geometry_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],geometry_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],geometry_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],geometry_identity_binding=review['identity_binding'],residual_readbacks_binding=review['raw_residual_binding'],conclusion_binding=conclusion,static_preflight_binding=static,executor_binding=c.snapshot(EXECUTOR)['binding'],analytic_geometry_binding=analytic_snapshot['binding'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,new_centered_residual_models=1,new_coefficients=0,new_directions=0,new_proxy_points=0,new_parameter_points=0,new_solver_calls=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,scope='Prepare exactly ONE local physical-output residual factor for original primitive44/side88 left_arm50:60 centered at the existing unchanged E452 coefficients and stored E454 output. Read original23 genuine output JVPs, validate original anchor primals/history/commit stitching, and apply existing analytic SO3 Exp/Log calculus at that SAME saved output to obtain1200x23 residual derivatives. Save center residual, original center coefficients, centered Jacobian and23 scalar energy slopes. Use r_saved + G_saved*(c-c_saved), N400 and original bounds; do not refit an intercept to remove the measured defect. Preserve original83 model/factors and all original11970 sides/native173/canonical42/floor1440/7OR; other82 rows untouched. Original rejected physical center remains rejected, no correction vector or model passage is claimed. No new coefficient/direction/output/parameter point, optimizer/solve, radius/margin/weight scan, Gram/Hessian, Torch AD, parameter-map, network/GPU/update/training/holdout or automatic subsequent execution. This is a local output-surrogate analytic derivative, not a new real parameter gradient or evidence of network quality improvement. E456 compiles/prepares this executor only and must not run it.'))
    text='\n'.join(['# E456 左臂旋转几何误差的逐残差核对','',
        '**本存档点的差异已精确归结到局部残差预测误差；物理代理仍未通过，没有生成修正点。**','',
        '- 核对原第44量/侧88，左臂关节索引25、26、27、28，50:60帧的10×10有序帧对。残差布局10×10×4×3共1200坐标，原归一化分母为400（帧对×关节，先求三维范数平方），没有改成1200。原锚点1200残差与存储因子逐字节一致。',
        f'- 在原锚点及现存输出，逐坐标比较Torch和独立SciPy旋转几何；2400项均通过，最大坐标差{max(g["maximum_abs_coordinate_error"] for g in identity["Torch_SciPy_endpoint_parity"]):.12g}。两个端点绝对幅度误差均位于同一正分支；到主值旋转对数π分支距离均大于2.88弧度。不推断未观测的连续路径。',
        f'- 精确分数恒等式验证：物理能量减局部能量{float(gap):.12g} = 2〈局部残差,残差预测误差〉/400的{float(cross):.12g} + 误差平方/400的{float(square):.12g} + 标量归约舍入{float(rounding):.12g}。交叉项占{100*cross_share:.6f}%，误差平方占{100*square_share:.6f}%；没有把该缺口归为可忽略舍入误差。',
        '- 再次用原评估器重算完整173指标/42区域/1440下限/7OR与5985物理值，全部与E455档案一致：172/173、41/42、1440/1440、7/7 OR，仅左臂幅度侧88失败。所有原界和科学容差0均保留。',
        '- 最小后续准备：只把这一条SO3局部模型的展开中心放到当前存档输出，复用已有23个真实输出JVP，用解析几何规则计算该处1200×23残差导数。保存r_current和G_current，以r_current+G_current·(c−c_current)表达，不拟合常数抹平缺口；其他82项不改，任何后续修正都仍须完整物理验收。执行器已编译与静态检查，本轮没有生成新因子/修正系数。',
        f'- 实际CPU{review["CPU_seconds"]:.3f}秒，父监督{out["parent_seconds"]:.3f}秒，峰值RSS{review["CPU_peak_RSS_bytes"]}字节；原进程、Job和物理句柄均关闭。',
        '- 本轮没有新输出、系数、求解、导数/AD、Gram/Hessian、GPU、真实参数点或训练，论文正文未修改。该结论只关于这个输出代理的几何预测，不证明唯一全局原因或真实网络非线性。真实质量147/173未重测。','',
        '下一阶段：CPU仅准备这一条在现存输出处的解析残差因子，不求解或生成修正点；不需要GPU。',''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E456_SAME_POINT_EXACT_GEOMETRY_ERROR_IDENTIFIED_ONE_ROW_RECENTER_PREPARED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],identity_binding=review['identity_binding'],raw_residual_binding=review['raw_residual_binding'],conclusion_binding=conclusion,next_CPU_scope_binding=future,executor_preflight_binding=static,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],physical_proxy_accepted=False,passed_native173=172,passed_canonical42=41,passed_floor1440=1440,physical_failed_sides=1,new_centered_residual_models=0,new_coefficients=0,new_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality_reevaluated=False,real_quality='147/173',paper_files_edited=False))
    notice='> **2026-10-19 E456左臂几何误差逐项核对完成**：原1200残差/N400布局及锚点逐字节一致，2400项Torch/SciPy端点坐标核对通过；绝对值分支未变。物理与局部能量差4.600e-7由残差非线性交叉项（约99.7%）及误差平方精确解释。原173/42/1440/7OR及5985物理值全部复现，当前代理仍172/173、41/42，侧88失败。已准备仅CPU在当前存档输出重新展开该一条模型的解析残差执行器，尚未生成因子或新点/GPU/训练；真实147/173未重测。见[逐残差证据与最小后续方案](logs/e456_left_arm_geometry_audit_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E456左臂几何误差逐项核对完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local_notice+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-456 |' not in body,'Unique ledger');pos=body.index('| E-455 |')
    row=f'| E-456 | 现存点左臂SO3几何误差精确核对 | 1200残差/N400、2400坐标与完整173/42/1440/7OR重放 | 能量差4.600e-7的交叉项约99.7%；布局与两算子一致；CPU{review["CPU_seconds"]:.3f}秒，资源闭 | [误差恒等式及后续准备](../logs/e456_left_arm_geometry_audit_20261019/result_summary_zh.md) | 物理代理仍172/173、侧88失败；真实147/173未重测 | 仅CPU准备当前存档点的一条解析残差因子，不求解/生成新点 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for snap in plan['inputs']+plan['sources']+plan['protected']+[analytic_snapshot]:c.verify(snap)
    for entry in prior['captures']:
        for key in ('capture','report','protocol'):c.verify(entry[key])
    c.require(c.snapshot(EXECUTOR)['binding']==p.read(future['path'])['executor_binding'],'Prepared executor source unchanged')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E456_EXACT_GEOMETRY_EVIDENCE_AND_ONE_ROW_PREPARATION_DELIVERED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_outputs_factors_coefficients_sources_STOP_records_and_manuscripts_unchanged=True,future_centered_model_not_executed=True))
    c.framework_free();print(json.dumps(dict(status='E456_DELIVERED',physical_proxy_still_rejected=True,next_centered_factor_prepared_only=True,receipt=receipt)),flush=True)

if __name__=='__main__':main()
