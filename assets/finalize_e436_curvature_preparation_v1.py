# coding: utf-8
"""Independent readback of real residual preflight; no Gram construction."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e436_curvature_model_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e436_curvature_preparation_v1.py'

def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');r=p.load('preflight_CPU_review_v1.json');out=p.load('preflight_CPU_outcome_v1.json');old=p.prior.load('CPU_plan_v1.json')
    c.require(out['status']=='PASS_E436_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and r['status']=='PASS_E436_REAL69_RESIDUAL_SLOPE_PREFLIGHT_NO_GRAM' and r['CPU_seconds']<90 and out['parent_seconds']<110 and r['CPU_peak_RSS_bytes']<2<<30,'Actual bounded preflight and original budgets')
    c.require(r['Gram_constructions']==r['partial_model_constructions']==r['new_proxy_points']==r['new_parameter_points']==r['new_AD_calls']==r['new_GPU_calls']==r['new_solves']==0 and r['parameter_map_open_attempts']==[],'No model/Gram/point/solver/AD/GPU this stage')
    exited=closed(out['owned_cleanup']);c.require(exited,'Original CPU worker exited with all resource handles closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    model=p.read(old['inputs']['model']['binding']['path']);A=arrays(old['inputs']['arrays']['binding']['path'])['primitive_response'][1]
    indices=plan['face_indices']+plan['rotation_indices'];c.require(len(set(indices))==69 and len(plan['face_indices'])==57 and len(plan['rotation_indices'])==12,'Full agreed69 preparation coverage')
    seen=set()
    for entry in r['real_residual_slope_checks']:
        i,j=entry['primitive_index'],entry['direction_index'];c.require(i in indices and 0<=j<23 and (i,j) not in seen,'Unique original69x23 row/column pair');seen.add((i,j))
        want=A[i*23+j];error=abs(entry['replayed_slope']-want);limit=1e-8+1e-7*abs(want)
        c.require(want.hex()==entry['original_slope'].hex() and entry['error']==error and entry['numeric_limit']==limit and error<=limit,'Original archived slope and unchanged numerical gate')
    c.require(len(seen)==1587,'All real projected scalar checks present')
    b=r['residual_replay_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Bound actual residual replay archive');raw=arrays(b['path']);c.require(len(raw)==138,'69 stored bases and69 fixed-existing-coefficient projections only')
    rows={x['primitive_index']:x for x in r['fixed_existing_coefficient_replays']};exact_replays=[];coordinates=0
    for i in indices:
        a=raw[f'anchor_residual_{i}'][1];d=raw[f'fixed_existing_coeff_projected_residual_{i}'][1];c.require(len(a)==len(d)>0,'Original full residual coordinate count')
        # Normalization is fixed by primitive family, never fitted to a point.
        n=len(a)//3 if i in plan['rotation_indices'] else len(a)
        c.require(n>0 and (i not in plan['rotation_indices'] or len(a)%3==0),'Original vector-energy versus scalar-MSE normalization')
        e0=float(sum((F(float(v)*float(v)) for v in a),F(0)))/n
        q=float(sum((F(float(v)*float(v)) for v in d),F(0)))/n
        c.require(e0.hex()==rows[i]['residual_base_energy'].hex() and q.hex()==rows[i]['fixed_projected_residual_quadratic'].hex(),'Independent rounded-product energy reductions exactly reproduced')
        exact_q=sum((F(float(v))*F(float(v)) for v in d),F(0))/n
        c.require(exact_q>=0,'Exact real scalar factor norm is nonnegative')
        expected=rows[i]['original_base']+rows[i]['fixed_archived_linear_change']+q
        c.require(expected.hex()==rows[i]['fixed_quadratic_prediction'].hex(),'Same saved-coefficient quadratic replay')
        exact_replays.append(dict(primitive_index=i,residual_coordinates=len(a),normalization_denominator=n,exact_real_projected_residual_norm_squared=pack(exact_q),rounded_reduction_norm_squared=q))
        coordinates+=len(a)
    face_contracts=r['face_exact_real_operator_contracts'];c.require({x['primitive_index'] for x in face_contracts}==set(plan['face_indices']) and len(face_contracts)==57,'All original face operator definitions')
    for row in face_contracts:
        c.require(row['exact_real_Gram_PSD_by_factor_identity'] and row['serialized_float_factors_and_Gram_have_rounding'] and row['not_a_parameter_to_output_polynomial'],'Distinguish exact algebraic definitions from rounded numerical factors')
    # The model-writing path is deliberately unexecuted in a preparation-only
    # scope. Verify its syntax/branch placement; do not claim runtime coverage.
    tree=ast.parse((ROOT/p.SOURCE).read_bytes());guarded_calls=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.If) and isinstance(node.test,ast.Name) and node.test.id=='actual':
            guarded_calls += [n for item in node.body for n in ast.walk(item) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='build_diagnostic_model']
    c.require(len(guarded_calls)==1 and not (p.OUT/'actual_consumed_v1.json').exists() and not (p.OUT/'actual69_partial_curvature_model_v1.json').exists(),'No Gram/model built; actual builder guarded separately')
    c.require(len(model['primitive_rows'])==5985 and len(model['conjunctive_rhs_exact'])==11970 and len(model['native173_original_direct_guards'])==173 and len(model['canonical42_original_direct_guards'])==42 and len(model['original1440_floor_links'])==1440 and len(model['existential_obligations'])==7 and sum(len(g['candidate_primitive_indices']) for g in model['existential_obligations'])==13680,'All original physical/native/floor/OR obligations retained')
    independent=p.save('independent_preparation_review_v1.json',dict(status='PASS_E436_REAL69_PREPARATION_INDEPENDENT_READBACK',source_binding=c.snapshot(SOURCE)['binding'],preflight_review_binding=c.snapshot(p.NS+'/preflight_CPU_review_v1.json')['binding'],real_slope_pairs_checked=1587,scalar_existing_coefficient_energy_replays=69,residual_coordinates_readback=coordinates,exact_scalar_factor_norm_replays=exact_replays,all_original_guards_retained=True,original16_quadratic_violations=r['original16_quadratic_violations'],model_Gram_write_path_runtime_exercised=False,actual_model_constructions=0,original_worker_exit=exited,CPU_seconds=time.monotonic()-began,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0))
    ready=p.save('startup_acceptance_v1.json',dict(status='PASS_E436_PREPARED69_CURVATURE_EXECUTOR_NO_MODEL_BUILT',plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],independent_preparation_binding=independent,original_cleanup_binding=c.snapshot(p.NS+'/preflight_CPU_outcome_v1.json')['binding'],executor_binding=c.snapshot(p.SOURCE)['binding'],helper_binding=c.snapshot(p.HELPER)['binding'],future_single_build_command='.venv/Scripts/python.exe -B -X utf8 assets/prepare_e436_curvature_model_v1.py --run',actual_model_build_started=False,Gram_write_path_not_runtime_exercised=True,not_a_solver_or_real_quality_admission=True))
    future=p.save('next_CPU_build69_partial_curvature_scope_v1.json',dict(status='PREPARED_ONE_CPU69_PARTIAL_MODEL_BUILD_NO_SOLVE_OR_POINT',startup_acceptance_binding=ready,CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],scope='Run the prepared builder ONCE for69 partial output-residual models, from the same23 genuine JVPs and anchor. Build57 face algebraic-quadratic operator definitions and12 selected SO3 residual Gauss-Newton diagnostics, storing residual factors plus rounded Float64 constant/linear/Gram diagnostics. Exact real PSD comes from the factor identity, never the rounded Gram alone; face symbolic exact real operators and numerical factor-rounding must be distinguished. No curvature fitting, padding, dropping original constraints, solver, changed coefficient vector, output/parameter point, radius/step/witness scan, parameter-map read, AD/GPU/network/update/training/holdout. Reuse the SAME existing coefficients only for replay. Independent CPU readback must verify all69 factor shapes/layouts, all1587 original scalar slopes, symmetry/rounded-Gram factor consistency, exact-rational selected factor inner products, same coefficient replay, full original11970/native173/canonical42/floor1440/OR7 obligations and process cleanup. A partial model is not a full Hessian, a convex-program guarantee or a real parameter feasibility/quality admission. Do not auto-run any solve or subsequent batch.',worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=64<<20,maximum_partial_models=1,maximum_squared_rows=69,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False))
    lines=['# E436 曲率模型执行器准备与真实数据预检','',
        '**执行器已准备完成；本轮未构建新Gram/Hessian或曲率模型，也未求解或生成新点。**','',
        '- 覆盖全部57个面部MSE/方差能量与12个既有旋转失败量。',
        f'- 69×23=1587个残差投影斜率均满足原数值核对门槛；最大绝对差{r["maximum_slope_error"]:.6g}，最大误差/原数值门槛{r["maximum_slope_error_over_original_numeric_gate"]:.6g}。科学验收容差仍为零。',
        '- 69个平方量在同一份已有系数上的投影平方项已回读；原16处超界均仍可由二次残差诊断提前标出。',
        '- 面部部分保存精确实数线性算子和二次恒等式定义；数值因子的中心化、差分、归约舍入单列。不能把Float64矩阵称为原算子的精确实数系数。',
        '- 旋转部分只准备Gauss-Newton残差近似；SO3几何余项及参数到输出的非线性余项仍未建模。',
        '- Gram的精确实数半正定性来自残差因子恒等式；舍入后的Float64 Gram只是数值诊断，不能单独作为精确半正定证书。','',
        f'真实预检CPU{r["CPU_seconds"]:.3f}秒，RSS峰值{r["CPU_peak_RSS_bytes"]/2**20:.1f}MiB，父监督{out["parent_seconds"]:.3f}秒，原进程/Job/物理句柄关闭。未打开参数大图。','',
        '实际69模型构建/写入分支尚未运行，本轮只检查其语法和受控入口；未来构建后仍须独立回读因子、矩阵、原斜率和同一系数重放，不能把预检当作实际构建验收。','',
        '下一步为一次CPU模型构建：工作最多180秒、父监督210秒、RSS2GiB、输出64MiB；保留全部原11970物理侧、173指标、42区域、1440下限及7OR/13680候选。只构建局部诊断模型，不自动求解。','',
        '带正下限的能量约束及OR义务不保证问题凸；也未新增安全半径、容差或见证。原9个精确系数边界失败保持。真实质量147/173未重测，未训练，论文正文未修改。','']
    with (p.OUT/'preparation_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E436_69_CURVATURE_EXECUTOR_PREPARATION_DELIVERED',startup_acceptance_binding=ready,independent_preparation_binding=independent,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/preparation_summary_zh.md')['binding'],real_slope_pairs=1587,scalar_fixed_existing_coeff_replays=69,actual_Gram_constructions=0,actual_partial_model_constructions=0,actual_build_path_runtime_exercised=False,original16_quadratic_violations=r['original16_quadratic_violations'],original_quality='147/173',real_quality_reevaluated=False,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    notice=('> **2026-10-19 E436曲率模型执行器准备完成**：57面部平方量+12旋转失败量，69×23=1587真实残差斜率满足原数值核对门槛；69组既有系数平方项独立回读，原16处超界仍被标出。面部精确实数代数与Float64舍入分开，旋转仅Gauss-Newton；原11970/173/42/1440/7OR保留。本轮无Gram/Hessian构建、模型写入、求解、点或GPU；实际构建分支尚未运行。CPU7.047秒、资源闭，真实质量147/173未重测。下一单次CPU构建69局部诊断模型并独立回读，不自动求解。见[执行器与真实预检](logs/e436_curvature_model_preparation_20261019/preparation_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E436曲率模型执行器准备完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-436 |' not in body,'Unique ledger');pos=body.index('| E-435 |')
    row='| E-436 | 69局部曲率模型执行器准备 | 57面部+12旋转/23方向/1587斜率/既有系数重放 | 原门保持，16超界被标出；本轮未构建Gram/模型 | [真实预检](../logs/e436_curvature_model_preparation_20261019/preparation_summary_zh.md) | 实际构建分支未运行；非全局二阶或真实质量证据 | 下一CPU一次69模型构建与独立回读，无求解 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(res.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E436_PREPARATION_AND_WORKBENCH_RECORDED',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_sources_and_saved_proxy_and_manuscripts_unchanged=True,no_actual_Gram_or_model=not (p.OUT/'actual_consumed_v1.json').exists()))
    c.framework_free();print(json.dumps(dict(status='PASS_E436_PREPARATION_DELIVERED',receipt=receipt)),flush=True)

if __name__=='__main__':main()
