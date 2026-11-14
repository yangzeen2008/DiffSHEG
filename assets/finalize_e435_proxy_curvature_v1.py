# coding: utf-8
"""Independent serialized residual identities and next CPU model preparation."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import collections,json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e435_proxy_curvature_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e435_proxy_curvature_v1.py'

def unpack(v):return F(int(v['numerator']),int(v['denominator']))
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');old=p.prior.load('CPU_plan_v1.json')
    c.require(out['status']=='PASS_E435_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and review['status']=='PASS_E435_EXISTING_PROXY_EXACT_CURVATURE_ACCOUNTING' and review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30 and review['parameter_map_open_attempts']==[],'Completed bounded CPU audit')
    exited=closed(out['owned_cleanup']);c.require(exited,'Original worker exited and resource handles closed')
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r)
    raw_binding=review['raw_residual_binding'];c.require(c.snapshot(raw_binding['path'])['binding']==raw_binding,'Actual serialized residual archive SHA');raw=arrays(raw_binding['path'])
    model=p.read(old['inputs']['model']['binding']['path']);matrix=arrays(old['inputs']['arrays']['binding']['path'])['primitive_response'][1];coefficients=p.read(old['inputs']['candidate']['binding']['path'])['x'];original=p.read(p.PRE+'metric_and_primitive_diagnostics_v1.json');failure=p.read(p.PRE+'proxy_curvature_and_guard_failures_v1.json')
    required={r['original_side_index']//2 for r in failure['physical_failed_sides']};seen=set();results=[];face_count=0;face_relative_max=F(0);total_coordinates=0
    for row in review['physical_failure_decompositions']:
        c.require(time.monotonic()-began<90,'Independent CPU90sec')
        i=row['primitive_index'];c.require(i in required and i not in seen,'Exactly existing failure set');seen.add(i)
        a=raw[f'anchor_residual_{i}'][1];b=raw[f'proxy_residual_{i}'][1];d=raw[f'analytic_projected_residual_{i}'][1];n=row['denominator'];c.require(len(a)==len(b)==len(d)==row['coordinates'],'Full serialized residual coordinates')
        aa=[F(float(v)) for v in a];bb=[F(float(v)) for v in b];dd=[F(float(v)) for v in d];delta=[v-u for u,v in zip(aa,bb)]
        e0=sum((v*v for v in aa),F(0))/n;e1=sum((v*v for v in bb),F(0))/n
        tangent=2*sum((u*v for u,v in zip(aa,dd)),F(0))/n
        geometry=2*sum((u*(v-w) for u,v,w in zip(aa,delta,dd)),F(0))/n
        q_observed=sum((v*v for v in delta),F(0))/n;q_linear=sum((v*v for v in dd),F(0))/n
        stored0=F(model['primitive_rows'][i]['base']);stored1=F(original['all5985_primitive_comparisons'][i]['physical_output_proxy_value'])
        slope=sum((F(matrix[i*23+j])*F(coefficients[j]) for j in range(23)),F(0))
        pieces=dict(anchor_exact_residual_energy=e0,proxy_exact_residual_energy=e1,analytic_residual_energy_derivative=tangent,observed_residual_change_squared=q_observed,nonlinear_residual_cross_term=geometry,analytic_projection_minus_archived_slope=tangent-slope,serialized_reduction_shift=(stored1-e1)+(e0-stored0),observed_proxy_minus_exact_affine=stored1-stored0-slope)
        c.require({k:pack(v) for k,v in pieces.items()}==row['pieces_exact'],'All exact reported identities independently reproduced')
        total=pieces['observed_proxy_minus_exact_affine'];c.require(total==q_observed+geometry+pieces['analytic_projection_minus_archived_slope']+pieces['serialized_reduction_shift'],'Exact complete debt accounting')
        cap=F(D(model['primitive_rows'][i]['upper_exact']));affine_excess=stored0+slope-cap;actual_excess=stored1-cap
        c.require(affine_excess==unpack(row['affine_excess_exact']) and actual_excess==unpack(row['physical_excess_exact'])>0,'Original upper bound and exact positive excess')
        # This uses ||analytic projected residual||^2, NOT the observed finite
        # residual change. It is available from an anchor residual Jacobian.
        quadratic_model_excess=affine_excess+q_linear
        if row['coordinate_map']=='linear_face_before_float_rounding':
            face_count+=1;face_relative_max=max(face_relative_max,abs(total-q_observed)/q_observed)
        results.append(dict(primitive_index=i,key=row['key'],coordinate_map=row['coordinate_map'],stored_affine_excess_exact=pack(affine_excess),stored_affine_excess_float=float(affine_excess),physical_proxy_excess_float=float(actual_excess),analytic_linear_residual_norm_squared_exact=pack(q_linear),analytic_linear_residual_norm_squared_float=float(q_linear),affine_plus_analytic_quadratic_excess_exact=pack(quadratic_model_excess),affine_plus_analytic_quadratic_excess_float=float(quadratic_model_excess),quadratic_model_flags_same_side=quadratic_model_excess>0,nonlinear_geometry_cross_float=float(geometry),observed_residual_change_squared_float=float(q_observed),not_a_solved_candidate_or_global_remainder_bound=True))
        total_coordinates+=len(a)
    c.require(seen==required and len(results)==16 and face_count==4,'Exact16 failures,4 face and12 SO3')
    branches=review['new_native_failure_branch_reviews'];c.require(len(branches)==12,'All12 new native failures')
    abs_rows=[r for r in branches if r['kind']=='native_absolute_amplitude_error'];peak_rows=[r for r in branches if r['kind']=='native_maximum_adjacent_angle']
    native={r['metric']:r for r in model['native173_original_direct_guards']}
    for r in abs_rows:
        guard=native[r['metric']];c.require(r['target_amplitude']==guard['target_amplitude'] and r['anchor_amplitude']==guard['current_amplitude'],'Original abs branch source')
        s0=int(r['anchor_amplitude']>r['target_amplitude'])-int(r['anchor_amplitude']<r['target_amplitude']);s1=int(r['proxy_amplitude']>r['target_amplitude'])-int(r['proxy_amplitude']<r['target_amplitude'])
        c.require((s0,s1)==(r['anchor_abs_sign'],r['proxy_abs_sign']) and r['endpoint_abs_branch_changed']==(s0!=s1),'Exact endpoint abs signs')
    c.require(len(abs_rows)==7 and not any(r['endpoint_abs_branch_changed'] for r in abs_rows) and len(peak_rows)==4 and all(r['anchor_active_cells']==r['proxy_active_cells']==[dict(frame_to=50,joint_index=27)] for r in peak_rows),'Seven unchanged abs signs and four unchanged endpoint argmax sets')
    overlap=sum(r['also_original_exact9_boundary_failure'] for r in review['physical_failure_decompositions'])
    quadratic_flags=sum(r['quadratic_model_flags_same_side'] for r in results)
    diagnostics=p.save('independent_curvature_and_quadratic_screen_v1.json',dict(status='PASS_E435_EXACT_RESIDUAL_DEBTS_INDEPENDENTLY_REPRODUCED',source_binding=c.snapshot(SOURCE)['binding'],raw_residual_binding=raw_binding,full_residual_coordinates_checked=total_coordinates,exact_decompositions=16,face_squared_rows=4,SO3_squared_rows=12,face_max_relative_gap_between_total_remainder_and_observed_quadratic=float(face_relative_max),seven_abs_endpoint_signs_unchanged=True,four_peak_endpoint_active_sets_unchanged=True,peak_endpoint_cell=dict(frame_to=50,joint_index=27,joint_name='LArm1'),intermediate_path_branches_unobserved=True,old_exact_boundary_failure_overlap=overlap,other_finite_physical_failed_sides=16-overlap,affine_plus_analytic_residual_quadratic_flags=quadratic_flags,quadratic_diagnostic_rows=results,analytic_projection_uses_observed_saved_output_displacement=True,full23_residual_Jacobian_not_built=True,no_claim_of_safe_parameter_radius_or_nonlinear_network_fidelity=True,original_worker_exit=exited,CPU_seconds=time.monotonic()-began,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0))
    face_primitives=[r['index'] for r in model['primitive_rows'] if (r['family']=='MSE' and r['key'].startswith('component_mse/face_')) or (r['family']=='amplitude_energy' and r['key'].startswith('face_temporal'))]
    rotation_failures=[r['primitive_index'] for r in results if r['coordinate_map']=='SO3_Exp_Log']
    c.require(len(face_primitives)==57 and len(rotation_failures)==12,'Minimal face-quadratic and observed rotation-residual preparation coverage')
    future=p.save('next_CPU_curvature_model_preparation_scope_v1.json',dict(status='PREPARED_CPU_MODEL_EXECUTOR_PREPARATION_NO_SOLVE_OR_POINT',original_plan_binding=c.snapshot(p.prior.NS+'/CPU_plan_v1.json')['binding'],saved_proxy_binding=plan['saved_proxy']['binding'],curvature_review_binding=diagnostics,face_squared_primitive_indices=face_primitives,observed_SO3_failure_primitive_indices=rotation_failures,scope='Prepare a bounded CPU-only model-building executor from the existing23 genuine output JVPs at the unchanged anchor. For all57 face MSE/variance energies, bind original masks/statistics/centering and exact real quadratic expressions in23 coefficients, including constant,linear and PSD Gram terms; preserve floating-reduction differences separately. For the12 observed SO3 failed squared primitives, prepare residual-Jacobian Gauss-Newton quadratic diagnostics using the existing analytic physical Exp/Log calculus, not a full second-order or globally safe model. Verify original bases/slopes and replay the SAME saved coefficient vector against analytic quadratic predictions and existing output-proxy values before any new candidate is proposed. Do not fit or pad curvature from observed finite residuals. Preserve the full11970 original physical sides/native173/canonical42/floors1440/7OR and intrinsic nonnegative constraints. All other curvature and parameter-to-output remainders remain unknown; a partial quadratic model cannot admit a real point. Current next stage is executor preparation/preflight only, not new Gram/Hessian construction or solve. No new coefficient vector, proxy/parameter point, LP/QP/nonlinear solve, radius/step/witness search, parameter-map read, AD/GPU/network/update/training/holdout.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,new_Gram_or_quadratic_model_constructions_this_stage=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,automatic_retries=0,training_authorized=False))
    lines=['# E435 现有输出代理的曲率来源','',
        '16处物理超界已逐项拆解，恒等式在序列化残差的精确有理运算下成立。没有生成新输出、改系数、求解或使用GPU。','',
        f'- 4处面部MSE/方差能量：遗漏正二次项几乎解释全部仿射预测差，最大相对差{float(face_relative_max):.3g}；这是误差来源诊断，不是新增验收容差。',
        '- 12处旋转相关量：同时存在残差平方项和Exp/Log非线性残差交叉项，不能把旋转变换整体当作精确二次函数。',
        f'- 用“原仿射能量＋解析线性残差的平方项”作只读诊断，能提前标出同样的{quadratic_flags}/16处上界超界。该平方项来自起点解析投影，不是用已观测有限残差拟合。尚未构建23方向的完整残差Jacobian或二次模型。',
        '- 7个新增幅度失败在起点和代理处的绝对值符号一致；4个峰值失败的最大值位置也一致，均为frame_to=50、joint_index=27。未观测中间路径，不能断言路径从未切换分支。',
        f'- 16处物理超界中，{overlap}处对应原9个精确边界失败，另{16-overlap}处是有限代理新增的物理超界；原9处精确失败仍全部保留。','',
        '分解使用 E1-E0-旧仿射斜率 = ||残差变化||²/N + 2<起点残差,残差变化-解析线性投影>/N + 解析投影与旧斜率差 + 序列化归约差。每项单独保存，舍入和后端差异没有吞入物理曲率。','',
        '下一最小步骤：仅CPU准备已有23方向上的曲率模型执行器。覆盖全部57个面部平方量的代数二次结构，并为12个已观测旋转失败量准备Gauss-Newton残差模型；原173/42/1440/7OR和11970物理侧继续保留。不得把部分模型当成完整二阶模型或真实网络可行性证明。准备阶段不构建新Gram/Hessian、不求解、不构造点。','',
        f'CPU{review["CPU_seconds"]:.3f}秒，RSS峰值{review["CPU_peak_RSS_bytes"]/2**20:.1f}MiB；原进程/Job/物理句柄关闭。代理仍154/173、34/42且未通过保护；真实模型147/173未重测，未训练，论文正文未修改。','',
        '| 物理量 | 实际代理超界 | 解析平方项加入后预测超界 |','|---|---:|---:|']
    for r in results:lines.append(f'| {r["key"]} | {r["physical_proxy_excess_float"]:.10g} | {r["affine_plus_analytic_quadratic_excess_float"]:.10g} |')
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E435_EXISTING_PROXY_CURVATURE_SOURCE_AUDIT_DELIVERED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=diagnostics,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],exact_physical_debt_decompositions=16,face_squared_rows=4,SO3_squared_rows=12,affine_plus_analytic_quadratic_flags=quadratic_flags,seven_abs_endpoint_signs_unchanged=True,four_peak_endpoint_sets_unchanged=True,original_quality='147/173',real_quality_reevaluated=False,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,new_updates=0,paper_files_edited=False,training_authorized=False))
    notice=(f'> **2026-10-19 E435现有代理曲率来源审查完成**：16处超界精确残差分解独立复核；4面部平方量的预测缺口几乎全由遗漏正二次项解释，12旋转量还需Exp/Log几何余项。原仿射量加解析线性残差平方项可提前标出{quadratic_flags}/16处超界，非修正候选或全局余项界；7幅度符号、4峰值位置在两个端点未变，中间路径未知。原9精确失败保留，无新点/求解/AD/GPU/训练；真实质量147/173未重测。下一只CPU准备57面部二次量和12旋转Gauss-Newton诊断执行器，保留全部原门。见[曲率分解](logs/e435_proxy_curvature_audit_20261019/result_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E435现有代理曲率来源审查完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-435 |' not in body,'Unique ledger');pos=body.index('| E-434 |')
    row=f'| E-435 | 现有16超界的残差曲率来源 | 精确恒等式/4面部与12旋转/12新增原生失败分支 | 解析平方项标出{quadratic_flags}/16；7绝对值符号和4峰位置端点未变 | [分解结果](../logs/e435_proxy_curvature_audit_20261019/result_summary_zh.md) | 非全局二阶/真实质量证据；147/173未重测，无新点求解GPU | 下一仅CPU准备局部曲率模型执行器 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(res.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for r in plan['inputs']+plan['sources']+plan['protected']:c.verify(r)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E435_CURVATURE_AUDIT_AND_WORKBENCH_RECORDED',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_sources_and_saved_proxy_and_manuscripts_unchanged=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E435_CURVATURE_AUDIT_DELIVERED',receipt=receipt,quadratic_flags=quadratic_flags)),flush=True)

if __name__=='__main__':main()
