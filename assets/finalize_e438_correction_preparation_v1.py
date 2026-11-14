# coding: utf-8
"""Read-only independent preflight admission; never invoke SLSQP."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e438_curvature_correction_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e438_correction_preparation_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');r=p.load('preflight_CPU_review_v1.json');out=p.load('preflight_CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(r['status']=='PASS_E438_REAL_OLD_COEFFICIENT_PROPOSAL_PREFLIGHT_NO_SOLVE' and out['status']=='PASS_E438_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and r['solver_calls']==0 and r['CPU_seconds']<90 and out['parent_seconds']<110 and r['CPU_peak_RSS_bytes']<2<<30 and r['parameter_map_open_attempts']==[],'Bounded real preflight without any solve')
    exited=closed(out['owned_cleanup']);c.require(exited,'Original CPU process exited and all native handles closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    model=p.read(scope['original_full_model_binding']['path']);partial=p.read(scope['actual69_model_binding']['path']);data=arrays(scope['original_full_arrays_binding']['path']);A=data['primitive_response'][1];factors=arrays(scope['actual69_factor_binding']['path']);x=p.read(scope['original23_coefficients_binding']['path'])['x'];xf=[F(v) for v in x];nz=[(j,v) for j,v in enumerate(xf) if v];lookup={row['primitive_index']:row for row in partial['rows']}
    exact=p.read(r['exact_review_binding']['path']);c.require(c.snapshot(r['exact_review_binding']['path'])['binding']==r['exact_review_binding'] and exact['coefficients']==x,'Original23 coefficients and durable exact review')
    callback=arrays(p.NS+'/preflight_real_constraint_values_and_jacobian_v1.npz');slack=callback['old_constraint_slacks'][1];jac=callback['old_constraint_Jacobian'][1];scale=callback['primitive_binary_scales'][1];sigma=callback['single_binary_coefficient_scale'][1][0];or_scale=callback['OR_binary_scales'][1]
    c.require(callback['old_coefficients'][1].tolist()==x and callback['old_constraint_Jacobian'][0]==(11977,23) and len(slack)==11977 and all(v>0 and math.frexp(v)[0]==.5 for v in scale) and sigma>0 and math.frexp(sigma)[0]==.5,'Saved callback shapes and positive binary unit scales')
    check={(row['primitive_index'],row['direction_index']):row for row in r['all1587_factor_gradient_checks']};c.require(len(check)==1587,'All69x23 factor gradients')
    derivative_components=0
    for i in range(5985):
        if i%128==0:c.require(time.monotonic()-began<90,'Independent CPU90sec')
        for j in range(23):
            if i in lookup:
                entry=check[i,j];g=entry['analytic_factor_gradient'];c.require(abs(g-entry['independent_reduction'])==entry['numeric_error']<=entry['numeric_limit'],'Independent factor gradient reduction record')
                gram=factors[f'Gram_float64_diagnostic_{i}'][1];linear=factors[f'linear_float64_{i}'][1];want=linear[j]+2*math.fsum(gram[j*23+k]*x[k] for k in range(23));c.require(abs(g-want)<=1e-8+1e-7*abs(want),'Factor derivative agrees with existing independently admitted quadratic coefficient diagnostics')
            else:g=A[i*23+j]
            c.require(jac[(2*i)*23+j]==-g*scale[i]*sigma and jac[(2*i+1)*23+j]==g*scale[i]*sigma,'All11970 side derivative signs and exact binary-unit chain rules');derivative_components+=2
    values=[];bad=[];negative=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:c.require(time.monotonic()-began<90,'Independent exact checker90sec')
        if i in lookup:
            a=factors[f'anchor_residual_{i}'][1];J=factors[f'residual_jacobian_{i}'][1];energy=F(0)
            for k,v in enumerate(a):
                if k%1024==0:c.require(time.monotonic()-began<90,'Independent exact factor budget')
                residual=F(float(v))+sum((F(float(J[k*23+j]))*w for j,w in nz),F(0));energy+=residual**2
            value=energy/lookup[i]['normalization_denominator']
        else:value=F(row['base'])+sum((F(float(A[i*23+j]))*w for j,w in nz),F(0))
        values.append(value)
        if row['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=row['key'],value_float=float(value),unmodeled_curvature=True))
        for side,amount in ((2*i,value-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-value)):
            if amount>0:bad.append(dict(original_side_index=side,key=row['key'],family=row['family'],excess_numerator=str(amount.numerator),excess_denominator=str(amount.denominator),excess_float=float(amount)))
    c.require(bad==exact['violations'] and negative==exact['negative_unmodeled_affine_energies'],'All mixed11970 exact bound decisions independently reproduced')
    OR=[]
    for k,g in enumerate(model['existential_obligations']):
        ids=g['candidate_primitive_indices'];vs=[values[i] for i in ids];bound=F(D(g['bound_exact']));ge=g['operator']=='some_cell_ge';count=sum(v>=bound for v in vs) if ge else sum(v<=bound for v in vs);OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(ids),satisfying_count=count,passed=count>0,witness_selected=False))
        extreme=max(vs) if ge else min(vs);active=[i for i,v in zip(ids,vs) if v==extreme];sign=1 if ge else -1
        # At this real old vector the seven exact extrema are unique. Do not
        # simulate a tie, select a future witness, or claim tie runtime coverage.
        c.require(len(active)==1 and r['OR_endpoint_records'][k]['tied_active_count']==1,'Same real OR endpoint branch')
        for j in range(23):c.require(jac[(11970+k)*23+j]==sign*A[active[0]*23+j]*sigma*or_scale[k],'All7 OR endpoint Jacobians independently checked')
    c.require(OR==exact['all_OR_groups'] and sum(g['candidate_count'] for g in OR)==13680,'All original7 OR obligations and13680 alternatives')
    floor_pass=sum(values[row['primitive_index']]>=F(row['original_floor']['required_raw_floor']) for row in model['original1440_floor_links']);c.require(floor_pass==exact['passed_exact_floor1440'] and len(model['original1440_floor_links'])==1440,'Original1440 floors independently checked')
    c.require(len(model['native173_original_direct_guards'])==len(exact['all173_surrogate_native_guards'])==173 and len(model['canonical42_original_direct_guards'])==len(exact['canonical42_surrogate'])==42 and not exact['real_quality_evaluated'] and not exact['real_parameter_admitted'],'Surrogate-only original native/region coverage')
    c.require(len(bad)==26 and len(negative)==9 and not exact['exact_mixed_surrogate_passed'],'Real old coefficient rejected, no fake successful callback')
    source_tree=ast.parse((ROOT/p.SOURCE).read_bytes());minimize_calls=[n for n in ast.walk(source_tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='minimize'];c.require(len(minimize_calls)==1 and not (p.OUT/'actual_consumed_v1.json').exists(),'One static optimizer call path and no executed solve')
    independent=p.save('independent_preparation_review_v1.json',dict(status='PASS_E438_CONCRETE_ONE_SOLVE_PROTOCOL_REAL_PREFLIGHT_ADMITTED',source_binding=c.snapshot(SOURCE)['binding'],preflight_review_binding=c.snapshot(p.NS+'/preflight_CPU_review_v1.json')['binding'],old_coefficients_binding=scope['original23_coefficients_binding'],independent_exact_bound_sides=11970,exact_mixed_side_failures=26,unknown_curvature_negative_affine_energies=9,original_constraint_Jacobian_components_checked=derivative_components,OR_Jacobian_components_checked=161,original_OR_alternatives_checked=13680,original_floor_rows_checked=1440,all1587_factor_gradients_checked=True,original_worker_exit=exited,solver_invocations=0,OR_tie_branch_runtime_exercised=False,nonsmooth_OR_has_no_global_solver_guarantee=True,negative_affine_energy_is_not_negative_real_energy=True,CPU_seconds=time.monotonic()-began,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0))
    ready=p.save('startup_acceptance_v1.json',dict(status='PASS_E438_PREPARED_ONE_LOCAL_CORRECTION_NO_SOLVE',plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],independent_preparation_binding=independent,original_cleanup_binding=c.snapshot(p.NS+'/preflight_CPU_outcome_v1.json')['binding'],executor_binding=c.snapshot(p.SOURCE)['binding'],problem_and_exact_checker_binding=c.snapshot(p.HELPER)['binding'],future_single_command='.venv/Scripts/python.exe -B -X utf8 assets/prepare_e438_curvature_correction_v1.py --run',actual_optimizer_call_runtime_exercised=False,OR_tied_active_branch_not_runtime_exercised=True,new_candidate_created=False))
    future=p.save('next_CPU_single_curvature_proposal_scope_v1.json',dict(status='PREPARED_ONE_LOCAL_MIXED_CURVATURE_PROPOSAL_NO_PROXY_OR_PARAMETER_POINT',startup_acceptance_binding=ready,CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],scope='Run the frozen executor ONCE: SLSQP with explicit objective/constraint Jacobians, maxiter100/ftol1e-12, solver120sec within worker180sec and parent210sec, RSS2GiB, output32MiB. Initial vector is exactly archived23 coefficients. Objective is nearest old coefficient vector in one global binary coefficient unit; not parameter norm. All11970 mixed surrogate bounds and7 dynamic full-alternative OR constraints remain, with no permanent/postselected witness, negative-energy clipping, cap/tolerance relaxation, new Gram, curvature fit, additional solve or retry. After one solver return, save its one returned vector and independently check exact-real serialized factor/affine11970 sides, all native173 surrogate/42/floor1440/7OR13680 obligations. Optimizer numeric success cannot admit the vector. If no exact candidate is obtained, record inconclusive/local failure without an infeasibility claim or retry. The2856 unmodeled squared rows retain affine positivity as a LOCAL SURROGATE restriction; the9 old negative affine energies were positive in the prior physical proxy, so failures of those planes or local optimizer failures do not prove physical infeasibility. No output proxy or parameter point is generated in this run, even on surrogate success. Any later proposal needs a separately bounded full physical-output/native proxy review, then actual network validation, before quality/training claims. No GPU/network/AD/parameter-map read/update/training/holdout or automatic subsequent batch.',solver_method='SLSQP',solver_options=plan['solver_options'],maximum_solver_calls=1,solver_seconds=120,worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,new_output_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,scientific_tolerance=0,automatic_retries=0,training_authorized=False))
    lines=['# E438 单次CPU曲率修正求解准备','',
        '**执行器和原系数真实预检完成；本轮没有调用求解器或生成新系数/点。**','',
        '- 固定SLSQP单次局部求解，maxiter=100、ftol=1e-12；目标是尽量少改动旧系数，使用单一二进制系数单位，不把系数距离解释为参数更新范数。',
        '- 69个平方量使用已验收残差因子值及显式导数；其余2856平方量和3060原面部坐标保留仿射表达。全部11970上下界和7组动态OR均进入求解器，正下限不省略，负仿射能量不截零。',
        '- OR每次检查所有原候选，以极值和并列梯度平均求导，不固定见证。当前旧系数下7组极值唯一；并列分支尚未运行，局部求解不保证全局可行或最优。',
        '- 数值求解只使用固定正二进制行缩放，所有原科学界值和零验收容差保持。精确验收仍用原Decimal界值与序列化因子的有理运算。','',
        '真实预检独立核对1587个因子梯度、11970侧的275310个导数组件、7OR的161个导数组件及13680候选、原1440下限。旧系数正确被拒绝：混合代理26侧失败，包含16个曲率模型上界、9个未建模能量的负仿射值、1个微小原面部下界残差。','',
        '这9个负仿射能量此前在真实物理输出代理中已是正值。本局部模型对未建模量保留的仿射非负条件可能过于保守；它们失败不是实际负物理能量，SLSQP失败也不能当作真实问题无解的证明。','',
        '实际优化器调用分支本轮未运行，不声称已有新候选。未来一次求解后，只保存唯一返回的系数并做完整精确混合代理复核；成功也不自动生成输出或参数点，失败不重试、不放宽界值。','',
        f'预检CPU{r["CPU_seconds"]:.3f}秒，RSS{r["CPU_peak_RSS_bytes"]/2**20:.1f}MiB、父监督{out["parent_seconds"]:.3f}秒；原进程/Job/句柄关闭。未来求解最多120秒、CPU工作180秒、父监督210秒、RSS2GiB。','',
        '原9个精确仿射边界失败记录保留。真实模型147/173未重测、未训练，论文正文未修改。任何以后返回的候选，都仍需独立完整物理输出代理和真实网络验证。','']
    with (p.OUT/'preparation_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E438_ONE_CPU_CORRECTION_EXECUTOR_PREPARATION_DELIVERED_NO_SOLVE',startup_acceptance_binding=ready,independent_preparation_binding=independent,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/preparation_summary_zh.md')['binding'],solver_calls=0,new_coefficients=0,solver_runtime_path_exercised=False,real_preflight_exact_side_failures=26,unknown_curvature_negative_affine_predictions=9,original_quality='147/173',real_quality_reevaluated=False,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    notice=('> **2026-10-19 E438单次CPU曲率修正执行器准备完成**：SLSQP单次、显式导数和最少系数改动目标已固定；全11970混合代理上下界及7OR/13680候选纳入，原173/42/1440和零容差保持。1587因子梯度、275310侧导数组件及161 OR导数组件独立核对，旧系数真实预检26侧失败，正确拒绝。9未建模负仿射能量不是物理负能量；局部失败非无解证明。本轮无求解/新系数/点/GPU/训练，CPU16.594秒、资源闭，真实质量147/173未重测。下一只运行一次冻结CPU求解并精确复核，不自动代理点/真实参数点或重试。见[协议与真实预检](logs/e438_curvature_correction_preparation_20261019/preparation_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E438单次CPU曲率修正执行器准备完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-438 |' not in body,'Unique ledger');pos=body.index('| E-437 |')
    row='| E-438 | 单次曲率修正CPU协议/执行器准备 | 11970混合侧+7OR/显式导数/旧系数精确预检 | 1587梯度与全部约束导数通过；旧系数26侧失败，无求解 | [协议预检](../logs/e438_curvature_correction_preparation_20261019/preparation_summary_zh.md) | 局部代理限制非物理无解；真实质量147/173未重测 | 下一冻结单次CPU提案和精确复核，不自动点/重试 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(res.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E438_CPU_CORRECTION_PREPARATION_AND_WORKBENCH_DELIVERED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_sources_factors_proxy_and_manuscripts_unchanged=True,optimizer_not_started=not (p.OUT/'actual_consumed_v1.json').exists()))
    c.framework_free();print(json.dumps(dict(status='PASS_E438_PREPARATION_DELIVERED',receipt=receipt)),flush=True)

if __name__=='__main__':main()
