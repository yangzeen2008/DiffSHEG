# coding: utf-8
"""Independent scalar/first-direction readback, without a full factor bank."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e443_residual_extension_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e443_residual_extension_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');r=p.load('preflight_CPU_review_v1.json');out=p.load('preflight_CPU_outcome_v1.json');scope=p.read(p.SCOPE);old=p.prior.load('CPU_plan_v1.json')
    c.require(out['status']=='PASS_E443_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and r['status']=='PASS_E443_REAL14_RESIDUAL_SLOPE_PREFLIGHT_NO_MODEL','Real preparation completed')
    c.require(r['CPU_seconds']<180 and out['parent_seconds']<210 and r['CPU_peak_RSS_bytes']<2<<30,'Frozen CPU resource limits')
    for key in ['Gram_constructions','partial_model_constructions','new_coefficients','new_proxy_points','new_parameter_points','new_GPU_calls','new_AD_calls','new_solves','new_updates']:c.require(r[key]==0,'No actual model/Gram/point/solver/network/update')
    c.require(r['parameter_map_open_attempts']==[],'No parameter-map reads');exit_fact=closed(out['owned_cleanup']);c.require(exit_fact,'Original worker physically exited and all handles closed')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    model=p.read(scope['original_model_binding']['path']);previous=p.read(scope['existing69_model_binding']['path']);indices=scope['primitive_indices'];A=arrays(scope['original_arrays_binding']['path'])['primitive_response'][1]
    c.require(plan['indices']==indices and len(set(indices))==14 and len(previous['rows'])==69 and not set(indices)&{v['primitive_index'] for v in previous['rows']},'Fixed14 selection disjoint from original69')
    seen=set();by_pair={};worst=0.
    for record in r['real_residual_slope_checks']:
        i,j=record['primitive_index'],record['direction_index'];c.require(i in indices and 0<=j<23 and (i,j) not in seen,'Unique original row/direction pair');seen.add((i,j));by_pair[i,j]=record
        want=float(A[i*23+j]);error=abs(record['replayed_slope']-want);limit=1e-8+1e-7*abs(want)
        c.require(want.hex()==record['original_slope'].hex() and error==record['error'] and limit==record['numeric_limit'] and error<=limit,'All322 archived scalar slopes and unchanged numerical gates');worst=max(worst,error/limit)
    c.require(len(seen)==r['real_residual_slope_count']==322,'All14x23 real slope checks present')
    b=r['residual_readback_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Actual preflight residual readback digest');raw=arrays(b['path']);c.require(len(raw)==28,'Only14 anchors and14 first-existing-direction vectors, no full factor bank')
    base={v['primitive_index']:v for v in r['anchor_energy_checks']};independent=[];coordinates=0
    for i in indices:
        c.require(time.monotonic()-began<90,'Bounded independent CPU90sec');record=base[i];a_shape,a,dtype=raw[f'anchor_residual_{i}'];d_shape,d,unused=raw[f'first_existing_direction_residual_{i}'];n=record['normalization_denominator']
        c.require(a_shape==d_shape==(3*n,) and len(a)==record['residual_coordinates'] and dtype=='<f8','Full3D residual shape and original normalization')
        if model['primitive_rows'][i]['family']=='transition_energy':c.require(n==1,'Single transition vector normalization')
        elif model['primitive_rows'][i]['family']=='MSE':
            guard=next(g for g in model['native173_original_direct_guards'] if g['metric']==model['primitive_rows'][i]['lineage']['native']);c.require(n==len(guard['group_indices'])*len(guard['committed_endpoints']),'Velocity original support/group normalization')
        else:
            kind,group,span=model['primitive_rows'][i]['key'].split('/');start,stop=map(int,span.split(':'));g=next(v for v in model['native173_original_direct_guards'] if v['kind']=='native_component_MSE' and v['component']=='gesture_pose' and v['group']==group)
            c.require(n==(stop-start)**2*len(g['group_indices']),'All ordered amplitude pairs and original group normalization')
        energy=math.fsum(float(v)*float(v) for v in a)/n;projected=2*math.fsum(float(u)*float(v) for u,v in zip(a,d))/n
        c.require(energy.hex()==record['residual_base_energy'].hex() and projected.hex()==by_pair[i,0]['replayed_slope'].hex(),'Independent all-coordinate first-direction energy and dot-product readback')
        want=model['primitive_rows'][i]['base'];c.require(want==record['original_base'] and record['numeric_limit']==1e-10+1e-9*abs(want) and abs(energy-want)<=record['numeric_limit'],'All14 anchor energy comparisons under original numerical gate')
        # Small exact-real samples check the serialization interpretation; this
        # is not a claim to have re-read unexported full23-column factors.
        sample_positions=sorted({0,len(a)//2,len(a)-1});exact_dot=sum((F(float(a[k]))*F(float(d[k])) for k in sample_positions),F(0))
        independent.append(dict(primitive_index=i,coordinates=len(a),normalization_denominator=n,base_energy=energy,first_direction_slope=projected,exact_serialized_sample_positions=sample_positions,exact_sample_inner_product_numerator=str(exact_dot.numerator),exact_sample_inner_product_denominator=str(exact_dot.denominator)))
        coordinates+=len(a)
    c.require(worst==r['maximum_slope_error_over_original_numeric_gate'],'Scalar slope summary exactly reproduced')
    tree=ast.parse((ROOT/p.SOURCE).read_bytes());worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker');guarded=[n for n in worker.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='actual']
    stacks=[n for n in ast.walk(worker) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='stack'];guarded_stacks=[n for node in guarded for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='stack']
    c.require(len(stacks)==len(guarded_stacks)==1,'Full factor-bank construction occurs only in unexecuted actual branch')
    c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('minimize','linprog','build_diagnostic_model')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','make_dual','dual_level','step'))) for n in ast.walk(tree)),'No optimizer/AD/Gram builder path')
    c.require(not any(f.name.startswith('actual_') for f in p.OUT.iterdir()),'No actual extension phase consumed or exported')
    c.require(len(model['primitive_rows'])==5985 and len(model['conjunctive_rhs_exact'])==11970 and len(model['native173_original_direct_guards'])==173 and len(model['canonical42_original_direct_guards'])==42 and len(model['original1440_floor_links'])==1440 and len(model['existential_obligations'])==7 and sum(len(v['candidate_primitive_indices']) for v in model['existential_obligations'])==13680,'Original scientific obligations preserved')
    failed=p.read(scope['exact_review_binding']['path']);c.require(not failed['exact_mixed_surrogate_passed'] and len(failed['violations'])==20 and any(v['family']=='raw_face' and v['original_side_index']%2==1 for v in failed['violations']),'Previous20-side rejection and raw-face lower failure unchanged')
    independent_binding=p.save('independent_preparation_review_v1.json',dict(status='PASS_E443_REAL14_EXTENSION_PREFLIGHT_INDEPENDENT_READBACK',source_binding=c.snapshot(SOURCE)['binding'],all_scalar_slope_pairs=322,full_first_existing_direction_inner_products=14,anchor_energy_reductions=14,residual_coordinates_readback=coordinates,rows=independent,full23_column_factor_readback_not_performed=True,future_factor_export_runtime_exercised=False,original_worker_exit=exit_fact,CPU_seconds=time.monotonic()-began,new_Gram_constructions=0,new_partial_model_exports=0,new_solver_calls=0,new_coefficients=0,new_GPU_calls=0,new_AD_calls=0))
    ready=p.save('startup_acceptance_v1.json',dict(status='PASS_E443_PREPARED14_EXTENSION_NO_MODEL_BUILT',plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],preflight_review_binding=c.snapshot(p.NS+'/preflight_CPU_review_v1.json')['binding'],preflight_outcome_binding=c.snapshot(p.NS+'/preflight_CPU_outcome_v1.json')['binding'],independent_preparation_binding=independent_binding,executor_binding=c.snapshot(p.SOURCE)['binding'],future_single_build_command='.venv/Scripts/python.exe -B -X utf8 assets/prepare_e443_residual_extension_v1.py --run',actual_model_build_started=False,new_Gram_constructions=0,not_solver_or_real_quality_admission=True))
    future=p.save('next_single_CPU14_extension_build_scope_v1.json',dict(status='PREPARED_ONE_CPU14_FACTOR_BUILD_AND83_ROW_REFERENCE_NO_SOLVE',startup_acceptance_binding=ready,CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],scope='Run prepared CPU builder ONCE for exactly14 residual-factor extensions using original anchor and23 saved observed output JVP columns. Export14 anchor/Jacobian/linear-factor diagnostics and one83-row model reference that keeps original69 rows and their immutable factor archive unchanged. No new Gram/Hessian; serialized factors define exact-real squared-norm algebra but all14 SO3 residual models remain local Gauss-Newton approximations, not exact physical or network curvature. Independently read back full14 factor shapes/layouts/normalizations, all322 archived anchor slopes and linear factors, and unchanged69 references; retain all original11970 bounds/native173/42/floor1440/7OR13680, binary coefficient/row/OR scales and zero scientific tolerance. Model accounting becomes83 modeled squared/2842 unknown squared/3060 raw face. Do not infer that the prior20 failed sides,11 negative affine predictions or original raw-face floor are repaired without a separately scoped point review. No optimizer, continuation/retry, changed coefficient vector, physical proxy or parameter point, coefficient/radius/margin/witness search, parameter-map reads, new network derivatives, GPU/AD/update/training/holdout. Preserve original deadline STOP and trace. No automatic solve or next batch.',worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=64<<20,maximum_new_factor_rows=14,maximum_total_model_rows=83,new_Gram_constructions=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False))
    lines=['# E443 剩余14项残差模型执行器准备','',
        '**14项的原锚点与已有23方向斜率核对通过；本轮没有导出新模型、构建Gram或启动求解。**','',
        '- 固定覆盖11项相邻旋转能量、2项动作幅度能量、1项右手指速度MSE，均来自上次最后接受点的精确失败集合，不另选方向、步长或权重。',
        f'- 14个锚点能量和14×23=322个真实存档方向的解析斜率均通过原数值核对门槛；最大斜率绝对差{r["maximum_slope_error"]:.10g}，最大误差/原门槛{worst:.10g}。科学验收容差仍为零。',
        f'- 独立回读全部322个标量与原列的对应关系；另对14个完整锚点及首个已有方向的{coordinates}个残差坐标重新计算能量、内积和归一化。当前只保存这些预检向量，未保存完整23列因子银行，因此不声称完整新因子已建成或全部回读。',
        '- 使用现有锚点和已采集的输出JVP，由原SO3物理残差函数解析计算；没有新增网络回传、有限差分或GPU调用。',
        '- 未来导出只写14项残差因子与线性系数，并引用保留的69项旧模型，合成83项模型目录；剩余未知曲率平方量2842项、原始面部仿射量3060项。无需构建新Gram矩阵。',
        '- 这些新增SO3残差因子仍是局部Gauss-Newton近似。平方范数保证的是所定义近似模型的非负性，不证明真实曲率或物理质量；不得把负仿射预测消失直接记成真实问题修复。',
        '- 所有11970上下界、173指标、42区域、1440下限及7OR/13680候选保留，原二进制单位/缩放不变。上次20侧失败及原面部下限失败完整保留，当前没有新的准入候选。',
        f'- CPU预检{r["CPU_seconds"]:.3f}秒、峰值RSS{r["CPU_peak_RSS_bytes"]/2**20:.1f}MiB、父监督{out["parent_seconds"]:.3f}秒，原进程/Job/物理句柄关闭。真实质量147/173未重测，未训练，论文正文未修改。','',
        '下一步仅单次CPU导出这14项因子和83项模型目录，并独立回读。实际导出分支本轮未运行；不自动继续求解、生成代理输出或真实参数点。','']
    with (p.OUT/'preparation_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E443_14_RESIDUAL_EXTENSION_PREPARED_NO_MODEL_EXPORT',startup_acceptance_binding=ready,independent_preparation_binding=independent_binding,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/preparation_summary_zh.md')['binding'],real_slope_pairs=322,anchor_checks=14,independent_first_direction_residual_coordinates=coordinates,actual_extended_model_exports=0,actual_Gram_constructions=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,original_quality='147/173',real_quality_reevaluated=False,training_authorized=False,paper_files_edited=False))
    notice='> **2026-10-19 E443剩余14项残差模型执行器准备完成**：11过渡能量+2幅度能量+1手指速度MSE，14锚点能量与322个已有方向解析斜率通过原门槛；独立回读标量及14组首方向残差。拟只导出因子并保留原69项，组成83项目录，无需新Gram；SO3仍仅局部Gauss-Newton近似。上次20侧和面部下限失败保留，未取得新准入候选。本轮无新模型/Gram/求解/系数/代理或参数点/GPU/训练，真实147/173未重测。下一仅单次CPU因子导出和独立回读。见[准备与真实预检](logs/e443_residual_extension_preparation_20261019/preparation_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E443剩余14项残差模型执行器准备完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-443 |' not in body,'Unique ledger');pos=body.index('| E-442 |')
    row='| E-443 | 14项残差扩充执行器准备 | 11过渡+2幅度+1速度/14锚点/322原方向斜率 | 原门通过、14组首方向完整残差独立回读；未导出扩充模型 | [真实预检与边界](../logs/e443_residual_extension_preparation_20261019/preparation_summary_zh.md) | 无新Gram/求解/系数/点/GPU；旧20侧失败保持，真实147/173未重测 | 下一仅CPU导出14因子及83项目录并独立回读，不自动求解 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for path in [p.SOURCE,SOURCE]:ast.parse((ROOT/path).read_bytes())
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row)
    c.require(not any(f.name.startswith('actual_') for f in p.OUT.iterdir()),'Actual export not started')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E443_PREPARATION_AND_WORKBENCH_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original69_factors_scientific_inputs_coefficients_STOP_trace_and_manuscripts_unchanged=True,no_actual_model_export=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E443_PREPARATION_DELIVERED_NO_MODEL_EXPORT',receipt=receipt,real_slope_pairs=322,maximum_slope_error=r['maximum_slope_error'])),flush=True)

if __name__=='__main__':main()
