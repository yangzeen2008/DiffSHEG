# -*- coding: utf-8 -*-
"""Independent exact square-factor review and operational delivery, no solve."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast,json,struct,subprocess,sys,time,zipfile
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e396_nonnegative_energy_v1 as p
c=p.c;SOURCE='assets/finalize_e396_nonnegative_energy_v1.py'
def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E396_CPU_STRUCTURAL_REVIEW_COMPLETED' and outcome['status']=='PASS_E396_CPU_REVIEW_AND_RESOURCES_CLOSED'
        and not outcome['errors'] and review['actual_LP_calls']==0,'Actual bounded structural review, no LP')
    cleanup=outcome['owned_cleanup'];h=cleanup['popen_close'];o=h['original_process']
    c.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and h['physical_handle_closed'] and not cleanup['failure_facts']
        and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU resources physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('exact_square_and_polynomial_identity_binding','residual_factor_binding','relaxed_screen_input_binding','future_CPU_scope_binding'):
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Original durable structural artifacts')
    exact=p.read(review['exact_square_and_polynomial_identity_binding']['path']);model=p.read(plan['inputs']['model']['binding']['path']);subset=p.read(review['relaxed_screen_input_binding']['path'])
    conflict=p.read(plan['inputs']['conflict']['binding']['path']);cert=p.read(plan['inputs']['certificate']['binding']['path'])
    selected=[r for r in conflict['conflict_rows'] if r['intrinsic_nonnegative_energy']]
    arrays={};shapes={}
    with zipfile.ZipFile(ROOT/review['residual_factor_binding']['path']) as z:
        for name in z.namelist():
            raw=z.read(name);c.require(raw[:8]==b'\x93NUMPY\x01\x00','Ordinary NPY1 factor archive');n=struct.unpack('<H',raw[8:10])[0]
            meta=ast.literal_eval(raw[10:10+n].decode('latin1'));c.require(meta['descr']=='<f8' and not meta['fortran_order'] and sys.byteorder=='little','C-order binary64 factors')
            arrays[name[:-4]]=memoryview(raw[10+n:]).cast('d');shapes[name[:-4]]=meta['shape']
    c.require(shapes==dict(residual_base=(5,3),residual_response=(5,3,20),independent_base=(5,3),independent_response=(5,3,20),Gram=(5,20,20),weighted_Gram=(20,20)),'All five residual factor dimensions')
    reports=[p.read(plan['inputs']['report%02d'%j]['binding']['path']) for j in range(20)]
    add_constant=F(0);add_linear=[F(0)]*20;add_Q=[[F(0)]*20 for i in range(20)];original_couplings=0
    for k,(record,old) in enumerate(zip(exact['rows'],selected)):
        c.require(record['side_index']==old['side_index'] and record['key']==old['key'],'Original five certificate rows')
        w=[F(float(arrays['residual_base'][k*3+a])) for a in range(3)]
        b=[[F(float(arrays['residual_response'][(k*3+a)*20+j])) for j in range(20)] for a in range(3)]
        e=sum(v*v for v in w);ell=[2*sum(w[a]*b[a][j] for a in range(3)) for j in range(20)]
        Q=[[sum(b[a][i]*b[a][j] for a in range(3)) for j in range(20)] for i in range(20)]
        c.require(e==p.unpack(record['exact_square_base'])>0 and ell==[p.unpack(v) for v in record['exact_square_linear_response']],'Independent exact nonzero base and linear terms of square')
        upper=[Q[i][j] for i in range(20) for j in range(i,20)]
        c.require(upper==[p.unpack(v) for v in record['exact_Gram_upper_triangle']],'Independent exact sum-of-three-squares Gram identity')
        for i in range(20):
            for j in range(20):c.require(arrays['Gram'][(k*20+i)*20+j]==float(Q[i][j]),'Serialized Gram entries')
        primitive=model['primitive_rows'][old['primitive_index']];de=e-F(float(primitive['base']));dl=[]
        for j,report in enumerate(reports):
            row=next(r for r in report['peak_transitions'] if (r['frame_to'],r['joint_index'])==(old['lineage']['frame_to'],old['lineage']['joint_index']))
            c.require(row['energy']==primitive['base'],'Original same-base energy');dl.append(ell[j]-F(float(row['energy_plus_derivative'])));original_couplings+=1
        c.require(de==p.unpack(record['exact_base_coupling_difference']) and dl==[p.unpack(v) for v in record['exact_slope_coupling_differences']],'Exact float coupling corrections preserved')
        y=p.unpack(old['multiplier']);c.require(y>0,'Original positive certificate multiplier')
        add_constant+=y*de
        for i in range(20):
            add_linear[i]+=y*dl[i]
            for j in range(20):add_Q[i][j]+=y*Q[i][j]
    c.require(add_constant==p.unpack(exact['weighted_base_coupling_difference_exact']) and add_linear==[p.unpack(v) for v in exact['weighted_linear_coupling_difference_exact']],'Independent weighted constant/linear corrections')
    c.require([add_Q[i][j] for i in range(20) for j in range(i,20)]==[p.unpack(v) for v in exact['weighted_Gram_upper_triangle_exact']],'Independent positive-weight sum-of-squares polynomial')
    for i in range(20):
        for j in range(20):c.require(arrays['weighted_Gram'][i*20+j]==float(add_Q[i][j]),'Serialized weighted quadratic entries')
    gap=-p.unpack(cert['weighted_original_RHS_exact']);c.require(gap-add_constant==p.unpack(exact['corrected_necessary_RHS_exact'])>0,'Independent corrected strict certificate inequality')
    # Determine exclusions solely from a quantity's algebraic nonnegativity,
    # independently over all5985 rows, including rows outside the certificate.
    intrinsic={2*r['index']+1 for r in model['primitive_rows'] if r['family'] in ('MSE','amplitude_energy','transition_energy') and Decimal(r['lower_exact'])==0}
    kept=set(range(11970))-intrinsic
    c.require(len(intrinsic)==2884 and len(kept)==9086 and intrinsic=={r['side_index'] for r in subset['removed_intrinsic_tangent_plane_sides']}
        and sorted(kept)==subset['retained_side_indices'],'Uniform complete classification, no result-dependent subset selection')
    for row in subset['removed_intrinsic_tangent_plane_sides']:
        primitive=model['primitive_rows'][row['side_index']//2]
        c.require((row['key'],row['family'])==(primitive['key'],primitive['family']) and row['side_index']%2==1 and Decimal(primitive['lower_exact'])==0,'Every proposed removal is intrinsic zero-lower tangent plane')
    c.require(all(2*r['index'] in kept for r in model['primitive_rows']),'Every original upper side retained')
    c.require(all(2*r['index']+1 in kept for r in model['primitive_rows'] if r['family']=='raw_face' or Decimal(r['lower_exact'])!=0),'Every raw face lower bound and nonzero energy lower retained')
    for oldkey,newkey in [('native173_original_direct_guards','all_original_native173_guards'),('canonical42_original_direct_guards','all_original42_guards'),
        ('original1440_floor_links','original1440_floor_links'),('existential_obligations','original7_existential_obligations'),('retained_two_local_targets','original_two_stronger_local_targets')]:
        c.require(model[oldkey]==subset[newkey],'All original finite/scientific guards and existential groups unchanged')
    c.require(len(subset['original7_existential_obligations'])==7 and sum(len(r['candidate_primitive_indices']) for r in subset['original7_existential_obligations'])==13680,'Every original existential candidate retained')
    verification=p.save('independent_structural_review_v1.json',dict(status='PASS_E396_INDEPENDENT_SQUARE_AND_UNIFORM_SCREEN_CLASSIFICATION',
        finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit_observation=exited,
        independent_exact_Gram_entries=2000,original_slope_coupling_checks=original_couplings,independent_weighted_Gram_entries=400,
        all_exact_base_linear_quadratic_and_weighted_polynomial_identities_passed=True,
        all_coupling_errors_retained=True,removed_intrinsic_tangent_plane_count=2884,remaining_screen_sides=9086,
        every_original_upper_raw_lower_nonzero_energy_lower_floor_OR_and_native_gate_retained=True,verification_seconds=time.monotonic()-began))
    old_scope=p.read('logs/e394_complete_response_audit_20261018/prospective_CPU_feasibility_scope_v1.json')
    old_solver=p.read('logs/e395_complete_affine_feasibility_20261018/CPU_plan_v1.json')
    requirement=p.save('next_CPU_screen_execution_requirements_v1.json',dict(status='PROSPECTIVE_RELAXED_SCREEN_ONLY_NOT_EXECUTED',
        subset_binding=review['relaxed_screen_input_binding'],original_arrays_binding=old_scope['arrays_binding'],
        original_model_binding=plan['inputs']['model']['binding'],independent_structural_review_binding=verification,
        original_side_count=11970,screen_side_count=9086,coefficient_count=20,
        maximum_LP_calls=2,per_LP_seconds=25,worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,
        solver_method=old_solver['solver_method'],solver_options=old_solver['solver_options'],
        zero_objective=True,coefficient_bounds='Twenty free coefficients, no new radius or norm objective',
        independent_review='Only retained9086 affine sides and all7 ORs over13680 candidates at any returned coefficients, exact original RHS and original binary64 slopes; scientific tolerance0. Explicitly count negative predictions on removed tangent planes as diagnostics, not restored physical energies. A screen pass is not a feasible nonlinear or squared-residual point.',
        optional_second='Only if this screen is solver-INFEASIBLE, one Farkas LP with exact independent rational certificate required for certified affine-screen infeasibility. No other solve, witness search or new point.',
        automated_GPU_point_training_or_paper_changes=False,solver_executor_implemented=False,actual_LP_calls_this_turn=0))
    title='E396平方能量切平面附加限制结构复核完成'
    lines=['# E396 CPU结构复核结果','',
        '确认上一轮线性模型包含额外限制：真实平方能量恒非负，并不要求它在有限位移处的一阶预测也非负。E395证书对其固定模型成立，但不能由此断言真实平方能量模型或网络无解。','',
        '已读取20份真实方向捕获，重建证书中5个过渡处的三维残差与全部20方向响应。两套解析SO3公式通过原数值容差；精确有理数复核平方展开、2000个Gram矩阵项、100个原始斜率耦合差异及原证书对应的加权多项式恒等式。',
        '', '残差线性化的平方表达为 ||w+B*u||²，它天然非负。但它只包含B.T*B项，不包含真实二阶能量中的w与二阶残差响应的乘积；这里5个原始残差均非零，缺失项不能默认是零。浮点重建与原编译系数的耦合差异全部保留。',
        '', f'按量的代数性质统一分类，共发现2884条额外的零下界切平面限制：96条MSE、2773条过渡能量、15条幅度能量。仅在下一轮候选筛查输入中移除这些限制，保留9086条其余侧界。原173指标、42区域、1440面部下限、7存在组及13680候选、原有两条更严局部目标均完整保留。',
        '', '这是一份更宽的一阶必要条件筛查方案，尚未求解；即使通过，也不能称为真实可行或质量改善。原科学门限没有放宽，原E395模型和证书文件均保留。',
        '', f'本次CPU工作进程{review["CPU_seconds"]:.3f}秒，峰值RSS {review["CPU_peak_RSS_bytes"]}字节；原Job与进程句柄关闭。未求解、未用GPU、未生成参数点、未更新参数或训练，质量仍147/173。',
        '', '下一步：最多两次、有界CPU筛查这9086条侧约束及完整存在条件；只评估局部必要条件，不自动启动GPU或真实点。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E396_STRUCTURAL_REVIEW_INDEPENDENTLY_ADMITTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=verification,
        readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        original_real_captures=20,selected_transitions=5,analytic_derivative_entries=300,exact_Gram_entries_checked=2000,
        all_five_nonnegative_affine_planes_are_additional_finite_coefficient_restrictions=True,
        original_E395_fixed_model_certificate_preserved_valid=True,nonlinear_or_squared_model_infeasibility_not_established=True,
        residual_affine_square_not_full_network_second_order_model=True,
        removed_only_in_prospective_screen=2884,removed_by_family=review['removed_by_family'],remaining_prospective_sides=9086,
        all_original_scientific_native_caps_floors_ORs_and_existing_local_targets_unchanged=True,
        next_CPU_execution_requirements_binding=requirement,future_screen_has_not_run=True,
        actual_LP_calls=0,new_GPU_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        original_resources_closed=True,original_quality='147/173',training_authorized=False,paper_files_edited=False,
        next_step='Implement and run only the frozen bounded relaxed affine necessary screen: retained9086 sides, all7 ORs, original20 free coefficients, maximum2 LP calls/25seconds each within90second worker/110second parent. No real parameter point, GPU, new derivatives or training. A feasible screen is not a full squared/nonlinear feasibility certificate.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：CPU{review["CPU_seconds"]:.3f}秒，20真实捕获同一原值；重建5过渡残差/20响应，两套解析SO3通过，2000精确Gram项、100原始斜率耦合与固定证书加权多项式独立复核通过。'
        '确认平方量恒非负不等于其有限系数切平面必须非负；原E395证书对固定代理仍有效，不能证明真实平方/非线性无解。残差平方含B.T*B，但完整二阶还含非零原残差乘未知二阶残差项；耦合误差未忽略。'
        '统一代数规则识别2884附加切平面界（96MSE/2773过渡/15幅度）；只在未执行的候选必要条件筛查中去除此类界，保留9086侧及全部原173/42/1440/7存在组13680候选/两更严局部目标，原科学门限不变。'
        '原CPU资源关闭；本轮无LP/GPU/新网络导数/新参数点/更新/训练/holdout/论文修改，质量仍147/173。下一可有界CPU筛查9086侧与完整OR，筛查通过也不是平方模型/真实可行或质量证书。'
        f'见[结构复核与下一范围]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E396 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local_notice+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E396五个证书能量界与真实20方向残差平方结构复核；统一识别2884附加切平面界，准备9086侧必要条件筛查，未求解或启动GPU。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-396 |' not in text,'Unique E396 ledger');pos=text.index('| E-395 |')
    row=(f'| E-396 | 平方能量切平面结构复核 | 20真实捕获/5残差/20响应，双解析几何与精确平方恒等式 | CPU{review["CPU_seconds"]:.3f}秒；2884额外切平面界，候选9086侧，原门限完整 | [结构结果与下一范围](../{target}) | 原线性证书有效但不外推平方/非线性无解；候选必要筛查未执行 | 无LP/GPU/新点/训练，质量147/173；下一有界CPU必要筛查 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check')
    c.require('27 open / 383 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Delivered task and intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only previous workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E396_STRUCTURAL_REVIEW_DELIVERED_NO_SOLVE_OR_GPU',summary_binding=binding,
        workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        protected_sources_and_manuscripts_unchanged=True,no_LP_GPU_point_or_training_started=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'],future_screen_sides=9086,quality='147/173')),flush=True)
if __name__=='__main__':main()
