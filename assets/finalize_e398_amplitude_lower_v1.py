# -*- coding: utf-8 -*-
"""Independent exact interval/certificate review and mainline delivery."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast,json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e398_amplitude_lower_r2_v1 as p
c=p.c;SOURCE='assets/finalize_e398_amplitude_lower_v1.py'
def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E398_BOUNDED_CPU_AMPLITUDE_STRUCTURE_COMPLETED' and outcome['status']=='PASS_E398_CPU_REVIEW_AND_RESOURCES_CLOSED' and not outcome['errors'],'Successful repaired CPU structural review')
    for r in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(r)
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits=[]
    for name,case in [('original_stopped',p.read(plan['inputs']['prior_stop']['binding']['path'])),('repaired',outcome)]:
        cleanup=case['owned_cleanup'];h=cleanup['popen_close'];o=h['original_process']
        c.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and h['physical_handle_closed'] and not cleanup['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Both original CPU Jobs/process handles closed')
        exits.append(dict(case=name,observation=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))))
    # Verify that R2 changed the worker's single faulty clipping predicate only.
    old_ast=ast.parse((ROOT/plan['inputs']['prior_source']['binding']['path']).read_bytes());new_ast=ast.parse((ROOT/p.SOURCE).read_bytes())
    olddefs={n.name:n for n in old_ast.body if isinstance(n,ast.FunctionDef)};newdefs={n.name:n for n in new_ast.body if isinstance(n,ast.FunctionDef)}
    class NormalizeClipping(ast.NodeTransformer):
        count=0
        def visit_Compare(self,node):
            self.generic_visit(node)
            if isinstance(node.left,ast.Name) and node.left.id=='original_L' and len(node.comparators)==1 and ast.unparse(node.comparators[0])=='max(F(0), T - cap)':
                node.comparators[0]=ast.parse('T-cap',mode='eval').body;self.count+=1
            return node
    normalized=NormalizeClipping();normalized.visit(newdefs['worker'])
    c.require(normalized.count==1 and ast.dump(olddefs['worker'])==ast.dump(newdefs['worker']),'Only clipping bookkeeping comparison changed in worker')
    for name in olddefs.keys()-{'prepare','worker'}:c.require(ast.dump(olddefs[name])==ast.dump(newdefs[name]),'Original arithmetic IO and resource functions unchanged')
    for key in ('all56_interval_review_binding','fixed_certificate_transport_binding','positive_norm_geometry_binding'):
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Original scalar review artifact SHA')
    audit=p.read(review['all56_interval_review_binding']['path']);transfer=p.read(review['fixed_certificate_transport_binding']['path']);model=p.read(plan['inputs']['model']['binding']['path'])
    contract=p.read(plan['inputs']['contract']['binding']['path']);native={r['metric']:r for r in contract['native_guard_rows']}
    reports=[p.read(plan['inputs']['report%02d'%j]['binding']['path']) for j in range(20)];midx={r['metric']:i for i,r in enumerate(reports[0]['native_rows'])}
    factor={};positive=0
    for row in audit['rows']:
        n=native[row['native_metric']];A=F(float(n['current_amplitude']));T=F(float(n['target_amplitude']));cap=F(float(n['original_native_cap']));L=max(F(0),T-cap);U=T+cap
        primitive=model['primitive_rows'][row['primitive_index']];E=F(float(primitive['base']));eps=E-A*A
        c.require(p.unpack(row['lower_amplitude_exact'])==L==F(Decimal(n['exact_real_lower_amplitude'])) and p.unpack(row['upper_amplitude_exact'])==U,'Independent clipped original interval')
        c.require(F(Decimal(primitive['lower_exact']))==L*L and F(Decimal(primitive['upper_exact']))==U*U,'Independent energy-square endpoints')
        low=(L*L-E)/(2*A)-(L-A);high=(U*U-E)/(2*A)-(U-A)
        c.require(low==((A-L)**2-eps)/(2*A)==p.unpack(row['energy_minus_native_lower_threshold_exact']) and high==((U-A)**2-eps)/(2*A)==p.unpack(row['energy_minus_native_upper_threshold_exact']),'Exact independently reconstructed threshold differences')
        c.require(eps==p.unpack(row['base_coupling_E_minus_A_squared_exact']),'Original base coupling retained')
        if L>0:positive+=1
        slopes=[];direct=[]
        for j,report in enumerate(reports):
            r=report['native_rows'][midx[row['native_metric']]];e=F(float(report['amplitude_energy_primitives'][row['key']]['slope']));a=F(float(r['plus_unit_direction_derivative']))/r['branch']['abs_sign']
            c.require(e-2*A*a==p.unpack(row['derivative_coupling_dE_minus_2A_native_dA_exact'][j]) and e/(2*A)==p.unpack(row['reference_chain_amplitude_derivatives_exact'][j])
                and a==p.unpack(row['direct_native_amplitude_derivatives_exact'][j]),'All1120 original derivatives and exact coupling differences')
            slopes.append(e);direct.append(2*A*a)
        upper=2*A*(U-A);lower=2*A*(A-L)
        c.require(upper==p.unpack(row['amplitude_upper_RHS_in_original_energy_slope_units_exact']) and lower==p.unpack(row['amplitude_lower_RHS_in_original_energy_slope_units_exact']),'Independent positive-row-scaled native thresholds')
        factor[row['primitive_index']]=dict(original=slopes,direct=direct,upper=upper,lower=lower)
    c.require(len(factor)==56 and positive==41,'Uniform56 intervals/41 genuine positive lower gates')
    normals=[F(0)]*20;native_normals=[F(0)]*20;old_rhs=F(0);new_rhs=F(0)
    cert=p.read(plan['inputs']['certificate']['binding']['path'])
    c.require([r['original_side_index'] for r in transfer['rows']]==cert['original_side_indices'],'Fixed original support, no new certificate search')
    for row,y_pack in zip(transfer['rows'],cert['multipliers']):
        side=row['original_side_index'];primitive=model['primitive_rows'][side//2];sign=1 if side%2==0 else -1;y=p.unpack(y_pack)
        rhs0=F(Decimal(model['conjunctive_rhs_exact'][side]));rhs1=rhs0
        if primitive['family']=='amplitude_energy':
            f=factor[primitive['index']];slopes=f['original'];direct=f['direct'];rhs1=f['upper'] if side%2==0 else f['lower']
        else:
            slopes=[]
            for report in reports:
                if primitive['family']=='MSE':v=report['native_rows'][midx[primitive['key']]]['plus_unit_direction_derivative']
                else:
                    t=primitive['lineage'];v=next(r['energy_plus_derivative'] for r in report['peak_transitions'] if (r['frame_to'],r['joint_index'])==(t['frame_to'],t['joint_index']))
                slopes.append(F(float(v)))
            direct=slopes
        c.require(rhs0==p.unpack(row['original_RHS_exact']) and rhs1==p.unpack(row['chain_amplitude_RHS_exact']) and y_pack==row['fixed_multiplier'],'Original multipliers and independent transported RHS')
        old_rhs+=y*rhs0;new_rhs+=y*rhs1
        for j in range(20):normals[j]+=y*sign*slopes[j];native_normals[j]+=y*sign*direct[j]
    c.require(all(v==0 for v in normals) and old_rhs==p.unpack(cert['weighted_original_RHS_exact'])<0 and new_rhs==p.unpack(transfer['chain_amplitude_weighted_RHS_exact'])<0,'Exact fixed certificate for original and defined chain-amplitude models')
    c.require(native_normals==[p.unpack(v) for v in transfer['direct_native_float_weighted_normals_exact']] and any(v!=0 for v in native_normals)
        and not transfer['same_certificate_valid_for_direct_native_float_model'],'Tiny direct-native residual is not treated as an exact certificate')
    independent=p.save('independent_amplitude_structure_review_v1.json',dict(status='PASS_E398_INDEPENDENT_EXACT_INTERVAL_CHAIN_AND_CERTIFICATE_REVIEW',
        finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit_observations=exits,repair_worker_single_predicate_AST_verified=True,
        reviewed_intervals=56,positive_lower=41,intrinsic_zero_lower=15,original_derivative_pair_checks=1120,original_fixed_support=21,
        original_and_chain_reference_normals_exactly_cancel=True,original_weighted_RHS_exact=p.pack(old_rhs),chain_reference_weighted_RHS_exact=p.pack(new_rhs),
        direct_native_weighted_normals_not_exactly_zero=True,no_unbounded_coefficient_proof_from_near_zero=True,
        scientific_thresholds_original_sources_and_manuscripts_preserved=True,verification_seconds=time.monotonic()-began))
    # Bridge to C-063 by identifying the information question, not by creating a
    # parameter direction or assuming projected data determines full normals.
    spec_path='logs/e379_directional_response_feasibility_20261018_v2/archived_normals_and_adjoint_expectations_v1.json';spec=p.read(spec_path)
    known=set(spec['metric_order']);byname=[]
    for row in transfer['rows']:
        primitive=model['primitive_rows'][row['original_side_index']//2];m=primitive['lineage'].get('native') if primitive['family']=='amplitude_energy' else primitive['key']
        byname.append(dict(original_side_index=row['original_side_index'],primitive_key=primitive['key'],native_metric_name=m,
            existing28_metric_name_present=m in known,
            name_lookup_is_not_a_linear_recoverability_or_minimum_VJP_count_proof=True))
    future=p.save('next_CPU_certificate_information_scope_v1.json',dict(status='PREPARED_CPU_INFORMATION_AUDIT_NOT_EXECUTED',
        existing28_spec_binding=c.snapshot(spec_path)['binding'],original_model_binding=plan['inputs']['model']['binding'],original_fixed_certificate_binding=plan['inputs']['certificate']['binding'],
        current_chain_transport_binding=review['fixed_certificate_transport_binding'],candidate_record_path='paper-workbench/records/2026-10-18-evidence-driven-innovation-candidates.md',
        original21_rows_name_coverage=byname,existing28_name_matches=sum(r['existing28_metric_name_present'] for r in byname),
        scope='Audit which of the21 certificate primitive covectors are directly available or linearly recoverable from the original28 full parameter covectors. Preserve primitive/native chain factors and original full-forward reference. The twenty projected columns only imply weighted projected cancellation, not a zero full-space aggregate. Derive a single-composite-VJP and new-direction adjoint protocol if the aggregate cannot be recovered. Do not compute new parameter directions, invoke a VJP/model or infer that nonlinear constraints are feasible.',
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_LP_calls=0,new_model_calls=0,new_GPU_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        training_authorized=False,no_new_weight_radius_step_witness_or_quality_threshold=True,actual_GPU_cost_not_yet_measured=True))
    selected=[r for r in audit['rows'] if r['selected_in_three_lower_review']]
    title='E398真实幅度下界与能量表达CPU复核完成'
    lines=['# E398 主线CPU幅度结构复核','',
        '已统一复核56个原幅度区间、41个真实正下界、15个截零下界和1120组已有导数。有限幅度区间与能量区间对应，但分别线性化后不等价。',
        '', '三条真实正下界在原能量一阶模型中，对幅度变化的要求更严格。相对原生幅度一阶下界，多出的变化门槛如下；它们只是表达差异，不作为新的质量余量或步长：',
        '', '|区域/时间范围|额外的一阶幅度变化门槛|','|---|---|']
    lines += [f'|{r["key"]}|{r["energy_minus_native_lower_threshold_float"]:.12g}|' for r in selected]
    lines += ['', f'使用原21条证书及原乘子，将幅度行换为明确定义的链式一致幅度一阶表达后，加权方向仍严格抵消，原右端加权和为{float(new_rhs):.12g}<0。因此单纯换成这种幅度一阶表达不能解除这份冲突；没有运行新的LP。',
        '', '直接保存的原生Float64幅度导数与能量链式换算存在微小耦合差异。相同乘子的加权方向最大绝对残差约7.71e-19，虽小却不为零；系数没有界时，不能把它当精确不可行证明。上述证明严格限于明确定义的链式参考模型，未证明原生浮点矩阵、完整平方模型或真实非线性模型无解。',
        '', '真实正幅度下界是范数球外的非凸条件。支持切平面只给出保持当前残差朝向的一种充分条件，不能代表全部可行情况。原门限保留，不再靠删除真实下界或重复同类标量LP推进。',
        '', '下一步衔接C-063：先做CPU信息覆盖核查，判断现有28张参数法向能否恢复证书组合；若不足，再形成单组合VJP/新方向响应的可审查协议。现有20列只能说明投影抵消，不能确定全参数组合是否为零，也不能证明一定需要/一定能通过新增方向解决。',
        '', f'修正版CPU{review["CPU_seconds"]:.3f}秒，峰值RSS {review["CPU_peak_RSS_bytes"]}字节。首版误将已截零下界与未截零表达比较而停止，原件保留；修正版只改一处校验，原数值/科学门限不变，两次原CPU资源均关闭。',
        '', '本轮无LP、GPU、网络求值、新网络导数、真实参数点或训练；质量仍147/173，论文正文未改。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E398_AMPLITUDE_STRUCTURE_INDEPENDENTLY_ADMITTED',classification=review['classification'],
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        original_stopped_outcome_binding=plan['inputs']['prior_stop']['binding'],independent_review_binding=independent,
        readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        amplitude_intervals=56,positive_lower=41,zero_lower=15,known_derivative_pairs=1120,three_lower_threshold_shifts=[dict(key=r['key'],value=r['energy_minus_native_lower_threshold_float']) for r in selected],
        original_certificate_still_proves_defined_chain_amplitude_reference_infeasible=True,same_certificate_does_not_exactly_certify_direct_native_float_slopes=True,
        original_scientific_native_gates_unchanged=True,no_full_parameter_or_squared_nonlinear_infeasibility_claim=True,
        next_CPU_information_scope_binding=future,actual_LP_calls=0,new_GPU_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        original_and_repaired_CPU_resources_closed=True,original_quality='147/173',training_authorized=False,paper_files_edited=False,
        next_step='CPU-only audit of original28 complete covector information versus certificate21 primitive rows, including exact support/chain recovery contracts; prepare a single composite-VJP/adjoint and cost protocol for C-063 if existing information is insufficient. No new solve, parameter direction, model/VJP, GPU, actual point or training.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：56区间/41真正下界/15截零/1120已有导数精确复核；能量与幅度的有限门等价不等于一阶模型等价。三下界的额外一阶门槛约5.356e-6/5.387e-5/2.614e-4，非新余量或步长。'
        '原21乘子迁移到明确定义的链式幅度参考后，方向仍精确抵消、右端仍负，单纯换标量表达不能解除该证书；直接原生浮点斜率有非零耦合残差，不将近零视为无界系数下精确证明。真实正范数下界非凸，单切平面仅充分条件，不宣称全参数/平方/非线性无解。'
        f'首版截零比较错误停止保留，修正一处校验后CPU{review["CPU_seconds"]:.3f}秒，原门限不变、两原资源关闭。无LP/GPU/新网络导数/真实点/更新/训练/holdout/正文修改，质量147/173。下一衔接C-063，只CPU核查28已知法向对21证书原子量的覆盖/恢复及组合回传协议，不生成新方向。见[主线复核与信息审计范围]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E398 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local_notice+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E398三真实幅度下界及全部56区间/1120导数复核；原乘子幅度参考迁移通过，保留浮点/非凸边界，未求解或启动GPU。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-398 |' not in text,'Unique E398 ledger');pos=text.index('| E-397 |')
    row=(f'| E-398 | 真实幅度下界/能量一阶表达结构 | 全56区间/41正下界/1120导数、固定证书代数迁移 | 修正版CPU{review["CPU_seconds"]:.3f}秒；链式幅度参考仍冲突，直接浮点不冒充精确；原资源闭 | [CPU复核与边界](../{target}) | 非凸下界与一阶代理边界，不证明全空间/非线性无解 | 无LP/GPU/真实点/训练，质量147/173；下一C-063信息覆盖CPU审计 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check')
    c.require('30 open / 386 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Delivered mainline task and intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for r in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(r)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E398_MAINLINE_REVIEW_DELIVERED_NO_NEW_SOLVE_OR_GPU',summary_binding=binding,workbench_commands=commands,
        operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],protected_sources_and_manuscripts_unchanged=True,
        no_new_solve_parameter_direction_GPU_point_or_training=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'],quality='147/173')),flush=True)
if __name__=='__main__':main()
