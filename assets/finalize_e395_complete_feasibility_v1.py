# -*- coding: utf-8 -*-
"""Independently verify the actual affine conflict certificate and deliver it."""
from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction as F
import ast,json,math,struct,subprocess,sys,time,zipfile
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import assess_e395_complete_feasibility_v1 as p
c=p.c;SOURCE='assets/finalize_e395_complete_feasibility_v1.py'
def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E395_BOUNDED_CPU_ASSESSMENT_COMPLETED' and outcome['status']=='PASS_E395_CPU_ASSESSMENT_AND_RESOURCES_CLOSED'
        and not outcome['errors'] and review['actual_LP_calls']==2,'Actual accepted two-LP assessment complete')
    c.require(review['classification']=='EXACT_CONJUNCTIVE_AFFINE_MODEL_INFEASIBLE','This finalizer verifies the observed exact-certificate outcome only')
    cleanup=outcome['owned_cleanup'];h=cleanup['popen_close'];o=h['original_process']
    c.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and h['physical_handle_closed'] and not cleanup['failure_facts']
        and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job and process handle physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for i in (1,2):
        r=p.load('LP_%d_result_v1.json'%i);c.require(r['status']==(2 if i==1 else 0),'Original primary infeasible and certificate LP optimal')
    b=review['certificate_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Original durable certificate SHA')
    cert=p.read(b['path']);model=p.read(plan['inputs']['model']['binding']['path']);support=cert['support']
    y=[F(int(v['numerator']),int(v['denominator'])) for v in cert['multipliers']]
    c.require(len(support)==len(y)==21 and len(set(support))==21 and all(v>0 for v in y) and sum(y)==1,'Twenty-one positive exact normalized multipliers')
    with zipfile.ZipFile(ROOT/plan['inputs']['arrays']['binding']['path']) as z:
        raw=z.read('conjunctive_matrix.npy');c.require(raw[:8]==b'\x93NUMPY\x01\x00','NPY1 serialized matrix')
        n=struct.unpack('<H',raw[8:10])[0];header=ast.literal_eval(raw[10:10+n].decode('latin1'))
        c.require(header==dict(descr='<f8',fortran_order=False,shape=(11970,20)) and sys.byteorder=='little','Complete original matrix layout')
        C=memoryview(raw[10+n:]).cast('d')
    # Do not call the executor's certificate checker: directly sum original exact
    # binary64 normals and independently reconstruct original bounds below.
    cancellation=[sum(v*F(float(C[i*20+j])) for i,v in zip(support,y)) for j in range(20)]
    c.require(all(v==0 for v in cancellation),'Independent exact cancellation in all twenty coordinates')
    oldplan=p.read(p.PRE+'CPU_plan_v1.json')
    for row in oldplan['sources']+oldplan['protected']+list(oldplan['inputs'].values()):c.verify(row)
    contract=p.read(oldplan['inputs']['contract']['binding']['path']);reg=p.read(oldplan['inputs']['registry']['binding']['path'])
    native={r['metric']:r for r in contract['native_guard_rows']};local={r['metric']:r['local_prediction_upper'] for r in contract['existing_two_measured_passing_no_worsening_targets_retained']}
    native_index={m:i for i,m in enumerate(reg['metric_order'])};peak_contract={(r['frame_to'],r['joint_index']):r for r in contract['conjunctive_peak_transition_rows']}
    face_contract={(r['frame'],r['channel_index']):r for r in contract['conjunctive_raw_face_coordinate_rows']}
    rows=[];expected_normals=[[] for i in support];D=lambda v:Decimal.from_float(float(v))
    with localcontext() as ctx:
        ctx.prec=240
        for s,mult in zip(support,y):
            primitive=model['primitive_rows'][s//2];family=primitive['family'];lineage=primitive['lineage'];key=primitive['key'];old=native.get(lineage.get('native'))
            if family=='MSE':lo=Decimal(0);hi=D(min(old['proposal_required_native_upper'],local.get(old['metric'],math.inf)))
            elif family=='amplitude_energy':lo=max(Decimal(0),Decimal(old['exact_real_lower_amplitude']))**2;hi=Decimal(old['exact_real_upper_amplitude'])**2
            elif family=='transition_energy':
                t=peak_contract[(lineage['frame_to'],lineage['joint_index'])];c.require(t==lineage,'Original peak contract row')
                lo=Decimal(0);hi=D(t['effective_native_angle_cap'])**2
            else:
                c.require(family=='raw_face','Original primitive family');t=face_contract[(lineage['frame'],lineage['channel_index'])]
                c.require(t==lineage,'Original raw coordinate contract');lo=D(t['effective_raw_lower']);hi=D(t['effective_raw_upper'])
            c.require(Decimal(primitive['lower_exact'])==lo and Decimal(primitive['upper_exact'])==hi,'Selected bounds independently reconstructed from original protection contract')
            rhs=hi-D(primitive['base']) if s%2==0 else D(primitive['base'])-lo
            c.require(Decimal(model['conjunctive_rhs_exact'][s])==rhs,'Exact original selected RHS')
            rows.append(dict(side_index=s,primitive_index=s//2,key=key,family=family,side='upper' if s%2==0 else 'lower',
                original_bound_exact=str(hi if s%2==0 else lo),original_RHS_exact=str(rhs),
                multiplier=dict(numerator=str(mult.numerator),denominator=str(mult.denominator)),
                native_metric=None if old is None else old['metric'],native_currently_passed=None if old is None else old['currently_passed'],
                depends_on_two_stronger_local_targets=(old is not None and old['metric'] in local),lineage=lineage,
                intrinsic_nonnegative_energy=(s%2==1 and family in ('MSE','amplitude_energy','transition_energy') and lo==0)))
        weighted_rhs=sum(v*F(Decimal(r['original_RHS_exact'])) for r,v in zip(rows,y))
    c.require(weighted_rhs<0 and F(int(cert['weighted_original_RHS_exact']['numerator']),int(cert['weighted_original_RHS_exact']['denominator']))==weighted_rhs,'Independent strictly negative exact original RHS')
    # Revisit actual per-column reports, proving the certificate uses original
    # acquired slopes rather than only trusting the compiled model matrix.
    for j,entry in enumerate(reg['original_column_reports']):
        report=p.read(entry['binding']['path']);peak={(r['frame_to'],r['joint_index']):r for r in report['peak_transitions']};face={(r['frame'],r['channel_index']):r for r in report['raw_face_coordinates']}
        for r in rows:
            family=r['family'];lineage=r['lineage']
            if family=='MSE':actual=report['native_rows'][native_index[r['native_metric']]]['plus_unit_direction_derivative']
            elif family=='amplitude_energy':actual=report['amplitude_energy_primitives'][r['key']]['slope']
            elif family=='transition_energy':actual=peak[(lineage['frame_to'],lineage['joint_index'])]['energy_plus_derivative']
            else:actual=face[(lineage['frame'],lineage['channel_index'])]['raw_coordinate_plus_derivative']
            if r['side']=='lower':actual=-actual
            c.require(C[r['side_index']*20+j]==actual,'All420 certificate slopes match original actual direction reports')
    families={};roles={}
    for r in rows:
        families[r['family']]=families.get(r['family'],0)+1
        role='intrinsic_nonnegative_energy' if r['intrinsic_nonnegative_energy'] else ('failed_native_target' if r['native_currently_passed'] is False else ('passing_native_guard' if r['native_currently_passed'] is True else 'expanded_physical_guard'))
        roles[role]=roles.get(role,0)+1;r['role']=role
    c.require(not any(r['depends_on_two_stronger_local_targets'] for r in rows),'Certificate does not use either stronger local target')
    attribution=p.save('independent_conflict_certificate_review_v1.json',dict(status='PASS_E395_INDEPENDENT_EXACT_CERTIFICATE_AND_ORIGINAL_LINEAGE',
        finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit_observation=exited,conflict_rows=rows,family_counts=families,role_counts=roles,
        original_actual_slopes_checked=420,positive_exact_multipliers=21,all20_original_weighted_normals_exactly_zero=True,
        weighted_original_RHS_exact=dict(numerator=str(weighted_rhs.numerator),denominator=str(weighted_rhs.denominator)),weighted_original_RHS_float=float(weighted_rhs),
        two_stronger_local_targets_not_needed_for_this_conflict=True,existential_OR_constraints_not_needed_for_this_conflict=True,
        subset_is_not_claimed_minimal_or_each_row_individually_necessary=True,dual_multipliers_are_certificate_not_loss_weights=True,
        nonlinear_model_infeasibility_not_established=True,verification_seconds=time.monotonic()-began))
    lines=['# E395 CPU局部可行性结果','',
        '当前20方向的指定原子量线性模型不可行。两次LP后，21条约束的精确有理数证书经独立复核：非负系数和为1，20个方向系数逐项抵消为0，原始右端加权和严格小于0。',
        '',f'工作进程耗时 {review["CPU_seconds"]:.3f} 秒，峰值RSS {review["CPU_peak_RSS_bytes"]} 字节；原CPU Job与进程句柄已关闭。',
        '', '这份冲突不使用既有两条更严局部上界，也不使用7组存在条件。因此只去掉这两条更严要求，或忽略存在条件，不能消除同一线性模型中已经证明的矛盾。',
        '', '证书包含5条过渡能量非负界。平方能量的一阶预测可能为负，而真实平方能量含高阶项。因此结论仅针对固定20方向、固定一阶量和当前门限，不能外推为真实非线性模型无解，也未证明必须增加GPU或训练。21条只是一个可验证冲突子集，未证明最小。',
        '', '实际质量仍147/173。本轮未计算新的网络导数、未生成真实参数点、未更新参数、未调用GPU或训练。',
        '', '|侧索引|原子量|侧|性质|','|---|---|---|---|']
    lines += [f'|{r["side_index"]}|{r["key"]}|{r["side"]}|{r["role"]}|' for r in rows]
    lines += ['', '下一步先做纯CPU结构复核：核对冲突中5个能量非负界的一阶有效性与原二次能量项，评估当前代理模型的限制。该复核不启动新LP、GPU、真实参数点或训练；不能用输出空间曲率替代缺失的网络二阶响应。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E395_EXACT_LOCAL_AFFINE_INFEASIBILITY_INDEPENDENTLY_ADMITTED',classification=review['classification'],
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        exact_certificate_binding=review['certificate_binding'],independent_conflict_review_binding=attribution,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        actual_LP_calls=2,CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],original_resources_closed=True,
        conflict_subset_rows=21,conflict_primitive_families=families,conflict_roles=roles,all420_original_acquired_slopes_verified=True,
        original_quality='147/173',scientific_tolerance=0,original_numeric_and_scientific_caps_retained=True,
        no_feasible_conjunctive_point_so_OR_not_evaluated_on_a_point=True,all7_ORs_and13680_candidates_preserved=True,
        removing_two_stronger_targets_or_ORs_does_not_remove_this_affine_conflict=True,
        no_nonlinear_infeasibility_quality_improvement_or_finite_safety_claim=True,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_updates=0,
        no_automatic_further_solve=True,training_authorized=False,paper_files_edited=False,
        next_step='CPU-only structural review of the five nonnegative transition-energy sides in the exact certificate and their original quadratic energy expressions. No new LP, network derivatives, real point, GPU or training. Distinguish output-transform curvature from unavailable network second-order response; do not claim nonlinear feasibility or select step/radius from this certificate.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];title='E395完整局部模型不可行及精确冲突证书复核完成'
    notice=(f'> **2026-10-18 {title}**：实际两次LP，CPU{review["CPU_seconds"]:.3f}秒、峰值{review["CPU_peak_RSS_bytes"]}字节。完整11970侧约束的指定20方向一阶模型不可行；21条约束精确有理证书独立复核通过，420斜率回查原20真实报告一致，20加权方向系数严格为0、原右端严格为负。'
        '冲突涉及9幅度能量/4MSE/7过渡能量/1面部坐标，含5过渡能量非负界；不依赖两条更严局部目标或7存在条件，去掉它们也保留同一代理模型矛盾。21条未证最小，证书乘子不是损失权重。原7存在组13680候选均保留；无合取可行点可供逐点存在检验。'
        '结论仅针对固定一阶代理，不是非线性无解/必须新增GPU或训练的证明；平方能量的高阶项和网络二阶响应尚未核验。原门限/1440下限/42及173直接门保持，质量仍147/173；原CPU资源关闭，无GPU/新网络导数/新参数点/更新/训练/holdout/论文修改，不自动第三次求解。下一仅CPU结构复核5个能量非负界与二次表达限制。'
        f'见[实际评估与独立证书]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E395 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local_notice+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E395一次有界CPU全模型可行性评估、21条精确冲突证书及原始420斜率独立复核；固定一阶模型不可行，不外推非线性无解。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-395 |' not in text,'Unique E395 ledger');pos=text.index('| E-394 |')
    row=(f'| E-395 | 完整局部模型CPU可行性 | 11970合取侧、20自由系数；最多2LP/25秒，精确原界复核 | 两LP/CPU{review["CPU_seconds"]:.3f}秒；21约束精确冲突，420原斜率回查一致，原资源关闭 | [评估与独立证书](../{target}) | 指定一阶代理不可行；不依赖两更严局部目标或OR，非非线性无解证明 | 无GPU/新点/更新/训练，质量147/173；下一CPU能量非负界结构复核 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check')
    c.require('27 open / 382 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Delivered task and intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only previous workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E395_EXACT_AFFINE_CONFLICT_DELIVERED_NO_ADDITIONAL_SOLVES',summary_binding=binding,
        workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        protected_sources_and_manuscripts_unchanged=True,no_additional_LP_GPU_point_or_training_started=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'],actual_LP_calls=2,quality='147/173')),flush=True)
if __name__=='__main__':main()
