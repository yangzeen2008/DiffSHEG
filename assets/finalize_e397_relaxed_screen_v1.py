# -*- coding: utf-8 -*-
"""Independent verification of the observed retained-screen exact conflict."""
from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction as F
import ast,json,struct,subprocess,sys,time,zipfile
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import assess_e397_relaxed_screen_v1 as p
c=p.c;SOURCE='assets/finalize_e397_relaxed_screen_v1.py'
def pack(x):return dict(numerator=str(x.numerator),denominator=str(x.denominator))
def unpack(x):return F(int(x['numerator']),int(x['denominator']))
def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(outcome['status']=='PASS_E397_CPU_SCREEN_AND_RESOURCES_CLOSED' and not outcome['errors']
        and review['status']=='PASS_E397_BOUNDED_RELAXED_SCREEN_COMPLETED' and review['classification']=='EXACT_RETAINED_AFFINE_SCREEN_INFEASIBLE'
        and review['actual_LP_calls']==2,'Observed bounded two-LP screen and exact conflict')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    cleanup=outcome['owned_cleanup'];h=cleanup['popen_close'];o=h['original_process']
    c.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and h['physical_handle_closed'] and not cleanup['failure_facts']
        and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job and process handle physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    b=review['certificate_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Original durable exact certificate SHA');cert=p.read(b['path'])
    model=p.read(plan['inputs']['model']['binding']['path']);subset=p.read(plan['inputs']['subset']['binding']['path']);kept=subset['retained_side_indices']
    intrinsic={2*r['index']+1 for r in model['primitive_rows'] if r['family'] in ('MSE','amplitude_energy','transition_energy') and Decimal(r['lower_exact'])==0}
    c.require(len(intrinsic)==2884 and kept==sorted(set(range(11970))-intrinsic) and len(kept)==9086,'Exact uniform accepted subset')
    original_sides=cert['original_side_indices'];c.require(original_sides==[kept[i] for i in cert['support']] and len(set(original_sides))==21
        and not intrinsic.intersection(original_sides),'Certificate only uses retained original sides')
    y=[unpack(v) for v in cert['multipliers']];c.require(len(y)==21 and all(v>0 for v in y) and sum(y)==1,'Exact normalized positive multipliers')
    with zipfile.ZipFile(ROOT/plan['inputs']['arrays']['binding']['path']) as z:
        raw=z.read('conjunctive_matrix.npy');c.require(raw[:8]==b'\x93NUMPY\x01\x00','Ordinary NPY1 matrix');n=struct.unpack('<H',raw[8:10])[0]
        meta=ast.literal_eval(raw[10:10+n].decode('latin1'));c.require(meta==dict(descr='<f8',fortran_order=False,shape=(11970,20)) and sys.byteorder=='little','Original C-order double matrix')
        C=memoryview(raw[10+n:]).cast('d')
    c.require(all(sum(v*F(float(C[s*20+j])) for s,v in zip(original_sides,y))==0 for j in range(20)),
        'Independent exact cancellation of original slopes in all twenty coordinates')
    oldplan=p.read('logs/e394_complete_response_audit_20261018/CPU_plan_v1.json')
    for row in oldplan['sources']+oldplan['protected']+list(oldplan['inputs'].values()):c.verify(row)
    contract=p.read(oldplan['inputs']['contract']['binding']['path']);reg=p.read(oldplan['inputs']['registry']['binding']['path'])
    native={r['metric']:r for r in contract['native_guard_rows']};native_index={m:i for i,m in enumerate(reg['metric_order'])}
    peak_contract={(r['frame_to'],r['joint_index']):r for r in contract['conjunctive_peak_transition_rows']}
    local={r['metric']:r['local_prediction_upper'] for r in contract['existing_two_measured_passing_no_worsening_targets_retained']};D=lambda v:Decimal.from_float(float(v))
    rows=[]
    with localcontext() as ctx:
        ctx.prec=240
        for s,mult in zip(original_sides,y):
            row=model['primitive_rows'][s//2];lineage=row['lineage'];old=native.get(lineage.get('native'));family=row['family']
            if family=='amplitude_energy':lo=max(Decimal(0),Decimal(old['exact_real_lower_amplitude']))**2;hi=Decimal(old['exact_real_upper_amplitude'])**2
            elif family=='MSE':lo=Decimal(0);hi=D(min(old['proposal_required_native_upper'],local.get(old['metric'],float('inf'))))
            else:
                c.require(family=='transition_energy' and s%2==0,'This observed certificate has only upper transition sides')
                guard=peak_contract[(lineage['frame_to'],lineage['joint_index'])];c.require(guard==lineage,'Original transition guard');lo=Decimal(0);hi=D(guard['effective_native_angle_cap'])**2
            c.require(lo==Decimal(row['lower_exact']) and hi==Decimal(row['upper_exact']),'Independent original bounds, no changed scientific cap')
            rhs=hi-D(row['base']) if s%2==0 else D(row['base'])-lo
            c.require(rhs==Decimal(model['conjunctive_rhs_exact'][s]),'Independent selected exact original RHS')
            if s%2==1:c.require(family=='amplitude_energy' and lo>0,'Every remaining certificate lower side is a genuine positive amplitude lower gate')
            rows.append(dict(original_side_index=s,key=row['key'],family=family,side='upper' if s%2==0 else 'lower',base=row['base'],
                bound_exact=str(hi if s%2==0 else lo),RHS_exact=str(rhs),multiplier=pack(mult),lineage=lineage,
                native_metric=None if old is None else old['metric'],native_currently_passed=None if old is None else old['currently_passed'],
                depends_on_two_stronger_local_targets=(old is not None and old['metric'] in local),
                genuine_nonzero_amplitude_lower=(s%2==1),intrinsic_zero_lower_plane=False))
        weighted=sum(v*F(Decimal(r['RHS_exact'])) for r,v in zip(rows,y))
    c.require(weighted==unpack(cert['weighted_original_RHS_exact'])<0,'Independent strictly negative exact weighted original RHS')
    for j,entry in enumerate(reg['original_column_reports']):
        report=p.read(entry['binding']['path']);peaks={(r['frame_to'],r['joint_index']):r for r in report['peak_transitions']}
        for row in rows:
            if row['family']=='amplitude_energy':slope=report['amplitude_energy_primitives'][row['key']]['slope']
            elif row['family']=='MSE':slope=report['native_rows'][native_index[row['native_metric']]]['plus_unit_direction_derivative']
            else:
                t=row['lineage'];slope=peaks[(t['frame_to'],t['joint_index'])]['energy_plus_derivative']
            if row['side']=='lower':slope=-slope
            c.require(slope==C[row['original_side_index']*20+j],'All420 original actual report slopes match certificate')
    families={};roles={}
    for row in rows:
        families[row['family']]=families.get(row['family'],0)+1
        role='failed_native_target' if row['native_currently_passed'] is False else ('passing_native_guard' if row['native_currently_passed'] is True else 'expanded_peak_upper_guard')
        row['role']=role;roles[role]=roles.get(role,0)+1
    lowers=[r for r in rows if r['genuine_nonzero_amplitude_lower']]
    c.require(len(lowers)==3 and families==dict(amplitude_energy=9,MSE=7,transition_energy=5)
        and not any(r['depends_on_two_stronger_local_targets'] for r in rows),'Observed new conflict families and absence of two stronger targets')
    for oldkey,newkey in [('native173_original_direct_guards','all_original_native173_guards'),('canonical42_original_direct_guards','all_original42_guards'),
        ('original1440_floor_links','original1440_floor_links'),('existential_obligations','original7_existential_obligations'),('retained_two_local_targets','original_two_stronger_local_targets')]:
        c.require(model[oldkey]==subset[newkey],'All direct native gates/floors/ORs/stronger targets retained')
    independent=p.save('independent_retained_screen_conflict_review_v1.json',dict(status='PASS_E397_ORIGINAL_RETAINED_SLOPES_AND_EXACT_CERTIFICATE_INDEPENDENTLY_VERIFIED',
        finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit_observation=exited,conflict_rows=rows,primitive_family_counts=families,native_roles=roles,
        strictly_positive_exact_multipliers=21,all20_original_weighted_normals_exactly_zero=True,weighted_original_RHS_exact=pack(weighted),
        weighted_original_RHS_float=float(weighted),original_acquired_slopes_checked=420,original_bounds_and_RHS_independently_reconstructed=True,
        no_intrinsic_zero_lower_plane_in_this_certificate=True,no_OR_raw_face_floor_or_two_stronger_local_target_in_this_certificate=True,
        genuine_nonzero_amplitude_lower_sides=[r['original_side_index'] for r in lowers],
        subset_is_not_claimed_minimal_or_each_row_individually_necessary=True,nonlinear_or_squared_model_infeasibility_not_established=True,
        original_scientific_gates_unchanged=True,verification_seconds=time.monotonic()-began))
    # Prepare only a structural review, without deleting any genuine lower gate
    # or starting a third LP after the accepted two-call assessment.
    future=p.save('next_CPU_amplitude_lower_structure_requirements_v1.json',dict(status='PREPARED_READ_ONLY_STRUCTURAL_REVIEW_NO_SOLVE',
        original_model_binding=plan['inputs']['model']['binding'],original_screen_subset_binding=plan['inputs']['subset']['binding'],
        new_conflict_binding=independent,selected_genuine_lower_rows=lowers,
        scope='Read-only compare the original three positive amplitude lower gates, their exact native-amplitude intervals and energy-interval first-order expressions at E346. Check squared-residual norm lower geometry and exact algebraic relations between amplitude and energy affine models; count all such genuine lower gates uniformly. Do not remove a scientific lower bound, select a witness/step, or infer feasibility from a different representation.',
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_LP_calls=0,
        automatic_retries=0,new_GPU_calls=0,new_model_calls=0,new_network_derivatives=0,new_parameter_points=0,new_updates=0,
        training_authorized=False,scientific_tolerance=0,required_full_native_gates_unchanged=True))
    title='E397去除附加切平面后的CPU筛查及新精确冲突复核完成'
    lines=['# E397 CPU筛查结果','',
        '按E396统一规则移除2884条附加非负切平面界后，9086条保留侧约束构成的固定20方向线性筛查仍不可行。两次LP后得到新的21条精确冲突证书；独立复核20个加权方向系数严格为0、原始右端严格为负，420个斜率回查真实方向报告一致。',
        '', '新证书包含9条幅度能量界、7条MSE上界和5条过渡峰值能量上界。其中涉及5个原本失败的面部/姿态误差目标、11个原本通过的幅度/姿态保护项，以及5个扩展峰值上界。21条未证明最小，也未证明每一条都不可缺少。',
        '', '新证书不再含任何已去除的零下界切平面，也不依赖7组存在条件、面部坐标下限或此前两条更严局部目标。因此额外的非负切平面不是唯一冲突来源。',
        '', '证书中的3条下界分别保护左臂10:20、右臂10:20和右指0:60的真实动作幅度。它们是原质量要求的正下界，不能当作平方量恒非负的冗余项直接去掉。下一步先核对这些下界的幅度/能量局部表达，保留原门限。',
        '', '这仍是固定方向及一阶代理的结论，不证明真实平方残差或非线性网络无解。合取筛查没有可行点，所以本轮未对某个点逐项验收7组存在条件；全部7组/13680候选均保留。',
        '', f'CPU工作进程{review["CPU_seconds"]:.3f}秒，峰值RSS {review["CPU_peak_RSS_bytes"]}字节；原Job及进程句柄均关闭。未启动第三次求解、GPU、真实参数点、参数更新或训练，质量仍147/173。',
        '', '|原侧索引|原子量|侧|性质|','|---|---|---|---|']
    lines += [f'|{r["original_side_index"]}|{r["key"]}|{r["side"]}|{r["role"]}|' for r in rows]
    lines += ['', '下一步为纯CPU幅度下界表达的结构复核，不启动新的LP、GPU或训练。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E397_RETAINED_SCREEN_EXACT_CONFLICT_INDEPENDENTLY_ADMITTED',classification=review['classification'],
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        exact_certificate_binding=review['certificate_binding'],independent_conflict_binding=independent,
        readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],actual_LP_calls=2,
        CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],original_resources_closed=True,
        retained_sides=9086,removed_intrinsic_tangent_plane_sides=2884,new_conflict_rows=21,new_conflict_families=families,new_conflict_roles=roles,
        no_removed_intrinsic_zero_lower_side_in_new_certificate=True,three_genuine_amplitude_lower_sides=[r['original_side_index'] for r in lowers],
        OR_groups_not_evaluated_at_a_point_because_conjunction_infeasible=True,all7_ORs_and13680_candidates_retained=True,
        original_quality='147/173',scientific_tolerance=0,no_actual_quality_threshold_relaxation=True,
        no_nonlinear_or_full_squared_model_infeasibility_claim=True,no_automatic_third_LP_or_point=True,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False,
        next_CPU_structural_scope_binding=future,
        next_step='CPU-only structural check of the three genuine positive amplitude lower gates: exact native amplitude versus energy first-order expressions and squared-residual norm lower geometry. Keep actual quality lower bounds. No new LP, network derivative, GPU, real point or training.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：按统一规则去除2884非负切平面后，9086保留侧/20方向的线性筛查仍不可行。两LP/CPU{review["CPU_seconds"]:.3f}秒；新21条精确证书独立复核20方向抵消/严格负原右端，420斜率回查真实报告一致。'
        '冲突9幅度能量/7MSE/5过渡上界，涉及5原失败目标、11原通过保护和5扩展峰值界；没有已去除的零下界、OR、面部坐标下限或两条更严局部目标。3条下界是左臂10:20/右臂10:20/右指0:60真实幅度正下界，不能当作冗余界直接删除。'
        '原门限/173/42/1440/7组13680候选保持；无合取可行点作OR逐点验收，非真实平方/非线性无解或质量证书。原CPU资源关闭，本轮无第三次LP/GPU/新导数/真实点/更新/训练/holdout/论文修改，质量147/173。下一仅CPU复核3真实幅度下界的原生幅度与能量局部表达，不新增求解。'
        f'见[实际筛查与新冲突证书]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E397 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local_notice+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E397一次9086侧CPU筛查与新21条精确冲突独立复核；仍局部不可行，无零下界附加平面，不外推真实无解。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-397 |' not in text,'Unique E397 ledger');pos=text.index('| E-396 |')
    row=(f'| E-397 | 去附加切平面的CPU必要筛查 | 9086保留侧、20方向、两LP；7组存在条件保留 | CPU{review["CPU_seconds"]:.3f}秒，新21条精确冲突/420原斜率回查，原资源关闭 | [筛查与独立证书](../{target}) | 固定线性筛查仍不可行；3真幅度下界保留，非真实无解证明 | 无GPU/真实点/训练，质量147/173；下一CPU幅度下界表达复核 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check')
    c.require('27 open / 384 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Delivered task and intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only previous workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E397_RETAINED_SCREEN_CONFLICT_DELIVERED_NO_ADDITIONAL_SOLVES',summary_binding=binding,
        workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        protected_sources_and_manuscripts_unchanged=True,no_additional_LP_GPU_point_or_training_started=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'],actual_LP_calls=2,quality='147/173')),flush=True)
if __name__=='__main__':main()
