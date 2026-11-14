"""Independent JSON numerical readback and a stopping verdict, no new experiment."""
from pathlib import Path
from collections import Counter
import json,math,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e577_saved_output_audit_v1 as p
from assets.build_e577_saved_output_audit_executor_v1 import build
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS=p.NS;SOURCE='assets/finalize_e577_saved_output_audit_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
SOURCES=[SOURCE,p.SOURCE,'assets/prepare_e577_saved_output_audit_v1.py','assets/build_e577_saved_output_audit_executor_v1.py','assets/worker_e577_saved_output_audit_body_v1.py']
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_outputs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)


def main():
    p.c.framework_free();p.c.require((ROOT/p.SOURCE).read_text('utf8')==build(),'Exact original owned executor derivation')
    out=p.read(NS+'/actual_outcome_v1.json');plan=p.read(NS+'/execution_plan_v1.json');worker=p.read(NS+'/CPU_worker_result_v1.json')
    p.c.require(out['status']==worker['status']=='COMPLETE_E577_SAVED_TRIPLET_MECHANISM_AUDIT'
        and not out['errors'] and out['resources_closed'] and out['owner_seconds']<120
        and worker['CPU_seconds']<90 and worker['CPU_peak_RSS_bytes']<2<<30 and not worker['CUDA_initialized'],'Actual bounded CPU completion')
    for b in plan['input_bindings']+plan['archive_bindings']:p.check(b)
    for key in ('original_profiles_binding','decomposition_binding','amplitudes_binding'):p.check(worker[key])
    for item in (out,worker):p.c.require(all(item[k]==0 for k in ZERO if k in item),'No GPU/AD/solver/new output or update')
    owned=p.read(NS+'/CPU_owned_outcome_v1.json');p.c.require(not owned['errors'] and p.closed(owned['owned_cleanup']),'Original Job and handles closed')
    proc=owned['owned_cleanup']['popen_close']['original_process'];exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    guards=[]
    for mode,condition in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
        guard=p.read(p.PREP+'/'+mode+'_owned_outcome_v1.json');result=p.read(p.PREP+'/'+mode+'_guard_result_v1.json')
        p.c.require(not guard['errors'] and guard['resources_closed'] and p.closed(guard['owned_cleanup']) and result['condition']==condition,'Actual guards and original handles closed')
        proc=guard['owned_cleanup']['popen_close']['original_process'];guards.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    profiles=p.read(worker['original_profiles_binding']['path']);data=p.read(worker['decomposition_binding']['path']);amplitudes=p.read(worker['amplitudes_binding']['path'])
    rows=data['rows'];amps=amplitudes['rows'];numeric=plan['numeric_verification'];near=lambda x,y:abs(x-y)<=numeric['absolute']+numeric['relative']*max(abs(x),abs(y))
    p.c.require(len(rows)==216 and len(amps)==168 and len(profiles['methods'])==3 and profiles['summary']==worker['summary'],'Complete3x72 derivative rows/3x56 amplitudes')
    by_method={x['method']:x for x in profiles['methods']};checks=[]
    ref=p.read(plan['reference_contract_binding']['path']);detail=p.read(plan['E521_details_binding']['path'])
    expected=dict(ref['strict_paired_reference_profiles']);expected['fixed_E521']=detail['native_profile']
    maximum_identity=0.;maximum_native=0.;unresolved=[]
    for method,item in by_method.items():
        native=item['all173_native_profile'];p.c.require(native==expected[method] and len(native)==173,'Independent original173 profile equality')
        chosen=[r for r in rows if r['method']==method]
        p.c.require(len(chosen)==72 and len({r['metric'] for r in chosen})==72,'Every derivative component/region/group present once')
        for r in chosen:
            P,T,C,E=[r[k] for k in ('P','T','C','E')];a=(math.sqrt(P)-math.sqrt(T))**2;b=2*(math.sqrt(P*T)-C)
            identity=math.fsum((P,T,-2*C));error=abs(E-identity);maximum_identity=max(maximum_identity,error)
            maximum_native=max(maximum_native,abs(E-native[r['metric']]))
            p.c.require(P>=0 and T>=0 and E>=0 and near(E,identity) and near(a,r['magnitude_mismatch']) and near(b,r['alignment_mismatch'])
                and near(E,a+b) and r['native_MSE']==native[r['metric']] and near(E,r['native_MSE']), 'Independent serialized decomposition versus actual native source')
            p.c.require(all(near(r[k],r['independent_fsum'][k]) for k in ('P','T','C','E')),'Worker independent fsum facts retained')
            threshold=numeric['absolute']+numeric['relative']*max(P,T,abs(C),E)
            p.c.require(r['verification_scale']==threshold and r['normalized_alignment_resolved']==(P>threshold and T>threshold),'Original numerical resolution, separate from scientific0')
            if r['normalized_alignment_resolved']:p.c.require(near(r['cosine'],C/math.sqrt(P*T)),'Independent alignment cosine')
            else:p.c.require(r['cosine'] is None,'No arbitrary epsilon for unresolved alignment');unresolved.append(dict(method=method,metric=r['metric']))
            order=r['derivative_order'];ends=list(range(order,60));seams=[t for t in ends if any(t-order<s<=t for s in (30,40,50))]
            expected_endpoints=ends if r['region']=='full' else seams if r['region']=='seam' else [t for t in ends if t not in seams]
            p.c.require(r['endpoints']==expected_endpoints,'Absolute true committed-stencil support')
        for component in {r['component'] for r in chosen}:
            for group in {r['group'] for r in chosen if r['component']==component}:
                part={r['region']:r for r in chosen if r['component']==component and r['group']==group}
                d=part['full']['reduction_denominator']
                p.c.require(d==part['seam']['reduction_denominator']+part['interior']['reduction_denominator'],'Disjoint support counts')
                for k in ('P','T','C','E'):
                    reconstructed=math.fsum(part[s][k]*part[s]['reduction_denominator'] for s in ('seam','interior'))/d
                    p.c.require(near(part['full'][k],reconstructed),'Independent seam/interior weighted full identity')
        own=[x for x in amps if x['method']==method];p.c.require(len(own)==56 and len({x['metric'] for x in own})==56,'All original physical amplitude rows')
        for x in own:p.c.require(abs(x['prediction_amplitude']-x['target_amplitude'])==native[x['metric']]==x['original_absolute_error'],'Raw physical amplitude and target error exactly reproduce source')
        checks.append(dict(method=method,all173_original_values_equal=True,all72_support_and_reduction_identities_passed=True,all56_amplitudes_passed=True))
    p.c.require(by_method['fixed_E521']['full_original_gate_review']==detail,'Every original E521 primitive and full gate exactly identical')
    targets={r['metric']:r['T'] for r in rows if r['method']=='unmoved_B1'}
    p.c.require(all(r['T']==targets[r['metric']] for r in rows),'Same own target derivative energies across all3 methods')
    save=lambda name,value:p.save(ROOT/NS,name,value)
    verified=save('independent_saved_numbers_supports_and_resource_readback_v1.json',dict(status='PASS_E577_ORIGINAL_PROFILES_SUPPORTS_AND_NUMERICAL_DECOMPOSITION',
        per_method_checks=checks,maximum_absolute_identity_residual=maximum_identity,maximum_absolute_direct_native_reduction_difference=maximum_native,
        native173_reproduction_tolerance=0,numerical_identity_verification= numeric,normalized_alignment_unresolved_rows=unresolved,
        same_target_energies_across3_methods=True,original_E521_all_physical_floor_OR_exactly_reproduced=True,
        independent_reduction_check_not_a_second_rotation_implementation=True,principal_log_branch_distance_not_newly_certified=True,
        original_worker_exit_fact=exit_fact,original_guard_exit_facts=guards,all_original_resources_closed=True,**ZERO))
    focal_keys=['component_mse/gesture_jerk/interior/left_fingers','component_mse/face_acceleration/seam/other_face','component_mse/gesture_velocity/seam/left_arm']
    focal=[r for r in rows if r['metric'] in focal_keys]
    dominant=Counter(r['method'] for r in rows if r['alignment_mismatch']>r['magnitude_mismatch'])
    focal_amps=[x for x in amps if x['metric']=='amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/left_fingers']
    facts=save('actual_three_method_mechanism_information_and_limits_v1.json',dict(status='DESCRIPTIVE_MAGNITUDE_ALIGNMENT_INFORMATION_NOT_INTERVENTION_BENEFIT',
        focal_rows=focal,full_left_fingers_physical_amplitudes=focal_amps,alignment_term_larger_count_per72=dict(dominant),
        all216_original_supports_reported=True,ratios_not_independent_sample_statistics=True,
        magnitude_fraction_not_maximum_scaling_benefit=True,alignment_term_not_proof_of_timing_cause=True,
        no_GT_scaling_time_shift_or_modified_motion_evaluated=True,
        additional_measurement='The original E521 whole left-fingers amplitude is smaller than both its own B1/CFM outputs and the target, while its interior derivative error has poor vector alignment. Magnitude-only MSE interpretation was inadequate.',
        coordinate_dependent_local_differences_not_world_space_derivatives=True,near_pi_stability_not_proven=True,
        original_gates_summary=profiles['summary'],**ZERO))
    decision=save('terminal_correction_and_unjustified_envelope_implementation_decision_v1.json',dict(
        status='STOP_LOCAL_BASIS_CORRECTION_AND_DEFER_UNSUPPORTED_ENVELOPE_ARCHITECTURE_NO_NEXT_EXPERIMENT',
        independent_binding=verified,mechanism_facts_binding=facts,
        cost=dict(owner_seconds=out['owner_seconds'],worker_seconds=worker['CPU_seconds'],worker_peak_RSS_bytes=worker['CPU_peak_RSS_bytes'],input_archive_bytes=1188867),
        information_value='One cheap archived audit successfully removed the false inference that large target jerk MSE means excessive prediction self-jerk. It does not establish which generator representation, training objective or data protocol will improve quality.',
        current_route_stopped=True,existing_five_column_gate_implementation=False,regional_activity_shape_model_implementation=False,
        why_no_architecture_now='Alignment dominates the chosen identity for all72 component/support/group rows in each method, and amplitude deficits/excesses coexist. This descriptive pattern does not isolate an identifiable envelope representation or a matched-quality causal benefit. A new architecture or a GPU run would currently be speculative.',
        no_scale_or_loss_only_repair_claim=True,no_new_architecture_inferred_from_certificate=True,
        no_automatic_followup_experiment=True,quality_counts_unchanged=dict(Scott=173,Wayne=75,total_per_case=173),
        next_nonexperimental_action='Return to original paper/project method and baseline objectives using source/config/protocol records only; explicitly distinguish this strict development Pareto screen from the original research claim. Do not launch another gradient or audit chain without a concrete original-task benefit.',**ZERO))
    next_scope=save('next_CPU_original_mainline_objective_and_baseline_reset_scope_v1.json',dict(
        status='CPU_ONLY_ORIGINAL_RESEARCH_OBJECTIVE_RESET_NO_EXPERIMENT_AUTHORIZED',input_bindings=[verified,facts,decision,
            p.bind('logs/e573_minimum_finite_quality_test_design_20261020/minimum_finite_quality_test_and_already_known_verdict_v1.json'),
            p.bind('logs/e575_wayne_necessary_obstruction_20261020/basis_only_condition_gate_local_repair_route_stopping_decision_v1.json')],
        scope='Read source/config/original project-method and baseline protocol records to identify the original research objective, what implementation and finite evidence already exist, which claim this rejected local correction actually tests, and one concrete original-task deliverable or an explicit stop. No manuscript drafting, novelty claim without research, new diagnostics/gradient/solver/arrays/model/checkpoint/GPU/AD, method implementation, training, new cases or automatic experiment. Do not convert this into another open-ended audit sequence.',
        no_next_experiment_issued=True,automatic_retries=0,**ZERO))
    publish(out,worker,verified,decision,next_scope,focal,focal_amps,exit_fact,guards)


def publish(out,worker,verified,decision,next_scope,focal,focal_amps,exit_fact,guards):
    lines=['# E577：已有三方法输出的真实CPU机制审计','',
        '**三种方法的原173指标全部逐项精确复现，E521全部原物理/下限/OR结果一致；当前信息不支持直接实施幅度包络新架构。停止原局部修正及无依据的架构扩展，不安排下一次GPU或训练。**','',
        '## 实际发现','',
        '| 方法 | 左手指整段物理幅度（rad） | 目标幅度（rad） | 内部jerk误差 | 导数RMS大小差项占比 | 向量/时序对齐项占比 | 对齐余弦 |','|---|---:|---:|---:|---:|---:|---:|']
    for method in ('unmoved_B1','original_CFM_fixed_point','fixed_E521'):
        a=next(x for x in focal_amps if x['method']==method);r=next(x for x in focal if x['method']==method and x['metric']=='component_mse/gesture_jerk/interior/left_fingers')
        lines.append('| {} | {:.8g} | {:.8g} | {:.10g} | {:.4f}% | {:.4f}% | {:.6g} |'.format(method,a['prediction_amplitude'],a['target_amplitude'],r['E'],100*r['magnitude_fraction'],100*r['alignment_fraction'],r['cosine']))
    lines += ['',
        '这里的jerk误差使用原局部SO3差分约定，不是动作自身的jerk能量。E521左手指整体幅度不足，而内部jerk的预测能量约85089.67、目标能量约104223.91；该误差不能简单解释成预测整体动得过快。相对自身B1和CFM，E521的幅度更低，对齐余弦也更低。','',
        '`E = P + T - 2C = (sqrt(P)-sqrt(T))² + 2(sqrt(P*T)-C)`','',
        '上述0.54%/99.46%仅是原固定序列在这一恒等式下的描述性分解。它不是缩放最多可改善多少的界，也不是“时序问题导致99.46%误差”的因果比例。向量方向、相位、关节局部坐标和目标对应均影响内积，不能单凭低余弦宣布应该加哪种模块。没有缩放、平移或改写任何动作。','',
        '每种方法的72条导数/区域/支持记录都由对齐项大于幅值差项，全部216条完整保存；这些重叠指标不提供216个独立样本。非嘴颌面部接缝加速度的E521误差中，约32.61%是幅值差项、67.39%是对齐项，说明不同区域不能套用一个统一解释。','',
        '## 原质量结果保持','',
        '| 方法 | 原173通过 | 区域42通过 | 下限1440通过 | 物理越界侧 | OR组通过 |','|---|---:|---:|---:|---:|---:|']
    for r in worker['summary']:lines.append('| {} | {} | {} | {} | {} | {}/7 |'.format(r['method'],r['passed_native173'],r['passed_canonical42'],r['passed_floor1440'],r['failed_physical_sides'],r['OR_passed']))
    lines += ['',
        '所有方法使用同一原Wayne案例、自身生成历史、原B1/CFM最小门槛及科学容差0。完整173指标、5985物理量/11970侧、42区域、1440下限、7OR/13680备选均重新计算。E521逐项结果与原保存评分完全相同，原E525末尾STOP及E526后续读回记录均保留。','',
        '原始Float64输出、首窗Float32空前缀、后三窗Float64生成历史、掩码和60帧唯一提交拼接均核验；没有读取checkpoint/大参数图或调用网络。评分使用真实原模块的物理转换与几何叶源码，不替代计算回调。','',
        '每条新分解在同一CPU任务内以NumPy直接误差、P/T/C及独立math.fsum核对，并复核full由真实seam/interior分区加权恢复。后续独立JSON读回重算所有标量恒等式、支持端点和原指标。数值验证仅用绝对1e-10/相对1e-11，原173指标复现要求精确相同，科学阈值不变。独立求和检查不等于第二套旋转实现或网络误差界；没有新增接近π稳定性证书。','',
        '## 决定与收益成本','',
        '这一次小审计有价值：排除了把“目标jerk误差大”直接等同于“预测自身抖动大”的错误解释。但结果还未识别可由某种包络/形态结构独立解决的机制，也未提供新表示改善有限质量的证据。因此不继续实现门控、旋转梯度扩方向、拟合缩放、加权loss或启动新架构训练。','',
        '当前局部修正分支到此停止；不自动安排下一个实验。下一项仅CPU对照原项目方法、配置和基线协议，恢复论文主任务与具体可交付目标，区分原研究主张和这次严格开发集Pareto筛查。没有明确原任务收益，就不再延长诊断链。','',
        '本次owner {:.3f}秒，工作计算{:.3f}秒，工作进程峰值{:.2f}MiB；原工作进程、两个实际守卫、Job与句柄全部关闭并独立核验退出。**0GPU/AD/求解/新输出/参数点/训练，原质量仍Scott173/173、Wayne75/173。**'.format(out['owner_seconds'],worker['CPU_seconds'],worker['CPU_peak_RSS_bytes']/(1<<20)),'',
        '[原始执行](actual_outcome_v1.json) · [全部216分解](all_derivative_magnitude_alignment_rows_v1.json) · [全部168物理幅度](all_original_physical_amplitudes_v1.json) · [独立复核](independent_saved_numbers_supports_and_resource_readback_v1.json) · [停止决定](terminal_correction_and_unjustified_envelope_implementation_decision_v1.json) · [原主线目标复核范围](next_CPU_original_mainline_objective_and_baseline_reset_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    brief='三方法原173指标精确复现；E521左手指内部jerk描述性对齐项约99.46%，不足以支持调强度或新架构实施'
    notice='> **2026-10-20 E577已有输出CPU实测完成**：'+brief+'。完整216分解/168幅度及原全部保护复核，资源闭、0GPU/新输出/训练，质量173/75保持。局部修正分支停止，不排下一实验；下一仅CPU恢复原研究任务与基线目标。见[真实审计]({link})。'
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E577已有输出CPU实测完成' not in raw.decode('utf8'),'Fresh operational notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-577 |' not in raw and raw.count(b'| E-576 |')==1,'Fresh experiment row')
    row='| E-577 | 已有Wayne三方法CPU幅值对齐实测 | 原4归档/真实几何/全部173及物理门槛精确复现/216分解 | 左手指内部jerk对齐项99.46%，不支持直接调强度或改网络 | [真实审计](../'+NS+'/result_summary_zh.md) | 描述性恒等式非因果或可干预收益，开发例非独立测试 | 局部修正分支停止，下一仅CPU原主线任务复核 |'
    path.write_bytes(raw.replace(b'| E-576 |',(row+nl).encode('utf8')+b'| E-576 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    checked=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+SOURCES)
    p.c.require('broken links     : 0' in update['stdout'],'Zero broken workbench links')
    for b in p.read(NS+'/execution_plan_v1.json')['input_bindings']+p.read(NS+'/execution_plan_v1.json')['archive_bindings']:p.check(b)
    paths=[x.relative_to(ROOT).as_posix() for folder in (ROOT/NS,ROOT/p.PREP) for x in sorted(folder.iterdir()) if x.is_file()]+DOCS+SOURCES
    p.save(ROOT/NS,'post_delivery_check_v1.json',dict(status='PASS_E577_ACTUAL_ARCHIVED_CPU_AUDIT_AND_STOPPING_VERDICT_DELIVERED',bindings=[p.bind(x) for x in paths],
        independent_binding=verified,decision_binding=decision,next_scope_binding=next_scope,all_original_resources_closed=True,
        original_worker_exit_fact=exit_fact,original_guard_exit_facts=guards,native173_exact_reproductions=3,
        derivative_decomposition_rows=216,physical_amplitude_rows=168,new_scientific_followup_experiment_issued=False,
        training_admitted=False,production_source_or_manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=checked,diff_check=diff,**ZERO))
    print(json.dumps(dict(status='PASS_E577_DELIVERY',exact_original173_profiles=3,decomposition_rows=216,amplitude_rows=168,
        all_original_resources_closed=True,new_GPU_calls=0,new_outputs=0,next_experiment_issued=False,broken_links=0)))


if __name__=='__main__':main()
