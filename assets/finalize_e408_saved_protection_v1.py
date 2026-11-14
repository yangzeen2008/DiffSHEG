# -*- coding: utf-8 -*-
"""Independent full-column, certificate and process-closure admission."""
from pathlib import Path
from fractions import Fraction as F
import json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e408_saved_protection_v1 as p
c=p.c;SOURCE='assets/finalize_e408_saved_protection_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E408_FULL_REVIEW_AND_RESOURCES_CLOSED' and not out['errors'] and review['status']=='COMPLETE_E408_FULL173_ATOMIC_AND_CERTIFICATE_NO_ADMISSION','Completed bounded saved-output CPU review')
    c.require(review['CPU_seconds']<180 and out['parent_seconds']<200 and review['CPU_peak_RSS_bytes']<2<<30,'CPU180/parent200/2GiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    for key in ('structure_binding','composite_binding','protection_binding','certificate_binding'):c.require(c.snapshot(review[key]['path'])['binding']==review[key],'Complete original CPU artifact binding')
    report=p.read(review['protection_binding']['path']);projection=p.read(review['certificate_binding']['path']);structure=p.read(review['structure_binding']['path']);composite=p.read(review['composite_binding']['path'])
    contract=get('protection_contract');numeric=get('protection_numeric_plan');packet=get('certificate_packet');certificate=get('certificate');model=get('primitive_model');original=get('registry');protocol=get('protocol')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits=[]
    def exited(handle):
        c.require(handle['physical_handle_closed'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original physical process handle closed')
        original_process=handle['original_process'];exits.append(not_live(dict(pid=original_process['pid'],native_birth_100ns=original_process['native_create_time_100ns'])))
    def closed(clean):
        c.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'],'Original owned Job closed without remaining members/failures')
        if clean.get('popen_close') is not None:exited(clean['popen_close'])
    closed(out['owned_cleanup']);GPU=get('GPU_worker');GPU_out=get('GPU_outcome');root=get('GPU_root')
    c.require(GPU_out['status']==GPU['status']=='COMPLETE_ONE_E404_DIRECTION_CAPTURE_NO_ADMISSION' and not GPU_out['errors'],'Actual saved GPU capture completed; original later adjoint STOP preserved')
    closed(GPU_out['owned_cleanup']);exited(root['original_coordinator_handle_close'])
    historical_co=p.read('logs/e404_certificate_direction_preparation_20261018/coordinator_result_v1.json');closed(historical_co['outer_owned_cleanup'])
    for row in historical_co['coordinator_owned_handle_closures']:exited(row['result'])
    c.require(GPU['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800) and GPU['source_probe_restored'] and GPU['temporary_E346_and_B1_restored'] and GPU['original_parameter_and_buffer_objects_and_versions_restored'] and GPU['state_hash_before']==GPU['state_hash_after']==protocol['derived_encoder_hash'] and GPU['new_parameter_points']==GPU['optimizer_updates']==GPU['parameter_VJPs']==0,'Original actual zero-update network execution, state and objects restored')
    signed=get('signed');c.require(GPU['raw_binding']==plan['inputs']['capture']['binding'] and c.snapshot(GPU['signed_direction_binding']['path'])['binding']==GPU['signed_direction_binding']==plan['inputs']['signed']['binding'],'Same durable capture and signed tangent receipt')
    c.require(signed['source_gradient_full_SHA_and_named_digest']==GPU['direction_input'] and GPU['direction_input']['full_SHA_verified'] and GPU['anchor_input']['full_SHA_verified'] and signed['direction_sign']==-1 and signed['positive_raw_normalizer']==protocol['direction_raw_norm'],'Actual original full parameter inputs and executed rounding/normalizer')
    c.require(structure['primal_arrays_exact']==13 and structure['internal_history_tangents_checked']==3 and structure['all22_arrays_checked'] and len(structure['rows'])==28,'Exact13 primals,all9 tangents and3 live histories')
    reference=get('reference');r28=get('review28');ind28=get('independent28')
    c.require(r28['all_original28_passed'] and ind28['all28_passed'] and reference['all21_full_SHA_and_named_digests_verified'],'Uniform parameter-only reference and independently complete28 pairing')
    rows=report['native_rows'];known={r['metric']:r for r in structure['rows']}
    c.require([r['metric'] for r in rows]==original['metric_order'] and len(rows)==173 and original['direction_indices']==list(range(20)),'Original173 metric order and20 directions')
    for row,guard in zip(rows,contract['native_guard_rows']):
        c.require(row['metric']==guard['metric'] and row['original_native_value']==guard['E346_value'] and row['original_native_cap']==guard['original_native_cap'] and row['currently_passed']==guard['currently_passed'],'Same original quality values,caps and flags on all173')
        for label in ('plus','minus'):
            actual=row[label+'_unit_direction_derivative'];independent=row['independent_'+label+'_derivative']
            c.require(math.isfinite(actual) and math.isfinite(independent) and abs(actual-independent)<=numeric['slope_abs']+numeric['slope_rel']*abs(independent),'Both signed native responses independently agree')
        if row['metric'] in known:
            target=known[row['metric']]['observed_JVP_adjoint'];c.require(abs(row['plus_unit_direction_derivative']-target)<=numeric['known28_abs']+numeric['known28_rel']*abs(target),'Physical expressions agree with all28 uniformly reviewed output pairings')
    c.require(sum(r['currently_passed'] for r in rows)==147 and len(report['geometry_checks'])==20 and all(r['maximum_error_over_numeric_limit']<=1 for r in report['geometry_checks']) and report['minimum_independent_principal_log_pi_margin']>1e-8,'All output geometry coordinates agree and original quality remains147/173')
    by={r['metric']:r for r in rows}
    c.require(len(report['canonical42'])==42 and len(report['peak_transitions'])==2773 and len(report['raw_face_coordinates'])==3060 and len(report['original1440_floors'])==1440 and len(report['existential_obligations'])==7,'Full42/2773/3060/1440/7 coverage')
    for row,guard in zip(report['canonical42'],contract['canonical42_direct_native_predicates']):
        c.require(all(row[key]==value for key,value in guard.items()) and row['plus_native_derivative']==by[row['metric']]['plus_unit_direction_derivative'] and row['minus_native_derivative']==by[row['metric']]['minus_unit_direction_derivative'],'Every original42 predicate and projected response')
    transitions={(r['frame_to'],r['joint_index']):r for r in report['peak_transitions']}
    c.require(len(transitions)==2773,'No duplicate/missing transition primitive')
    for guard in contract['conjunctive_peak_transition_rows']:
        row=transitions[(guard['frame_to'],guard['joint_index'])]
        c.require(row['original_cap']==guard['effective_native_angle_cap'] and row['energy_minus_derivative']==-row['energy_plus_derivative'] and row['native_parents']==guard['native_parent_metrics'] and row['smooth_energy_derivative_verified'],'Unchanged original transition caps,lineage and two signed energy slopes')
    face={(r['frame'],r['channel_index']):r for r in report['raw_face_coordinates']};c.require(len(face)==3060,'No duplicate/missing raw face coordinate')
    for guard in contract['conjunctive_raw_face_coordinate_rows']:
        row=face[(guard['frame'],guard['channel_index'])]
        c.require(row['effective_raw_lower']==guard['effective_raw_lower'] and row['effective_raw_upper']==guard['effective_raw_upper'] and row['lower_slack']==row['value']-guard['effective_raw_lower'] and row['upper_slack']==guard['effective_raw_upper']-row['value'] and row['raw_coordinate_minus_derivative']==-row['raw_coordinate_plus_derivative'],'Original face bounds and unaltered signed coordinate slopes')
    for row,guard in zip(report['original1440_floors'],contract['original1440_other_face_floor_records']):
        cell=face[(guard['frame'],guard['channel_index'])]
        c.require(row['frame']==guard['frame'] and row['channel_index']==guard['channel_index'] and row['required_raw_floor']==guard['required_raw_floor'] and row['original_slack']==cell['value']-guard['required_raw_floor'] and row['plus_slack_derivative']==cell['raw_coordinate_plus_derivative'] and row['minus_slack_derivative']==-row['plus_slack_derivative'],'All1440 original lower floors and links')
    for row,guard in zip(report['existential_obligations'],contract['existential_range_obligations']):c.require(row['metric']==guard['metric'] and row['operator']==guard['operator'] and row['original_bound']==guard['bound'] and row['future_witness_not_frozen'],'All7 original OR obligations; no new witness chosen')
    # Independent exact certificate replay, without using the producer helper.
    unpack=lambda value:F(int(value['numerator']),int(value['denominator']))
    exact=machine=rhs=rounding=F(0);envelope=0.
    for term,y_raw,side in zip(packet['primitive_terms'],certificate['multipliers'],certificate['original_side_indices']):
        y=unpack(y_raw);sign=1 if side%2==0 else -1;primitive=model['primitive_rows'][side//2]
        c.require(y>=0 and y==unpack(term['exact_certificate_multiplier']) and side==term['original_side_index'] and sign==term['sign'] and primitive['key']==term['key'] and primitive['family']==term['family'],'Original certificate multipliers,side signs and primitive identity')
        if term['family']=='MSE':slope=by[term['key']]['plus_unit_direction_derivative']
        elif term['family']=='amplitude_energy':slope=report['amplitude_energy_primitives'][term['key']]['slope']
        else:
            c.require(term['family']=='transition_energy','Declared smooth primitive family');lineage=term['physical_primitive_lineage'];slope=transitions[(lineage['frame_to'],lineage['joint_index'])]['energy_plus_derivative']
        s=F(slope);coefficient=F(term['actual_signed_Float64_scalar_coefficient'])
        bound=F(primitive['upper_exact'])-F(primitive['base']) if sign==1 else F(primitive['base'])-F(primitive['lower_exact'])
        c.require(bound==F(model['conjunctive_rhs_exact'][side]),'Original exact side RHS')
        exact+=y*sign*s;machine+=coefficient*s;rhs+=y*bound;rounding+=(coefficient-sign*y)*s;envelope+=float(y)*(numeric['slope_abs']+numeric['slope_rel']*abs(slope))
    c.require(len(certificate['multipliers'])==21 and sum((unpack(v) for v in certificate['multipliers']),F(0))==1 and rhs==unpack(certificate['weighted_original_RHS_exact'])<0,'Original normalized nonnegative certificate and negative RHS')
    c.require(exact==unpack(projection['exact_certificate_new_entry']) and machine==unpack(projection['actual_machine_coefficient_new_entry']) and rounding==unpack(projection['coefficient_rounding_contribution'])==machine-exact and envelope==projection['inherited_numeric_agreement_envelope'],'Independent exact and machine coefficient projections')
    c.require(exact!=0 and float(exact)+envelope<0 and projection['negative_at_inherited_numeric_agreement_limits'],'Only this old certificate fails the expanded matrix annihilation requirement')
    from assets.finalize_e400_composite_output_v1 import arrays
    capture=arrays(plan['inputs']['capture']['binding']['path']);seed=arrays(plan['inputs']['extra_output_seed']['binding']['path'])
    q=seed['cotangent'][1];v=capture['tangent_committed'][1];q_dot=sum((F(a)*F(b) for a,b in zip(q,v)),F(0))
    c.require(len(q)==len(v)==11520 and capture['primal_committed'][1].tobytes()==seed['original_anchor_committed'][1].tobytes(),'Actual fixed composite output seed and same anchor')
    c.require(abs(float(q_dot)-signed['actual_g_dot_constructed_d'])<=1e-10+1e-7*abs(signed['actual_g_dot_constructed_d']) and abs(float(machine-q_dot))<=envelope and composite['actual_g_dot_constructed_d']==signed['actual_g_dot_constructed_d'],'Full primitive certificate response agrees with actual fixed-q pairing and constructed tangent')
    c.require(len(model['primitive_rows'])==5985 and len(model['conjunctive_rhs_exact'])==11970,'Original complete affine model retained for next step')
    old_stop=get('old_stop');c.require(old_stop['status']=='STOP_E405_ACTUAL_JVP_SAVED_NATIVE28_NOT_ADMITTED' and not old_stop['new_column_admitted'],'Original version STOP kept immutable')
    independent=p.save('independent_complete_column_admission_v1.json',dict(status='PASS_E408_COMPLETE_SAVED_COLUMN_AND_INDEPENDENT_CERTIFICATE_REPLAY',finalizer_binding=c.snapshot(SOURCE)['binding'],process_exit_observations=exits,original_resources_closed=True,original173_values_caps_flags_unchanged=True,full42_2773_3060_1440_7_checked=True,uniform28_reference_binding=plan['inputs']['reference']['binding'],exact_certificate_entry=projection['exact_certificate_new_entry'],machine_certificate_entry=projection['actual_machine_coefficient_new_entry'],actual_fixed_q_pairing=float(q_dot),actual_certificate_entry=float(exact),certificate_numeric_envelope=envelope,old_specific_certificate_invalid_for_expanded_serialized_matrix_only=True,expanded_feasibility_unknown=True,finite_quality_unknown=True,full_parameter_map_reads=0,verification_seconds=time.monotonic()-began))
    plus=[old+[row['plus_unit_direction_derivative']] for old,row in zip(original['plus_response_rows'],rows)];minus=[old+[row['minus_unit_direction_derivative']] for old,row in zip(original['minus_response_rows'],rows)]
    c.require(all(len(row)==21 and all(math.isfinite(x) for x in row) for row in plus+minus),'Complete173 by21 signed matrix, no missing coefficient zero-filled')
    registry=p.save('admitted_native_projected_columns21_v1.json',dict(status='ACTUAL_ORIGINAL20_PLUS_ONE_CERTIFICATE_DIRECTION_ADMITTED_WITH_UNIFORM_STABLE_REFERENCE_V2',metric_order=original['metric_order'],direction_indices=list(range(21)),plus_response_rows=plus,minus_response_rows=minus,original20_registry_binding=plan['inputs']['registry']['binding'],original_column_reports=original['original_column_reports']+[dict(index=20,binding=review['protection_binding'])],new_direction=dict(index=20,sign=-1,source_gradient_binding=signed['source_gradient_binding'],positive_raw_normalizer=signed['positive_raw_normalizer'],actual_construction_binding=plan['inputs']['signed']['binding']),uniform_stable_reference_binding=plan['inputs']['reference']['binding'],independent_admission_binding=independent,primitive_responses_retained_in_original_per_column_reports=True,no_coefficient_sign_margin_or_radius_selected=True,old_specific_certificate_no_longer_annihilates_this_matrix=True,expanded_feasibility_unknown=True,finite_quality_unknown=True,original_quality='147/173'))
    saved=p.read(registry['path'])
    for label in ('plus_response_rows','minus_response_rows'):
        c.require([[float(x).hex() for x in row[:20]] for row in saved[label]]==[[float(x).hex() for x in row] for row in original[label]],'All original20 coefficient bits preserved after registry roundtrip')
    future=p.save('next_CPU_expanded_affine_model_scope_v1.json',dict(status='PREPARED_CPU21_COLUMN_AFFINE_CONSOLIDATION_NO_SOLVE_NOT_RUN',admitted21_registry_binding=registry,actual_new_protection_binding=review['protection_binding'],original20_primitive_model_binding=plan['inputs']['primitive_model']['binding'],original_certificate_binding=plan['inputs']['certificate']['binding'],actual_new_certificate_projection_binding=review['certificate_binding'],independent_column_admission_binding=independent,scope='CPU-only assemble original5985-primitive11970-side affine model with21 actual direction columns. Preserve original173 caps,42 regions,1440 floors,upper/7 OR obligations and all old20 coefficient bits. Recheck exact old specific certificate new-column projection and side signs. Do not solve an LP/correction, choose a radius/step/witness, create a parameter direction/point, run network/GPU or AD, reread full parameter maps, update or train. No automatic later step or retry.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_solves=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False))
    title='E408完整保护响应及原证书新列复核通过，第21方向验收'
    text=f'''# E408 完整保护响应与第21方向验收

已完成：全部173项指标的正反方向响应、42区域、2773个转移能量、3060个原始面部坐标、1440个下限保护和7项OR义务，均按原规则复核。两条独立CPU几何路径一致，原13组输出及3段内部历史完整；28项使用统一稳定参考的既有通过结果，没有修改阈值。

本次CPU计算{review['CPU_seconds']:.3f}秒，父流程{out['parent_seconds']:.3f}秒，观察RSS上限{review['CPU_peak_RSS_bytes']}字节。已独立确认本轮进程/Job/物理句柄及原GPU任务的资源关闭。未重新调用GPU或网络、未读完整参数图、未做参数回传；只对已保存输出做CPU几何微分。

独立精确有理数复核得到原证书的新方向加权响应为{float(exact):.14g}，继承的数值一致性包络为{envelope:.6g}，显著为负，与实际固定q·JVP及g·d一致。因此原先那一组证书乘子不能继续证明加入新列后的序列化仿射系统不可行；这不说明新系统可行，仍可能存在其他证书，也不证明任何有限步长安全。

第21方向现已在独立复核及资源关闭后登记。响应矩阵由173×20扩至173×21，原20列所有浮点系数逐位保留；原E405/E407失败版本记录未改写。该列是一个方向上完整指标响应，不是新增145个完整参数梯度。

沿此方向，原26个失败指标中12项局部降低、14项局部升高；原147个通过指标中46项局部升高。没有选择步长或生成参数点，不能把局部方向导数当作实际质量提升。当前质量仍147/173，未训练。

下一步仅CPU整合21列的5985原子量/11970侧仿射模型，保留所有原约束并复核旧20列及证书；预算90秒，不求解、不生成方向/参数点、不自动后续批次。目前不需要GPU服务器。
'''
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E408_COMPLETE_SAVED_JVP_PROTECTION_CERTIFICATE_AND21_COLUMN_ADMISSION',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_admission_binding=independent,admitted21_registry_binding=registry,protection_binding=review['protection_binding'],certificate_binding=review['certificate_binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_seconds=review['CPU_seconds'],parent_seconds=out['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],original_resources_closed=True,new_column_admitted=True,native_response_matrix_shape=[173,21],old20_coefficient_bits_preserved=True,original_quality='147/173',actual_certificate_new_entry=float(exact),original_specific_certificate_invalid_for_new_serialized_matrix=True,expanded_feasibility_unknown=True,finite_quality_unknown=True,no_step_or_radius_selected=True,historical_STOPs_preserved=True,new_GPU_calls=0,new_network_calls=0,new_parameter_AD_calls=0,CPU_output_geometry_forward_AD_only=True,full_parameter_map_reads=0,new_solves=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=future))
    notice=f'> **2026-10-18 {title}**：原13输出/3活历史、统一28参考、完整173双向/42区域/2773转移/3060面部/1440下限/7 OR响应通过两条独立CPU几何复核；CPU{review["CPU_seconds"]:.3f}秒、原资源闭。原证书新列精确响应{float(exact):.12g}，包络{envelope:.3g}，仅旧特定乘子不再证明扩展系统不可行；新系统可行性/有限质量未知。正式登记173×21、旧20系数逐位保留，历史STOP不改，质量147/173。无GPU/网络/参数AD/完整图重读/点/求解/更新/训练/正文修改。下一纯CPU90秒整合完整21列模型，不求解。见[完整响应与新列验收]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E408 admission delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E408保存真实JVP的完整173/原子保护/原证书新列复核、独立资源关闭验收；登记173×21并逐位保留旧20列，质量不变、未求解或生成点。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-408 |' not in body,'Unique E408 experiment ledger');position=body.index('| E-407r2 |');row=f'| E-408 | 完整保护响应与证书新列 | 保存真实JVP、双CPU几何、精确21项证书重放 | 全173/42/2773/3060/1440/7覆盖；CPU{review["CPU_seconds"]:.3f}秒、资源闭；173×21验收 | [完整响应与独立验收](../{summary["path"]}) | 旧特定证书新列{float(exact):.8g}不再为零，不等于可行或质量提升 | 下一CPU整合21列完整仿射模型；质量147/173，无GPU/点/求解/训练 |\n';path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Operational workbench refresh/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E408_COMPLETE21_COLUMN_ADMISSION_DELIVERED_NO_SOLVE',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,no_following_affine_model_solve_GPU_point_or_training_started=True,independent_review_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E408_21_COLUMN_ADMITTED_NO_SOLVE_OR_QUALITY_IMPROVEMENT',receipt=receipt,CPU_seconds=review['CPU_seconds'],certificate_entry=float(exact),native_matrix=[173,21])),flush=True)

if __name__=='__main__':main()
