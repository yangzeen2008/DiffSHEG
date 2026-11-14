# -*- coding: utf-8 -*-
"""Admit actual one-direction receipts and preserve a21-column response registry."""
from pathlib import Path
from fractions import Fraction as F
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e404_direction_v1 as p
SOURCE='assets/finalize_e405_actual_direction_v1.py'

def closure(clean):
    p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'],'Original owned Job empty and physically closed')

def exited(h):
    p.require(h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original process handle closed without unresolved failures')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    o=h['original_process'];return not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))

def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');root=p.load('root_coordinator_outcome_v1.json');co=p.load('coordinator_result_v1.json');outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json');review=p.load('author_review_v1.json')
    p.require(root['status']=='PASS_E404_ROOT_AND_ORIGINAL_HANDLE_CLOSED' and not root['errors'] and co['status']=='PASS_ONE_REAL_DIRECTION_AND_CPU_WITHIN_600_SECONDS' and not co['errors'] and co['total_seconds']<600,'Actual GPU/CPU/cleanup passed original shared600sec')
    p.require(worker['status']==outcome['status']=='COMPLETE_ONE_E404_DIRECTION_CAPTURE_NO_ADMISSION' and not outcome['errors'] and worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800),'One actual real new direction and exactly800 fields per network')
    p.require(review['status']=='PASS_ONE_REAL_DIRECTION_ALL13_PRIMALS_AND28_ADJOINTS' and all(review[k] for k in ('all28_adjoint_checks_passed','all13_primal_arrays_exact','all3_internal_prefix_tangents_checked','all173_and_atomic_protection_checked','extra_composite_adjoint_checked','certificate_new_column_checked')),'Complete actual primal/adjoint/physical/certificate admission')
    closure(outcome['owned_cleanup']);closure(co['outer_owned_cleanup']);exit_observations=[exited(root['original_coordinator_handle_close']),exited(outcome['owned_cleanup']['popen_close'])]
    for row in co['coordinator_owned_handle_closures']:exit_observations.append(exited(row['result']))
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large input identity after owned runtime SHA; no new map reread')
    material={r['role']:r for r in protocol['materials']};get=lambda role:p.read(material[role]['binding']['path'])
    for key in ('review_binding','protection_binding','extra_composite_adjoint_binding','certificate_new_column_binding'):
        b=review[key];p.require(p.snapshot(b['path'])['binding']==b,'Actual admitted CPU artifact SHA')
    b=worker['signed_direction_binding'];p.require(p.snapshot(b['path'])['binding']==b,'Actual constructed direction receipt SHA');signed=p.read(b['path'])
    p.require(signed['direction_sign']==-1 and signed['positive_raw_normalizer']==protocol['direction_raw_norm'] and signed['source_gradient_binding']==protocol['signed_gradient_binding'] and signed['source_gradient_full_SHA_and_named_digest']==worker['direction_input'] and worker['direction_input']['full_SHA_verified'],'Actual signed source stream, positive normalization and full SHA/named digest')
    p.require(worker['source_probe_restored'] and worker['temporary_E346_and_B1_restored'] and worker['original_parameter_and_buffer_objects_and_versions_restored'] and worker['state_hash_before']==worker['state_hash_after']==protocol['derived_encoder_hash'] and worker['new_parameter_points']==worker['optimizer_updates']==worker['parameter_VJPs']==0,'Source/RNG/options/object versions restored, no point/update/VJP')
    composite=p.read(review['extra_composite_adjoint_binding']['path']);adjoints=p.read(review['review_binding']['path']);report=p.read(review['protection_binding']['path']);certificate_review=p.read(review['certificate_new_column_binding']['path'])
    from assets.certificate_new_column_e403_v1 import evaluate,unpack
    independent_certificate=evaluate(report,get('certificate_packet'),get('certificate'),get('primitive_model'),get('protection_numeric_plan'),p.require)
    p.require(independent_certificate==certificate_review and not certificate_review['original_certificate_still_annihilates_this_serialized_column'] and certificate_review['negative_at_inherited_numeric_agreement_limits'],'Actual new serialized primitive column invalidates these original multipliers; independent exact replay')
    from assets.finalize_e400_composite_output_v1 import arrays
    p.require(p.snapshot(worker['raw_binding']['path'])['binding']==worker['raw_binding'],'Actual durable JVP capture SHA')
    capture=arrays(worker['raw_binding']['path']);seed=arrays(material['extra_output_seed']['binding']['path']);q=seed['cotangent'][1];v=capture['tangent_committed'][1]
    p.require(capture['primal_committed'][1].tobytes()==seed['original_anchor_committed'][1].tobytes(),'Exact admitted E346 committed anchor')
    direct=math.fsum(a*b for a,b in zip(q,v));absolute=math.fsum(abs(a*b) for a,b in zip(q,v));target=signed['actual_g_dot_constructed_d'];tol=1e-10+1e-7*abs(target)
    p.require(abs(direct-target)<=tol and abs(direct-composite['actual_q_dot_real_JVP'])<=1e-12+1e-10*absolute and composite['actual_g_dot_constructed_d']==target,'Independent saved q dot actual JVP versus actually constructed g dot d')
    p.require(len(adjoints['rows'])==28 and all(r['passed'] and r['absolute_error']<=r['numerical_tolerance'] for r in adjoints['rows']),'All28 original fixed numerical gates admitted, no threshold change')
    old_plan=p.read('logs/e403_direction_expansion_design_20261018/CPU_plan_v1.json');old_row=old_plan['inputs']['registry'];p.verify(old_row);old=p.read(old_row['binding']['path']);contract=get('protection_contract')
    metrics=old['metric_order'];native=report['native_rows'];p.require(len(metrics)==len(native)==173 and [r['metric'] for r in native]==metrics and report['direction_index']==20 and old['direction_indices']==list(range(20)),'Original173 order and new direction20')
    for r,guard in zip(native,contract['native_guard_rows']):p.require(r['original_native_value']==guard['E346_value'] and r['original_native_cap']==guard['original_native_cap'] and r['currently_passed']==guard['currently_passed'],'Same original quality values/caps/pass flags, no new quality result')
    plus=[r+[n['plus_unit_direction_derivative']] for r,n in zip(old['plus_response_rows'],native)];minus=[r+[n['minus_unit_direction_derivative']] for r,n in zip(old['minus_response_rows'],native)]
    p.require(all(len(r)==21 and all(math.isfinite(x) for x in r) for r in plus+minus) and [r[:20] for r in plus]==old['plus_response_rows'] and [r[:20] for r in minus]==old['minus_response_rows'],'Every actual native coefficient present, all old20 columns untouched')
    registry=p.save('admitted_native_projected_columns21_v1.json',dict(status='ACTUAL_ORIGINAL20_PLUS_ONE_CERTIFICATE_DIRECTION_ADMITTED',metric_order=metrics,direction_indices=list(range(21)),plus_response_rows=plus,minus_response_rows=minus,
        original20_registry_binding=old_row['binding'],original_column_reports=old['original_column_reports']+[dict(index=20,binding=review['protection_binding'])],
        new_direction=dict(index=20,source_gradient_binding=protocol['signed_gradient_binding'],sign=-1,positive_raw_normalizer=protocol['direction_raw_norm'],actual_construction_binding=worker['signed_direction_binding']),
        primitive_responses_retained_in_original_per_column_reports=True,remaining_unknown_direction_indices=[],matrix_shape=[173,21],no_missing_or_small_response_zero_filled=True,no_step_radius_or_correction_coefficients_selected=True,
        no_new_quality_admission=True,training_authorized=False))
    independent=p.save('actual_independent_receipt_and21_column_review_v1.json',dict(status='PASS_E405_REAL_NEW_DIRECTION_AND21_NATIVE_COLUMNS',finalizer_binding=p.snapshot(SOURCE)['binding'],original_process_exit_observations=exit_observations,
        independently_replayed_actual_exact_certificate=independent_certificate,independent_saved_q_dot_real_JVP=direct,actual_g_dot_constructed_d=target,composite_absolute_error=abs(direct-target),original28_maximum_adjoint_error=max(r['absolute_error'] for r in adjoints['rows']),
        original20_native_columns_unchanged=True,admitted21_native_registry_binding=registry,all_original_native_caps_and_atomic_protections_preserved=True,no_full_parameter_map_reread=True,all_original_resources_closed=True))
    future=p.save('next_CPU_expanded_affine_model_scope_v1.json',dict(status='PREPARED_CPU_ONLY21_COLUMN_MODEL_CONSOLIDATION_NO_SOLVE',admitted21_native_registry_binding=registry,actual_new_full_protection_binding=review['protection_binding'],original20_primitive_model_binding=material['primitive_model']['binding'],original_certificate_binding=material['certificate']['binding'],actual_new_certificate_projection_binding=review['certificate_new_column_binding'],independent_actual_admission_binding=independent,
        scope='CPU-only assemble the original5985-primitive11970-side affine model with21 actual direction columns and preserve all original native173 caps,42 regions,1440 floors,upper and7 OR obligations. Recheck existing20 coefficient bytes, all21 side signs and exact original certificate new-column projection. Do not solve an LP/correction, select a step/radius/witness, generate a parameter point/direction, call network/GPU, train or read holdout.',
        old_certificate_invalid_only_for_its_specific_multiplier_vector=True,expanded_feasibility_and_finite_quality_unknown=True,worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False))
    phi=certificate_review['exact_entry_float'];machine=certificate_review['actual_machine_entry_float'];max_error=max(r['absolute_error'] for r in adjoints['rows']);title='E405真实新方向JVP及原证书新列复核完成'
    lines=['# E405 新方向真实响应结果','',
        f'固定负组合梯度方向的真实JVP通过。实际g·d为{target:.15g}，独立保存数组复算q·JVP为{direct:.15g}，误差{abs(direct-target):.6g}；28个原有指标伴随全部在原门限内通过，最大绝对误差{max_error:.6g}。','',
        f'原21项精确证书乘子对新增真实原子响应列的投影为{phi:.15g}；实际机器系数投影为{machine:.15g}，两者差异独立保存。该投影非零且在原数值一致性门限下为负，旧乘子不再能证明扩展后仿射矩阵不可行。此结论只针对这组旧乘子，不排除其他冲突证书，不证明约束可行或有限质量改善。','',
        '完整真实响应已保存：173指标、42区域、2773转移、3060表情原始坐标、1440幅度保护与7组OR；原20列保持不变，原生响应矩阵扩展为173×21。各原子量完整响应保留在逐列报告中，未以原生误差替代能量，也未将未知或微小系数填零。','',
        f'GPU阶段连同输入校验、方向构造、保存及状态复核为{outcome["outer_elapsed_seconds"]:.3f}秒，CPU复核{review["CPU_seconds"]:.3f}秒；共享全流程{co["total_seconds"]:.3f}/600秒，每个网络800次场调用、零参数VJP。CUDA峰值分配{worker["CUDA_peak_allocated_bytes"]}字节，峰值保留{worker["CUDA_peak_reserved_bytes"]}字节。','',
        '原参数、缓冲区、RNG、模式、对象及版本恢复；13原始数组一致、3内部历史切向传递通过；内外Job为空且关闭，原进程与句柄关闭。不额外导出方向文件、没有新修正参数点、求解、更新、训练或自动后续GPU批次。质量仍147/173，尚无质量提升证据。','',
        '下一步只在CPU把新增真实列并入完整仿射模型，保持全部原保护，检查扩展后的结构；不自动求解或启动训练。','']
    with (p.OUT/'actual_result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E405_ONE_REAL_CERTIFICATE_DIRECTION_JVP_AND_COMPLETE_CPU_ADMISSION',worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],CPU_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],root_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],independent_review_binding=independent,admitted21_registry_binding=registry,actual_new_protection_binding=review['protection_binding'],actual_certificate_projection_binding=review['certificate_new_column_binding'],readable_result_binding=p.snapshot(p.NS+'/actual_result_summary_zh.md')['binding'],
        actual_direction_JVPs=1,actual_parameter_VJPs=0,actual_field_calls_per_network=800,actual_g_dot_constructed_d=target,independent_q_dot_actual_JVP=direct,composite_error=abs(direct-target),native28_maximum_adjoint_error=max_error,
        original_certificate_new_exact_entry=certificate_review['exact_certificate_new_entry'],original_certificate_new_entry_float=phi,old_specific_certificate_no_longer_annihilates_expanded_serialized_matrix=True,expanded_problem_feasibility_unknown=True,
        native_response_matrix_shape=[173,21],all_original173_42_1440_upper_and_OR_preserved=True,GPU_parent_seconds=outcome['outer_elapsed_seconds'],CPU_seconds=review['CPU_seconds'],total_seconds=co['total_seconds'],original_resources_closed=True,new_temporary_parameter_directions=1,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,original_quality='147/173',training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=future)
    binding=p.save('actual_execution_summary_20261018_v1.json',summary);target_path=binding['path']
    notice=(f'> **2026-10-18 {title}**：一次真实负方向JVP，800场/网络，13原始数组/3活历史/28原伴随及组合配对通过；q·JVP{direct:.10g}，与实际g·d差{abs(direct-target):.3g}。完整173与原子保护响应保存，矩阵173×21、旧20列不变。原21乘子新列精确投影{phi:.10g}，该组旧证书不再消去扩展列；不等于扩展可行或质量改善。全流程{co["total_seconds"]:.3f}/600秒，GPU阶段{outcome["outer_elapsed_seconds"]:.3f}秒、CPU{review["CPU_seconds"]:.3f}秒，原状态/对象版本恢复、Job/句柄闭。无修正点/求解/更新/训练/正文修改，质量147/173。下一只CPU并入完整21列仿射模型，不自动求解。见[真实新列与证书边界]({target_path})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique E405 actual delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E405真实负方向JVP、28+组合伴随、完整173原子响应及旧证书新列复核，原600秒内资源关闭；无修正点或训练。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-405 |' not in text,'Unique actual experiment ledger');pos=text.index('| E-404 |');row=f'| E-405 | 真实新增方向JVP响应 | 负g方向、28+组合、173×21/原子保护 | 全流程{co["total_seconds"]:.3f}/600秒；原证书新列投影{phi:.8g}，全核验与资源关闭通过 | [真实新列与证书](../{target_path}) | 只排除这组旧证书，扩展可行与有限质量未知 | 无修正点/求解/训练，质量147/173；下一CPU完整21列模型 |\n';path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update/check complete')
    p.require('30 open / 393 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Actual new-direction task delivered and links intact')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('actual_post_delivery_checks_v1.json',dict(status='PASS_E405_ACTUAL_NEW_COLUMN_DELIVERED_NO_NEW_SOLVE',summary_binding=binding,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,original_resources_closed=True,no_later_GPU_point_solve_or_training_started=True))
    p.common.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,total_seconds=co['total_seconds'],q_dot_actual_JVP=direct,old_certificate_new_entry=phi)),flush=True)
if __name__=='__main__':main()
