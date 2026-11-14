# -*- coding: utf-8 -*-
"""Record a real stopped diagnostic, without retry, threshold edits or admission."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e404_direction_v1 as p
SOURCE='assets/finalize_e405_direction_stop_v1.py'

def handle_exit(h):
    p.require(h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original process handle physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    o=h['original_process'];return not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))

def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');root=p.load('root_coordinator_outcome_v1.json');co=p.load('coordinator_result_v1.json');out=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json');diag=p.load('saved_native28_failure_localization_v1.json');extra=p.load('extra_composite_adjoint_review_v1.json');partial=p.load('parameter_product_diagnostic_stop_v1.json')
    p.require(root['status']=='E404_ROOT_STOP_NO_RETRY' and co['status']=='E404_DIRECTION_PIPELINE_STOP_NO_RETRY' and co['CPU_returncode']==1 and co['GPU_parent_returncode']==0 and not co['real_direction_admitted_only_for_this_single_case'],'Actual CPU stop preserved, never changed to PASS')
    p.require(worker['status']==out['status']=='COMPLETE_ONE_E404_DIRECTION_CAPTURE_NO_ADMISSION' and not out['errors'] and worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800),'Actual one JVP capture completed, not an admitted column')
    for clean in (out['owned_cleanup'],co['outer_owned_cleanup']):p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'],'Both original Jobs empty and closed')
    exits=[handle_exit(root['original_coordinator_handle_close']),handle_exit(out['owned_cleanup']['popen_close'])]+[handle_exit(r['result']) for r in co['coordinator_owned_handle_closures']]
    p.require(worker['source_probe_restored'] and worker['temporary_E346_and_B1_restored'] and worker['original_parameter_and_buffer_objects_and_versions_restored'] and worker['state_hash_before']==worker['state_hash_after']==protocol['derived_encoder_hash'],'Actual model/source/RNG/options/objects restored')
    p.require(diag['failed_count']==2 and diag['passed_count']==26 and not diag['new_column_admitted'] and extra['status']=='PASS_ACTUAL_SIGNED_DIRECTION_COMPOSITE_ADJOINT','Actual26/28 stop and separate passing composite pairing')
    p.require({r['raw20_support_indices'][0] for r in diag['failed_rows']}=={9,11} and all(not r['passed'] and r['absolute_error']>r['original_numeric_limit'] for r in diag['failed_rows']),'Exactly two high-precision failures at original frozen limits')
    p.require(not partial['complete_parameter_product_report_exists'] and not (p.OUT/'parameter_product_failure_localization_v1.json').exists(),'Timed diagnostic has no completed/full-SHA result; do not infer cause')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large input identities stable after original runtime read')
    p.require(p.snapshot(worker['raw_binding']['path'])['binding']==worker['raw_binding']==p.load('direction_capture_v1.json')['raw_binding'],'Original real raw capture preserved unchanged')
    p.require(not any((p.OUT/x).exists() for x in ('author_review_v1.json','complete173_and_atomic_protection_v1.json','actual_new_column_certificate_review_v1.json','admitted_native_projected_columns21_v1.json','actual_execution_summary_20261018_v1.json')),'No full response/certificate success or21-column registry was produced')
    composite_error=abs(extra['actual_q_dot_real_JVP']-extra['actual_g_dot_constructed_d'])
    independent=p.save('stopped_case_independent_review_v1.json',dict(status='STOP_E405_NATIVE28_GATE_FAILURE_CONFIRMED_AND_RESOURCES_CLOSED',source_binding=p.snapshot(SOURCE)['binding'],original_process_exit_observations=exits,original_GPU_case_and_CPU_failure_status_preserved=True,
        actual_capture_binding=worker['raw_binding'],actual_native28_failure_binding=p.snapshot(p.NS+'/saved_native28_failure_localization_v1.json')['binding'],actual_extra_composite_pairing_binding=p.snapshot(p.NS+'/extra_composite_adjoint_review_v1.json')['binding'],parameter_localization_stop_binding=p.snapshot(p.NS+'/parameter_product_diagnostic_stop_v1.json')['binding'],
        passed_native_adjoint_count=26,failed_native_adjoint_count=2,failed_rows=diag['failed_rows'],composite_pairing_error=composite_error,root_cause_not_proven=True,ordinary_dot_summation_not_sufficient_to_explain_failure=True,
        original_primal_and_history_checks_reached_before_final28_gate=True,full173_atomic_response_review_not_reached=True,exact_certificate_new_column_review_not_reached=True,existing_native_matrix_remains173_by20=True,no_new_column_admitted=True,no_tolerance_changed=True,original_resources_closed=True))
    authority=p.read('logs/e401_composite_vjp_preparation_20261018/CPU_review_plan_v1.json')['existing20_files'];materials={r['role']:r for r in protocol['materials']}
    targets=[authority[j] for j in (9,11)]
    for row in targets:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Two affected prior parameter maps remain at original identities')
    future=p.save('next_CPU_two_jerk_precision_localization_scope_v1.json',dict(status='PREPARED_PURE_CPU_CAUSE_LOCALIZATION_NOT_A_REVIEW_RETRY',stopped_case_review_binding=independent,actual_capture_binding=worker['raw_binding'],signed_construction_binding=worker['signed_direction_binding'],gradient_input=materials['direction'],affected_prior_parameter_maps=targets,
        old_expected_normal_spec_binding=materials['normal_spec']['binding'],old_output_normals_binding=materials['normals']['binding'],old_current20_manifest_binding=materials['manifest']['binding'],failure_binding=p.snapshot(p.NS+'/saved_native28_failure_localization_v1.json')['binding'],
        scope='Pure CPU read-only cause localization of the two stopped jerk adjoints. Compare archived rounded-inner-product expectation, stable full g dot h followed by normalization, actual per-coordinate rounded(-g/norm) dot h, and the saved output-normal dot actual JVP. Read at most g and the two affected old maps, keep raw SHA/named order and incremental progress. No new network/AD/GPU/output acquisition, no retry or admission of the stopped case, no quality/numerical threshold changes, no coefficient/step/point/solve/training/holdout.',
        purpose='Distinguish expectation construction/normalization rounding from actual forward-reverse numerical mismatch. Large cancellation and a passing composite pairing are not themselves proof of a specific cause.',
        bounded_method='Use stable product expansions and summation with chunk progress/checkpoints; do not claim a completed product or full-file SHA until EOF, hashes and identities all pass. Any faster implementation must first establish its error accounting from ordinary saved real data, not fit a failed result.',
        CPU_worker_seconds=300,parent_seconds=320,CPU_RSS_bytes=2<<30,maximum_full_parameter_files_read=3,maximum_full_parameter_input_bytes=3745013376,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,automatic_retries=0))
    title='E405真实方向已保存但28伴随门未通过'
    lines=['# E405 真实方向执行停止记录','',
        '真实GPU方向响应已完成并保存，但CPU原28项伴随检查只通过26项，因此本次整列未验收。原失败状态、原门限和未验收输出完整保留，没有重跑GPU，也没有将停止任务改成成功。','',
        f'新增组合配对通过：q·真实JVP={extra["actual_q_dot_real_JVP"]:.15g}，实际g·d={extra["actual_g_dot_constructed_d"]:.15g}，差约{composite_error:.6g}。这支持组合方向响应一致，但不能替代全部28项检查。','',
        '| 未通过项 | Decimal70独立误差 | 原数值门限 | 超限倍数 |','|---|---:|---:|---:|']
    for r in diag['failed_rows']:lines.append(f'| {r["metric"]} | {r["absolute_error"]:.9g} | {r["original_numeric_limit"]:.9g} | {r["error_over_original_limit"]:.6g} |')
    lines+=['','两项都是左右手指内部jerk。点积绝对乘积和约1.94×10^6、1.26×10^6，最终预期只有10^−10量级，存在强抵消。Decimal70复算仍未通过，故不能只归因于普通点积求和；也不能据此直接证明网络实现错误或确定是原预期值构造错误。','',
        '为区分预期构造、逐坐标归一化和正反向差异，追加的只读参数图定位在预设70秒上限停止。它没有形成完整积或新全文件SHA结论，未重试，根因尚未坐实。下一只CPU将为这三个输入文件设单独300秒上限与分块进度，不采集新GPU输出，也不改门限。','',
        f'原GPU阶段{out["outer_elapsed_seconds"]:.3f}秒，原GPU+CPU停止和清理全流程{co["total_seconds"]:.3f}/600秒。真实轨迹每个网络800次场调用、零参数VJP，原状态/RNG/对象/版本恢复，原进程、句柄和内外Job关闭。随后只读定位均在原预算剩余时间内执行，没有续开GPU。','',
        '原始输出与历史检查位于失败门之前，已执行；完整173指标/原子响应和原证书新列复核位于该门之后，本次未执行。原生响应矩阵仍为173×20，未发布第21列，也不能宣称旧证书已解除。','',
        '质量仍147/173，没有新修正参数点、求解、更新、训练或正文修改。无需重新开启GPU服务器；已有原始响应可用于下一步CPU排查。','']
    with (p.OUT/'stopped_result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='STOP_E405_ACTUAL_JVP_SAVED_NATIVE28_NOT_ADMITTED',independent_stop_review_binding=independent,readable_result_binding=p.snapshot(p.NS+'/stopped_result_summary_zh.md')['binding'],worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],coordinator_stop_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],root_stop_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],actual_capture_binding=worker['raw_binding'],
        actual_direction_JVPs=1,actual_fields_per_network=800,actual_parameter_VJPs=0,native_adjoints_passed=26,native_adjoints_total=28,failed_native_metrics=[r['metric'] for r in diag['failed_rows']],extra_composite_pairing_passed=True,extra_composite_error=composite_error,new_column_admitted=False,existing_native_response_matrix_shape=[173,20],full173_and_certificate_column_review_not_reached=True,root_cause_unknown=True,parameter_localization70sec_stopped_without_full_result=True,
        GPU_parent_seconds=out['outer_elapsed_seconds'],original_case_seconds=co['total_seconds'],original_resources_closed=True,no_tolerance_changed=True,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,original_quality='147/173',training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=future)
    binding=p.save('stopped_execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：真实800场/网络JVP完成，组合q·JVP≈−0.05473329，与实际g·d差{composite_error:.3g}；原28伴随26通过，左右手指内部jerk Decimal70误差1.354e−10/1.208e−10超原1e−10门，整列保持STOP未验收。强抵消已量化，不能归因于普通求和或直接宣称根因；参数图精度定位70秒停止，无完整结论、不重试。原流程{co["total_seconds"]:.3f}/600秒、原状态/RNG/对象恢复、GPU/Job/句柄关闭。完整173/证书新列复核未到达，矩阵仍173×20，未解除证书。无修正点/求解/更新/训练/正文修改，质量147/173。下一纯CPU三文件精度定位，不重跑GPU或改门限。见[停止与误差定位]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique E405 stopped delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 执行并记录E405真实单方向JVP及26/28停止：组合配对通过，原门限/失败状态保留，资源关闭；新增列未验收，待CPU精度根因定位。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-405 |' not in text,'Unique stopped experiment ledger');pos=text.index('| E-404 |');row=f'| E-405 | 真实新方向JVP停止记录 | 负g方向、组合及原28伴随 | GPU响应保存、组合配对通过；26/28，双手指jerk超1e−10门，STOP未验收；资源闭 | [停止与CPU误差定位](../{target}) | 无新列/证书解除/可行/质量主张，70秒参数定位未完 | 矩阵仍173×20、质量147/173；下一纯CPU，不重跑GPU |\n';path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench checks complete')
    p.require('30 open / 393 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Stopped execution accurately recorded, links intact')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('stopped_post_delivery_checks_v1.json',dict(status='STOP_E405_RECORDED_WITHOUT_ADMISSION_OR_RETRY',summary_binding=binding,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_manuscripts_unchanged=True,original_resources_closed=True,no_threshold_changed_or_column_admitted=True))
    p.common.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,native_passed=26,composite_error=composite_error)),flush=True)
if __name__=='__main__':main()
