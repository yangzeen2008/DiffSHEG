# -*- coding: utf-8 -*-
"""Independent numerical attribution and bounded CPU correction preparation."""
from pathlib import Path
from fractions import Fraction as F
import json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e406_two_jerk_precision_v1 as p
c=p.c;SOURCE='assets/finalize_e406_precision_result_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(outcome['status']=='PASS_E406_CPU_DIAGNOSIS_AND_RESOURCES_CLOSED' and not outcome['errors'] and review['status']=='COMPLETE_E406_CPU_PRECISION_LOCALIZATION_NO_CASE_ADMISSION','Actual300sec CPU precision diagnostic complete')
    c.require(review['full_parameter_input_bytes']==3745013376 and review['parameter_coordinates']==156042224 and review['parameter_tensors']==552 and review['all_input_handles_closed'],'All three complete files and named coordinates verified')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for row,b in zip(plan['parameter_maps'],review['fully_verified_parameter_map_bindings']):c.require(row['binding']==b and c.identity(c.plain(ROOT/b['path']))==row['identity'],'Same original large maps, full SHA already verified inside diagnostic; no second full read')
    c.require(c.snapshot(review['sample_validation_binding']['path'])['binding']==review['sample_validation_binding'],'Original real-coordinate validation SHA')
    samples=p.read(review['sample_validation_binding']['path']);c.require(samples['sample_count']==len(samples['checks'])==1024 and samples['no_synthetic_gradient_inputs'],'Deterministic real input validation, no made-up tangent')
    unpack=lambda row:F(int(row['numerator']),int(row['denominator']))
    for row in samples['checks']:c.require(abs(unpack(row['exact_product'])-unpack(row['expanded_product']))==unpack(row['difference'])==0,'All1024 real expansion checks exactly agree, not tolerance tuning')
    clean=outcome['owned_cleanup'];h=clean['popen_close'];o=h['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and h['physical_handle_closed'] and not clean['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job and physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    attribution=[]
    for r in review['results']:
        old=r['original_predicted_adjoint'];new=r['stable_actual_rounded_d_dot_raw_basis'];normalized=r['stable_dot_then_normalize'];exact=unpack(r['exact_saved_output_normal_dot_real_JVP']);observed=float(exact);limit=r['original_numeric_limit'];bound=r['actual_d_dot_error_allowance']+2*math.ulp(observed)
        c.require(observed==r['exact_saved_output_dot_float'] and abs(observed-new)==r['output_vs_actual_d_parameter_dot_error'] and abs(observed-new)+bound<limit,'Both stable actual-direction residuals remain under original limits including recorded arithmetic allowances')
        # Exact algebra on serialized Float64 components: attribution does not
        # lose the signed cancellation between error sources.
        delta_old=F(normalized)-F(old);delta_norm=F(new)-F(normalized);delta_ad=F(observed)-F(new)
        c.require(delta_old+delta_norm+delta_ad==F(observed)-F(old),'Exact signed three-component error decomposition')
        c.require(abs(observed-old)>limit and r['original_decision_robust_to_product_allowance'],'Original frozen target still fails; never reclassify it')
        attribution.append(dict(metric=r['metric'],old_target=old,stable_target_actual_rounded_direction=new,exact_output_pairing=observed,old_target_to_stable_target_shift=new-old,
            archived_inner_product_reference_component=float(delta_old),coordinate_normalization_component=float(delta_norm),remaining_forward_reverse_array_component=float(delta_ad),remaining_error_over_original_limit=abs(observed-new)/limit,
            original_limit=limit,stable_product_allowance=bound,original_case_remains_STOP=True,diagnostic_does_not_admit_column=True))
    old_summary='logs/e404_certificate_direction_preparation_20261018/stopped_execution_summary_20261018_v1.json';old=p.read(old_summary)
    c.require(old['status']=='STOP_E405_ACTUAL_JVP_SAVED_NATIVE28_NOT_ADMITTED' and old['existing_native_response_matrix_shape']==[173,20] and not old['new_column_admitted'],'Original scientific stop and20-column boundary preserved')
    independent=p.save('independent_error_attribution_v1.json',dict(status='PASS_E406_UNSTABLE_REFERENCE_CONSTRUCTION_IDENTIFIED_ON_SAVED_FLOAT64_DATA',finalizer_binding=c.snapshot(SOURCE)['binding'],original_CPU_process_exit=exited,all1024_sample_product_expansions_exact=True,
        signed_error_components=attribution,interpretation='Archived rounded parameter inner products propagated into strict near-zero native targets with insufficient numerical stability. Stable actual-direction full-coordinate products bring both observed array-pair residuals under unchanged original limits. Per-coordinate normalization contributes much less; the remaining forward/reverse numerical discrepancy is nonzero. This does not establish exact real-valued AD equality or finite quality.',
        no_original_stop_rewritten=True,no_threshold_changed=True,no_new_column_admitted=True,verification_seconds=time.monotonic()-began))
    future=p.save('next_CPU_uniform_stable_reference_scope_v1.json',dict(status='PREPARED_UNIFORM_REFERENCE_FIX_AND_NEW_OFFLINE_REVIEW_ONLY',independent_attribution_binding=independent,gradient_input=plan['parameter_maps'][0],original_failed_case_summary_binding=c.snapshot(old_summary)['binding'],actual_capture_binding=plan['inputs']['capture']['binding'],
        scope='Pure CPU uniformly correct the reference-construction method for all20 original raw covectors and all28 native targets using the exact executed rounded(-g/norm) rule and validated stable product/sum expansions. Publish/hash all parameter-only reference targets before reading actual JVP arrays for offline comparison. Do not patch only two failed values, fit targets to JVP values, change thresholds, rewrite the original STOP, admit a new column, run full173/atomic protection automatically, call model/network/GPU/AD, generate a new direction/point, solve or train.',
        source='assets/prepare_e407_stable_native_reference_v1.py',worker_seconds=1200,parent_seconds=1220,CPU_RSS_bytes=2<<30,maximum_full_parameter_files_read=21,maximum_full_parameter_input_bytes=26215093632,
        measured_four_product_CPU_seconds=review['CPU_seconds'],arithmetic_twenty_product_reference_seconds=review['CPU_seconds']*5,completion_time_unknown_budget_is_hard_limit=True,
        original_adjoint_abs=1e-10,original_adjoint_rel=1e-7,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,new_column_admitted=False,training_authorized=False,automatic_retries=0))
    title='E406双手jerk伴随超限的参考精度问题定位完成'
    lines=['# E406 双手jerk精度定位','',
        '已定位到旧预期值构造的数值精度缺陷：它使用已舍入的参数内积，再经归一化传递；在强抵消场景中，内积误差足以影响原1e−10伴随门限。稳定全坐标计算后，两项输出侧与实际方向参数侧的残差均在原门限内。归一化逐坐标舍入的影响小得多，剩余正反向数值差异仍不为零。','',
        '| 项目 | 左手指内部jerk | 右手指内部jerk |','|---|---:|---:|']
    left,right=attribution
    for label,key in [('旧预期','old_target'),('稳定实际方向参考','stable_target_actual_rounded_direction'),('保存输出的精确点积','exact_output_pairing'),('剩余正反向差异','remaining_forward_reverse_array_component'),('占原门限比例','remaining_error_over_original_limit'),('逐坐标归一化影响','coordinate_normalization_component')]:lines.append(f'| {label} | {left[key]:.12g} | {right[key]:.12g} |')
    lines+=['','三个文件共3,745,013,376字节已完整读取，所有156,042,224坐标、552命名张量、SHA及命名摘要通过。使用乘积高低位展开、分块求和残差及最终稳定求和，记录的参数点积算术误差量级约10^−25与10^−27；它们只是本次数组算术的误差记账，不是新的AD验收余量或非线性安全界。1024个固定真实坐标的乘积展开与精确有理数逐个相等。','',
        f'CPU耗时{review["CPU_seconds"]:.3f}秒，峰值RSS {review["CPU_peak_RSS_bytes"]}字节，全部输入句柄及原进程/Job关闭。未运行GPU、网络或AD，也未创建新方向、参数点、求解、更新或训练。','',
        '上次E405仍保持STOP：26/28、未验收。此次只是独立原因定位，不能改写旧失败记录、只替换失败两项后宣布通过，或将响应矩阵直接扩为21列。当前矩阵仍173×20，质量仍147/173，完整173/原子保护与证书新列复核尚未完成。','',
        '已编写统一稳定参考生成器，复用本次经真实数据验证的同一内核。下一步纯CPU完整读取g及原20张图（约26.2GB），统一生成全部28项新参考；先固定与哈希这些仅由参数文件生成的参考，再读取真实JVP作离线比较。不会用响应结果拟合预期值，不放宽原1e−10/1e−7数值门限，也不更改任何质量门。','',
        f'新CPU任务上限20分钟、2GiB内存，按本次实测外推约{review["CPU_seconds"]*5/60:.1f}分钟，但不保证完成。新执行器仅准备、未启动；不需要开启GPU服务器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E406_PRECISION_CAUSE_LOCALIZED_ORIGINAL_CASE_NOT_READMITTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=independent,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],full_parameter_input_bytes=3745013376,parameter_coordinates=156042224,validated_real_coordinate_expansions=1024,attribution=attribution,
        identified_defect='Insufficiently stable archived parameter-inner-product expectations in a near-zero cancellation case',both_stable_array_comparisons_within_original_limits=True,original_stop_unchanged=True,no_new_column_admitted=True,native_response_matrix_shape=[173,20],original_quality='147/173',original_resources_closed=True,
        new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=future)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    # Prepare the correction executable now; leave its1200sec run unconsumed.
    prep=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'assets/prepare_e407_stable_native_reference_v1.py'),'--prepare'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
    c.require(prep.returncode==0,'Uniform stable reference constructor prepared, not executed')
    next_plan='logs/e407_stable_native_reference_20261018/CPU_plan_v1.json';next_obj=p.read(next_plan);c.require(next_obj['full_parameter_files']==21 and next_obj['worker_seconds']==1200 and not (ROOT/'logs/e407_stable_native_reference_20261018/CPU_consumed_v1.json').exists(),'Future CPU-only executable ready and unconsumed')
    notice=(f'> **2026-10-18 {title}**：三个完整参数文件3.745GB/1.56亿坐标/552张量SHA与命名摘要通过，1024真实坐标乘积展开精确核对；CPU{review["CPU_seconds"]:.3f}秒、资源关闭。旧舍入参数内积构造近零预期不稳定，稳定实际方向参考下左右残差9.768e−11/2.258e−11，在原1e−10门内；逐坐标归一化影响仅约1.106e−13/2.497e−14，剩余正反向数值差异仍保留。此为原因定位，E405原STOP不改、矩阵仍173×20、质量147/173，无新列/点/训练/门限修改。已准备统一全部20原始/28原生参考修复器，先固定参数侧参考再比较JVP；下一纯CPU最多1200秒/约26.2GB，不重跑GPU。见[精度归因与修复方案]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E406 diagnosis delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E406三完整参数图稳定内积与实际方向误差归因，确认旧近零预期精度缺陷；保留原STOP，准备统一全部28参考修复，不修改门限。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-406 |' not in text,'Unique E406 ledger');pos=text.index('| E-405 |');row=f'| E-406 | 双手jerk精度原因定位 | 三图全坐标、稳定乘积/求和、精确输出点积 | CPU{review["CPU_seconds"]:.3f}秒；旧预期内积精度缺陷确认，稳定剩余差9.768e−11/2.258e−11，原资源闭 | [精度归因与统一修复](../{target}) | 未重判旧失败或证明有限质量，矩阵仍173×20 | 下一纯CPU统一20/28参考；无GPU/新列/点/训练，质量147/173 |\n';path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check complete')
    c.require('30 open / 394 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Precision task delivered, links intact')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E406_PRECISION_DIAGNOSIS_DELIVERED_NO_CASE_ADMISSION',summary_binding=binding,prepared_next_CPU_plan_binding=c.snapshot(next_plan)['binding'],CPU_preparation_command=dict(returncode=prep.returncode,stdout=prep.stdout,stderr=prep.stderr),workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],protected_sources_and_manuscripts_unchanged=True,original_STOP_preserved=True,no_next_CPU_run_or_GPU_started=True))
    c.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,CPU_seconds=review['CPU_seconds'],stable_error_fractions=[r['remaining_error_over_original_limit'] for r in attribution])),flush=True)
if __name__=='__main__':main()
