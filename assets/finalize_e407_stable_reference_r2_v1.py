# -*- coding: utf-8 -*-
"""Independently replay the saved-data comparison, without new case admission."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D, localcontext
import json,math,subprocess,sys,time

ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e407_stable_native_reference_20261018_r2'
OUT=ROOT/NS
SOURCE='assets/finalize_e407_stable_reference_r2_v1.py'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return c.snapshot(NS+'/'+name)['binding']

def main():
    c.framework_free();began=time.monotonic()
    plan=load('CPU_plan_v1.json');review=load('CPU_review_v1.json');outcome=load('CPU_outcome_v1.json')
    c.require(outcome['status']=='PASS_E407_CPU_REFERENCE_AND_RESOURCES_CLOSED' and not outcome['errors'],'Completed owned CPU execution')
    c.require(review['status']=='COMPLETE_E407_UNIFORM_REFERENCE_AND_OFFLINE_COMPARISON_NO_CASE_ADMISSION' and review['all_input_handles_closed'],'Complete28 reference/comparison, not column admission')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('stable_reference_binding','sample_validation_binding'):
        binding=review[key];c.require(c.snapshot(binding['path'])['binding']==binding,'Complete saved review input binding')
    reference=read(review['stable_reference_binding']['path']);samples=read(review['sample_validation_binding']['path'])
    c.require(review['full_parameter_map_files']==21 and review['full_parameter_input_bytes']==26215093632 and reference['parameter_coordinates']==156042224 and reference['full_map_bytes_read']==26215093632 and reference['all21_full_SHA_and_named_digests_verified'],'Full21 maps,552 named tensors and all156M coordinates per map')
    c.require(review['fully_verified_parameter_map_bindings']==[r['binding'] for r in plan['parameter_maps']],'Complete original21 file receipts in original order')
    for row in plan['parameter_maps']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Same full-verified original large file identity; no second26GB read')
    unpack=lambda row:F(int(row['numerator']),int(row['denominator']))
    c.require(samples['sample_count']==len(samples['checks'])==5120 and samples['no_synthetic_inputs'],'All20 first-chunk real-coordinate checks')
    for row in samples['checks']:c.require(unpack(row['exact_product'])==unpack(row['expanded_product']) and unpack(row['difference'])==0,'Independent exact5120 coordinate checks')
    clean=outcome['owned_cleanup'];handle=clean['popen_close'];process=handle['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and handle['physical_handle_closed'] and not clean['failure_facts'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original CPU process,Job and physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    c.require(review['CPU_seconds']<1200 and outcome['parent_seconds']<1220 and review['CPU_peak_RSS_bytes']<2<<30,'Actual bounded CPU run')
    spec=read(plan['inputs']['spec']['binding']['path']);manifest=read(plan['inputs']['manifest']['binding']['path']);signed=read(plan['inputs']['signed']['binding']['path'])
    c.require(len(manifest['named_layout'])==552 and spec['metric_order']==manifest['current28_metrics'] and spec['recovery28_from_current20']==manifest['recovery28_from_current20'],'All original native rows and fixed recovery map')
    raw=reference['raw20_expected_adjoint'];allowances=reference['raw20_arithmetic_allowances']
    c.require(len(raw)==len(allowances)==20 and reference['positive_normalizer']==signed['positive_raw_normalizer'],'All20 stable actual rounded direction references')
    diagnosis=read('logs/e406_two_jerk_precision_20261018/CPU_review_v1.json')
    for row in diagnosis['results']:c.require(raw[row['raw_basis_index']]==row['stable_actual_rounded_d_dot_raw_basis'],'Full uniform computation exactly reproduces prior independent affected-map diagnosis')
    # Different accumulation method from the worker: high precision decimal.
    # Only frozen output arrays; no framework/AD or new network execution.
    from assets.finalize_e400_composite_output_v1 import arrays
    capture=arrays(plan['inputs']['capture']['binding']['path']);bank=arrays(plan['inputs']['normals']['binding']['path'])
    tangent=capture['tangent_committed'][1];normals=bank['normals'][1];n=len(tangent)
    c.require(n==11520 and len(normals)==20*n and all(math.isfinite(v) for v in tangent),'Exact saved committed JVP dimensions')
    with localcontext() as ctx:
        ctx.prec=100
        outputs=[]
        for index in spec['permutation_archive_rows_to_current20']:
            q=normals[index*n:(index+1)*n]
            outputs.append(sum((D.from_float(a)*D.from_float(b) for a,b in zip(q,tangent)),D(0)))
        independent=[]
        for index,(native,row) in enumerate(zip(reference['native28'],review['comparison_rows'])):
            metric=spec['metric_order'][index];chain=F(spec['native_chain_factors'][index]);coefficients=[chain*F(w) for w in spec['recovery28_from_current20'][index]]
            expected=float(sum((a*F(v) for a,v in zip(coefficients,raw)),F(0)))
            decimal_output=D.from_float(spec['native_chain_factors'][index])*sum((D.from_float(w)*v for w,v in zip(spec['recovery28_from_current20'][index],outputs)),D(0))
            observed=float(decimal_output);error=abs(observed-expected);limit=1e-10+1e-7*abs(expected)
            allowance=math.fsum(float(abs(a))*b for a,b in zip(coefficients,allowances))+2*math.ulp(expected)
            c.require(metric==native['metric']==row['metric'] and expected==native['stable_expected_native_adjoint']==row['stable_expected'],'Independently recover every native parameter-side target')
            c.require(observed==row['exact_recovered_output_pairing'] and error==row['absolute_error'] and limit==row['original_numeric_limit'] and allowance==row['reference_error_allowance'],'Decimal100 output replay and unchanged original numerical rule')
            passed=error<=limit
            c.require(passed==row['passed'],'Original all28 decisions reproduced, including failures')
            independent.append(dict(metric=metric,stable_expected=expected,independent_Decimal100_output=observed,error=error,original_limit=limit,passed=passed,arithmetic_allowance=allowance,error_fraction=error/limit,under_limit_including_recorded_parameter_arithmetic=error+allowance<=limit))
    count=sum(row['passed'] for row in independent);all_pass=count==28
    c.require(count==review['native28_passed'] and all_pass==review['all_original28_passed'] and len(independent)==28,'Complete independently reproduced result count')
    old_stop_path='logs/e404_certificate_direction_preparation_20261018/stopped_execution_summary_20261018_v1.json';old_stop=read(old_stop_path)
    c.require(old_stop['status']=='STOP_E405_ACTUAL_JVP_SAVED_NATIVE28_NOT_ADMITTED' and old_stop['existing_native_response_matrix_shape']==[173,20] and not old_stop['new_column_admitted'],'Original case and registry not reclassified by reference audit')
    original_startup=read('logs/e407_stable_native_reference_20261018/CPU_outcome_v1.json')
    c.require(original_startup['status']=='STOP_E407_CPU_REFERENCE_NO_RETRY','Original missing-helper STOP preserved')
    independent_binding=save('independent_native28_replay_v1.json',dict(status='PASS_COMPLETE_UNIFORM_REFERENCE_AND_INDEPENDENT_NATIVE28_REPLAY',rows=independent,passed=count,total=28,all28_passed=all_pass,real_coordinate_expansions_exact=5120,original_CPU_process_exit=exited,original_resources_closed=True,method='Independent exact native target recovery from all20 stable actual-coordinate products and Decimal100 output-normal dot products; inherited limits unchanged.',seconds=time.monotonic()-began,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_column_admitted=False))
    # This is a concrete next scope only, not execution of additional physical
    # geometry derivatives, certificate checks, or admission of a new column.
    future=None
    if all_pass:
        original_protocol=read('logs/e404_certificate_direction_preparation_20261018/protocol_v1.json')
        materials={row['role']:row for row in original_protocol['materials']}
        future=save('next_CPU_saved_output_protection_scope_v1.json',dict(status='PREPARED_CPU_ONLY_SAVED_JVP_FULL173_ATOMIC_AND_CERTIFICATE_REVIEW_NOT_RUN',uniform_reference_binding=review['stable_reference_binding'],complete28_review_binding=c.snapshot(NS+'/CPU_review_v1.json')['binding'],independent28_review_binding=independent_binding,actual_capture_binding=plan['inputs']['capture']['binding'],signed_construction_binding=plan['inputs']['signed']['binding'],original_protocol_binding=c.snapshot('logs/e404_certificate_direction_preparation_20261018/protocol_v1.json')['binding'],materials={role:materials[role] for role in ('bank','anchor_raw','protection_contract','protection_numeric_plan','protection_aliases','certificate_packet','certificate','primitive_model','extra_output_seed')},
            scope='Reuse existing actual JVP and uniformly corrected28 references. Independently recheck exact13 primals/3 live internal histories and fixed-q pairing. Compute all173 native signed responses,42 regions,2773 transition energies,3060 raw face coordinates,1440 floors,upper and7 OR obligations with original caps and arithmetic rules. Compare CPU output-only Torch forward geometry AD against independent SciPy analytic geometry. Re-evaluate old specific certificate exact and machine new-column projections. Preserve original historical STOPs. Do not call network/model/GPU or parameter AD, reread full parameter maps, generate directions/points, choose radius/step/witness, solve, update or train. No automatic following stage or retry. Column admission requires all obligations passing and its own independent closure review.',
            worker_seconds=180,parent_seconds=200,CPU_RSS_bytes=2<<30,maximum_full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_parameter_AD_calls=0,CPU_output_geometry_forward_AD_only=True,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False,prepared_scope_only_executor_not_claimed_ready=True))
    status='PASS_E407_R2_UNIFORM_STABLE28_REFERENCE_AND_JVP_COMPARISON_NO_COLUMN_ADMISSION' if all_pass else 'STOP_E407_R2_UNIFORM_REFERENCE_COMPLETE_SOME_NATIVE_ADJOINTS_FAILED'
    worst=max(independent,key=lambda row:row['error_fraction'])
    title='E407修正版完整统一参考与28项JVP复核完成' if all_pass else 'E407修正版统一参考已完成，部分伴随仍未通过'
    lines=['# E407 修正版统一参考与真实JVP离线复核','',f'本次完整任务已完成：28项中{count}项满足原伴随门限。所有20张原始回传图统一重算，没有仅修改之前失败的两项。参数侧全部参考先固定及哈希，再解码已有真实JVP作比较；未根据输出拟合参考。','',f'完整读取21个原参数文件，共26,215,093,632字节；每文件156,042,224坐标、552命名张量，全部SHA/命名摘要和文件身份通过。CPU耗时{review["CPU_seconds"]:.3f}秒，父流程{outcome["parent_seconds"]:.3f}秒，峰值RSS{review["CPU_peak_RSS_bytes"]}字节；原CPU进程/Job/物理句柄均已关闭。5120真实坐标展开与精确有理数一致。','',f'独立Decimal100重放全部28项输出侧点积，决定与执行器一致。最大门限占比来自 `{worst["metric"]}`，为{worst["error_fraction"]:.6g}；门限仍为1e-10 + 1e-7×|参数侧参考|，未放宽。记录的乘积/求和算术余量不充当AD或质量门限。','','| 指标 | 稳定参数侧参考 | 独立输出侧点积 | 绝对误差 | 原门限 | 通过 |','|---|---:|---:|---:|---:|---|']
    for row in independent:lines.append(f'| {row["metric"]} | {row["stable_expected"]:.12g} | {row["independent_Decimal100_output"]:.12g} | {row["error"]:.6g} | {row["original_limit"]:.6g} | {row["passed"]} |')
    lines+=['','E405旧26/28停止和E407首次启动停止均保留；本结果是统一修正参考版本的完整离线复核，不重判旧版本。当前173×20响应矩阵和147/173质量不变，完整173/原子保护与旧证书新列复核尚未执行，未验收新列。','',('下一步仅CPU复用现有输出：复核完整173指标、原子保护和原证书新列，预算最多180秒；允许的自动微分只作用于已有输出的几何表达式，不运行网络或参数回传。当前仅冻结下一范围，未执行。' if all_pass else '下一步先依据本次所有失败项定位剩余数值差异；不筛选通过项、放宽门限或绕过失败验收新列。'),'','本轮无GPU、网络、AD、参数点、求解、更新或训练调用；未修改论文正文。不需要启动GPU服务器。','']
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=save('execution_summary_20261018_v1.json',dict(status=status,CPU_review_binding=c.snapshot(NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(NS+'/CPU_outcome_v1.json')['binding'],uniform_reference_binding=review['stable_reference_binding'],independent_review_binding=independent_binding,readable_result_binding=c.snapshot(NS+'/result_summary_zh.md')['binding'],native28_passed=count,native28_total=28,all28_passed=all_pass,worst_relative_to_original_limit=worst,CPU_seconds=review['CPU_seconds'],parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],full_parameter_bytes=26215093632,original_resources_closed=True,historical_STOPs_preserved=True,new_column_admitted=False,native_response_matrix_shape=[173,20],original_quality='147/173',new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,full173_and_certificate_review_not_run=True,next_CPU_scope_binding=future))
    notice=f'> **2026-10-18 {title}**：21完整参数文件26.2GB、1.56亿坐标/552张量全部SHA及命名摘要通过；5120真实坐标精确核对。全部28项稳定参考统一生成后比较已有真实JVP，{count}/28满足原门限，独立Decimal100复核一致；CPU{review["CPU_seconds"]:.3f}秒，原资源关闭。历史STOP保留，无新列/点/求解/更新/训练/论文正文修改；矩阵仍173×20、质量147/173。'+('下一纯CPU完整173/原子保护/原证书新列复核，范围已固定、未执行。' if all_pass else '剩余失败项保留，先定位，未进入完整173后续复核。')+f'见[完整统一参考结果]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique completed uniform-reference delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+=f'- [x] P1 完成E407修正版21完整参数文件统一参考与真实JVP离线复核，{count}/28原门限通过，独立重放与资源关闭；历史STOP及新列未验收边界保持。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-407r2 |' not in body,'Unique corrected execution ledger');position=body.index('| E-407 |')
    row=f'| E-407r2 | 全部28稳定参考与保存真实JVP | 21完整参数文件26.2GB、统一实际舍入方向内积、独立Decimal100 | {count}/28原门限通过；CPU{review["CPU_seconds"]:.3f}秒、资源闭；5120坐标精确 | [统一参考与离线比较](../{summary["path"]}) | 历史STOP保留、新列未验收、质量未变 | '+('下一CPU完整173/原子保护/原证书新列复核' if all_pass else '先定位仍失败的原生伴随项')+'；无GPU/点/求解/训练 |\n'
    path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(r.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=save('post_delivery_checks_v1.json',dict(status='PASS_E407_R2_UNIFORM_REFERENCE_RESULT_DELIVERED_NO_COLUMN_ADMISSION',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],original_sources_and_protected_manuscripts_unchanged=True,no_following173_review_GPU_or_training_started=True,independent_review_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status=status,receipt=receipt,passed=count,total=28,CPU_seconds=review['CPU_seconds'],worst_metric=worst['metric'],worst_error_fraction=worst['error_fraction'])),flush=True)

if __name__=='__main__':main()
