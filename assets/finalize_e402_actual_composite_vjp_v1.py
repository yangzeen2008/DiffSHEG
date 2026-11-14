# -*- coding: utf-8 -*-
"""Post-run receipt admission; no network, optimizer, or full-map reread."""
from pathlib import Path
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e401_composite_vjp_v1 as p
SOURCE='assets/finalize_e402_actual_composite_vjp_v1.py'

def closed_job(clean):
    p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'],'Original Job empty and physically closed')

def closed_handle(record):
    p.require(record['physical_handle_closed'] and record['primary_failure'] is None and not record['secondary_failures'],'Original process handle physically closed')
    o=record['original_process']
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    return not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))

def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');root=p.load('root_coordinator_outcome_v1.json');coordinator=p.load('coordinator_result_v1.json');outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json');review=p.load('author_review_v1.json');auth=p.load('user_authorization_v1.json')
    p.require(root['status']=='PASS_ONE_COMPOSITE_OUTPUT_ROOT_AND_HANDLE_CLOSED' and not root['errors'] and root['returncode']==0,'Actual root pipeline succeeded')
    p.require(coordinator['status']=='PASS_ONE_E346_COMPOSITE_OUTPUT_PARAMETER_GPU_AND_CPU_WITHIN_900_SECONDS' and not coordinator['errors'] and coordinator['GPU_parent_returncode']==coordinator['CPU_returncode']==0 and coordinator['total_seconds']<900,'Both actual stages and cleanup completed inside shared900sec')
    p.require(outcome['status']==worker['status']=='COMPLETE_ONE_E346_COMPOSITE_OUTPUT_PARAMETER_VJPS_ZERO_UPDATE' and not outcome['errors'],'Actual complete network VJP succeeded')
    p.require(review['status']=='PASS_ONE_COMPOSITE_PARAMETER_MAP_AND20_ADJOINTS_CPU_REVIEW' and review['all21_full_input_SHAs_verified'] and review['fully_read_input_bytes']==26215093632 and review['complete_parameter_coordinates']==156042224,'Whole21-map CPU admission, all raw hashes and156M coordinates')
    p.require(auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and auth['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'] and auth['direct_human_reply_confirmed'],'Same actual human-accepted protocol')
    closed_job(outcome['owned_cleanup']);closed_job(coordinator['outer_owned_cleanup']);exits=[closed_handle(root['original_coordinator_handle_close']),closed_handle(outcome['result']['parent_popen_close'])]
    for row in coordinator['coordinator_owned_handle_closures']:exits.append(closed_handle(row['result']))
    p.require(len(coordinator['coordinator_owned_handle_closures'])==2,'Both GPU parent and CPU reviewer physically closed')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large inputs unchanged since runtime SHA; no extra whole-file read')
    for row in plan['existing20_files']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original20 complete maps stable after full CPU admission')
    p.require(worker['parameter_VJPs']==1 and len(worker['gradient_maps'])==1 and worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),2400) and worker['optimizer_updates']==0 and worker['model_parameter_updates']==0 and not worker['optimizer_created'],'One true VJP, exact2400 fields and zero updates')
    p.require(review['new_parameter_points']==review['new_parameter_directions']==review['new_parameter_solutions']==review['new_updates']==0 and not review['training_authorized'],'No correction solve/direction/point/training')
    m=worker['gradient_maps'][0];p.require(m==review['gradient_map'] and m['binding']['bytes']==1248337792,'Same one complete CPU-admitted parameter map')
    new_identity=p.common.identity(p.common.plain(ROOT/m['binding']['path']));p.require(new_identity['size']==m['binding']['bytes'],'New map still complete; full SHA was checked inside CPU budget')
    r=worker['phase_receipts'][-1];p.require(r==p.load('restoration_receipt_v1.json') and r['source_state_before']==r['source_state_after']==protocol['derived_encoder_hash'] and r['execution_before']==r['execution_after'] and r['source_restored'] and r['original_objects_restored'] and r['anchor_state_unchanged'],'Source bytes, RNG, options, state and objects restored')
    checks=review['adjoint_checks'];p.require(len(checks)==20,'Exactly20 existing direction pairings')
    errors=[]
    for j,(row,target) in enumerate(zip(checks,protocol['actual_output_seed_adjoint_targets'])):
        want=target['actual_admitted_q_dot_saved_JVP'];limit=1e-10+1e-7*abs(want)
        p.require(row['direction_index']==j and row['primary_expected_actual_q_dot_saved_JVP']==want and row['numeric_limit']==limit and row['scientific_tolerance']==0,'Original actual non-zero-filled target and frozen tolerances')
        error=max(abs(row['observed_parameter_adjoint']-want),abs(row['independent_parameter_adjoint']-want));p.require(error<=limit,'Every20 primal/adjoint scalar matches actual observation');errors.append(error)
    geom=review['descriptive_parameter_information'];norm2=geom['squared_norm'];projection=geom['projection_on_existing20_squared_norm'];outside=geom['outside_existing20_squared_norm_raw']
    p.require(all(math.isfinite(x) for x in (norm2,projection,outside)) and norm2>=0 and outside==norm2-projection,'Actual finite unmodified parameter geometry')
    p.require(math.isclose(norm2,math.fsum(m['branch_squared_norm'].values()),abs_tol=1e-12,rel_tol=1e-8),'Full CPU norm agrees with independent GPU branch receipt')
    independent=p.save('actual_independent_receipt_admission_v1.json',dict(status='PASS_E402_ACTUAL_COMPOSITE_VJP_AND_FULL_CPU_RECEIPTS',finalizer_binding=p.snapshot(SOURCE)['binding'],original_process_exit_observations=exits,original_jobs_and_handles_closed=True,actual_primary_pairing_checks=checks,maximum_actual_adjoint_error=max(errors),parameter_information=geom,
        new_map_binding=m['binding'],new_map_identity_after_full_CPU_admission=new_identity,full21_file_hashes_verified_by_original_bounded_CPU_stage=True,post_finalizer_does_not_reread26GB=True,all_sources_protected_and_existing20_map_identities_unchanged=True,no_parameter_direction_point_or_update=True))
    next_scope=p.save('next_CPU_information_expansion_scope_v1.json',dict(status='PREPARED_CPU_ONLY_INFORMATION_EXPANSION_DESIGN_NOT_RUN',admitted_parameter_map_binding=m['binding'],admitted_parameter_map_identity=new_identity,actual_map_receipt_admission_binding=independent,
        original_current20_manifest_binding=plan['current20_manifest_binding'],original_seed_binding=protocol['seed_binding'],original_seed_review_binding=protocol['seed_review_binding'],
        parameter_geometry=geom,
        scope='CPU-only assess measured composite parameter information and prepare one explicit direction-expansion/JVP acquisition protocol. Preserve all173 native metrics,42 regions,1440 floors,upper/OR protections and exact E346 anchor. Do not generate a new parameter direction file/vector or point, solve a correction, call a network/GPU, train, or read holdout.',
        possible_future_direction='Mathematical candidate -g/||g|| if actual g is demonstrably nonzero; this packet does not construct it. Its sign must be reconciled with the frozen certificate sides before a later separately scoped real direction/JVP.',
        future_data_needed='A separately accepted actual JVP along one constructed and hash-bound direction would supply the missing response column. Existing20 adjoints alone do not reveal all primitive/173 native/1440 floor responses of that new direction.',
        output_q_nonzero_no_longer_substitutes_for_actual_parameter_norm=True,small_actual_adjoint_residuals_not_filled_with_zero=True,
        maximum_CPU_seconds=90,CPU_RSS_bytes=2<<30,maximum_new_full_map_reads=0,new_network_calls=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,training_authorized=False,automatic_retries=0))
    title='E402真实组合参数回传及20伴随复核完成'
    if norm2>0 and outside>0:
        finding=f'真实完整参数组合梯度非零，平方范数为{norm2:.12g}；相对原20张同起点参数图，其空间之外的平方范数为{outside:.12g}，比例约{outside/norm2:.12g}。这是实际参数坐标的数值信息增量，尚未构造新方向或证明它能改善质量。'
    else:finding=f'实际完整参数梯度平方范数为{norm2:.12g}，原20方向之外的原始平方范数差为{outside:.12g}。未据此宣称存在可用的新方向。'
    lines=['# E402 真实组合回传结果','',finding,'',
        '已在原E346参数起点和完整条件/生成历史参考上，使用固定E400输出种子q完成一次真实参数VJP。保留普通/检查点全部26份输出数组的原始字节一致性、三个内部生成前缀的活梯度、552个命名参数张量和156,042,224个参数坐标。','',
        f'新参数图完整导出1,248,337,792字节。原共享预算内CPU完整读取新图加原20图，共26,215,093,632字节；全部SHA及命名摘要核对通过。20个真实伴随配对全部通过，最大误差为{max(errors):.12g}，使用原先固定的数值门限，没有将微小残差填零。','',
        f'GPU阶段连同加载、校验及导出共{outcome["outer_elapsed_seconds"]:.3f}秒；CPU复核{review["CPU_seconds"]:.3f}秒；共享全流程{coordinator["total_seconds"]:.3f}秒，低于900秒上限。每个网络实际场调用为2,400次。CUDA峰值分配{worker["CUDA_peak_allocated_bytes"]}字节，峰值保留{worker["CUDA_peak_reserved_bytes"]}字节。','',
        '原参数/缓冲区/RNG/模式/选项/对象恢复通过，内外Job及全部原进程句柄关闭，GPU工作进程已退出。没有额外批次或自动重试。','',
        '原20张直接参数图新增1张组合图，原8项解析恢复保持；这不代表新增了某个原生质量指标的完整导数覆盖。质量仍147/173，未运行新参数点、未测得质量改善、未更新模型或训练；原42区域、173指标、1440幅度保护及OR条件不变。','',
        '这一步把C-063“从冲突证书提取新增参数信息”的候选思路推进到了真实回传证据。下一步只在CPU准备如何用这张图扩展一个方向及其真实JVP响应的方案；本次没有生成该方向，也没有自动启动后续GPU任务。','']
    with (p.OUT/'actual_result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E402_ONE_ACTUAL_COMPOSITE_PARAMETER_VJP_FULL_CPU_ADMISSION',CPU_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],GPU_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],root_outcome_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],independent_receipt_admission_binding=independent,readable_result_binding=p.snapshot(p.NS+'/actual_result_summary_zh.md')['binding'],new_parameter_map_binding=m['binding'],new_parameter_map_identity=new_identity,
        actual_parameter_VJPs=1,actual_field_calls_per_network=2400,current_direct_parameter_maps_before=20,current_direct_parameter_maps_after=21,existing_analytic_recovery_rows=8,original_native_metric_derivative_coverage_unchanged=28,
        actual_adjoint_checks=20,maximum_adjoint_error=max(errors),parameter_information=geom,GPU_parent_seconds=outcome['outer_elapsed_seconds'],CPU_review_seconds=review['CPU_seconds'],total_GPU_and_CPU_seconds=coordinator['total_seconds'],CPU_full_read_bytes=review['fully_read_input_bytes'],CUDA_peak_allocated_bytes=worker['CUDA_peak_allocated_bytes'],CUDA_peak_reserved_bytes=worker['CUDA_peak_reserved_bytes'],
        original_source_state_RNG_options_and_objects_restored=True,original_resources_closed=True,new_parameter_directions=0,new_parameter_points=0,new_updates=0,new_correction_solves=0,automatic_retries=0,original_quality='147/173',quality_retested_at_new_point=False,training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=next_scope)
    binding=p.save('actual_execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：真实一次完整网络参数VJP、2,400场/网络；1.248GB新图与原20图共26.215GB在共享预算内完整SHA/命名坐标复核，20实际伴随通过，最大误差{max(errors):.3g}。参数组合平方范数{norm2:.8g}、原20图外分量平方范数{outside:.8g}；这是真实参数信息，非质量改善。GPU阶段{outcome["outer_elapsed_seconds"]:.3f}秒、CPU{review["CPU_seconds"]:.3f}秒、全流程{coordinator["total_seconds"]:.3f}/900秒，原状态/RNG/对象恢复，Job/句柄关闭。原20图新增1组合图，8解析恢复与28原生指标导数覆盖保持。无新方向/真实点/修正求解/更新/训练/holdout/正文修改，质量147/173。下一只CPU准备单方向扩展及真实JVP响应方案，不自动生成方向或启动GPU。见[真实组合回传与边界]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique E402 actual delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E402真实一次组合参数VJP、21完整参数文件CPU复核及20伴随关系，原900秒内资源闭合；未生成新方向或参数点。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-402 |' not in text,'Unique actual experiment entry');pos=text.index('| E-401 |')
    row=f'| E-402 | 真实单组合完整参数VJP | 固定q/E346完整图、21文件/20伴随 | 全流程{coordinator["total_seconds"]:.3f}/900秒；实际参数范数平方{norm2:.8g}、原20图外{outside:.8g}；CPU全SHA通过、原资源闭 | [真实回传及参数信息](../{target}) | C-063实际新增参数信息；无新方向有效性或质量提升结论 | 无修正点/训练/更新，质量147/173；下一CPU扩展方案 |\n'
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench checks complete')
    p.require('30 open / 390 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Actual mainline task delivered, links intact')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('actual_post_delivery_checks_v1.json',dict(status='PASS_E402_ACTUAL_MAINLINE_DELIVERED_NO_NEW_DIRECTION',summary_binding=binding,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,original_resources_closed=True,no_additional_GPU_or_parameter_direction_started=True))
    p.common.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,total_seconds=coordinator['total_seconds'],squared_parameter_norm=norm2,outside_existing20_squared_norm=outside,maximum_adjoint_error=max(errors))),flush=True)
if __name__=='__main__':main()
