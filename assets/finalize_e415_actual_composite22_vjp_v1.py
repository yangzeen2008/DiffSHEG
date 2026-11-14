"""Admit actual bounded E414 results; no model, solver, or full-map reread."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import hashlib,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e414_composite22_vjp_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
SOURCE='assets/finalize_e415_actual_composite22_vjp_v1.py'

def closed_job(clean):
    p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'],'Original owned Job empty and physically closed')

def closed_handle(record):
    p.require(record['physical_handle_closed'] and record['primary_failure'] is None and not record['secondary_failures'],'Original process handle physically closed')
    obj=record['original_process']
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    return not_live(dict(pid=obj['pid'],native_birth_100ns=obj['native_create_time_100ns']))

def main():
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');root=p.load('root_coordinator_outcome_v1.json');coordinator=p.load('coordinator_result_v1.json');outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json');review=p.load('author_review_v1.json');auth=p.load('user_authorization_v1.json')
    p.require(root['status']=='PASS_ONE_COMPOSITE22_OUTPUT_ROOT_AND_HANDLE_CLOSED' and not root['errors'] and root['returncode']==0,'Actual fixed35min root pipeline succeeded')
    p.require(coordinator['status']=='PASS_ONE_E346_COMPOSITE22_OUTPUT_PARAMETER_GPU_AND_CPU_WITHIN_2100_SECONDS' and not coordinator['errors'] and coordinator['GPU_parent_returncode']==coordinator['CPU_returncode']==0 and coordinator['total_seconds']<2100,'Actual GPU+CPU+cleanup all passed within original2100sec')
    p.require(outcome['status']==worker['status']=='COMPLETE_ONE_E346_COMPOSITE22_OUTPUT_PARAMETER_VJPS_ZERO_UPDATE' and not outcome['errors'],'Actual full network reverse completed')
    p.require(review['status']=='PASS_ONE_COMPOSITE22_PARAMETER_MAP_AND21_ADJOINTS_CPU_REVIEW' and review['all22_full_input_SHAs_verified'] and review['fully_read_input_bytes']==27463431424 and review['complete_parameter_coordinates']==156042224,'All22 complete files, every SHA/named coordinate verified inside original CPU budget')
    p.require(auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and auth['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'] and auth['direct_human_reply_confirmed'],'Same direct-human accepted repaired case')
    d=coordinator['original_deadline_descriptor'];p.require(d==p.load('pipeline_deadline_v1.json')['descriptor'] and d['wall_seconds']==2100 and d['schema']=='development_sampling_owned_qpc_clock_e414_2100_v1','Actual repaired original deadline, no clock reset')
    closed_job(outcome['owned_cleanup']);closed_job(coordinator['outer_owned_cleanup']);exits=[closed_handle(root['original_coordinator_handle_close']),closed_handle(outcome['result']['parent_popen_close'])]
    for row in coordinator['coordinator_owned_handle_closures']:exits.append(closed_handle(row['result']))
    p.require(len(coordinator['coordinator_owned_handle_closures'])==2,'Both actual GPU parent and CPU reviewer closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits.append(not_live(worker))
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large original material identity unchanged after bounded worker full SHA')
    for row in plan['existing21_files']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original21 complete covector identities after CPU admission')
    p.require(worker['parameter_VJPs']==1 and len(worker['gradient_maps'])==1 and worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),2400) and worker['optimizer_updates']==worker['model_parameter_updates']==0 and not worker['optimizer_created'],'One actual VJP,2400 calls per network, zero updates')
    p.require(review['new_parameter_points']==review['new_parameter_directions']==review['new_parameter_solutions']==review['new_updates']==0 and not review['training_authorized'],'No direction, point, solver or training')
    m=worker['gradient_maps'][0];p.require(m==review['gradient_map'] and m['label']=='composite22_output' and m['binding']['bytes']==1248337792,'One actual admitted full Float64 parameter map')
    new_identity=p.common.identity(p.common.plain(ROOT/m['binding']['path']));p.require(new_identity['size']==1248337792,'New complete map remains present; full SHA already checked in bounded CPU stage')
    r=worker['phase_receipts'][-1];p.require(r==p.load('restoration_receipt_v1.json') and r['source_state_before']==r['source_state_after']==protocol['derived_encoder_hash'] and r['execution_before']==r['execution_after'] and r['source_restored'] and r['original_objects_restored'] and r['anchor_state_unchanged'],'Original source/RNG/options/objects restored')
    # Independent stdlib decoding of genuine captures, not another GPU call or
    # another27.46GB parameter stream. Preserve original array dtypes and bytes.
    mats={row['role']:row['binding']['path'] for row in protocol['materials']};saved=arrays(worker['raw_binding']['path']);archive={k.replace('fixed_candidate','complete_condition_ordinary',1):v for k,v in arrays(mats['anchor_raw']).items() if k.startswith('fixed_candidate_')};seed=arrays(protocol['seed_binding']['path']);q=seed['cotangent'][1]
    p.require(p.snapshot(worker['raw_binding']['path'])['binding']==worker['raw_binding'] and len(saved)==28 and len(archive)==13,'Saved ordinary/checkpoint/seed capture SHA')
    for key,(shape,value,dtype) in archive.items():
        for raw_key in (key,key.replace('ordinary','checkpoint',1)):
            got=saved[raw_key];p.require(got[0]==shape and got[2]==dtype and got[1].tobytes()==value.tobytes(),'Independent full26 primal arrays exactly reproduce original E346')
    for key,seed_key in [('composite22_output_admitted_CPU_output_cotangent','cotangent'),('composite22_output_analytic_CPU_output_cotangent','independent_cotangent')]:
        p.require(saved[key][0]==seed[seed_key][0] and saved[key][2]==seed[seed_key][2] and saved[key][1].tobytes()==seed[seed_key][1].tobytes(),'Actual full11520 GPU seed bytes equal independently admitted E412 seed')
    p.require(worker['phase_receipts'][0]['internal_prefix_grad_flags']==[False,True,True,True] and worker['phase_receipts'][0]['metric_spec']==protocol['metric_specs'][0],'All3 generated prefixes live, same fixed linear seed')
    scope=p.read(mats['accepted_CPU_scope']);checks=review['adjoint_checks'];p.require(len(checks)==len(scope['all21_capture_bindings'])==21,'All21 actual original directions covered')
    secondary=p.read(protocol['seed_review_binding']['path'])['all21_real_JVP_pairs'];errors=[];decimal_rows=[]
    for j,(row,target,cap) in enumerate(zip(checks,protocol['actual_output_seed_adjoint_targets'],scope['all21_capture_bindings'])):
        p.require(p.snapshot(cap['path'])['binding']==cap,'Every actual historical JVP capture SHA unchanged');v=arrays(cap['path'])['tangent_committed'][1];want=target['actual_admitted_q_dot_saved_JVP'];limit=1e-10+1e-7*abs(want)
        replay=math.fsum(a*b for a,b in zip(q,v));p.require(replay==want and row['primary_expected_actual_q_dot_saved_JVP']==want and row['direction_index']==target['direction_index']==j and row['numeric_limit']==limit and row['scientific_tolerance']==0,'All actual tiny targets independently replay, original limits unchanged')
        with localcontext() as ctx:
            ctx.prec=100;exactish=sum((Decimal.from_float(a)*Decimal.from_float(b) for a,b in zip(q,v)),Decimal(0))
        p.require(abs(float(exactish)-replay)<=1e-12+1e-10*math.fsum(abs(a*b) for a,b in zip(q,v)),'Independent Decimal100 output product accumulation')
        error=abs(row['observed_stable_parameter_adjoint']-want);p.require(error==row['absolute_error'] and error<=limit and row['passed'],'Actual full-coordinate stable parameter adjoint passes original gate, no allowance enlargement');errors.append(error)
        p.require(review['secondary_original_machine_coefficient_reference'][j]==secondary[j]['expected_exact'],'Original machine coefficient rational expectations retained separately')
        decimal_rows.append(dict(direction_index=j,original_actual_target=want,Decimal100_output_pairing=str(exactish),observed_stable_parameter_adjoint=row['observed_stable_parameter_adjoint'],absolute_error=error,numeric_limit=limit,arithmetic_allowance=row['arithmetic_allowance']))
    sb=review['stable_product_sample_binding'];p.require(p.snapshot(sb['path'])['binding']==sb,'Actual stable-product sample record SHA');samples=p.read(sb['path'])['checks'];unpack=lambda x:F(int(x['numerator']),int(x['denominator']))
    p.require(len(samples)==5632 and all(unpack(s['exact_product'])==unpack(s['expanded_product']) and unpack(s['difference'])==0 for s in samples),'All5632 actual new-gradient/direction sample products exactly replayed')
    geom=review['descriptive_parameter_information'];norm2=geom['squared_norm'];p.require(math.isfinite(norm2) and norm2>=0 and geom['parameter_nonzero']==(norm2>0) and geom['actual21_unit_direction_pairings']==[row['observed_stable_parameter_adjoint'] for row in checks] and geom['outside_existing21_norm_not_computed'] and geom['no_Gram_solve_no_parameter_direction'],'Actual unmodified norm/pairings only; no invented out-of-span number')
    p.require(math.isclose(norm2,math.fsum(m['branch_squared_norm'].values()),abs_tol=1e-12,rel_tol=1e-8),'Stable full new-map norm matches separate GPU export branches')
    # Receipt admission remains within the original clock when completed early.
    # No deadline or work scope is extended if these inexpensive checks finish later.
    qpc,*unused=p.helpers();clock=qpc.clock_module().NativeQPC();now=clock.sample();admission_seconds=(qpc.require_domain(d,now)-d['owner_start_tick'])/d['frequency_hz']
    p.require(admission_seconds<2100,'Independent small receipt checks completed within original35min')
    independent=p.save('actual_independent_receipt_admission_v1.json',dict(status='PASS_E415_ACTUAL22_COMPOSITE_VJP_AND_STABLE21_ADJOINTS',finalizer_binding=p.snapshot(SOURCE)['binding'],original_process_exit_observations=exits,original_jobs_and_handles_closed=True,all26_primal_arrays_bit_identical=True,all11520_actual_seed_coordinates_bit_identical=True,independent_Decimal100_21_output_pairs=decimal_rows,actual5632_new_gradient_products_exact=True,maximum_actual_adjoint_error=max(errors),parameter_information=geom,new_map_binding=m['binding'],new_map_identity_after_full_CPU_admission=new_identity,full22_file_hashes_verified_by_original_bounded_CPU_stage=True,post_finalizer_does_not_reread27GB=True,independent_receipt_elapsed_owner_seconds=admission_seconds,no_parameter_direction_point_solve_or_update=True))
    next_scope=p.save('next_CPU_parameter22_information_scope_v1.json',dict(status='PREPARED_CPU_ONLY_INFORMATION_AUDIT_NO_DIRECTION_OR_GPU',admitted_parameter_map_binding=m['binding'],admitted_parameter_map_identity=new_identity,actual_receipt_admission_binding=independent,parameter_information=geom,original_current20_manifest_binding=plan['current20_manifest_binding'],original21_map_rows=plan['existing21_files'],original21_direction_rules=plan['direction_rules'],original_response_registry_binding=next(row['binding'] for row in protocol['materials'] if row['role']=='registry21'),original22_term_seed_binding=protocol['seed_binding'],original22_term_seed_review_binding=protocol['seed_review_binding'],
        scope='CPU-only audit the actual new fixed22-term composite gradient norm and21 stable adjoints against frozen original21 information. Report exact known/unknown quantities and prepare the smallest next acquisition protocol. No full parameter-map reads,Gram/correction solve,direction/vector or point construction,GPU/network calls,updates,training or holdout. Keep original E346 anchor,173 metrics,42 regions,1440 floors,upper/OR protections and all numerical/scientific thresholds.',maximum_CPU_seconds=90,CPU_RSS_bytes=2<<30,maximum_new_full_map_reads=0,new_network_calls=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False,parameter_outside_existing21_norm_unknown=True,new_JVP_response_column_not_acquired=True,current_response_registry_shape=[173,21]))
    title='E415真实22项组合参数回传与稳定21伴随复核完成'
    lines=['# E415 真实新组合回传结果','',
        f'固定22项输出种子已在原E346完整条件/生成历史参考网络完成一次真实参数回传，取得一张完整参数梯度图。实际参数平方范数{norm2:.12g}，范数{math.sqrt(norm2):.12g}；'+('新梯度确实非零。' if norm2>0 else '本次实际参数组合梯度为零。'),' ',
        f'CPU完整读取新图和21张已有图，共27,463,431,424字节；552命名张量、156,042,224坐标、22文件全部SHA/命名摘要通过。按原实际方向逐坐标舍入与稳定乘积算法核对，21个真实伴随全部通过，最大误差{max(errors):.12g}。未把接近零的目标置零，未放宽1e-10+1e-7|目标|门限；5632个新梯度真实坐标乘积和21个输出配对分别以有理数/Decimal100独立复核。','',
        '普通/检查点26份原始数组保持原始类型并逐位等于原起点，实际11520维输出种子逐位相同，三个内部生成前缀保持活梯度。原参数/缓冲区/RNG/模式/选项/对象恢复，GPU工作进程、内外Job和原句柄关闭。','',
        f'GPU父阶段{outcome["outer_elapsed_seconds"]:.3f}秒，CPU稳定复核{review["CPU_seconds"]:.3f}秒；全流程{coordinator["total_seconds"]:.3f}/2100秒，独立小文件验收在原起点{admission_seconds:.3f}秒完成。实际每网络2400场调用、一次参数VJP；CUDA峰值分配{worker["CUDA_peak_allocated_bytes"]}字节。原E413的启动STOP保留，本次是单独接受的修复版任务，没有自动重试或后续批次。','',
        '已知是新组合参数梯度的实际范数和相对21原方向的内积；未求解Gram系统，未计算其在原21方向之外的分量范数，也未构造新方向或取得新的真实JVP列。现有响应矩阵仍173×21。直接保存参数图由21张增为22张，不代表新增原生质量指标的直接梯度覆盖。','',
        '这一步取得了此前缺少的真实完整网络参数证据，尚未证明有限修正可行或质量改善。原质量仍147/173，42区域/1440幅度下限/上界/OR保护保持；无求解、新参数点、更新、训练、holdout读取或论文正文修改。','',
        '下一步只在CPU审查新图的实际信息与固定证书之间的关系，准备最小后续验证方案。本轮不自动生成方向、求解或启动GPU。','']
    with (p.OUT/'actual_result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('actual_execution_summary_20261018_v1.json',dict(status='PASS_E415_ACTUAL22_COMPOSITE_PARAMETER_VJP_AND_STABLE21_ADJOINTS',CPU_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],GPU_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],root_outcome_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],independent_receipt_admission_binding=independent,readable_result_binding=p.snapshot(p.NS+'/actual_result_summary_zh.md')['binding'],new_parameter_map_binding=m['binding'],new_parameter_map_identity=new_identity,actual_parameter_VJPs=1,actual_field_calls_per_network=2400,current_direct_parameter_maps_before=21,current_direct_parameter_maps_after=22,original_native_metric_derivative_coverage_unchanged=28,response_registry_shape_unchanged=[173,21],actual_adjoint_checks=21,maximum_adjoint_error=max(errors),parameter_information=geom,GPU_parent_seconds=outcome['outer_elapsed_seconds'],CPU_review_seconds=review['CPU_seconds'],total_GPU_and_CPU_seconds=coordinator['total_seconds'],independent_receipt_owner_seconds=admission_seconds,CPU_full_read_bytes=review['fully_read_input_bytes'],CUDA_peak_allocated_bytes=worker['CUDA_peak_allocated_bytes'],CUDA_peak_reserved_bytes=worker['CUDA_peak_reserved_bytes'],original_source_state_RNG_options_and_objects_restored=True,original_resources_closed=True,new_parameter_directions=0,new_parameter_points=0,new_updates=0,new_solves=0,automatic_retries=0,original_quality='147/173',quality_retested_at_new_point=False,training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=next_scope))
    notice=f'> **2026-10-18 {title}**：一次真实完整网络参数VJP/2400场每网络，1.248GB新图与原21图共27.463GB在原35分钟内完整SHA/552命名/1.56亿坐标核验，21稳定实际伴随与5632精确乘积/Decimal100输出配对通过，最大误差{max(errors):.3g}。实际参数平方范数{norm2:.9g}；未计算原21空间外范数，未取新方向/JVP列。GPU父{outcome["outer_elapsed_seconds"]:.3f}秒、CPU{review["CPU_seconds"]:.3f}秒、全流程{coordinator["total_seconds"]:.3f}/2100秒，原状态/RNG/对象及内外Job/句柄恢复关闭。参数图21→22，响应仍173×21，质量147/173、28原生梯度覆盖保持。无求解/方向/参数点/更新/训练/正文修改，原E413 STOP保留。下一只CPU审查参数信息与证书，不自动GPU。见[真实新组合回传及独立验收]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');p.require(title not in body,'Unique E415 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E415真实22项组合完整参数回传、22文件27.46GB全SHA与21稳定伴随及独立原值/乘积复核，原35分钟内资源闭；无新方向/点或训练。\n\n'
        path.write_text(body[:pos]+addition+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');p.require('| E-415 |' not in body,'Unique E415 ledger');pos=body.index('| E-414 |');row=f'| E-415 | 真实22项组合完整参数VJP | 完整E346/22文件/21稳定伴随/5632精确乘积 | 全流程{coordinator["total_seconds"]:.3f}/2100秒、资源闭；实际参数范数平方{norm2:.9g} | [真实回传与独立验收](../{summary["path"]}) | 新参数图已采，原21空间外信息未计算；质量147/173 | 下一只CPU信息审查；无方向/新点/求解/训练 |\n';path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);p.require(r.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    p.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('actual_post_delivery_checks_v1.json',dict(status='PASS_E415_REAL_COMPOSITE22_MAINLINE_DELIVERED_NO_NEXT_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,original_resources_closed=True,no_additional_GPU_direction_point_solve_or_training=True,post_receipt_CPU_seconds=time.monotonic()-began))
    p.common.framework_free();print(json.dumps(dict(status='PASS_E415_REAL_COMPOSITE22_MAINLINE_DELIVERED',receipt=receipt,total_seconds=coordinator['total_seconds'],squared_parameter_norm=norm2,maximum_adjoint_error=max(errors))),flush=True)

if __name__=='__main__':main()
