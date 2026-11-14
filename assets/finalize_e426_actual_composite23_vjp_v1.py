"""Independently admit one actual E425 VJP from saved receipts, never rerun it."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e425_composite23_vjp_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
SOURCE='assets/finalize_e426_actual_composite23_vjp_v1.py'

def job_closed(c):p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'],'Original Job empty and physically closed')
def process_closed(h):
    p.require(h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original physical process handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    o=h['original_process'];return not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))

def main():
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');root=p.load('root_coordinator_outcome_v1.json');co=p.load('coordinator_result_v1.json');out=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');r=p.load('author_review_v1.json');auth=p.load('user_authorization_v1.json')
    p.require(auth['finalizer_binding']==p.snapshot(SOURCE)['binding'],'Independent receipt reviewer frozen before launch')
    p.require(root['status']=='PASS_ONE_COMPOSITE23_OUTPUT_ROOT_AND_HANDLE_CLOSED' and not root['errors'] and root['returncode']==0,'Actual root succeeded')
    p.require(co['status']=='PASS_ONE_E346_COMPOSITE23_OUTPUT_PARAMETER_GPU_AND_CPU_WITHIN_2100_SECONDS' and not co['errors'] and co['GPU_parent_returncode']==co['CPU_returncode']==0 and co['total_seconds']<2100,'Actual GPU/CPU/cleanup inside original clock')
    p.require(out['status']==w['status']=='COMPLETE_ONE_E346_COMPOSITE23_OUTPUT_PARAMETER_VJPS_ZERO_UPDATE' and not out['errors'],'Actual full network VJP completed')
    p.require(r['status']=='PASS_ONE_COMPOSITE23_PARAMETER_MAP_AND22_ADJOINTS_CPU_REVIEW' and r['all23_full_input_SHAs_verified'] and r['fully_read_input_bytes']==28711769216 and r['complete_parameter_coordinates']==156042224,'All23 full SHA/named-coordinate checks passed within CPU stage')
    p.require(auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and auth['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'] and auth['direct_human_reply_confirmed'],'Same human accepted concrete case')
    d=co['original_deadline_descriptor'];p.require(d==p.load('pipeline_deadline_v1.json')['descriptor'] and d['wall_seconds']==2100 and d['schema']==protocol['clock_schema'],'Original clock, no reset')
    job_closed(out['owned_cleanup']);job_closed(co['outer_owned_cleanup']);exits=[process_closed(root['original_coordinator_handle_close']),process_closed(out['result']['parent_popen_close'])]
    p.require(len(co['coordinator_owned_handle_closures'])==2,'GPU parent and CPU reviewer each closed')
    for row in co['coordinator_owned_handle_closures']:exits.append(process_closed(row['result']))
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits.append(not_live(w))
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large material identity after worker full SHA')
    p.require(len(plan['existing22_files'])==22,'Original22 maps')
    for row in plan['existing22_files']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original map identity after admission')
    p.require(w['parameter_VJPs']==1 and len(w['gradient_maps'])==1 and w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),2400) and w['optimizer_updates']==w['model_parameter_updates']==0 and not w['optimizer_created'],'One actual VJP,2400 fields/network, zero update')
    p.require(r['new_parameter_points']==r['new_parameter_directions']==r['new_parameter_solutions']==r['new_updates']==0 and not r['training_authorized'],'No direction/point/solve/training')
    m=w['gradient_maps'][0];p.require(m==r['gradient_map'] and m['label']=='composite23_output' and m['binding']['bytes']==1248337792 and len(w['named_layout'])==552,'One actual complete new map')
    identity=p.common.identity(p.common.plain(ROOT/m['binding']['path']));p.require(identity['size']==1248337792,'Complete new file still present, no second full read')
    restoration=w['phase_receipts'][-1]
    p.require(restoration==p.load('restoration_receipt_v1.json') and restoration['source_state_before']==restoration['source_state_after']==protocol['derived_encoder_hash'] and restoration['execution_before']==restoration['execution_after'] and restoration['source_restored'] and restoration['original_objects_restored'] and restoration['anchor_state_unchanged'],'Original source/objects/RNG/modes/options restored')
    mats={row['role']:row['binding']['path'] for row in protocol['materials']};saved=arrays(w['raw_binding']['path']);anchor={k.replace('fixed_candidate','complete_condition_ordinary',1):v for k,v in arrays(mats['anchor_raw']).items() if k.startswith('fixed_candidate_')};seed=arrays(protocol['seed_binding']['path']);q=seed['cotangent'][1]
    p.require(p.snapshot(w['raw_binding']['path'])['binding']==w['raw_binding'] and len(saved)==28 and len(anchor)==13,'Actual primal/seed capture SHA')
    for key,(shape,value,dtype) in anchor.items():
        for k in (key,key.replace('ordinary','checkpoint',1)):
            got=saved[k];p.require(got[0]==shape and got[2]==dtype and got[1].tobytes()==value.tobytes(),'Every26 original primal arrays bit identical')
    for key,source in [('composite23_output_admitted_CPU_output_cotangent','cotangent'),('composite23_output_analytic_CPU_output_cotangent','independent_cotangent')]:
        p.require(saved[key][0]==seed[source][0] and saved[key][2]==seed[source][2] and saved[key][1].tobytes()==seed[source][1].tobytes(),'Actual11520 seed bytes match admitted E424')
    phase=w['phase_receipts'][0];p.require(phase['internal_prefix_grad_flags']==[False,True,True,True] and phase['metric_spec']==protocol['metric_specs'][0],'All3 generated prefixes live, same fixed seed')
    scope=p.read(mats['accepted_CPU_scope']);checks=r['adjoint_checks'];targets=protocol['actual_output_seed_adjoint_targets'];caps=scope['all22_capture_bindings'];seed_review=p.read(protocol['seed_review_binding']['path'])
    p.require(len(checks)==len(caps)==len(targets)==22 and len(seed_review['all506_primitive_pairs'])==506,'Exactly22 actual pairings, actual506 primitive records')
    errors=[];pairs=[]
    for j,(row,target,cap) in enumerate(zip(checks,targets,caps)):
        p.require(p.snapshot(cap['path'])['binding']==cap,'Every original actual JVP capture SHA')
        v=arrays(cap['path'])['tangent_committed'][1];want=target['actual_admitted_q_dot_saved_JVP'];limit=1e-10+1e-7*abs(want)
        replay=math.fsum(a*b for a,b in zip(q,v));p.require(replay==want==row['primary_expected_actual_q_dot_saved_JVP'] and row['direction_index']==target['direction_index']==j and row['numeric_limit']==limit and row['scientific_tolerance']==0,'Actual tiny targets/gates exactly retained')
        with localcontext() as ctx:
            ctx.prec=100;dec=sum((Decimal.from_float(a)*Decimal.from_float(b) for a,b in zip(q,v)),Decimal(0))
        p.require(abs(float(dec)-replay)<=1e-12+1e-10*math.fsum(abs(a*b) for a,b in zip(q,v)),'Independent Decimal100 output pairing')
        err=abs(row['observed_stable_parameter_adjoint']-want);p.require(err==row['absolute_error'] and err<=limit and row['passed'],'Original adjoint gate; no allowance enlargement');errors.append(err)
        p.require(r['secondary_original_machine_coefficient_reference'][j]==seed_review['all22_real_JVP_pairs'][j]['expected_exact'],'Secondary exact machine reference retained')
        pairs.append(dict(direction_index=j,original_actual_target=want,Decimal100_output_pairing=str(dec),observed_stable_parameter_adjoint=row['observed_stable_parameter_adjoint'],absolute_error=err,numeric_limit=limit,arithmetic_allowance=row['arithmetic_allowance']))
    sb=r['stable_product_sample_binding'];p.require(p.snapshot(sb['path'])['binding']==sb,'Actual stable sample receipt SHA');samples=p.read(sb['path'])['checks'];frac=lambda x:F(int(x['numerator']),int(x['denominator']))
    p.require(len(samples)==5888 and all(frac(s['exact_product'])==frac(s['expanded_product']) and frac(s['difference'])==0 for s in samples),'All5888 actual new-map/direction products exact')
    geom=r['descriptive_parameter_information'];norm2=geom['squared_norm']
    p.require(math.isfinite(norm2) and norm2>=0 and geom['parameter_nonzero']==(norm2>0) and geom['actual22_unit_direction_pairings']==[x['observed_stable_parameter_adjoint'] for x in checks] and geom['outside_existing22_norm_not_computed'] and geom['no_Gram_solve_no_parameter_direction'],'Actual norm/pairings; no fabricated span conclusion')
    p.require(math.isclose(norm2,math.fsum(m['branch_squared_norm'].values()),abs_tol=1e-12,rel_tol=1e-8),'Actual stable full norm and GPU branch export agree')
    qpc,*unused=p.helpers();clock=qpc.clock_module().NativeQPC();now=clock.sample();elapsed=(qpc.require_domain(d,now)-d['owner_start_tick'])/d['frequency_hz'];p.require(elapsed<2100,'Independent small receipt admission within original budget')
    independent=p.save('actual_independent_receipt_admission_v1.json',dict(status='PASS_E426_ACTUAL23_COMPOSITE_VJP_AND_STABLE22_ADJOINTS',finalizer_binding=p.snapshot(SOURCE)['binding'],original_process_exit_observations=exits,original_jobs_and_handles_closed=True,all26_primal_arrays_bit_identical=True,all11520_actual_seed_coordinates_bit_identical=True,independent_Decimal100_22_output_pairs=pairs,actual5888_new_gradient_products_exact=True,maximum_actual_adjoint_error=max(errors),parameter_information=geom,new_map_binding=m['binding'],new_map_identity_after_full_CPU_admission=identity,full23_file_hashes_verified_by_original_bounded_CPU_stage=True,post_finalizer_does_not_reread28GB=True,independent_receipt_elapsed_owner_seconds=elapsed,no_parameter_direction_point_solve_or_update=True))
    next_scope=p.save('next_CPU_parameter23_information_scope_v1.json',dict(status='PREPARED_CPU_ONLY_INFORMATION_AUDIT_NO_DIRECTION_OR_GPU',admitted_parameter_map_binding=m['binding'],admitted_parameter_map_identity=identity,actual_receipt_admission_binding=independent,parameter_information=geom,original_current20_manifest_binding=plan['current20_manifest_binding'],original22_map_rows=plan['existing22_files'],original22_direction_rules=plan['direction_rules'],original_response_registry_binding=next(row['binding'] for row in protocol['materials'] if row['role']=='registry22'),original23_term_seed_binding=protocol['seed_binding'],original23_term_seed_review_binding=protocol['seed_review_binding'],eye_coordinate_witness_binding=scope['eye_witness_binding'],scope='CPU-only inspect actual new norm/22 stable adjoints and eye-coordinate witness, report known/unknown and prepare smallest next acquisition. No full map reads,Gram/correction solve,direction/point construction,GPU/network/AD,training,holdout or threshold edits.',maximum_CPU_seconds=90,CPU_RSS_bytes=2<<30,maximum_new_full_map_reads=0,new_network_calls=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False,parameter_outside_existing22_norm_unknown=True,new_JVP_response_column_not_acquired=True,current_response_registry_shape=[173,22]))
    title='E426真实23项组合参数回传与22稳定伴随复核完成'
    lines=['# E426 真实23项组合网络回传结果','',f'含原眼部下限信息的23项固定输出种子，在原E346完整条件和生成历史网络完成一次真实参数回传。新图完整552张量、156,042,224坐标、1,248,337,792字节。参数平方范数{norm2:.12g}，范数{math.sqrt(norm2):.12g}。'+('实际参数梯度非零。' if norm2>0 else '实际组合参数梯度为零。'),'',f'新图加原22图共28,711,769,216字节完整流读；23个SHA/命名摘要通过，22个实际方向伴随通过原数值门，最大误差{max(errors):.12g}。5888个新梯度真实乘积有理数复算、22个输出配对Decimal100复核通过。微小目标未置零，未放宽门限。','',f'GPU父阶段{out["outer_elapsed_seconds"]:.3f}秒，稳定CPU{r["CPU_seconds"]:.3f}秒，总流程{co["total_seconds"]:.3f}/2100秒；独立验收于原起点{elapsed:.3f}秒完成。原26份输出/检查点数组、11520种子字节、3内部活梯度前缀、参数/缓冲区/RNG/模式/选项/对象恢复均通过，GPU进程及内外Job/物理句柄已关闭。','', '本次确认的是这个新组合的真实参数范数及22个方向内积；没有求解Gram系统，尚未计算原22方向之外的分量或取得第23列真实JVP。参数图22→23，响应矩阵仍173×22。非零梯度不自动证明参数独立、可行修正或质量改善，原质量147/173未重测。','', '无新方向、参数点、求解、更新、训练、holdout读取或论文正文修改。下一步仅CPU审查新参数证据与原眼部输出缺口、固定证书的关系，准备最小后续验证。','']
    with (p.OUT/'actual_result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('actual_execution_summary_20261018_v1.json',dict(status='PASS_E426_ACTUAL23_COMPOSITE_PARAMETER_VJP_AND_STABLE22_ADJOINTS',CPU_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],GPU_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],root_outcome_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],independent_receipt_admission_binding=independent,readable_result_binding=p.snapshot(p.NS+'/actual_result_summary_zh.md')['binding'],new_parameter_map_binding=m['binding'],new_parameter_map_identity=identity,actual_parameter_VJPs=1,actual_field_calls_per_network=2400,current_direct_parameter_maps_before=22,current_direct_parameter_maps_after=23,original_native_metric_derivative_coverage_unchanged=28,response_registry_shape_unchanged=[173,22],actual_adjoint_checks=22,maximum_adjoint_error=max(errors),parameter_information=geom,GPU_parent_seconds=out['outer_elapsed_seconds'],CPU_review_seconds=r['CPU_seconds'],total_GPU_and_CPU_seconds=co['total_seconds'],independent_receipt_owner_seconds=elapsed,CPU_full_read_bytes=r['fully_read_input_bytes'],CUDA_peak_allocated_bytes=w['CUDA_peak_allocated_bytes'],CUDA_peak_reserved_bytes=w['CUDA_peak_reserved_bytes'],original_source_state_RNG_options_and_objects_restored=True,original_resources_closed=True,new_parameter_directions=0,new_parameter_points=0,new_updates=0,new_solves=0,automatic_retries=0,original_quality='147/173',quality_retested_at_new_point=False,training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=next_scope))
    notice=f'> **2026-10-18 {title}**：含原眼部下限的新组合完成一次真实完整网络参数VJP/2400场每网络，参数图22→23，实际平方范数{norm2:.9g}。23图28.71GB完整SHA/命名/1.56亿坐标通过，22稳定实际伴随/5888精确乘积/Decimal100输出复核通过，最大误差{max(errors):.3g}。GPU父{out["outer_elapsed_seconds"]:.3f}秒、CPU{r["CPU_seconds"]:.3f}秒、全流程{co["total_seconds"]:.3f}/2100秒，原状态/RNG/对象及内外Job/句柄恢复关闭。原22空间外参数信息未计算，未取新JVP，响应仍173×22；质量147/173。无方向/点/求解/更新/训练/正文修改，下一只CPU审查参数信息与原眼部缺口。见[真实回传与独立验收]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');p.require(title not in body,'Unique E426 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E426真实23项组合网络参数VJP、23文件28.71GB全SHA/22稳定伴随/5888真实乘积及独立输出复核，预算内资源闭；未取新方向或训练。\n\n'
        path.write_text(body[:pos]+addition+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');p.require('| E-426 |' not in body,'Unique E426 ledger');pos=body.index('| E-425 |');row=f'| E-426 | 真实23项组合网络参数VJP | 完整E346/23文件/22实际伴随/5888精确样本 | 总流程{co["total_seconds"]:.3f}/2100秒、资源闭；参数平方范数{norm2:.9g} | [真实回传与独立验收](../{summary["path"]}) | 新参数图23张、空间外信息未知；质量147/173 | 下一只CPU信息审查，未取新JVP/方向/点/训练 |\n';path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);p.require(res.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    p.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('actual_post_delivery_checks_v1.json',dict(status='PASS_E426_REAL_COMPOSITE23_MAINLINE_DELIVERED_NO_NEXT_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,original_resources_closed=True,no_additional_GPU_direction_point_solve_or_training=True,post_receipt_CPU_seconds=time.monotonic()-began))
    p.common.framework_free();print(json.dumps(dict(status='PASS_E426_MAINLINE_DELIVERED',receipt=receipt,total_seconds=co['total_seconds'],squared_parameter_norm=norm2,maximum_adjoint_error=max(errors))),flush=True)

if __name__=='__main__':main()
