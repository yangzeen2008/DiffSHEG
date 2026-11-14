# coding: utf-8
"""Admit saved actual direction23 evidence; no network, solve or parameter reread."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e428_direction_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
SOURCE='assets/finalize_e429_actual_direction23_v1.py'

def unpack(x):return F(int(x['numerator']),int(x['denominator']))
def pack(x):return dict(numerator=str(x.numerator),denominator=str(x.denominator))
def closed_job(x):p.require(x['job_empty'] and x['job_close']['closed'] and not x['failure_facts'],'Original Job empty and physically closed')
def closed_process(x):
    p.require(x['physical_handle_closed'] and x['primary_failure'] is None and not x['secondary_failures'],'Original physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    o=x['original_process'];return not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))

def admit():
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');auth=p.load('user_authorization_v1.json');root=p.load('root_coordinator_outcome_v1.json');co=p.load('coordinator_result_v1.json');gpu=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');r=p.load('author_review_v1.json');ref=p.load('stable_parameter_reference_v1.json');plan=p.load('CPU_reference_plan_v1.json')
    p.require(auth['finalizer_binding']==p.snapshot(SOURCE)['binding'] and auth['direct_human_reply_confirmed'] and auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Same authorized concrete case and frozen finalizer')
    p.require(root['status']=='PASS_E428_ROOT_AND_HANDLE_CLOSED' and not root['errors'] and root['returncode']==0 and co['status']=='PASS_E428_REFERENCE_FIRST_JVP31_AND_PROTECTION_WITHIN2100' and not co['errors'] and co['stage_returncodes']==dict(reference_CPU=0,GPU=0,response_CPU=0) and co['actual_JVPs']==1 and co['total_seconds']<2100,'All three actual stages completed within original clock')
    p.require(gpu['status']==w['status']=='COMPLETE_ONE_E428_DIRECTION_CAPTURE_NO_ADMISSION' and not gpu['errors'] and gpu['outer_elapsed_seconds']<480 and r['status']=='PASS_E428_REFERENCE_FIRST_REAL_JVP31_AND_ALL_PROTECTIONS' and r['CPU_seconds']<240,'Actual JVP and response review completed')
    closed_job(co['outer_owned_cleanup']);closed_job(gpu['owned_cleanup']);exits=[closed_process(root['original_coordinator_handle_close']),closed_process(gpu['owned_cleanup']['popen_close'])]
    p.require([x['stage'] for x in co['coordinator_owned_handle_closures']]==['reference_CPU','GPU','response_CPU'],'All3 original stage handles closed')
    exits += [closed_process(x['result']) for x in co['coordinator_owned_handle_closures']]
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits.append(not_live(w))
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']+plan['parameter_maps']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large inputs retain original fully verified identity')
    pb=p.snapshot(p.NS+'/protocol_v1.json')['binding'];rb=p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding'];phase=p.load('GPU_phase_deadline_v1.json');request=p.load('request_v1.json');descriptor=co['original_deadline_descriptor']
    p.require(ref['status']=='PASS_E428_FULL_PARAMETER_REFERENCE_FROZEN_BEFORE_JVP' and ref['protocol_binding']==pb and ref['all23_full_SHA_and_named_verified'] and ref['fully_read_bytes']==28711769216 and ref['complete_coordinates']==156042224 and ref['all_input_handles_closed'] and ref['raw_JVP_not_observed'] and ref['CPU_seconds']<1300 and ref['full23_file_bindings']==[x['binding'] for x in plan['parameter_maps']],'Original fresh23-file reference completed and frozen before JVP')
    p.require(rb==w['reference_binding']==r['reference_binding']==phase['reference_binding'] and request['descriptor']==phase['descriptor']==descriptor and descriptor['wall_seconds']==2100 and ref['freeze_sample']['tick']<phase['start_sample']['tick']<=request['case_start_sample']['tick'],'Original shared clock and parameter reference precedes output')
    construction=p.read(w['signed_direction_binding']['path'])
    p.require(p.snapshot(w['signed_direction_binding']['path'])['binding']==w['signed_direction_binding'] and construction['rounded_direction_named_digest']==ref['rounded_direction_named_digest'] and construction['positive_raw_normalizer']==ref['positive_raw_normalizer']==protocol['direction_raw_norm'],'Actual GPU/CPU rounded direction named bytes match')
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800) and w['parameter_directions']==1 and w['parameter_VJPs']==w['new_parameter_points']==w['optimizer_updates']==0 and w['state_hash_before']==w['state_hash_after']==protocol['derived_encoder_hash'] and w['source_probe_restored'] and w['temporary_E346_and_B1_restored'] and w['original_parameter_and_buffer_objects_and_versions_restored'] and w['durable_capture_before_post_hash'],'One true JVP and original model/state/RNG/object restoration')
    p.require(p.snapshot(w['raw_binding']['path'])['binding']==w['raw_binding'],'Durable actual capture SHA')
    mats={row['role']:row['binding']['path'] for row in protocol['materials']};capture=arrays(w['raw_binding']['path']);anchor={key[16:]:value for key,value in arrays(mats['anchor_raw']).items() if key.startswith('fixed_candidate_')}
    p.require(len(capture)==22 and len(anchor)==13,'Original13 primal/9 tangent arrays')
    for name,(shape,value,dtype) in anchor.items():
        got=capture['primal_'+name];p.require(got[0]==shape and got[2]==dtype and got[1].tobytes()==value.tobytes(),'Every13 primal shapes/types/bytes independently reproduce anchor')
    tangent=capture['tangent_committed'][1];normals=arrays(mats['normals'])['normals'][1];spec=p.read(mats['normal_spec']);size=len(tangent);checks=[]
    p.require(size==11520 and len(r['native28_rows'])==28 and len(r['composite3_rows'])==3,'All31 expected adjoint dimensions')
    with localcontext() as ctx:
        ctx.prec=100;dots=[]
        for index in spec['permutation_archive_rows_to_current20']:
            dots.append(sum((Decimal.from_float(a)*Decimal.from_float(b) for a,b in zip(normals[index*size:(index+1)*size],tangent)),Decimal(0)))
        for index,row in enumerate(r['native28_rows']):
            coeff=[F(spec['native_chain_factors'][index])*F(a) for a in spec['recovery28_from_current20'][index]];exact=sum((a*F(b) for a,b in zip(coeff,ref['raw20'])),F(0));want=float(exact)
            got=Decimal.from_float(spec['native_chain_factors'][index])*sum((Decimal.from_float(a)*b for a,b in zip(spec['recovery28_from_current20'][index],dots)),Decimal(0));limit=1e-10+1e-7*abs(want)
            p.require(unpack(ref['native28'][index]['exact_recovery'])==exact and want==ref['native28'][index]['stable_expected_native_adjoint']==row['expected_existing_VJP_adjoint'] and row['numerical_tolerance']==limit and row['passed'] and float(got)==row['observed_JVP_adjoint'] and abs(float(got)-want)<=limit,'Independent native28 Decimal100 output and exact parameter recovery')
            checks.append(dict(metric=row['metric'],expected=want,Decimal100_observed=str(got),absolute_error=abs(float(got)-want),original_limit=limit))
        for row,(role,key) in zip(r['composite3_rows'],[('old_output_seed','old_composite_adjoint'),('middle_output_seed','middle_composite_adjoint'),('new_output_seed','new_composite_adjoint')]):
            q=arrays(mats[role])['cotangent'][1];got=sum((Decimal.from_float(a)*Decimal.from_float(b) for a,b in zip(q,tangent)),Decimal(0));want=ref[key];limit=1e-10+1e-7*abs(want)
            p.require(row['composite']==key and row['expected']==want and row['numeric_limit']==limit and row['passed'] and Decimal(row['Decimal100_observed'])==got and abs(float(got)-want)<=limit,'Independent all3 composite output/parameter pairings')
            checks.append(dict(metric=key,expected=want,Decimal100_observed=str(got),absolute_error=abs(float(got)-want),original_limit=limit))
    sb=ref['sample_binding'];samples=p.read(sb['path'])['checks']
    p.require(p.snapshot(sb['path'])['binding']==sb and len(samples)==6144 and all(unpack(x['exact_product'])==unpack(x['expanded_product']) and unpack(x['difference'])==0 for x in samples),'All6144 actual direction-coordinate products independently exact')
    p.require(r['all31_adjoint_checks_passed'] and r['all13_primal_arrays_exact'] and r['all3_internal_prefix_tangents_checked'] and r['all173_and_atomic_protection_checked'] and r['certificate_new_column_checked'],'Actual full response admission flags')
    for key in ('protection_binding','certificate_binding'):
        bound=r[key];p.require(p.snapshot(bound['path'])['binding']==bound,'Full physical/certificate report SHA')
    protection=p.read(r['protection_binding']['path']);certificate=p.read(r['certificate_binding']['path']);packet=p.read(mats['certificate_packet']);oldcert=p.read(mats['certificate']);model=p.read(mats['primitive_model'])
    for key,count in [('native_rows',173),('canonical42',42),('peak_transitions',2773),('raw_face_coordinates',3060),('original1440_floors',1440),('existential_obligations',7)]:p.require(len(protection[key])==count,'Full physical response dimension: '+key)
    # Independently select all physical slopes, including the actual raw eye.
    native={x['metric']:x for x in protection['native_rows']};trans={(x['frame_to'],x['joint_index']):x for x in protection['peak_transitions']};faces={(x['frame'],x['channel_index']):x for x in protection['raw_face_coordinates']}
    exact=machine=rhs=F(0);old=[F(0) for _ in range(22)]
    p.require(len(packet['primitive_terms'])==len(oldcert['multipliers'])==len(certificate['terms'])==23,'Original23 certificate support')
    for term,yraw,side,record in zip(packet['primitive_terms'],oldcert['multipliers'],oldcert['original_side_indices'],certificate['terms']):
        line=term['physical_primitive_lineage'];family=term['family'];key=term['key']
        if family=='MSE':slope=native[key]['plus_unit_direction_derivative']
        elif family=='amplitude_energy':slope=protection['amplitude_energy_primitives'][key]['slope']
        elif family=='transition_energy':slope=trans[(line['frame_to'],line['joint_index'])]['energy_plus_derivative']
        else:
            p.require(family=='raw_face','Original physical families only');slope=faces[(line['frame'],line['channel_index'])]['raw_coordinate_plus_derivative']
        weight=unpack(yraw);sign=1 if side%2==0 else -1
        p.require(weight>0 and side==term['original_side_index'] and sign==term['sign'] and slope==record['actual_primitive_slope'],'Independent actual physical slopes, sides and weights')
        exact+=weight*sign*F(slope);machine+=F(term['actual_signed_Float64_scalar_coefficient'])*F(slope);rhs+=weight*F(model['conjunctive_rhs_exact'][side])
        for j in range(22):old[j]+=weight*sign*F(term['original22_primitive_response'][j])
    p.require(exact==unpack(certificate['exact_certificate_new_entry'])!=0 and machine==unpack(certificate['actual_machine_coefficient_new_entry']) and machine-exact==unpack(certificate['coefficient_rounding_contribution']) and rhs==unpack(oldcert['weighted_original_RHS_exact'])<0 and all(x==0 for x in old) and float(exact)+certificate['inherited_numeric_agreement_envelope']<0,'Exact serialized old22 annihilation/new23 primitive-column separation witness')
    eye=faces[(5,9)];p.require(eye['raw_coordinate_plus_derivative']==eye['lower_slack_plus_derivative'] and eye==p.load('original_eye_lower_response_v1.json')['row'],'Explicit raw_eye lower-side actual response retained')
    qpc,*_=p.helpers();clock=qpc.clock_module().NativeQPC();owner_seconds=(qpc.require_domain(descriptor,clock.sample())-descriptor['owner_start_tick'])/descriptor['frequency_hz'];p.require(owner_seconds<2100,'Independent saved-data admission inside original clock')
    independent=p.save('actual_independent_receipt_admission_v1.json',dict(status='PASS_E429_ACTUAL_JVP31_AND_NEW_SELECTED23_PRIMITIVE_COLUMN',source_binding=p.snapshot(SOURCE)['binding'],original_process_exits=exits,all_original_jobs_and_handles_closed=True,independent31_actual_adjoint_checks=checks,original13_primals_bit_identical=True,original6144_coordinate_samples_exact=True,CPU_GPU_rounded_direction_named_digest=ref['rounded_direction_named_digest'],original22_exact_certificate_entries=[pack(x) for x in old],new_exact_certificate_entry=pack(exact),new_machine_coefficient_entry=pack(machine),original_negative_RHS=pack(rhs),new_selected23_primitive_column_outside_original22_span=True,raw_eye_lower_response=eye,native173_rank_not_evaluated=True,parameter_Gram_rank_not_evaluated=True,expanded_feasibility_unknown=True,finite_quality_unknown=True,owner_seconds=owner_seconds,independent_CPU_seconds=time.monotonic()-began,full_parameter_rereads=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False))
    return protocol,co,gpu,w,r,ref,protection,exact,eye,independent,owner_seconds

def publish(protocol,co,gpu,w,r,ref,physical,exact,eye,independent,owner_seconds):
    oldpath='logs/e419_frozen_reference_resume_20261018/admitted_native_projected_columns22_v1.json';old=p.read(oldpath)
    p.require(old['direction_indices']==list(range(22)) and len(old['metric_order'])==173,'Original actual22 response registry')
    native={x['metric']:x for x in physical['native_rows']};plus=[];minus=[]
    for j,key in enumerate(old['metric_order']):
        plus.append(old['plus_response_rows'][j]+[native[key]['plus_unit_direction_derivative']]);minus.append(old['minus_response_rows'][j]+[native[key]['minus_unit_direction_derivative']])
        p.require(all(a.hex()==b.hex() for a,b in zip(plus[-1][:22],old['plus_response_rows'][j])) and all(a.hex()==b.hex() for a,b in zip(minus[-1][:22],old['minus_response_rows'][j])),'Every old22 coefficient bit preserved')
    registry=p.save('admitted_native_projected_columns23_v1.json',dict(status='ACTUAL22_PLUS_REFERENCE_FIRST_DIRECTION23_ADMITTED',original22_registry_binding=p.snapshot(oldpath)['binding'],independent_admission_binding=independent,direction_indices=list(range(23)),metric_order=old['metric_order'],plus_response_rows=plus,minus_response_rows=minus,original_column_reports=old['original_column_reports']+[dict(index=22,binding=r['protection_binding'])],new_direction=dict(index=22,sign=-1,positive_raw_normalizer=protocol['direction_raw_norm'],source_gradient_binding=protocol['signed_gradient_binding'],actual_construction_binding=w['signed_direction_binding'],rounded_direction_named_digest=ref['rounded_direction_named_digest']),specific_old_certificate_new_entry=pack(exact),specific_old_certificate_no_longer_annihilates_expanded_primitive_matrix=True,selected23_primitive_column_span_increment_witness=independent,native173_rank_not_evaluated=True,expanded_feasibility_unknown=True,finite_quality_unknown=True,original_quality='147/173',no_step_coefficients_margin_or_radius_selected=True))
    future=p.save('next_CPU_complete_affine23_scope_v1.json',dict(status='PREPARED_CPU_COMPLETE_AFFINE23_NO_SOLVE',admitted23_registry_binding=registry,actual_response_binding=r['protection_binding'],independent_admission_binding=independent,original22_model_binding=next(x['binding'] for x in protocol['materials'] if x['role']=='primitive_model'),original_certificate_binding=next(x['binding'] for x in protocol['materials'] if x['role']=='certificate'),scope='CPU only rebuild/independently audit complete23-direction native/atomic affine model from saved actual23 columns. Preserve all original11970 sides/RHS/1440 floors/upper/OR/E346 anchor; old22 coefficient bits and exact old-certificate nonzero23rd entry. No LP/Gram/correction solve,margin/radius/step/point,new derivative/GPU/update/training/holdout. Do not invent a23-direction Gram matrix.',maximum_CPU_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False))
    title='E429真实第23方向JVP与31伴随验收完成'
    lines=['# E429 真实第23方向响应结果','',
        '已取得第23列真实完整网络响应，31项伴随、13份原始输出和3段内部生成历史复核通过。',
        f'固定23项旧证书的新列精确投影为{float(exact):.15g}，旧22列仍精确为零。',
        '因此在这23个所选原子量的响应空间，新列确实不在旧22列的线性张成中；这份固定旧证书在扩展矩阵上失效。',
        '这不是173原生指标秩或参数Gram秩证明，也不保证没有其他冲突、有限步安全或质量改善。','',
        '先完整读取23图28,711,769,216字节，固定24稳定乘积及全部SHA/552命名/1.56亿坐标参考，再运行一次JVP。',
        'CPU/GPU实际舍入方向命名字节一致；原生28项+三个组合共31项沿用原数值门，6144真实乘积及Decimal100独立复核通过。',
        '完整173指标、42区域、2773过渡、3060原始表情坐标/6120界、1440下限和7组OR均保留。',
        f'原眼部raw_face/5/9下限余量为{eye["lower_slack"]:.12g}，本方向下限余量导数为{eye["lower_slack_plus_derivative"]:.12g}；这不是有限步安全结论。','',
        f'参考CPU{ref["CPU_seconds"]:.3f}秒、GPU父阶段{gpu["outer_elapsed_seconds"]:.3f}秒、响应CPU{r["CPU_seconds"]:.3f}秒。',
        f'总流程{co["total_seconds"]:.3f}/2100秒，独立验收于原时钟{owner_seconds:.3f}秒完成。',
        '原模型参数/缓冲区/RNG/模式/对象恢复，原工作进程及内外Job/物理句柄均已关闭。','',
        '响应矩阵173×22→173×23，旧22列逐位保持；参数图仍23张，未做新参数回传、求解、参数点或训练。',
        '原质量147/173未重测，论文正文未改。下一步仅CPU重建完整23方向约束模型，保留全部原始门限。','']
    with (p.OUT/'actual_result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('actual_execution_summary_20261018_v1.json',dict(status='PASS_E429_REAL_JVP31_AND23_DIRECTION_RESPONSES_ADMITTED',worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],reference_binding=p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding'],CPU_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],GPU_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],root_outcome_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],independent_admission_binding=independent,admitted23_registry_binding=registry,protection_binding=r['protection_binding'],certificate_binding=r['certificate_binding'],readable_result_binding=p.snapshot(p.NS+'/actual_result_summary_zh.md')['binding'],next_CPU_scope_binding=future,actual_new_JVPs=1,actual_field_calls_per_network=800,actual_parameter_VJPs=0,actual_adjoint_checks=31,current_response_matrix_shape=[173,23],original22_coefficient_bits_preserved=True,specific_old_certificate_invalidated=True,actual_new_certificate_entry=float(exact),selected23_primitive_column_span_increment=True,native173_rank_not_evaluated=True,expanded_feasibility_unknown=True,finite_quality_unknown=True,reference_CPU_seconds=ref['CPU_seconds'],GPU_parent_seconds=gpu['outer_elapsed_seconds'],CPU_response_seconds=r['CPU_seconds'],total_seconds=co['total_seconds'],receipt_owner_seconds=owner_seconds,full_reference_bytes=ref['fully_read_bytes'],raw_eye_lower_slack=eye['lower_slack'],raw_eye_lower_slack_plus_derivative=eye['lower_slack_plus_derivative'],original_resources_closed=True,original_source_state_RNG_and_objects_restored=True,new_parameter_points=0,new_solves=0,new_updates=0,original_quality='147/173',training_authorized=False,paper_files_edited=False))
    notice=(f'> **2026-10-18 {title}**：新鲜23图28.71GB/24稳定参考先于单真实JVP，31伴随/13原值/3历史/全部173及原子保护通过。'
        f'固定23项旧证书新列精确投影{float(exact):.10g}、原22列精确零，取得所选原子响应空间新信息；非可行/质量或原生173秩证明。'
        f'矩阵173×22→173×23、旧位保持，原眼下限导数{eye["lower_slack_plus_derivative"]:.6g}。'
        f'参考CPU{ref["CPU_seconds"]:.3f}秒/GPU父{gpu["outer_elapsed_seconds"]:.3f}秒/响应CPU{r["CPU_seconds"]:.3f}秒/总{co["total_seconds"]:.3f}/2100秒，原状态/Job/句柄恢复关闭。'
        f'无新VJP/点/求解/训练/正文修改，质量147/173；下一只CPU完整23方向模型。见[真实新列与独立验收]({summary["path"]})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');p.require(title not in body,'Unique E429 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E429真实第23方向JVP、31伴随/完整保护/精确证书独立核验，矩阵173×23、旧位保持；资源闭，无新点/求解/训练。\n\n'
        path.write_text(body[:pos]+addition+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');p.require('| E-429 |' not in body,'Unique E429 ledger');pos=body.index('| E-428 |')
    row=(f'| E-429 | 真实第23方向JVP | 23图先行参考/31伴随/完整保护/精确23证书 | '
         f'总{co["total_seconds"]:.3f}秒、资源闭，响应173×23、固定旧证书失效 | '
         f'[真实新列与独立验收](../{summary["path"]}) | 原子响应新信息；质量147/173 | 下一CPU完整23方向模型，无新GPU/点/求解/训练 |\n')
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ('update','check'):
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);p.require(res.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    p.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('actual_post_delivery_checks_v1.json',dict(status='PASS_E429_REAL_JVP23_MAINLINE_DELIVERED_NO_NEXT_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_manuscripts_unchanged=True,original_resources_closed=True,no_additional_GPU_point_solve_or_training=True))
    print(json.dumps(dict(status='PASS_E429_MAINLINE_DELIVERED',receipt=receipt,total_seconds=co['total_seconds'],certificate_entry=float(exact),raw_eye_lower_derivative=eye['lower_slack_plus_derivative'])),flush=True)

if __name__=='__main__':publish(*admit())
