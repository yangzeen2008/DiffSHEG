# -*- coding: utf-8 -*-
"""Independently check expanded coefficient bytes and retained original model."""
from pathlib import Path
from fractions import Fraction as F
import collections,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import consolidate_e409_affine21_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c;SOURCE='assets/finalize_e409_affine21_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E409_CONSOLIDATION_AND_RESOURCES_CLOSED' and not out['errors'] and review['status']=='COMPLETE_E409_AFFINE21_CONSOLIDATION_NO_SOLVE','Completed CPU-only consolidation')
    c.require(review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30,'Original CPU90/parent110/2GiB budget')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('model_binding','arrays_binding','certificate_replay_binding','subset_binding','next_CPU_scope_binding'):c.require(c.snapshot(review[key]['path'])['binding']==review[key],'Actual generated artifact SHA')
    get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    model=p.read(review['model_binding']['path']);old_model=get('old_model');registry=get('registry');report=get('new_report');certificate=get('old_certificate');replay=p.read(review['certificate_replay_binding']['path']);old_projection=get('new_projection');contract=get('contract')
    data=arrays(review['arrays_binding']['path']);old=arrays(plan['inputs']['old_arrays']['binding']['path'])
    shapes={key:list(value[0]) for key,value in data.items()}
    c.require(shapes==dict(native_plus=[173,21],native_minus=[173,21],primitive_base=[5985],primitive_response=[5985,21],conjunctive_matrix=[11970,21],conjunctive_rhs=[11970],original20_unit_parameter_Gram=[20,20]),'Complete real serialized21 dimensions; no invented21 Gram')
    c.require(model['direction_order'][:20]==old_model['direction_order'] and len(model['direction_order'])==21,'Original20 order retained with one admitted actual direction')
    for key,value in old_model.items():
        if key not in ('status','direction_order'):c.require(model[key]==value,'Unchanged entire original model component: '+key)
    for key in ('primitive_base','conjunctive_rhs'):c.require(data[key][1].tobytes()==old[key][1].tobytes(),'Original base/RHS serialized bytes unchanged')
    c.require(data['original20_unit_parameter_Gram'][1].tobytes()==old['unit_parameter_Gram'][1].tobytes(),'Old20 Gram retained only as reference')
    for key in ('native_plus','native_minus','primitive_response','conjunctive_matrix'):
        count=data[key][0][0];new=data[key][1];original=old[key][1]
        for i in range(count):c.require(new[i*21:i*21+20].tobytes()==original[i*20:(i+1)*20].tobytes(),'Every original20 coefficient bit preserved, including signed zero')
    native={row['metric']:row for row in report['native_rows']};transitions={(row['frame_to'],row['joint_index']):row for row in report['peak_transitions']};face={(row['frame'],row['channel_index']):row for row in report['raw_face_coordinates']}
    A=data['primitive_response'][1];C=data['conjunctive_matrix'][1];families=collections.Counter()
    for row in model['primitive_rows']:
        i=row['index'];family=row['family'];key=row['key'];lineage=row['lineage'];families[family]+=1
        if family=='MSE':value=native[key]['original_native_value'];slope=native[key]['plus_unit_direction_derivative']
        elif family=='amplitude_energy':value=report['amplitude_energy_primitives'][key]['value'];slope=report['amplitude_energy_primitives'][key]['slope']
        elif family=='transition_energy':item=transitions[(lineage['frame_to'],lineage['joint_index'])];value=item['energy'];slope=item['energy_plus_derivative']
        else:c.require(family=='raw_face','Declared family');item=face[(lineage['frame'],lineage['channel_index'])];value=item['value'];slope=item['raw_coordinate_plus_derivative']
        c.require(value==row['base']==data['primitive_base'][1][i] and A[i*21+20].hex()==float(slope).hex(),'Independently select each actual new primitive response')
        for j in range(21):c.require(C[(2*i)*21+j].hex()==A[i*21+j].hex() and C[(2*i+1)*21+j].hex()==(-A[i*21+j]).hex(),'Every upper+response/lower-response coefficient bit and side sign')
    c.require(dict(families)==dict(MSE=96,amplitude_energy=56,transition_energy=2773,raw_face=3060),'Original primitive families complete')
    for i,metric in enumerate(registry['metric_order']):
        for label in ('plus','minus'):
            for j in range(21):c.require(data['native_'+label][1][i*21+j].hex()==float(registry[label+'_response_rows'][i][j]).hex(),'All serialized native21 matrix coefficients exactly equal admitted registry')
        c.require(data['native_plus'][1][i*21+20].hex()==float(native[metric]['plus_unit_direction_derivative']).hex() and data['native_minus'][1][i*21+20].hex()==float(native[metric]['minus_unit_direction_derivative']).hex(),'New native signed responses match actual report')
    c.require(model['native173_original_direct_guards']==contract['native_guard_rows'] and model['canonical42_original_direct_guards']==contract['canonical42_direct_native_predicates'],'All original173 and42 direct gates retained')
    face_index={(row['lineage']['frame'],row['lineage']['channel_index']):row['index'] for row in model['primitive_rows'] if row['family']=='raw_face'}
    for row,guard in zip(model['original1440_floor_links'],contract['original1440_other_face_floor_records']):c.require(row['original_floor']==guard and row['primitive_index']==face_index[(guard['frame'],guard['channel_index'])],'All1440 original floor links retained')
    for row,guard in zip(model['existential_obligations'],contract['existential_range_obligations']):c.require(row['operator']==guard['operator'] and row['metric']==guard['metric'] and row['candidate_primitive_indices']==[face_index[(frame,ch)] for frame in range(60) for ch in guard['indices']] and not row['future_witness_selected'],'All original OR alternatives, no witness selected')
    c.require(len(model['original1440_floor_links'])==1440 and len(model['existential_obligations'])==7 and sum(len(row['candidate_primitive_indices']) for row in model['existential_obligations'])==13680,'Original floor and OR counts')
    # Direct exact-multiplier replay on the raw serialized side matrix.
    unpack=lambda value:F(int(value['numerator']),int(value['denominator']))
    exact=[F(0) for _ in range(21)];rhs=F(0)
    c.require(len(certificate['multipliers'])==len(certificate['original_side_indices'])==21,'Same frozen original certificate support')
    for y_raw,side in zip(certificate['multipliers'],certificate['original_side_indices']):
        y=unpack(y_raw);c.require(y>=0 and 0<=side<11970,'Nonnegative original multiplier and side index')
        for j in range(21):exact[j]+=y*F(C[side*21+j])
        rhs+=y*F(model['conjunctive_rhs_exact'][side])
    c.require(all(value==0 for value in exact[:20]) and [unpack(row) for row in replay['exact_projected_columns']]==exact and exact[20]==unpack(old_projection['exact_certificate_new_entry'])!=0 and rhs==unpack(certificate['weighted_original_RHS_exact'])==unpack(replay['weighted_original_RHS'])<0,'Old20 exact annihilation and new nonzero entry independently reproduced from serialized side coefficients')
    subset=p.read(review['subset_binding']['path']);original_subset=get('old_subset')
    c.require(subset['retained_side_indices']==original_subset['retained_side_indices'] and subset['removed_intrinsic_tangent_plane_sides']==original_subset['removed_intrinsic_tangent_plane_sides'],'No new screen exclusions; complete model still has all11970 sides')
    c.require(len(subset['retained_side_indices'])==9086 and len(subset['removed_intrinsic_tangent_plane_sides'])==2884,'Existing uniform screen classification')
    clean=out['owned_cleanup'];handle=clean['popen_close'];process=handle['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and handle['physical_handle_closed'] and not clean['failure_facts'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original CPU process/Job/physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    independent=p.save('independent_serialized21_review_v1.json',dict(status='PASS_E409_INDEPENDENT_SERIALIZED21_AND_ORIGINAL_MODEL_PRESERVATION',finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit=exited,serialized_shapes=shapes,primitive_family_counts=dict(families),old20_native_primitive_and_side_coefficient_bits_preserved=True,all21_side_signs_verified=True,original_bounds_RHS_and_guards_unchanged=True,original1440_floors_retained=True,OR_groups=7,OR_alternatives=13680,old20_exact_certificate_cancellation=True,new_actual_certificate_entry=float(exact[20]),same9086_screen_side_indices_no_new_exclusion=True,full_model_11970_sides_retained=True,new_solves=0,new_AD_calls=0,new_GPU_calls=0,verification_seconds=time.monotonic()-began))
    title='E409完整21方向约束模型整合与独立序列化复核完成'
    text=f'''# E409 完整21方向约束模型

已整合并独立检查：173×21正反原生响应、5985×21原子响应、11970×21上下界系数。96项MSE、56项幅度能量、2773项转移能量、3060个面部坐标全部覆盖。

旧20列的原生、原子及上下界系数逐位保留，包括带符号的零；原始基值、全部上下界、RHS字符串和173/42直接守卫未变。1440个下限链接和7组OR的全部13680个候选均保留，没有选择见证、步长、半径或修正方向。未虚构21方向Gram，旧20方向Gram只作原数据引用。

在写出的真实21列上下界矩阵上独立复算旧精确证书：旧20列仍严格抵消为零，新列加权响应为{float(exact[20]):.14g}，与上一轮完整保护报告一致。原特定证书不再覆盖扩展系统；这不是新的可行性证明。

CPU计算{review['CPU_seconds']:.3f}秒、父流程{out['parent_seconds']:.3f}秒，观察最高RSS {review['CPU_peak_RSS_bytes']}字节，进程/Job/物理句柄已关闭。未调用GPU、网络、AD或求解器，没有新参数点、更新或训练，质量仍147/173。

下一步准备评估与E397相同的9086侧诊断筛查，变量从20扩展到21，最多90秒CPU、两次LP各25秒。不新增剔除：完整模型始终保留11970侧，原先2884项固有非负下界的切平面只在既有筛查中排除。筛查通过不等于完整平方模型或真实非线性系统可行；必须精确复核返回系数的残差、全部OR候选，并报告负能量线性预测。浮点不可行必须有精确证书才能认证。

本轮没有启动该求解。下一执行器必须把旧脚本中写死的20维检查改为21维，证书支持上限改为22，并用真实矩阵行先检查。暂不需要GPU服务器。
'''
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E409_COMPLETE_AFFINE21_MODEL_DELIVERED_NO_SOLVE',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=independent,model_binding=review['model_binding'],arrays_binding=review['arrays_binding'],certificate_replay_binding=review['certificate_replay_binding'],subset_binding=review['subset_binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_seconds=review['CPU_seconds'],parent_seconds=out['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],original_resources_closed=True,native_shape=[173,21],primitive_shape=[5985,21],conjunctive_shape=[11970,21],old20_coefficient_bits_preserved=True,original_guards_bounds_RHS_floors_and_ORs_retained=True,original_quality='147/173',old_specific_certificate_new_entry=float(exact[20]),feasibility_status='NOT_ASSESSED',new_solves=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=review['next_CPU_scope_binding']))
    notice=f'> **2026-10-18 {title}**：173×21原生/5985×21原子/11970×21上下界系数完整，旧20系数逐位保留，原界值/RHS/173及42守卫/1440下限/7 OR全部13680候选未变。序列化实际矩阵精确重放旧证书，旧20列仍零、新列{float(exact[20]):.12g}，与E408一致；不据此声称可行。CPU{review["CPU_seconds"]:.3f}秒、资源闭。无GPU/网络/AD/求解/点/更新/训练/正文修改，质量147/173。下一拟CPU90秒评估同一9086侧诊断筛查的21变量版本，最多两次25秒LP；完整11970侧保留，未启动求解。见[完整模型与独立复核]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E409 delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E409完整21方向仿射模型及序列化独立复核，逐位保留旧20列及全部原约束；矩阵重放旧证书一致，未求解或生成点。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-409 |' not in body,'Unique E409 ledger');position=body.index('| E-408 |');row=f'| E-409 | 完整21方向仿射模型整合 | 173×21/5985×21/11970×21，原20系数逐位及全部约束保留 | CPU{review["CPU_seconds"]:.3f}秒、资源闭；真实序列化矩阵精确旧证书新列{float(exact[20]):.8g} | [模型与独立序列化复核](../{summary["path"]}) | 可行性未评估、质量147/173，无新点/求解/训练 | 下一同一9086侧筛查扩为21变量，CPU90秒/最多2 LP，当前未求解 |\n';path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E409_COMPLETE21_MODEL_DELIVERED_NO_SOLVER_OR_POINT',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],original_sources_and_protected_manuscripts_unchanged=True,no_following_solver_GPU_point_or_training_started=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E409_COMPLETE21_MODEL_NO_SOLVE',receipt=receipt,CPU_seconds=review['CPU_seconds'],shape=[11970,21],certificate_new_entry=float(exact[20]))),flush=True)

if __name__=='__main__':main()
