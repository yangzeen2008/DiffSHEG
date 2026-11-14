# -*- coding: utf-8 -*-
"""Independently certify the observed21-direction screen conflict."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D,localcontext
import collections,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import assess_e410_screen21_r2_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c;SOURCE='assets/finalize_e410_screen21_v1.py'
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))
def unpack(v):return F(int(v['numerator']),int(v['denominator']))

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E410_CPU_SCREEN_AND_RESOURCES_CLOSED' and not out['errors'] and review['status']=='PASS_E410_BOUNDED_RELAXED_SCREEN_COMPLETED' and review['classification']=='EXACT_RETAINED_AFFINE_SCREEN_INFEASIBLE' and review['actual_LP_calls']==2,'Actual bounded21-variable screen and exact-certificate branch')
    c.require(review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30,'Original bounded CPU budget')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    c.require(c.snapshot(review['certificate_binding']['path'])['binding']==review['certificate_binding'],'Durable actual certificate binding')
    get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    model=get('model');subset=get('subset');cert=p.read(review['certificate_binding']['path']);oldcert=get('old_certificate');kept=subset['retained_side_indices']
    c.require(len(model['direction_order'])==21 and len(model['primitive_rows'])==5985 and len(model['conjunctive_rhs_exact'])==11970,'Complete original21 affine model')
    intrinsic={2*row['index']+1 for row in model['primitive_rows'] if row['family'] in ('MSE','amplitude_energy','transition_energy') and D(row['lower_exact'])==0}
    c.require(len(intrinsic)==2884 and len(kept)==9086 and kept==sorted(set(range(11970))-intrinsic),'Same uniform diagnostic screen, no extra exclusions')
    first=p.load('LP_1_result_v1.json');second=p.load('LP_2_result_v1.json')
    c.require(first['status']==2 and second['status']==0 and second['objective']<0 and len(second['x'])==9086,'One actual infeasible primary and its one optional dual')
    c.require(cert['support']==[i for i,value in enumerate(second['x']) if value>0] and cert['original_side_indices']==[kept[i] for i in cert['support']],'Actual returned strictly positive dual support, no pruning or search')
    sides=cert['original_side_indices'];weights=[unpack(value) for value in cert['multipliers']]
    c.require(len(sides)==len(weights)==22 and len(set(sides))==22 and all(y>0 for y in weights) and sum(weights)==1 and not intrinsic.intersection(sides),'Normalized positive22-row certificate using only retained original sides')
    a=arrays(plan['inputs']['arrays']['binding']['path']);C=a['conjunctive_matrix'][1]
    c.require(a['conjunctive_matrix'][0]==(11970,21) and a['primitive_response'][0]==(5985,21),'Raw serialized21-column array dimensions')
    zero=[sum((y*F(C[side*21+j]) for side,y in zip(sides,weights)),F(0)) for j in range(21)]
    c.require(all(value==0 for value in zero),'Independent exact cancellation in all21 coordinates, including new column')
    native={row['metric']:row for row in model['native173_original_direct_guards']};local={row['metric']:row for row in model['retained_two_local_targets']}
    rows=[];rhs=F(0);restored_rhs=F(0);families=collections.Counter();roles=collections.Counter();restored=[]
    with localcontext() as ctx:
        ctx.prec=240
        for side,y in zip(sides,weights):
            row=model['primitive_rows'][side//2];family=row['family'];lineage=row['lineage'];guard=native.get(lineage.get('native'));families[family]+=1
            if family=='amplitude_energy':lower=max(D(0),D(guard['exact_real_lower_amplitude']))**2;upper=D(guard['exact_real_upper_amplitude'])**2
            elif family=='MSE':lower=D(0);upper=D.from_float(min(guard['proposal_required_native_upper'],local.get(guard['metric'],{}).get('local_prediction_upper',math.inf)))
            else:c.require(family=='transition_energy' and side%2==0,'Observed remaining family is upper transition energy');lower=D(0);upper=D.from_float(lineage['effective_native_angle_cap'])**2
            c.require(lower==D(row['lower_exact']) and upper==D(row['upper_exact']),'Independently reconstruct original selected bounds')
            original_rhs=upper-D.from_float(row['base']) if side%2==0 else D.from_float(row['base'])-lower
            c.require(original_rhs==D(model['conjunctive_rhs_exact'][side]),'Selected original RHS and side signs')
            if side%2:c.require(family=='amplitude_energy' and lower>0,'All certificate lower sides are genuine positive amplitude gates')
            term_rhs=F(model['conjunctive_rhs_exact'][side]);rhs+=y*term_rhs;restored_rhs+=y*term_rhs
            if guard is not None and side%2==0 and guard['metric'] in local:
                target=local[guard['metric']];c.require(target['actual_scientific_cap']==guard['original_native_cap'],'Existing local target and original scientific cap')
                delta=F(target['actual_scientific_cap'])-F(row['upper_exact']);c.require(delta>=0,'Restoration control never tightens an original scientific cap')
                restored_rhs+=y*delta;restored.append(dict(original_side_index=side,metric=guard['metric'],retained_upper_exact=row['upper_exact'],original_scientific_cap=target['actual_scientific_cap'],weighted_RHS_change_exact=pack(y*delta)))
            role='failed_native_target' if guard is not None and not guard['currently_passed'] else ('passing_native_guard' if guard is not None else 'expanded_transition_upper_guard');roles[role]+=1
            rows.append(dict(original_side_index=side,primitive_index=side//2,key=row['key'],family=family,side='upper' if side%2==0 else 'lower',base=row['base'],bound_exact=str(upper if side%2==0 else lower),RHS_exact=str(original_rhs),multiplier=pack(y),role=role,lineage=lineage,native_metric=None if guard is None else guard['metric'],genuine_nonzero_amplitude_lower=side%2==1,contains_retained_stronger_local_target=guard is not None and guard['metric'] in local,not_a_minimality_claim=True))
    c.require(rhs==unpack(cert['weighted_original_RHS_exact'])<0 and cert['all21_weighted_normals_exactly_zero'],'Independent normalized exact negative RHS and full21 cancellation')
    c.require(dict(families)==dict(amplitude_energy=13,MSE=5,transition_energy=4) and len(restored)==1 and restored_rhs<0,'Observed22 families; same fixed certificate remains negative in original-cap control')
    c.require(restored[0]['original_side_index']==302,'Only the already retained right-finger seam-velocity no-worsening target is involved')
    registry_binding=model['admitted21_registry_binding'];c.require(c.snapshot(registry_binding['path'])['binding']==registry_binding,'Actual admitted21 registry binding')
    registry=p.read(registry_binding['path']);c.require(len(registry['original_column_reports'])==21,'All21 actual column report lineages')
    checked=0
    for j,entry in enumerate(registry['original_column_reports']):
        c.require(c.snapshot(entry['binding']['path'])['binding']==entry['binding'],'Original actual report SHA')
        report=p.read(entry['binding']['path']);nr={r['metric']:r for r in report['native_rows']};tr={(r['frame_to'],r['joint_index']):r for r in report['peak_transitions']}
        for row in rows:
            if row['family']=='MSE':slope=nr[row['key']]['plus_unit_direction_derivative']
            elif row['family']=='amplitude_energy':slope=report['amplitude_energy_primitives'][row['key']]['slope']
            else:lineage=row['lineage'];slope=tr[(lineage['frame_to'],lineage['joint_index'])]['energy_plus_derivative']
            if row['side']=='lower':slope=-slope
            c.require(float(slope).hex()==C[row['original_side_index']*21+j].hex(),'Every one of462 selected actual report slopes matches raw matrix bits');checked+=1
    c.require(checked==462,'All22 terms across21 actual directions')
    for modelkey,subsetkey in [('native173_original_direct_guards','all_original_native173_guards'),('canonical42_original_direct_guards','all_original42_guards'),('original1440_floor_links','original1440_floor_links'),('existential_obligations','original7_existential_obligations'),('retained_two_local_targets','original_two_stronger_local_targets')]:c.require(model[modelkey]==subset[subsetkey],'All original native/floor/upper/OR conditions retained')
    c.require(len(model['original1440_floor_links'])==1440 and len(model['existential_obligations'])==7 and sum(len(row['candidate_primitive_indices']) for row in model['existential_obligations'])==13680,'Original floor and OR coverage retained')
    c.require(review['OR_evaluation']=='NO_FEASIBLE_CONJUNCTIVE_SCREEN_POINT_TO_CHECK_OR_GROUPS','Do not claim OR evaluation at a nonexistent feasible point')
    clean=out['owned_cleanup'];handle=clean['popen_close'];process=handle['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and handle['physical_handle_closed'] and not clean['failure_facts'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original CPU process/Job/physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    c.require(not (ROOT/'logs/e410_retained_screen21_20261018/CPU_consumed_v1.json').exists() and not (ROOT/'logs/e410_retained_screen21_20261018/LP_1_started_v1.json').exists(),'Preparation field-label failure never started an LP; only the accepted2 runtime LPs occurred')
    overlap=sorted(set(sides)&set(oldcert['original_side_indices']))
    independent=p.save('independent_exact21_screen_conflict_v1.json',dict(status='PASS_E410_EXACT21_SCREEN_CONFLICT_INDEPENDENTLY_VERIFIED',finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit=exited,all21_weighted_normals_exactly_zero=True,strictly_positive_normalized_multipliers=22,weighted_original_RHS_exact=pack(rhs),weighted_original_RHS_float=float(rhs),conflict_rows=rows,primitive_family_counts=dict(families),native_roles=dict(roles),actual_original_report_slopes_rechecked=checked,original_bounds_and_RHS_reconstructed=True,original20_certificate_shared_original_sides=overlap,shared_side_count=len(overlap),no_intrinsic_zero_lower_side_used=True,genuine_nonzero_amplitude_lower_sides=[row['original_side_index'] for row in rows if row['genuine_nonzero_amplitude_lower']],fixed_weight_original_scientific_cap_control=dict(restored_rows=restored,weighted_RHS_exact=pack(restored_rhs),weighted_RHS_float=float(restored_rhs),still_strictly_negative=True,actual_model_and_caps_unchanged=True,no_LP_or_weight_selection=True),certificate_not_claimed_minimal=True,OR_point_checks_not_run_because_conjunction_infeasible=True,nonlinear_or_squared_model_infeasibility_not_proved=True,verification_seconds=time.monotonic()-began))
    # Reuse E398's established amplitude/energy limits; do not repeat it or
    # acquire another GPU derivative automatically after this two-call task.
    future=p.save('next_CPU_certificate22_information_scope_v1.json',dict(status='PREPARED_CPU_ONLY_NEW22_CERTIFICATE_INFORMATION_AUDIT_NO_DERIVATIVE_OR_SOLVE',original21_model_binding=plan['inputs']['model']['binding'],original21_arrays_binding=plan['inputs']['arrays']['binding'],admitted21_registry_binding=registry_binding,new_exact_certificate_binding=review['certificate_binding'],independent_conflict_binding=independent,previous20_exact_certificate_binding=plan['inputs']['old_certificate']['binding'],previous_parameter_information_manifest_binding=c.snapshot('logs/e370_all_jerk_preparation_20261018/fixed48_current20_and_recovered28_information_v1.json')['binding'],previous_E398_structural_result_binding=c.snapshot('logs/e398_amplitude_lower_structure_20261018_r2/execution_summary_20261018_v1.json')['binding'],old_composite_output_seed_binding=c.snapshot('logs/e400_composite_output_cotangent_20261018/one_composite_output_cotangent_v1.npz')['binding'],
        scope='Read-only map all22 new certificate primitive sides to original physical/native/parameter-information lineage and compare with the old certificate. Audit recoverability using the existing20 raw parameter maps,28 native recoveries,and the one acquired composite map,without full map reads. Build a new exact22-term mathematical packet,retaining both exact certificate multipliers and Float64 scalar-rounding residuals in all21 observed columns. Identify whether a further single combined parameter VJP would add unmeasured information; at most prepare its protocol,not execute it. Reuse E398 limits; do not remove genuine lower gates or choose a different representation to force feasibility. No LP,network/GPU/output or parameter AD,new direction/point,radius/step/witness selection,update or training.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_LP_calls=0,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False))
    title='E410完整21方向CPU筛查仍不可行，新22项精确证书通过独立复核'
    lines=['# E410 21方向CPU筛查结果','',
        '同一9086侧线性筛查扩展到21方向后仍不可行。正式运行共两次LP：一次零目标可行性求解，随后一次允许的证书求解。得到22条约束的一组精确证书；权重全正、和为1，21列加权系数严格为0，原右端严格为负。未额外搜索、裁剪支持或追加求解。','',
        f'独立读取原矩阵并回查21份真实方向报告，462个斜率逐位一致。精确加权右端为{float(rhs):.12g}。新证书含13条幅度能量界、5条MSE界、4条过渡能量上界，分别涉及14个原通过指标保护、4个原失败目标及4个扩展转移保护；其中6条幅度下界均是真实正下界，没有使用已排除的非负零下界切平面。证书与旧20方向证书共享13条原侧，不证明这22条是最小冲突。','',
        f'证书涉及此前更严的“右手指接缝速度不恶化”局部目标。固定同一组权重，只在只读代数对照中恢复其原科学上界后，加权右端仍为{float(restored_rhs):.12g}<0，因此额外局部目标并非该证书成立的必要来源。实际模型、门限、系数和LP结果均未修改，未因此启动新求解。','',
        '完整11970侧模型、原173/42科学门、1440下限及7组OR的13680候选均保留。由于合取筛查没有可行点，本轮未对某个候选执行OR点验证。结论仅限当前21方向及指定局部线性筛查，不证明真实平方模型或非线性网络无解；质量仍147/173。','',
        f'CPU工作进程{review["CPU_seconds"]:.3f}秒，父流程{out["parent_seconds"]:.3f}秒，观察最高RSS{review["CPU_peak_RSS_bytes"]}字节；进程/Job/物理句柄均关闭。准备阶段预检发现一个仍沿用20维的结果字段名，已在新版本修正；该失败预检未启动任何LP。正式运行仅两次LP，无GPU、网络、AD、新参数点、更新或训练。','',
        '下一步仅CPU核查新22项证书的信息覆盖，复用既有幅度表达结论，不重复改门限试验，也不自动增加GPU回传。先确认已有21张参数图/28原生恢复是否足以解释这组新组合，再决定是否值得准备下一次组合回传协议。','',
        '|原侧索引|原子量|侧|角色|','|---|---|---|---|']
    lines.extend(f'|{row["original_side_index"]}|{row["key"]}|{row["side"]}|{row["role"]}|' for row in rows)
    lines+=['','暂不需要开启GPU服务器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E410_EXACT21_DIRECTION_SCREEN_CONFLICT_ADMITTED',classification=review['classification'],CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],exact_certificate_binding=review['certificate_binding'],independent_conflict_binding=independent,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],actual_LP_calls=2,exact_certificate_terms=22,exact_cancelled_columns=21,weighted_original_RHS_float=float(rhs),fixed_weight_original_scientific_cap_RHS_float=float(restored_rhs),primitive_family_counts=dict(families),native_roles=dict(roles),CPU_seconds=review['CPU_seconds'],parent_seconds=out['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],original_resources_closed=True,original_quality='147/173',new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False,nonlinear_feasibility_status='UNKNOWN',new_OR_candidate_checks=0,original_all7_OR_and13680_candidates_retained=True,no_third_LP_or_new_derivative_started=True,next_CPU_scope_binding=future))
    notice=f'> **2026-10-18 {title}**：同一9086侧/21自由系数筛查两次LP后，22正权重归一、21列精确抵消、右端{float(rhs):.8g}<0；462真实报告斜率逐位复核。证书13幅度/5 MSE/4转移，含6真实幅度下界；恢复更严局部目标至原科学上界的固定权重代数对照仍负，不改实际门限。原11970侧/173及42门/1440下限/7 OR全部候选保留，无可行合取点故未做OR点检查；不证明非线性无解。CPU{review["CPU_seconds"]:.3f}秒、资源闭，无GPU/AD/点/更新/训练/正文修改，质量147/173。下一仅CPU新22项证书信息覆盖核查，不自动新LP或回传。见[新精确证书与边界](logs/e410_retained_screen21_20261018_r2/execution_summary_20261018_v1.json)。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E410 delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1;local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local_notice+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E410真实21方向9086侧CPU筛查与新22项精确证书独立复核，21列抵消/负右端及462真实斜率通过，资源关闭；不据此声称非线性无解。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-410 |' not in body,'Unique E410 ledger');position=body.index('| E-409 |');row=f'| E-410 | 同一9086侧筛查扩至21方向 | 2 LP/22项精确新证书/21列全抵消/462真实斜率 | 筛查仍不可行；右端{float(rhs):.8g}，原科学上界对照仍负；CPU{review["CPU_seconds"]:.3f}秒、资源闭 | [精确新冲突与边界](../{summary["path"]}) | 仅局部21方向线性筛查，无非线性无解或质量提升结论；质量147/173 | 下一纯CPU新22证书信息核查，不追加LP/GPU/点/训练 |\n';path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E410_TWO_LP_EXACT_CONFLICT_DELIVERED_NO_FOLLOWUP',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,no_third_LP_or_GPU_AD_point_training_started=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E410_EXACT21_SCREEN_INFEASIBLE_NOT_NONLINEAR',receipt=receipt,LP_calls=2,CPU_seconds=review['CPU_seconds'],certificate_terms=22,weighted_rhs=float(rhs),original_cap_control_rhs=float(restored_rhs))),flush=True)

if __name__=='__main__':main()
