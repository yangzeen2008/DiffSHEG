# coding: utf-8
"""Independent exact admission of the actual bounded23-variable CPU result."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D,localcontext
import collections,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import assess_e431_screen23_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c;SOURCE='assets/finalize_e431_screen23_v1.py'

def pack(x):return dict(numerator=str(x.numerator),denominator=str(x.denominator))
def unpack(x):return F(int(x['numerator']),int(x['denominator']))
def closed(clean):
    h=clean['popen_close'];c.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and h['physical_handle_closed'] and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job and physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    o=h['original_process'];return not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))

def certify(plan,review,get,model,subset,data):
    kept=subset['retained_side_indices'];b=review['certificate_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Actual durable certificate SHA');cert=p.read(b['path']);primary=p.load('LP_1_result_v1.json');dual=p.load('LP_2_result_v1.json')
    c.require(primary['status']==2 and dual['status']==0 and dual['objective']<0 and len(dual['x'])==9086 and cert['support']==[i for i,x in enumerate(dual['x']) if x>0] and cert['original_side_indices']==[kept[i] for i in cert['support']],'Exactly original positive returned dual support; no pruning/search')
    sides=cert['original_side_indices'];ys=[unpack(x) for x in cert['multipliers']];C=data['conjunctive_matrix'][1]
    c.require(1<=len(sides)==len(ys)<=24 and len(set(sides))==len(sides) and all(y>=0 for y in ys) and sum(ys)==1,'At most24 nonnegative normalized original multipliers')
    normal=[sum((y*F(C[side*23+j]) for side,y in zip(sides,ys)),F(0)) for j in range(23)]
    c.require(all(x==0 for x in normal) and cert['all23_weighted_normals_exactly_zero'],'All23 columns cancel exactly')
    native={r['metric']:r for r in model['native173_original_direct_guards']};targets={r['metric']:r for r in model['retained_two_local_targets']};rows=[];families=collections.Counter();rhs=restored=F(0);controls=[]
    with localcontext() as ctx:
        ctx.prec=240
        for side,y in zip(sides,ys):
            row=model['primitive_rows'][side//2];family=row['family'];line=row['lineage'];guard=native.get(line.get('native'));families[family]+=1
            if family=='amplitude_energy':lo=max(D(0),D(guard['exact_real_lower_amplitude']))**2;hi=D(guard['exact_real_upper_amplitude'])**2
            elif family=='MSE':lo=D(0);hi=D.from_float(min(guard['proposal_required_native_upper'],targets.get(guard['metric'],{}).get('local_prediction_upper',math.inf)))
            elif family=='transition_energy':lo=D(0);hi=D.from_float(line['effective_native_angle_cap'])**2
            else:
                c.require(family=='raw_face','Original physical families only');lo=D.from_float(line['effective_raw_lower']);hi=D.from_float(line['effective_raw_upper'])
            c.require(lo==D(row['lower_exact']) and hi==D(row['upper_exact']),'Original physical bounds independently reconstructed')
            value=hi-D.from_float(row['base']) if side%2==0 else D.from_float(row['base'])-lo
            c.require(value==D(model['conjunctive_rhs_exact'][side]),'Original RHS and side sign')
            if side%2 and family!='raw_face':c.require(family=='amplitude_energy' and lo>0,'No intrinsic zero-lower plane in certificate')
            rhs+=y*F(value);restored+=y*F(value)
            if guard is not None and side%2==0 and guard['metric'] in targets:
                t=targets[guard['metric']];c.require(t['actual_scientific_cap']==guard['original_native_cap'],'Original cap identity');delta=F(t['actual_scientific_cap'])-F(row['upper_exact']);c.require(delta>=0,'Read-only original-cap control does not tighten')
                restored+=y*delta;controls.append(dict(side=side,metric=guard['metric'],weighted_delta=pack(y*delta)))
            rows.append(dict(original_side_index=side,primitive_index=side//2,key=row['key'],family=family,side='upper' if side%2==0 else 'lower',base=row['base'],bound_exact=str(hi if side%2==0 else lo),RHS_exact=str(value),multiplier=pack(y),lineage=line,not_a_unique_cause_or_minimality_claim=True))
    c.require(rhs==unpack(cert['weighted_original_RHS_exact'])<0,'Exact negative original RHS')
    registry_binding=model['admitted23_registry_binding'];c.require(c.snapshot(registry_binding['path'])['binding']==registry_binding,'Actual23 registry SHA');registry=p.read(registry_binding['path']);c.require(len(registry['original_column_reports'])==23,'All23 actual reports')
    checked=0
    for j,entry in enumerate(registry['original_column_reports']):
        c.require(entry['index']==j and c.snapshot(entry['binding']['path'])['binding']==entry['binding'],'Original ordered physical report SHA')
        report=p.read(entry['binding']['path']);nr={x['metric']:x for x in report['native_rows']};tr={(x['frame_to'],x['joint_index']):x for x in report['peak_transitions']};face={(x['frame'],x['channel_index']):x for x in report['raw_face_coordinates']}
        for row in rows:
            family=row['family'];line=row['lineage']
            if family=='MSE':slope=nr[row['key']]['plus_unit_direction_derivative']
            elif family=='amplitude_energy':slope=report['amplitude_energy_primitives'][row['key']]['slope']
            elif family=='transition_energy':slope=tr[(line['frame_to'],line['joint_index'])]['energy_plus_derivative']
            else:slope=face[(line['frame'],line['channel_index'])]['raw_coordinate_plus_derivative']
            if row['side']=='lower':slope=-slope
            c.require(float(slope).hex()==C[row['original_side_index']*23+j].hex(),'Selected genuine report slope exactly matches serialized matrix');checked+=1
    c.require(checked==len(sides)*23,'All selected real report/column pairs checked')
    return dict(status='EXACT_23_COLUMN_SCREEN_CONFLICT_INDEPENDENTLY_VERIFIED',certificate_terms=len(sides),strictly_positive_multipliers=sum(y>0 for y in ys),all23_weighted_normals_exactly_zero=True,weighted_original_RHS_exact=pack(rhs),weighted_original_RHS_float=float(rhs),conflict_rows=rows,primitive_family_counts=dict(families),actual_report_slopes_rechecked=checked,original_bounds_and_RHS_reconstructed=True,fixed_weight_original_scientific_cap_control=dict(restored_rows=controls,weighted_RHS_exact=pack(restored),weighted_RHS_float=float(restored),still_strictly_negative=restored<0,actual_model_unchanged=True,new_LP_calls=0),raw_face_rows=[r for r in rows if r['family']=='raw_face'],certificate_not_claimed_minimal=True,no_nonlinear_infeasibility_or_quality_claim=True)

def returned_point(plan,review,model,subset,data):
    b=review['returned_screen_review_binding'];c.require(c.snapshot(b['path'])['binding']==b,'Actual exact-returned-point record SHA');saved=p.read(b['path']);primary=p.load('LP_1_result_v1.json');x=primary['x'];c.require(primary['status']==0 and len(x)==23 and saved['coefficients']==x,'Exactly one actual returned23 coefficient vector')
    xf=[F(v) for v in x];A=data['primitive_response'][1];base=data['primitive_base'][1];kept=set(subset['retained_side_indices']);violations=[];negative=[];pred=[];worst=F(0)
    for i,row in enumerate(model['primitive_rows']):
        change=sum((F(A[i*23+j])*xf[j] for j in range(23)),F(0));value=F(base[i])+change;pred.append(value)
        if row['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=row['key'],family=row['family'],prediction_exact=pack(value),prediction_float=float(value),lower_plane_removed=2*i+1 not in kept,physical_energy_restored=False))
        for side,amount in ((2*i,change),(2*i+1,-change)):
            if side in kept:
                err=amount-F(model['conjunctive_rhs_exact'][side])
                if err>0:worst=max(worst,err);violations.append(dict(original_side_index=side,key=row['key'],side='upper' if side%2==0 else 'lower',violation_exact=pack(err),violation_float=float(err)))
    groups=[]
    for g in model['existential_obligations']:
        bound=F(g['bound_exact']);values=[pred[i] for i in g['candidate_primitive_indices']];count=sum(v>=bound for v in values) if g['operator']=='some_cell_ge' else sum(v<=bound for v in values)
        groups.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(values),satisfying_count=count,passed=count>0,witness_selected=False))
    passed=not violations and all(g['passed'] for g in groups)
    classification='EXACT_RETURNED_RELAXED_SCREEN_POINT_PASSED' if passed else 'INCONCLUSIVE_RETURNED_SCREEN_POINT_FAILS_EXACT_CHECKS'
    c.require(saved['retained_side_violations']==violations and saved['negative_primitive_predictions']==negative and saved['OR_groups']==groups and saved['maximum_retained_violation_float']==float(worst) and saved['scientific_tolerance']==0 and saved['status']==review['classification']==classification,'Independent complete retained-side/OR/negative-energy exact review')
    return dict(status='RETURNED_COEFFICIENTS_INDEPENDENTLY_EXACT_REVIEWED',classification=classification,retained_sides_checked=9086,OR_groups_checked=7,OR_alternatives_checked=sum(g['candidate_count'] for g in groups),retained_side_violation_count=len(violations),OR_passed=all(g['passed'] for g in groups),negative_primitive_prediction_count=len(negative),no_finite_parameter_point_or_quality_claim=True)

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E431_CPU_SCREEN_AND_RESOURCES_CLOSED' and not out['errors'] and review['status']=='PASS_E431_BOUNDED_RELAXED_SCREEN_COMPLETED' and 1<=review['actual_LP_calls']<=2 and review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30,'Actual bounded screen and original resource cleanup')
    c.require(review['parameter_map_open_attempts']==[],'No parameter/model file open')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    get=lambda key:p.read(plan['inputs'][key]['binding']['path']);model=get('model');subset=get('subset');data=arrays(plan['inputs']['arrays']['binding']['path'])
    intrinsic={2*r['index']+1 for r in model['primitive_rows'] if r['family'] in ('MSE','amplitude_energy','transition_energy') and D(r['lower_exact'])==0};kept=subset['retained_side_indices']
    c.require(len(model['direction_order'])==23 and len(model['primitive_rows'])==5985 and len(model['conjunctive_rhs_exact'])==11970 and len(intrinsic)==2884 and kept==sorted(set(range(11970))-intrinsic) and len(kept)==9086 and data['conjunctive_matrix'][0]==(11970,23) and data['primitive_response'][0]==(5985,23),'Same actual23 full model and uniform9086 sides; no new exclusions')
    for key,other in [('native173_original_direct_guards','all_original_native173_guards'),('canonical42_original_direct_guards','all_original42_guards'),('original1440_floor_links','original1440_floor_links'),('existential_obligations','original7_existential_obligations'),('retained_two_local_targets','original_two_stronger_local_targets')]:c.require(model[key]==subset[other],'Original gates/floors/upper/OR/targets unchanged')
    c.require(len(model['original1440_floor_links'])==1440 and len(model['existential_obligations'])==7 and sum(len(x['candidate_primitive_indices']) for x in model['existential_obligations'])==13680,'All original floors and OR alternatives')
    primary=p.load('LP_1_result_v1.json');classification=review['classification']
    if classification=='EXACT_RETAINED_AFFINE_SCREEN_INFEASIBLE':
        c.require(review['actual_LP_calls']==2 and primary['status']==2,'One primary and optional dual only');detail=certify(plan,review,get,model,subset,data)
        c.require(review['OR_evaluation']=='NO_FEASIBLE_CONJUNCTIVE_SCREEN_POINT_TO_CHECK_OR_GROUPS','No false feasible-point OR claim')
    elif primary['status']==0:
        c.require(review['actual_LP_calls']==1,'Feasible candidate triggers no dual');detail=returned_point(plan,review,model,subset,data)
    else:
        c.require(classification in ('RETAINED_SCREEN_INFEASIBLE_UNCERTIFIED','INCONCLUSIVE_SCREEN_SOLVER_DID_NOT_DECIDE'),'Known bounded inconclusive classification')
        detail=dict(status='BOUNDED_SOLVER_OBSERVATION_WITHOUT_EXACT_PROOF',primary_status=primary['status'],classification=classification,no_infeasibility_or_quality_proof=True)
    exits=[closed(out['owned_cleanup']),closed(p.load('preflight_process_v1.json')['owned_cleanup'])]
    independent=p.save('independent_screen23_result_v1.json',dict(status='PASS_E431_ACTUAL23_SCREEN_INDEPENDENT_RESULT_ADMISSION',finalizer_binding=c.snapshot(SOURCE)['binding'],classification=classification,detail=detail,original_process_exits=exits,original_constraints_unchanged=True,full11970_sides_retained=True,parameter_file_opens=0,new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,verification_seconds=time.monotonic()-began))
    future=p.save('next_CPU_screen23_information_scope_v1.json',dict(status='PREPARED_CPU_ONLY_RESULT_INFORMATION_AUDIT_NO_SOLVE_OR_DERIVATIVE',model_binding=plan['inputs']['model']['binding'],arrays_binding=plan['inputs']['arrays']['binding'],subset_binding=plan['inputs']['subset']['binding'],admitted23_registry_binding=model['admitted23_registry_binding'],actual_result_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],independent_result_binding=independent,new_exact_certificate_binding=review['certificate_binding'],returned_screen_review_binding=review['returned_screen_review_binding'],previous23_certificate_binding=plan['inputs']['old_certificate']['binding'],acquired23_parameter_maps_plan_binding=c.snapshot('logs/e428_reference_first_direction23_preparation_20261018/CPU_reference_plan_v1.json')['binding'],scope='CPU-only audit this actual screen result. If exactly infeasible, trace every certificate side/physical provenance and existing23 acquired parameter information; distinguish exact weights and machine coefficients and assess information gaps. If a point was returned, audit exact retained/OR/negative-energy limitations. Do not remove/relax constraints or automatically acquire a new direction/gradient. No full parameter map reads,LP,Gram/correction solve,AD/GPU,finite point/radius/step/witness,update/training/holdout.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_LP_calls=0,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False))
    exact_conflict=classification=='EXACT_RETAINED_AFFINE_SCREEN_INFEASIBLE'
    title='E431真实23方向CPU线性筛查与独立复核完成'
    if exact_conflict:
        conclusion=f'同一9086侧筛查仍不可行：取得{detail["certificate_terms"]}项精确证书，23列加权系数全零、原加权右端{detail["weighted_original_RHS_float"]:.15g}<0。'
        evidence=f'独立回查23份真实报告的{detail["actual_report_slopes_rechecked"]}个所选斜率，逐位一致；原始物理界值和RHS用240位Decimal重建通过。证书类型为{detail["primitive_family_counts"]}。'
        control=detail['fixed_weight_original_scientific_cap_control'];limitation=f'固定权重的原科学上界只读对照RHS为{control["weighted_RHS_float"]:.15g}，是否仍负：{control["still_strictly_negative"]}；实际模型与LP未改变。'
    elif primary['status']==0:
        conclusion=f'求解器返回候选系数，独立精确检查结果为{classification}。'
        evidence=f'完整核对9086保留侧、7组OR/13680候选和全部非负量预测；违反保留侧{detail["retained_side_violation_count"]}项，OR通过：{detail["OR_passed"]}，负预测{detail["negative_primitive_prediction_count"]}项。'
        limitation='诊断筛查候选不是完整平方模型或真实网络的可行修正，不构造参数点。'
    else:conclusion='本次有界求解未取得可独立确认的精确可行或不可行结论。';evidence=f'记录分类：{classification}；没有自动重试、追加求解或裁剪支持。';limitation='浮点求解器观察不能替代精确证书。'
    lines=['# E431 23方向CPU线性筛查结果','',conclusion,'',evidence,'',limitation,'',
        '旧证书被新列打破与本轮筛查结果属于不同判断。全部11970侧、173指标/42区域、1440下限、上界和7组OR义务保留，未新增排除或放宽门限。',
        '原来统一分类的2884个非负平方量下侧切平面仅在同一诊断筛查中排除；完整模型和真实有限验收条件保持。该筛查不是完整平方模型或非线性系统无解/有解的证明。','',
        f'实际LP调用{review["actual_LP_calls"]}次，单次上限25秒，CPU{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，原进程/Job/物理句柄关闭。',
        '无参数大图读取、GPU、网络/参数求导、有限参数点、更新、训练或论文正文修改，质量147/173未重测。',
        '下一步仅CPU审查实际结果的物理来源与已有参数信息，决定最小下一步；不自动追加LP或梯度。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E431_ACTUAL23_SCREEN_RESULT_DELIVERED',classification=classification,CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_result_binding=independent,certificate_binding=review['certificate_binding'],returned_screen_review_binding=review['returned_screen_review_binding'],model_binding=plan['inputs']['model']['binding'],arrays_binding=plan['inputs']['arrays']['binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],next_CPU_scope_binding=future,coefficient_count=23,retained_sides=9086,full_original_sides=11970,actual_LP_calls=review['actual_LP_calls'],certificate_terms=detail.get('certificate_terms'),weighted_original_RHS_float=detail.get('weighted_original_RHS_float'),actual_report_slopes_rechecked=detail.get('actual_report_slopes_rechecked'),original_resources_closed=True,CPU_seconds=review['CPU_seconds'],parent_seconds=out['parent_seconds'],original_quality='147/173',new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False,nonlinear_feasibility_or_infeasibility_not_proved=True,no_automatic_followup_solve_or_derivative=True))
    notice=(f'> **2026-10-18 {title}**：同一9086侧/23变量，实际{review["actual_LP_calls"]} LP；{conclusion}{evidence}'
        f' 原11970侧/173及42门/1440下限/7 OR保留，非非线性可行性或质量结论。CPU{review["CPU_seconds"]:.3f}秒、资源闭，'
        f'无GPU/AD/点/训练/正文修改，质量147/173；下一只CPU来源与信息审查，不追加求解或梯度。见[筛查与独立复核]({summary["path"]})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E431 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E431真实23方向同一9086侧有界LP筛查及独立精确结果复核，原门不变、资源闭；无GPU/参数点/训练。\n\n'
        path.write_text(body[:pos]+addition+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-431 |' not in body,'Unique E431 ledger');pos=body.index('| E-430 |')
    row=(f'| E-431 | 同一9086侧/23方向线性筛查 | {review["actual_LP_calls"]} LP/独立精确结果/原界值保护 | '
         f'{classification}；CPU{review["CPU_seconds"]:.3f}秒、资源闭 | [筛查与独立复核](../{summary["path"]}) | '
         '仅局部线性筛查，非非线性结论；147/173 | 下一只CPU物理来源和已有信息审查，无自动LP/梯度 |\n')
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ('update','check'):
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(res.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E431_BOUNDED_SCREEN_MAINLINE_DELIVERED',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],original_sources_and_manuscripts_unchanged=True,no_third_LP_GPU_AD_point_or_training=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E431_SCREEN_DELIVERED',receipt=receipt,classification=classification,LP_calls=review['actual_LP_calls'],certificate_terms=detail.get('certificate_terms'),RHS=detail.get('weighted_original_RHS_float'))),flush=True)

if __name__=='__main__':main()
