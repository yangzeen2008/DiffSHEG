# -*- coding: utf-8 -*-
"""Read serialized output22 seed and all21 real captures without a framework."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import build_e412_output22_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c;SOURCE='assets/finalize_e412_output22_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E412_CPU_OUTPUT_COTANGENT_CONSTRUCTED_AND_ADMITTED' and out['status']=='PASS_E412_CPU_OUTPUT_AND_RESOURCES_CLOSED' and not out['errors'],'Completed one actual22-term output gradient/21 real pairings')
    c.require(review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30,'Original CPU90/parent110/2GiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('complete_review_binding','output_cotangent_binding'):c.require(c.snapshot(review[key]['path'])['binding']==review[key],'Actual complete output-seed artifact SHA')
    get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    packet=get('packet');model=get('model');terms=packet['primitive_terms'];a=arrays(review['output_cotangent_binding']['path']);q=a['cotangent'][1];aq=a['independent_cotangent'][1];pq=a['independent_primitive_cotangents'][1];weights=a['actual_scalar_coefficients'][1];n=len(q)
    c.require(all(row[2]=='<f8' for row in a.values()) and n==11520 and len(terms)==22 and a['cotangent'][0]==a['independent_cotangent'][0]==a['original_anchor_committed'][0]==(1,60,192) and a['independent_primitive_cotangents'][0]==(22,1,60,192),'All22 genuine primitive covectors and full11520 composite coordinates')
    for key in ('primitive_values','independent_primitive_values','actual_scalar_coefficients'):c.require(a[key][0]==(22,),'All22 scalar vector dimensions')
    errors=[];recomposition=0.;values=[]
    for k,(x,y) in enumerate(zip(q,aq)):
        error=abs(x-y);limit=plan['normal_coordinate_abs']+plan['normal_coordinate_rel']*abs(y);c.require(error<=limit,'Every serialized composite coordinate independently agrees')
        rebuilt=math.fsum(weights[i]*pq[i*n+k] for i in range(22));c.require(abs(rebuilt-y)<=limit,'Analytic composite equals all22 fixed primitive covectors')
        errors.append(error);recomposition=max(recomposition,abs(rebuilt-y))
    for i,term in enumerate(terms):
        row=model['primitive_rows'][term['primitive_index']];c.require(weights[i].hex()==float(term['actual_signed_Float64_scalar_coefficient']).hex() and row['key']==term['key'] and row['family']==term['family'],'Actual22 fixed weights and original primitive identity')
        expected=row['base'];limit=plan['value_abs']+plan['value_rel']*abs(expected);error=max(abs(a[key][1][i]-expected) for key in ('primitive_values','independent_primitive_values'));c.require(error<=limit,'Original scalar reproduced by Torch and independent physical expression')
        values.append(dict(term_index=i,key=term['key'],original_value=expected,max_abs_error=error,numeric_limit=limit))
    native={row['metric']:row for row in get('contract')['native_guard_rows']}
    velocity=[i for i,term in enumerate(terms) if term['family']=='MSE' and native[term['key']]['component']=='gesture_velocity'];c.require(len(velocity)==1,'New required real velocity MSE is explicitly covered, not skipped')
    gamma=n*sys.float_info.epsilon/(1-n*sys.float_info.epsilon);pairs=[];primitive_pairs=[];primal_count=0;first=None
    for j in range(21):
        saved=arrays(plan['inputs']['capture%02d'%j]['binding']['path']);v=saved['tangent_committed'][1]
        c.require(saved['tangent_committed'][0]==(1,60,192) and saved['tangent_committed'][2]=='<f8' and len(v)==n,'Complete actual21st and original20 Double JVPs')
        primals={key:row for key,row in saved.items() if key.startswith('primal_')}
        if first is None:first=primals
        c.require(len(primals)==13 and set(primals)==set(first),'All original13 primal arrays present')
        for key,(shape,data,dtype) in primals.items():c.require(shape==first[key][0] and dtype==first[key][2] and data.tobytes()==first[key][1].tobytes(),'All273 original arrays bit-identical, preserving Float32 prefix/bool mask types');primal_count+=1
        c.require(saved['primal_committed'][1].tobytes()==a['original_anchor_committed'][1].tobytes(),'New seed evaluated at the exact same actual anchor')
        observed=math.fsum(x*y for x,y in zip(q,v));analytic=math.fsum(x*y for x,y in zip(aq,v));expected=sum((F(weights[i])*F(term['original21_primitive_response'][j]) for i,term in enumerate(terms)),F(0))
        c.require(expected==p.unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]),'Every actual Float64 coefficient expectation retained as an exact rational')
        inherited=math.fsum(abs(weights[i])*(plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(term['original21_primitive_response'][j])) for i,term in enumerate(terms));accumulation=gamma*math.fsum(abs(x*y) for x,y in zip(q,v));limit=inherited+accumulation;error=max(abs(observed-float(expected)),abs(analytic-float(expected)))
        c.require(error<=limit,'Independent serialized composite pairing at inherited original numeric rule')
        pairs.append(dict(direction_index=j,actual_admitted_q_dot_saved_JVP=observed,analytic_pairing=analytic,expected_exact=packet['actual_rounded_coefficient_projected_expectation_exact'][j],expected_float=float(expected),maximum_abs_error=error,numeric_limit=limit))
        for i,term in enumerate(terms):
            got=math.fsum(pq[i*n+k]*v[k] for k in range(n));want=term['original21_primitive_response'][j];tol=plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(want);c.require(abs(got-want)<=tol,'All462 independent serialized primitive pairings')
            primitive_pairs.append(dict(direction_index=j,term_index=i,absolute_error=abs(got-want),numeric_limit=tol))
    c.require(primal_count==273 and len(primitive_pairs)==462 and len(pairs)==21,'All required original arrays,primitives and actual direction pairings checked')
    source_tree=ast.parse((ROOT/p.SOURCE).read_bytes());grad_calls=[node for node in ast.walk(source_tree) if isinstance(node,ast.Call) and ast.unparse(node.func)=='torch.autograd.grad']
    c.require(len(grad_calls)==review['CPU_autograd_calls']==1 and review['actual_existing_JVP_pairs_checked']==21 and review['independent_primitive_direction_checks']==462 and review['original_primitive_value_checks']==22,'One consumed output-AD evaluation; all dimensions adapted')
    preflight=p.load('CPU_preflight_v1.json');c.require(preflight['output_autograd_calls']==0 and preflight['analytic_pairs_checked']==462,'Actual new velocity and dimensions preflight used no additional output AD')
    c.require(all(review[key]==0 for key in ('actual_LP_calls','new_network_VJPs','new_GPU_calls','new_parameter_directions','new_parameter_points','new_updates')),'No parameter,network,GPU,solver or training acquisition')
    norm=math.fsum(value*value for value in q);c.require(norm>0,'Actual new output seed nonzero; parameter aggregate remains unknown')
    old_seed=arrays(plan['inputs']['old_seed']['binding']['path']);old_q=old_seed['cotangent'][1]
    c.require(old_seed['cotangent'][0]==(1,60,192) and old_seed['original_anchor_committed'][1].tobytes()==a['original_anchor_committed'][1].tobytes(),'Old output seed compared only at same actual anchor')
    old_norm=math.fsum(value*value for value in old_q);dot=math.fsum(x*y for x,y in zip(q,old_q));scale=dot/old_norm;cosine=dot/math.sqrt(norm*old_norm);residual_norm=math.fsum((x-scale*y)**2 for x,y in zip(q,old_q))
    relation=dict(new_output_squared_norm=norm,old_output_squared_norm=old_norm,output_inner_product=dot,output_cosine=cosine,diagnostic_old_output_scalar_projection=scale,diagnostic_remaining_output_squared_norm=residual_norm,no_projected_seed_or_new_objective_exported=True,not_parameter_Gram_or_novelty_evidence=True)
    clean=out['owned_cleanup'];handle=clean['popen_close'];process=handle['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and handle['physical_handle_closed'] and not clean['failure_facts'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original CPU process/Job/physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    independent=p.save('independent_serialized_output22_and21_pairings_v1.json',dict(status='PASS_E412_OUTPUT22_SEED_AND21_REAL_PAIRINGS_INDEPENDENTLY_ADMITTED',finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit=exited,full_output_coordinates=11520,maximum_coordinate_abs_error=max(errors),maximum_recomposition_abs_error=recomposition,all22_values=values,all462_primitive_pairs=primitive_pairs,all21_real_JVP_pairs=pairs,all273_original_primals_bit_identical=True,velocity_MSE_primitive_indices=velocity,old_output_seed_relation=relation,output_cotangent_squared_norm=norm,no_framework_imported=True,no_new_AD_or_network_call=True,verification_seconds=time.monotonic()-began))
    # Only CPU preparation is the next action. Future parameter-side near-zero
    # pairings must use stable products; old fast BLAS expectations are unsafe.
    future=p.save('next_CPU_network_VJP22_executor_scope_v1.json',dict(status='PREPARED_CPU_ONLY_FULL_NETWORK22_COMPOSITE_VJP_EXECUTOR_AND_COST_REVIEW',output_cotangent_binding=review['output_cotangent_binding'],independent_output_review_binding=independent,composite_math_packet_binding=plan['inputs']['packet']['binding'],original_reference_protocol_binding=plan['inputs']['original_protocol']['binding'],admitted21_registry_binding=plan['inputs']['registry']['binding'],all21_capture_bindings=[plan['inputs']['capture%02d'%j]['binding'] for j in range(21)],actual_primary_adjoint_targets=[dict(direction_index=row['direction_index'],actual_admitted_q_dot_saved_JVP=row['actual_admitted_q_dot_saved_JVP']) for row in pairs],secondary_original_machine_expectations=[row['expected_exact'] for row in pairs],
        scope='CPU-only prepare an executable for one full conditional/generated-history network VJP of the admitted22-term fixed output seed. Reuse actual E401/E402 network/reference/restoration/owned-stop paths and explicitly adapt all21 directions. Do not construct/run a model,call parameter VJP/GPU,read full large maps,generate a direction/point,solve,update or train in this preparation. Freeze and test real-input source dependencies,all21 materialization/normalization rules and cost/stop protocol. Any prospective parameter adjoints must use the validated stable E406/E407 product-and-sum expansions on actual rounded directions,not archived BLAS near-zero references; test the complete helper dependency path on real input coordinates before consuming execution.',future_network_operation='One fixed-output linear seed q dot Y at exact E346 full reference; q held fixed. It is not a claim that this linear seed equals the nonlinear22-term scalar away from the anchor.',future_export=dict(raw_parameter_covectors=1,named_tensors=552,coordinates=156042224,raw_Float64_bytes=1248337792,separate22_maps_not_required=True),future_required_primal_checks='Original13 arrays and3 live generated prefixes,parameter/buffer/RNG/mode identity and restoration,original same-anchor conditioning.',future_cost_requirements='Use observed E402 VJP timing and E407 stable20-product851.437sec as evidence,not guarantees. Budget for one new map plus21 existing maps,full SHA/named-coordinate coverage,stable actual21 pairings and closure;22 file streams are about27.46GB. Publish a concrete total GPU+CPU+cleanup deadline before requesting an additional GPU run. No automatic retry/follow-on.',parameter_gradient_norm_and_out_of_span_component_unknown=True,nonzero_output_seed_does_not_prove_parameter_VJP_nonzero=True,maximum_CPU_preparation_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,full_parameter_map_reads=0,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False,GPU_budget_not_authorized=True))
    title='E412新22项组合输出种子与21真实JVP配对复核完成'
    lines=['# E412 新22项组合的CPU输出种子','',
        '已在原保存E346输出上完成一次CPU输出求导，生成固定22项组合的输出余切向量。补齐的新项为右手指接缝速度MSE，使用原body-angular速度定义与独立SO(3)转置导数，没有代理回调或替代指标。准备阶段先用真实22原值及462解析方向配对校验，不额外求导。','',
        f'全部11520坐标、22项原标量、462项原子方向导数、21项已有真实JVP组合配对通过。21份捕获的273个原始数组逐位一致，Float32空前缀与bool掩码保持原类型；最终直接读取保存文件以标准库独立复算通过。最大坐标差{max(errors):.12g}，组合配对最大差{max(row["maximum_abs_error"] for row in pairs):.12g}，原数值规则未改。','',
        f'新输出种子平方范数{norm:.12g}、范数{math.sqrt(norm):.12g}，确实非零；与旧输出种子的余弦{cosine:.12g}。这只是输出空间关系，不证明完整参数回传非零或能增加现有21方向的信息，未按诊断投影修改种子。','',
        f'CPU工作进程{review["CPU_seconds"]:.3f}秒，父流程{out["parent_seconds"]:.3f}秒，观察最高RSS{review["CPU_peak_RSS_bytes"]}字节，进程/Job/物理句柄均关闭。无GPU、网络或参数VJP、求解、参数方向/点、更新或训练，质量仍147/173。','',
        '下一步只在CPU准备一次完整网络组合VJP的执行器、真实输入启动检查和总成本/停止协议。未来应导出一张完整参数图，并以稳定内积核验21个已有方向；不得回退到曾造成近零误判的BLAS参考。GPU回传加约27.46GB稳定CPU流读的总预算须明确固定，不能只给GPU阶段留预算。','',
        '本轮没有准备或启动新的GPU预算；目前不需要开启GPU服务器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E412_OUTPUT22_SEED_AND21_PAIRINGS_INDEPENDENTLY_ADMITTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=independent,output_cotangent_binding=review['output_cotangent_binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_seconds=review['CPU_seconds'],parent_seconds=out['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],CPU_output_autograd_calls=1,full_output_coordinates_checked=11520,primitive_values_checked=22,primitive_pairs_checked=462,real_JVP_pairs_checked=21,original_primal_arrays_verified=273,maximum_coordinate_abs_error=max(errors),maximum_composite_pair_abs_error=max(row['maximum_abs_error'] for row in pairs),output_cotangent_squared_norm=norm,old_output_seed_relation=relation,original_resources_closed=True,original_quality='147/173',actual_full_parameter_gradient_unknown=True,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,actual_LP_calls=0,training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=future))
    notice=f'> **2026-10-18 {title}**：新增真实速度MSE标量/解析转置；预检无AD，正式单次CPU输出AD，11520坐标/22原值/462导数/21真实配对/273原始数组逐位复核通过。CPU{review["CPU_seconds"]:.3f}秒、资源闭；q平方范数{norm:.6g}，旧输出余弦{cosine:.6g}，仅输出空间信息，不证明参数新信息。原数值规则不改，无网络VJP/GPU/求解/方向/点/更新/训练/正文修改，质量147/173。下一只CPU准备完整网络组合VJP、稳定21方向内积与含约27.46GB流读的总成本/停止协议，未授权GPU执行。见[输出种子与独立配对](logs/e412_certificate22_output_cotangent_20261018/execution_summary_20261018_v1.json)。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E412 delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E412新22项输出种子、真实速度MSE导数及11520坐标/462导数/21真实JVP/273原始数组独立复核，单次输出AD资源闭；未新增参数回传。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-412 |' not in body,'Unique E412 ledger');position=body.index('| E-411 |');row=f'| E-412 | 新22项输出余切向量与21真实配对 | 真速度MSE/单CPU输出AD/11520坐标/462导数/273数组 | CPU{review["CPU_seconds"]:.3f}秒、资源闭；独立保存文件复核通过，q非零 | [输出种子与独立复核](../{summary["path"]}) | 输出余弦{cosine:.4g}非参数新信息证明；质量147/173 | 下一CPU准备网络VJP与稳定21方向成本/硬停协议；无GPU/参数点/训练 |\n';path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E412_OUTPUT22_SEED_DELIVERED_NO_PARAMETER_VJP_OR_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,no_following_model_parameter_VJP_GPU_solver_or_training_started=True,independent_review_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E412_OUTPUT22_SEED_AND21_PAIRINGS_NO_GPU',receipt=receipt,CPU_seconds=review['CPU_seconds'],output_norm=math.sqrt(norm),old_output_cosine=cosine)),flush=True)

if __name__=='__main__':main()
