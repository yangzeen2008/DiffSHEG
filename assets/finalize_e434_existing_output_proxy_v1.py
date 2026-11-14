# coding: utf-8
"""Independent exact coordinate readback and complete proxy-only result delivery."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import ast,collections,json,math,struct,subprocess,sys,time,zipfile
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import review_e434_existing_output_proxy_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e434_existing_output_proxy_v1.py'

def face_statistics(path):
    # The bank also contains integer/string metadata outside the historical
    # floating-only decoder contract. Read only the two required numeric arrays.
    result={}
    with zipfile.ZipFile(ROOT/path) as z:
        for name in ('face_std','face_mean'):
            raw=z.read(name+'.npy');c.require(raw[:8]==b'\x93NUMPY\x01\x00','Original NPY1 statistics')
            size=struct.unpack('<H',raw[8:10])[0];meta=ast.literal_eval(raw[10:10+size].decode('latin1'))
            c.require(meta['descr'] in ('<f8','<f4') and meta['shape']==(51,) and not meta['fortran_order'],'Original51 C-order face statistics')
            values=memoryview(raw[10+size:]).cast('d' if meta['descr']=='<f8' else 'f');c.require(len(values)==51 and all(math.isfinite(v) for v in values),'Complete finite physical statistics')
            result[name]=values
    return result

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');prior=p.old.load('CPU_plan_v1.json')
    c.require(out['status']=='PASS_E434_OFFLINE_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and review['status']=='PASS_E434_EXISTING_PROXY_CPU_REVIEW' and review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30 and review['parameter_map_open_attempts']==[],'Successful bounded existing-output CPU review')
    exits=[closed(out['owned_cleanup']),closed(p.old.load('actual_CPU_outcome_v1.json')['owned_cleanup'])];c.require(all(exits),'Both original worker processes exited and resources closed')
    for r in plan['sources']+plan['protected']+plan['inputs']+list(prior['inputs'].values()):c.verify(r)
    get=lambda k:p.read(prior['inputs'][k]['binding']['path'])
    model=get('model');registry=get('registry');candidate=get('candidate');exact=get('exact_candidate');detail=p.read(review['details_binding']['path'])
    c.require(c.snapshot(review['details_binding']['path'])['binding']==review['details_binding'],'Actual saved diagnostic SHA')
    proxy=arrays(plan['saved_proxy']['binding']['path']);c.require(list(proxy)==['output_proxy_committed'] and proxy['output_proxy_committed'][0]==(1,60,192),'Exactly original durable output proxy')
    output=proxy['output_proxy_committed'][1];anchor=arrays(prior['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed'][1]
    tangents=[]
    for j,entry in enumerate(prior['captures']):
        c.require(entry['index']==j,'Saved direction order');c.verify(entry['capture']);raw=arrays(entry['capture']['binding']['path']);v=raw['tangent_committed'];c.require(v[0]==(1,60,192) and v[2]=='<f8','Full generated-history actual tangent');tangents.append(v[1])
    # Reconstruct the SAME saved point by exact rational addition of the
    # separately rounded products. This is a readback, not another candidate.
    coefficients=candidate['x'];c.require(coefficients==exact['coefficients'],'Original unmodified23 coefficients')
    maximum=0.0
    for k,value in enumerate(output):
        c.require(time.monotonic()-began<90,'Independent CPU90sec')
        total=sum((F(float(coefficients[j])*float(tangents[j][k])) for j in range(23)),F(0))
        expected=float(anchor[k])+float(total)
        c.require(float(value).hex()==expected.hex(),'Every proxy coordinate exactly reproduces the frozen arithmetic')
        maximum=max(maximum,abs(value-anchor[k]))
    rows=detail['all5985_primitive_comparisons'];c.require(len(rows)==len(model['primitive_rows'])==5985,'Complete primitive list')
    data=arrays(prior['inputs']['arrays']['binding']['path']);bank=face_statistics(prior['inputs']['bank']['binding']['path']);slopes=data['primitive_response'][1]
    values=[];physical_failures=[];raw_checks=0
    for i,(row,m) in enumerate(zip(rows,model['primitive_rows'])):
        c.require(row['index']==i and row['key']==m['key'] and row['family']==m['family'],'Original primitive ordering')
        affine=m['base']+math.fsum(slopes[i*23+j]*coefficients[j] for j in range(23));v=row['physical_output_proxy_value'];values.append(v)
        c.require(affine.hex()==row['affine_estimate'].hex() and (v-affine).hex()==row['proxy_minus_affine'].hex(),'Independent every primitive affine comparison')
        if m['family']=='raw_face':
            line=m['lineage'];ch=line['channel_index'];want=float(output[line['normalized_output_index']])*float(bank['face_std'][ch])+float(bank['face_mean'][ch])
            c.require(want.hex()==v.hex(),'Independent3060 raw physical output coordinates');raw_checks+=1
        else:c.require(v>=0 and math.isfinite(v),'Nonnegative squared physical output values')
        for side,excess in ((2*i,F(v)-F(D(m['upper_exact']))),(2*i+1,F(D(m['lower_exact']))-F(v))):
            if excess>0:physical_failures.append(dict(original_side_index=side,key=m['key'],excess=float(excess)))
    physical=detail['physical_primitive_diagnostics'];c.require(physical_failures==physical['failed_physical_sides'] and raw_checks==3060,'Independent all11970 exact physical sides and3060 raw-face values')
    OR=[]
    for g in model['existential_obligations']:
        b=F(D(g['bound_exact']));vs=[F(values[i]) for i in g['candidate_primitive_indices']]
        count=sum(v>=b for v in vs) if g['operator']=='some_cell_ge' else sum(v<=b for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(OR==physical['OR_groups'] and sum(g['candidate_count'] for g in OR)==13680,'Every original OR alternative independently checked')
    gate=detail['original_evaluator_diagnostics'];native=gate['profiles']['fixed_candidate'];oldnative=gate['profiles']['anchor_E346'];quality=get('quality_requirements');caps={r['metric']:r['required_maximum'] for r in quality['requirements']}
    order=registry['metric_order'];c.require(len(order)==len(native)==173 and set(order)==set(native)==set(caps),'Full original native ordering and bounds')
    native_comparisons=[];new_failures=[];rescued=[]
    for i,key in enumerate(order):
        linear=oldnative[key]+math.fsum(data['native_plus'][1][i*23+j]*coefficients[j] for j in range(23));passed=native[key]<=caps[key];was=oldnative[key]<=caps[key]
        r=dict(metric=key,anchor_native=oldnative[key],original_cap=caps[key],affine_native_estimate=linear,proxy_native_value=native[key],proxy_minus_affine=native[key]-linear,anchor_passed=was,proxy_passed=passed,affine_native_estimate_passed=linear<=caps[key],new_failure=was and not passed,rescued_failure=not was and passed)
        native_comparisons.append(r)
        if r['new_failure']:new_failures.append(r)
        if r['rescued_failure']:rescued.append(r)
    c.require(sum(r['proxy_passed'] for r in native_comparisons)==gate['passed_original173_metrics']==review['proxy_native173_passed'],'Original173 proxy gate count')
    c.require({r['metric'] for r in new_failures}=={r['metric'] for r in gate['new_failed_previously_passing_guards']},'All newly failing native guards preserved')
    canonical=[]
    for r in get('finite_contract')['actual_acceptance']['canonical42_native_predicates']:
        key=r['metric'];cap=r['strict_dual_reference_cap'];c.require(cap==caps[key] and r['scientific_tolerance']==0,'Original canonical42 native caps')
        canonical.append(dict(region=r['region'],metric=key,value=native[key],required_maximum=cap,passed=native[key]<=cap))
    c.require(len(canonical)==42 and sum(r['passed'] for r in canonical)==gate['passed_original42_regions']==review['proxy_canonical42_passed'],'All canonical42 direct native guards independently checked')
    floors=[]
    for row in model['original1440_floor_links']:
        # The original links can be inspected without assuming a new schema;
        # authoritative floor rows below retain the original evaluator records.
        floors.append(row)
    floor_rows=gate['full1440_floor_records'];c.require(len(floors)==len(floor_rows)==1440 and gate['passed_lower_floors']==1440,'Complete1440 original floor records')
    c.require(gate['independent_amplitude_check_count']==126 and len(gate['independent_amplitude_checks'])==126 and all(math.isclose(r['value'],r['native'],abs_tol=1e-12,rel_tol=1e-9) for r in gate['independent_amplitude_checks']),'Original independent physical amplitude checks unchanged')
    negative_review=[]
    for oldrow in exact['negative_primitive_predictions']:
        i=oldrow['primitive_index'];r=rows[i];m=model['primitive_rows'][i];affine=F(int(oldrow['prediction_exact']['numerator']),int(oldrow['prediction_exact']['denominator']));v=F(r['physical_output_proxy_value']);remainder=v-affine
        negative_review.append(dict(primitive_index=i,key=m['key'],original_exact_affine_prediction=float(affine),physical_output_proxy_energy=float(v),proxy_minus_exact_affine=float(remainder),original_upper_exact=m['upper_exact'],proxy_within_original_energy_bounds=0<=v<=F(D(m['upper_exact'])),real_parameter_energy_observed=False))
    c.require(len(negative_review)==9 and all(r['physical_output_proxy_energy']>0 and r['proxy_within_original_energy_bounds'] for r in negative_review),'All9 negative affine predictions are positive within bounds in this output proxy')
    c.require(detail['exact_affine_boundary_failures']==exact['retained_side_violations'] and len(exact['retained_side_violations'])==9 and not detail['full_real_acceptance'],'Original9 exact affine failures and no real acceptance')
    # Native evaluator exposes compatibility labels such as fixed_candidate;
    # every derived result here is explicitly output-proxy evidence only.
    physical_detail=[];families=collections.Counter()
    for r in physical_failures:
        i=r['original_side_index']//2;m=model['primitive_rows'][i];families[m['family']]+=1
        physical_detail.append(dict(r,family=m['family'],side='upper' if r['original_side_index']%2==0 else 'lower',lineage=m['lineage'],affine_estimate=rows[i]['affine_estimate'],proxy_value=values[i],proxy_minus_affine=rows[i]['proxy_minus_affine']))
    failure_binding=p.save('proxy_curvature_and_guard_failures_v1.json',dict(status='FIXED_OUTPUT_PROXY_FAILS_ORIGINAL_GUARDS_NOT_A_REAL_PARAMETER_RESULT',physical_failed_sides=physical_detail,physical_failure_family_counts=dict(families),all173_native_affine_vs_proxy=native_comparisons,all42_proxy_canonical=canonical,newly_failed_previously_passing_native_metrics=new_failures,previously_failed_now_passing_proxy_metrics=rescued,old9_negative_energy_predictions=negative_review,original9_exact_affine_failures=exact['retained_side_violations'],no_coefficient_repair_or_search=True,no_real_quality_claim=True))
    independent=p.save('independent_proxy_review_v1.json',dict(status='PASS_E434_SAME_DURABLE_PROXY_COORDINATES_AND_COMPLETE_DIAGNOSTICS',source_binding=c.snapshot(SOURCE)['binding'],saved_proxy_binding=plan['saved_proxy']['binding'],exact_coordinate_readbacks=11520,full_generated_history_tangents_consumed=23,independent_raw_face_coordinates=3060,exact_physical_sides_checked=11970,OR_alternatives_checked=13680,native173_affine_comparisons=173,proxy_native173_passed=gate['passed_original173_metrics'],proxy_canonical42_passed=gate['passed_original42_regions'],proxy_floors1440_passed=1440,proxy_OR7_passed=all(g['passed'] for g in OR),proxy_new_native_failures=len(new_failures),proxy_rescued_native_failures=len(rescued),proxy_physical_failed_sides=len(physical_failures),original9_negative_affine_predictions_positive_and_within_caps_in_proxy=True,original9_exact_affine_failures_retained=True,maximum_normalized_output_coordinate_change=maximum,original_process_exits=exits,CPU_seconds=time.monotonic()-began,real_quality='147/173_NOT_REEVALUATED',new_output_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0))
    future=p.save('next_CPU_proxy_curvature_scope_v1.json',dict(status='PREPARED_CPU_ONLY_EXISTING_PROXY_CURVATURE_AUDIT',saved_proxy_binding=plan['saved_proxy']['binding'],diagnostics_binding=review['details_binding'],independent_review_binding=independent,guard_failure_binding=failure_binding,original_plan_binding=c.snapshot(p.old.NS+'/CPU_plan_v1.json')['binding'],scope='Read-only CPU audit of the SAME saved output proxy and16 physical failed sides plus12 new native failures. Reconstruct which debts arise from affine-boundary residuals versus physical-output curvature; use existing face/MSE/energy exact quadratic structure where applicable, distinguish SO3 transform curvature and native max/abs branch changes. Preserve all173/42/1440/7OR and intrinsic nonnegative bounds, original9 exact affine failures and original coefficients. Determine the smallest curvature-aware CPU model preparation supported by existing23 output tangents. No new proxy or parameter point, coefficient change/repair, LP/QP/nonlinear solve, radius/step/witness scan, parameter-map reads, AD/GPU/network/update/training/holdout. No automatic gradient acquisition or real-candidate admission.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,new_output_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,automatic_retries=0,training_authorized=False))
    lines=['# E434 单固定输出代理复核结果','',
        '**代理未通过原保护条件。真实网络质量仍是147/173，未重测。**','',
        f'- 输出代理的原173指标通过{gate["passed_original173_metrics"]}项：原先失败的{len(rescued)}项转为通过，但原先通过的{len(new_failures)}项新增超界，最终19项未通过。',
        f'- 42区域通过{gate["passed_original42_regions"]}个，1440原面部下限和7组OR全部通过。',
        f'- 完整11970物理侧中{len(physical_failures)}处超界，类型{dict(families)}。',
        '- 先前9项负仿射能量在物理输出代理中全部为正且落在原能量上下界内。它们不是这次代理保护失败的位置。',
        '- 原9处精确系数边界超界仍保留；没有修复、放宽容差、改系数或试其他步长。','',
        '这次实际观测到的是：即使使用相同系数和完整网络JVP切向，一阶原子预测与输出物理变换的有限值仍有足以改变验收结果的差异。不能只修补约1e-17的数值残差，就把此候选送入真实参数验收。','',
        '代理使用固定的一阶网络输出，加上真实物理Exp/Log、面部和指标计算；它没有运行参数扰动后的生成网络，也未测量实际历史递推的非线性余项。因此154/173不能记为模型质量提升，代理失败也不是该真实参数点失败的证明。','',
        '执行经过：E433单次生成已保存唯一代理；随后在报告构造时因漏导入math停止。原停止记录和原源码保持，未重新生成代理或重试原执行。E434直接读取这个持久化输出完成CPU复核；11520坐标由第二套精确有理求和逐位回读通过，所有5985比较、11970物理侧、173原生/42区域、13680 OR候选及原126项独立幅度检查复核完成。','',
        f'原生成/停止父进程{p.old.load("actual_CPU_outcome_v1.json")["parent_seconds"]:.3f}秒；离线复核CPU{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒。两批原进程/Job/物理句柄均关闭。无GPU/AD/求解/参数点/训练，论文正文未修改。','',
        '下一步仅CPU分析现有16个物理超界与12个新增原生失败的曲率来源，确定已有23份切向能支持的最小曲率模型准备；暂不追加GPU梯度，不重新求解或构造点。','',
        '| 新增失败指标 | 起点值 | 代理值 | 原上限 |','|---|---:|---:|---:|']
    for r in new_failures:lines.append(f'| {r["metric"]} | {r["anchor_native"]:.10g} | {r["proxy_native_value"]:.10g} | {r["original_cap"]:.10g} |')
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    summary=p.save('execution_summary_20261019_v1.json',dict(status='PASS_E434_ONE_EXISTING_OUTPUT_PROXY_REVIEW_DELIVERED_PROXY_GATES_FAILED',original_generation_stop_binding=c.snapshot(p.old.NS+'/actual_CPU_outcome_v1.json')['binding'],saved_proxy_binding=plan['saved_proxy']['binding'],CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=independent,curvature_and_guard_failure_binding=failure_binding,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],proxy_native173_passed=154,proxy_canonical42_passed=34,proxy_floors1440_passed=1440,proxy_OR7_passed=True,proxy_new_native_failures=len(new_failures),proxy_rescued_native_failures=len(rescued),proxy_physical_side_failures=16,original_negative9_energy_predictions_positive_within_caps_in_proxy=True,original_exact9_affine_side_failures_remain=True,original_quality='147/173',real_quality_reevaluated=False,proxy_reconstructed_for_generation_again=False,full_real_acceptance=False,new_GPU_calls=0,new_AD_calls=0,new_LP_calls=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False))
    notice=('> **2026-10-19 E434单固定输出代理复核完成，原保护条件未通过**：仅生成并保存1个代理，原E433在报告构造漏导入math后停止；原记录/源码保留，E434直接读取已有输出补完复核、未重生成。11520坐标精确逐位回读；代理154/173、34/42、1440下限及7 OR通过，19旧失败转好但12原通过项新增失败、16物理侧超界。原9负仿射能量在代理中全部正且在原界内，9精确系数边界失败仍保留。上述为输出物理曲率证据，真实网络质量仍147/173未重测；两批资源闭，无GPU/AD/求解/参数点/训练。下一只CPU审查16超界和12新增失败的曲率来源，不自动追加梯度。见[完整结果与退化项](logs/e434_existing_output_proxy_review_20261019/result_summary_zh.md)。')
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        path=ROOT/name;body=path.read_text('utf8');c.require('E434单固定输出代理复核完成' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-434 |' not in body,'Unique ledger');pos=body.index('| E-433 |')
    row='| E-434 | 单固定输出代理有限物理复核 | 同一持久化输出/11520精确回读/完整173与5985 | 代理154/173、34/42；12新增失败、16物理超界；原9负预测转正 | [代理结果与退化](../logs/e434_existing_output_proxy_review_20261019/result_summary_zh.md) | 真实质量147/173未重测，精确9边界失败保留；原报告错误保留 | 下一只CPU曲率来源审查，无新点/求解/梯度 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(r.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for r in plan['sources']+plan['protected']+plan['inputs']+list(prior['inputs'].values()):c.verify(r)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E434_PROXY_ONLY_EVIDENCE_AND_WORKBENCH_RECORDED',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_preparation_sources_and_stop_and_proxy_unchanged=True,original_core_and_manuscripts_unchanged=True))
    c.framework_free();print(json.dumps(dict(status='PASS_E434_PROXY_REVIEW_DELIVERED',receipt=receipt,native_proxy=gate['passed_original173_metrics'],new_failures=len(new_failures))),flush=True)

if __name__=='__main__':main()
