# coding: utf-8
"""One saved physical proxy, complete original gate readback and parameter readiness scope."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e463_selected_physical_proxy_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e463_selected_physical_proxy_v1.py'
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator),float_diagnostic=float(v))
def unpack(q):return F(int(q['numerator']),int(q['denominator']))
def save(name,value):
    """Resume delivery only by exact byte equality; never overwrite an artifact."""
    target=p.OUT/name
    if target.exists():
        raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
        c.require(target.read_bytes()==raw,'Existing delivery artifact exactly matches independent readback; never overwrite')
        return c.snapshot(p.NS+'/'+name)['binding']
    return p.save(name,value)

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');r=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json');scope=p.read(p.SCOPE)
    c.require(r['status']=='PASS_E463_ONE_PHYSICAL_PROXY_AND_NATIVE_REVIEW_COMPLETED' and out['status']=='PASS_E463_CPU_AND_RESOURCES_CLOSED' and not out['errors'] and closed(out['owned_cleanup']),'Actual one-proxy task and native resources closed')
    c.require(r['CPU_seconds']<300 and out['parent_seconds']<330 and r['CPU_peak_RSS_bytes']<2<<30 and r['output_proxy_points']==1 and r['actual_capture_count']==23 and r['original_report_pairs']==137655 and r['parameter_map_open_attempts']==[],'Frozen one-proxy CPU budget and actual complete provenance checks')
    for key in ['new_coefficients','new_solver_calls','new_parameter_points','new_GPU_calls','new_AD_calls','new_updates']:c.require(r[key]==0,'No other point/solve/network/training')
    for snap in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(snap)
    for entry in plan['captures']:
        for key in ('capture','report','protocol'):c.verify(entry[key])
    for key in ['proxy_binding','details_binding']:
        b=r[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual physical evidence SHA')
    get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    candidate=get('candidate');primary=get('exact_candidate');independent=get('independent_exact');model=get('model');coefficients=candidate['coefficients']
    c.require(coefficients==primary['coefficients']==independent['coefficients'] and primary['exact_mixed_surrogate_passed'] and independent['exact_mixed_surrogate_passed'],'Identical reviewed E461 coefficient vector')
    saved=arrays(r['proxy_binding']['path']);c.require(list(saved)==['output_proxy_committed'] and saved['output_proxy_committed'][0]==(1,60,192) and saved['output_proxy_committed'][2]=='<f8','One full finite serialized Float64 output')
    y=saved['output_proxy_committed'][1];anchor=arrays(plan['inputs']['anchor_raw']['binding']['path'])['fixed_candidate_committed'][1];tangents=[arrays(e['capture']['binding']['path'])['tangent_committed'][1] for e in plan['captures']]
    # Scalar readback of the existing output only: no new output array/file or
    # constructor invocation; the expected scalar is discarded after comparison.
    for k,actual in enumerate(y):
        expected=float(anchor[k])+math.fsum(float(coefficients[j])*float(tangents[j][k]) for j in range(23))
        c.require(float(actual).hex()==expected.hex(),'Every serialized proxy coordinate equals fixed ordered products/fsum/anchor addition')
    d=p.read(r['details_binding']['path']);native=d['original_evaluator_diagnostics'];physical=d['physical_primitive_diagnostics'];rows=d['all5985_primitive_comparisons']
    c.require(len(rows)==5985 and all(row['index']==i and row['key']==model['primitive_rows'][i]['key'] for i,row in enumerate(rows)),'All original physical primitive identities')
    values=[F(row['physical_output_proxy_value']) for row in rows];failed_sides=[]
    for i,m in enumerate(model['primitive_rows']):
        for side,excess in [(2*i,values[i]-F(D(m['upper_exact']))),(2*i+1,F(D(m['lower_exact']))-values[i])]:
            if excess>0:failed_sides.append(dict(original_side_index=side,key=m['key'],excess=float(excess)))
    OR=[]
    for g in model['existential_obligations']:
        bound=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=bound for v in vs) if g['operator']=='some_cell_ge' else sum(v<=bound for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(failed_sides==physical['failed_physical_sides'] and OR==physical['OR_groups'] and sum(g['candidate_count'] for g in OR)==13680 and physical['original_physical_sides_checked']==11970,'Independent exact readback of all physical sides and OR alternatives')
    keyed={row['key']:row['index'] for row in model['primitive_rows']};raw=[row for row in model['primitive_rows'] if row['family']=='raw_face'];decisions={}
    for g in model['native173_original_direct_guards']:
        key=g['metric'];cap=F(g['original_native_cap']);kind=g['kind']
        if kind=='native_component_MSE':v=values[keyed[key]];ok=0<=v<=cap
        elif kind=='native_absolute_amplitude_error':
            start,stop=g['span'];v=values[keyed[f'{g["amplitude_kind"]}/{g["group"]}/{start}:{stop}']];target=F(g['target_amplitude']);lo=max(F(0),target-cap);hi=target+cap;ok=v>=0 and lo*lo<=v<=hi*hi
        elif kind=='native_maximum_adjacent_angle':
            vs=[values[row['index']] for row in model['primitive_rows'] if row['family']=='transition_energy' and key in row['lineage']['native_parent_metrics']];ok=bool(vs) and all(0<=v<=cap*cap for v in vs)
        else:
            c.require(kind=='native_absolute_face_extreme_error','Original native metric family');vs=[values[row['index']] for row in raw if row['lineage']['channel_index'] in g['group_indices']];extreme=(min if g['extreme']=='min' else max)(vs);ok=abs(extreme-F(g['target_extreme']))<=cap
        decisions[key]=ok
    metric_rows=native['all173_dual_reference_metric_rows'];region_rows=native['all42_region_rows'];floor_rows=native['full1440_floor_records'];caps={g['metric']:g['original_native_cap'] for g in model['native173_original_direct_guards']}
    c.require(len(metric_rows)==173 and len(region_rows)==42 and len(floor_rows)==1440 and set(decisions)==set(caps),'Complete original metric/region/floor readback')
    for row in metric_rows:
        c.require(row['required_maximum']==caps[row['metric']] and row['value']==native['profiles']['fixed_candidate'][row['metric']] and row['passed']==(row['value']<=row['required_maximum'])==decisions[row['metric']],'All173 original caps and exact energy/native decisions reproduced')
    canonical=sum(decisions[g['metric']] for g in model['canonical42_original_direct_guards']);floors=sum(values[g['primitive_index']]>=F(g['original_floor']['required_raw_floor']) for g in model['original1440_floor_links'])
    c.require(canonical==native['passed_original42_regions']==r['passed_canonical42'] and floors==native['passed_lower_floors']==r['passed_floor1440'] and all(not v['current_lower_violation'] for v in floor_rows),'All original canonical and floor guards')
    for row,g in zip(region_rows,model['canonical42_original_direct_guards']):c.require(row['metric']==g['metric'] and row['region']==g['region'] and row['passed']==decisions[g['metric']],'All42 canonical region/metric identities')
    c.require(native['scientific_tolerance']==0 and native['independent_amplitude_check_count']==len(native['independent_amplitude_checks'])==126 and not native['training_authorized'] and not native['checkpoint_promotion_authorized'] and not native['sealed_holdout_read'],'Frozen original physical parity and no promotion/training/holdout')
    passed=all(decisions.values()) and canonical==42 and floors==1440 and not failed_sides and all(g['passed'] for g in OR) and native['full_finite_gate_accepted']
    c.require(passed==r['physical_proxy_all_original_gates_passed'] and sum(decisions.values())==r['passed_native173'] and r['physical_failed_sides']==len(failed_sides),'Physical scientific acceptance separate from process completion')
    changes=native['all173_actual_changes_from_E346'];resolved=[row for row in changes if not row['was_passing'] and row['actual_passed']];new_failures=[row for row in changes if row['new_failure']];kept=sum(row['was_passing'] and row['actual_passed'] for row in changes);worsen=native['every_numeric_worsening_even_below_cap']
    c.require(len(resolved)==26 and kept==147 and not new_failures and len(worsen)==38 and passed,'All26 targets resolved in proxy,147 protections retained and38 numerical regressions retained')
    readback=save('serialized_proxy_and_original_physical_gate_readback_v1.json',dict(status='PASS_E463_ONE_SERIALIZED_OUTPUT_AND_ALL_ORIGINAL_PHYSICAL_GATES',proxy_binding=r['proxy_binding'],coefficient_binding=plan['inputs']['candidate']['binding'],exact_proxy_coordinates_checked=len(y),ordered_direction_products_checked=len(y)*23,physical_sides_checked=11970,physical_failed_sides=failed_sides,all173_original_native_decisions=decisions,passed_canonical42=canonical,passed_floor1440=floors,OR_groups=OR,OR_alternatives=13680,physical_proxy_passed=passed,independent_amplitude_check_count=126,independent_amplitude_max_error=native['independent_amplitude_max_error'],original_evaluator_quality_label=native['quality'],real_network_evaluated=False,checkpoint_promotion_authorized=False,scientific_tolerance=0))
    comparison=save('physical_proxy_gain_and_all_guard_changes_v1.json',dict(status='SAVED_OUTPUT_PROXY_FULL_PASS_REAL_PARAMETER_POINT_STILL_UNTESTED',physical_proxy_passed=passed,real_anchor_passed_native173=147,prior_E455_proxy_passed_native173=172,current_proxy_passed_native173=r['passed_native173'],current_proxy_passed_canonical42=canonical,all26_original_targets_resolved=resolved,previous147_passing_guards_retained=kept,new_failed_original_guards=new_failures,all173_changes=changes,all38_numeric_worsenings_below_original_caps=worsen,real_quality='147/173_NOT_REEVALUATED',parameter_point_admitted=False))
    local_binding=get('independent_CPU_review')['full_exact_values_binding'];c.require(c.snapshot(local_binding['path'])['binding']==local_binding,'Original independent centered energies SHA');local=p.read(local_binding['path']);c.require(local['coefficients']==coefficients,'Same coefficient vector for physical/local comparison');local44=unpack(local['primitive_rows'][44]['exact_value']);upper44=F(D(model['primitive_rows'][44]['upper_exact']));metric44=model['primitive_rows'][44]['lineage']['native'];native44=next(row for row in metric_rows if row['metric']==metric44)
    left=save('previous_left_arm_failure_now_passes_v1.json',dict(status='PHYSICAL_LEFT_ARM_50_60_ORIGINAL_UPPER_NOW_PASSES',primitive_index=44,original_side_index=88,metric=metric44,physical_value=pack(values[44]),centered_local_value=pack(local44),unchanged_original_energy_upper=pack(upper44),physical_upper_slack=pack(upper44-values[44]),local_upper_slack=pack(upper44-local44),physical_minus_centered_local_energy=pack(values[44]-local44),native_value=native44['value'],unchanged_native_cap=native44['required_maximum'],native_upper_slack=native44['required_maximum']-native44['value'],not_a_real_network_hessian_or_parameter_nonlinearity_measurement=True))
    # Future real-parameter provenance catalog: JSON and filesystem metadata only.
    # No .bin/.tar/.pt/.pth content is opened in this delivery/preparation stage.
    catalog=[];common_materials=None;metadata_problems=[];layout_binding=None
    for j,entry in enumerate(plan['captures']):
        proto=p.read(entry['protocol']['binding']['path']);roles={v['role']:v for v in proto['materials']};sign=1 if j<20 else -1
        c.require(proto['direction_index']==j and proto['direction_raw_norm']>0 and math.isfinite(proto['direction_raw_norm']),'Original direction index and positive normalizer')
        if j>=20:c.require(proto['direction_sign']==sign and proto['signed_gradient_binding']==roles['direction']['binding'],'Actual signed composite map binding')
        common={k:roles[k] for k in ['checkpoint','config','anchor_delta','manifest']}
        if common_materials is None:common_materials=common
        else:c.require(common==common_materials,'All23 genuine directions share original checkpoint/anchor/parameter layout')
        maprow=roles['direction'];path=ROOT/maprow['binding']['path'];exists=path.exists();identity_ok=exists and c.identity(c.plain(path))==maprow['identity']
        if not identity_ok:metadata_problems.append(dict(index=j,path=maprow['binding']['path'],reason='missing or filesystem identity changed'))
        catalog.append(dict(index=j,metric=proto['direction_metric'],coefficient=coefficients[j],protocol_binding=entry['protocol']['binding'],JVP_capture_binding=entry['capture']['binding'],raw_gradient=maprow,direction_raw_named_digest=proto['direction_named_digest'],raw_normalizer=proto['direction_raw_norm'],direction_sign=sign,actual_direction_recipe='Float64(raw/normalizer)' if sign==1 else 'Float64(-raw/normalizer)',metadata_file_present=exists,metadata_identity_matches=identity_ok,raw_map_content_rehashed_this_stage=False))
    c.verify({k:common_materials['manifest'][k] for k in ['binding','identity']});manifest=p.read(common_materials['manifest']['binding']['path']);layout=manifest['named_layout'];offset=0
    for item in layout:c.require(item['offset']==offset and item['count']==math.prod(item['shape']),'Original complete parameter layout');offset+=item['count']
    c.require(len(layout)==552 and offset==156042224 and all(v['raw_gradient']['binding']['bytes']==offset*8 for v in catalog),'Original552 tensors and156042224 Double coordinates per raw map')
    catalog_binding=save('real_parameter_direction_material_catalog_metadata_only_v1.json',dict(status='METADATA_CATALOG_ONLY_FULL_MAP_CONTENT_VERIFICATION_PENDING',candidate_binding=plan['inputs']['candidate']['binding'],physical_proxy_binding=r['proxy_binding'],common_materials=common_materials,named_layout=layout,parameter_coordinates=offset,named_parameter_tensors=len(layout),directions=catalog,raw_direction_map_bytes=sum(v['raw_gradient']['binding']['bytes'] for v in catalog),direction_count=23,normalization_sign_pattern=[v['direction_sign'] for v in catalog],metadata_problems=metadata_problems,all23_raw_map_content_verified=False,new_maps_exported=0,new_parameter_points=0,new_GPU_calls=0))
    future=save('next_CPU_real_parameter_readiness_scope_v1.json',dict(status='PREPARED_CPU_MAP_PROVENANCE_AND_ONE_FIXED_REAL_PARAMETER_POINT_EXECUTOR_PREPARATION',physical_CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],physical_CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],physical_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],physical_details_binding=r['details_binding'],physical_proxy_binding=r['proxy_binding'],physical_readback_binding=readback,comparison_binding=comparison,candidate_binding=plan['inputs']['candidate']['binding'],direction_catalog_binding=catalog_binding,original_anchor_protocol_binding=plan['inputs']['original_protocol']['binding'],worker_seconds=900,parent_seconds=960,CPU_RSS_bytes=2<<30,output_bytes=32<<20,new_coefficients=0,new_solver_calls=0,new_parameter_points=0,new_proxy_points=0,new_parameter_map_exports=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,training_authorized=False,executor_ready=False,scope='CPU-only readiness and executor preparation for the ONE unchanged E461 candidate whose saved-output proxy passed original physical173/42/1440/11970/7OR gates. Follow every original23 parameter direction back to its actual JVP protocol and raw Double gradient map, original552 tensor layout/156042224 coordinates, positive normalizer, raw named digest and actual rounded direction sign. Directions0..19 are +raw/normalizer;20..22 are -raw/normalizer. Independently stream/hash/named-hash all23 raw maps and original anchor displacement with bounded buffers and original identities; finite/norm readback must use original numerical arithmetic gates and cannot relax scientific quality bounds. Metadata-only current catalog is not full content verification. Read original checkpoint/config/input/noise/derived-encoder bindings and original functional-anchor application source, without loading a network or opening checkpoint tensor contents. Implement/source-check a future deterministic streaming fixed23 coefficient parameter combination, preserving actual Float64 direction normalization and separating checkpoint+anchor displacement from candidate increment; document parameter addition order and all rounding differences rather than assuming summed output JVP equals nonlinear network output. Do not export a parameter map or create any coefficient/parameter/output point in this CPU readiness stage. Prepare one separately named owned GPU zero-update fixed-parameter forward and CPU original173/42/1440/11970/7OR verification protocol using the original generated-history/noise/masks/committed60-frame case, one fixed candidate only, output saved before expensive post-hashes, full restoration and cleanup, existing resource thresholds and concrete wall/field budgets. No VJP/JVP/backward/optimizer/training, source/default inference changes, sealed holdout, scan/rescaling/repair/retry or automatic GPU/later execution. If material verification fails record exact missing/stale binding and stop that readiness path. Current E463 must not execute this next stage. Physical output proxy passage alone is not actual parameter/network admission; real147/173 remains not reevaluated.'))
    summary_text='\n'.join(['# E463 固定输出代理通过全部原始物理与原生守卫','',
        '**同一E461候选的物理输出代理173/173指标、42/42区域全部通过。真实参数网络尚未运行。**','',
        '- 构建前已核对23份真实输出JVP的全部锚点/生成历史/掩码/提交拼接，并逐位核对137655个报告/原列配对。仅构建并保存一个固定Float64输出代理；交付读回11520个存档坐标均与固定方向顺序的乘法/fsum/锚点加法逐位一致。没有修改系数或再次构建。',
        '- 原评估器重新计算SO3/面部物理量：173/173原生指标、42/42区域、1440/1440原下限、7/7 OR通过，全部11970物理侧零失败、13680替代项完整检查；126项独立Torch/SciPy幅度核对最大差'+f'{native["independent_amplitude_max_error"]:.12g}。原界、科学容差0全部保留。',
        '- 原先26个失败目标在这个输出代理中全部通过；原先147个通过指标全部保持通过，没有新增失败。38项数值虽变差但仍在原界内，已逐项保留，不能概括为全部数值都改善。',
        f'- 旧物理代理唯一失败的左臂50:60幅度现为{native44["value"]:.17g}，原cap仍{native44["required_maximum"]:.17g}，通过余量{native44["required_maximum"]-native44["value"]:.12g}；对应原侧88能量余量{float(upper44-values[44]):.12g}。与当前中心局部模型的能量差也已存档，不据此推断真实网络Hessian。',
        f'- 实际CPU worker{r["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒、峰值RSS{r["CPU_peak_RSS_bytes"]}字节，原进程/Job/物理句柄均关闭。SciPy几何合法使用；E454停止及E455旧172/173结果均保留。',
        '- 已建立下一步真实参数验证的原23方向材料目录：前20方向是正归一化原梯度，后三方向是负归一化组合梯度，必须保留符号及每个原normalizer。本轮只读JSON与文件元数据，未读取参数图内容；23张图合计'+str(sum(v['raw_gradient']['binding']['bytes'] for v in catalog))+'字节，完整内容校验留给下一CPU准备任务。',
        '- 下一阶段有界CPU核验原参数图内容/布局/归一化和锚点应用顺序，并准备一次固定参数点的真实网络零更新前向协议；本轮不导出参数图、不构建真实参数点、不启动GPU。输出JVP线性组合通过，仍不能代替真实网络输出通过。',
        '- 原评估器继续保留LOCAL_GATE_PASS_REQUIRES_INDEPENDENT_CONFIRMATION标签；无checkpoint晋升、GPU、AD、训练、holdout或默认推理修改，论文正文未修改。真实网络质量仍147/173、未重测。','',
        '下一阶段：CPU完成真实参数点执行准备，随后再按固定协议验证真实网络；当前无需立即开启GPU。',''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(summary_text)
    summary=save('execution_summary_20261019_v1.json',dict(status='E463_ONE_SAVED_PHYSICAL_PROXY_FULL_ORIGINAL_PASS',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],proxy_binding=r['proxy_binding'],physical_details_binding=r['details_binding'],serialized_physical_readback_binding=readback,all_guard_changes_binding=comparison,previous_left_arm_pass_binding=left,direction_metadata_catalog_binding=catalog_binding,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],physical_proxy_passed=passed,passed_native173=173,passed_canonical42=42,passed_floor1440=1440,OR_groups_passed=7,original_physical_failed_sides=0,all26_targets_resolved_in_proxy=True,previous147_guards_retained=True,numeric_worsening_below_caps_count=38,output_proxy_points=1,new_parameter_points=0,new_GPU_calls=0,new_updates=0,real_network_evaluated=False,real_quality='147/173',paper_files_edited=False))
    notice='> **2026-10-19 E463固定输出代理全部原始物理守卫通过**：物理173/173、42/42、1440/1440、7/7 OR，11970物理侧零失败；原26失败目标全部通过，原147保护全部保留，38项界内数值变差完整记录。唯一固定输出已保存及11520坐标逐位读回，126项独立幅度核对通过，CPU'+f'{r["CPU_seconds"]:.3f}'+'秒、资源闭。旧左臂失败现通过，原界/容差0不变；下一CPU核验23参数图并准备一次真实参数零更新前向。真实网络147/173未重测，无GPU/训练或晋升。见[物理通过及真实网络准备边界](logs/e463_selected_physical_proxy_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E463固定输出代理全部原始物理守卫通过' not in body,'Unique delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local_notice+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-463 |' not in body,'Unique experiment');pos=body.index('| E-462 |')
    row='| E-463 | 一次固定E461系数CPU物理输出及完整原生验收 | 23真实JVP/137655列位核对，11520输出坐标读回，原173/42/1440/11970/7OR及126独立幅度核对 | 全部物理守卫通过；26目标解决、147保护保留、38项界内数值变差记录；资源闭 | [物理通过与下一真实参数准备](../logs/e463_selected_physical_proxy_20261019/result_summary_zh.md) | 输出代理通过不是真实网络通过；真实147/173未重测，无GPU/训练 | CPU核验23原参数图及准备单一固定真实参数前向 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for source in [p.SOURCE,SOURCE]:compile((ROOT/source).read_bytes(),source,'exec')
    for snap in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(snap)
    for entry in plan['captures']:
        for key in ('capture','report','protocol'):c.verify(entry[key])
    c.require(c.snapshot(r['proxy_binding']['path'])['binding']==r['proxy_binding'],'Original one-proxy output unchanged')
    receipt=save('post_delivery_checks_v1.json',dict(status='PASS_E463_FULL_PHYSICAL_PROXY_PASS_AND_REAL_PARAMETER_READINESS_SCOPE_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],delivery_metadata_role_fix_stop_binding=c.snapshot(p.NS+'/delivery_metadata_validation_stop_v1.json')['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_sources_bounds_maps_coefficient_models_old_STOP_records_and_manuscripts_unchanged=True,no_second_proxy_or_real_parameter_point_or_automatic_later_execution=True))
    c.framework_free();print(json.dumps(dict(status='E463_DELIVERED',physical_proxy_passed=passed,real_network_evaluated=False,receipt=receipt)),flush=True)

if __name__=='__main__':main()
