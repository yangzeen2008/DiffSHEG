"""Independent saved-output/gate readback for one actual fixed network point."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e470_real_fixed_point_v2 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e470_real_fixed_point_v1.py'


def binding(b):
    c.require(c.snapshot(b['path'])['binding']==b,'Durable actual artifact SHA')


def main():
    c.framework_free();plan=p.load('execution_plan_v1.json');out=p.load('actual_outcome_v1.json')
    c.require(out['status']=='COMPLETE_ONE_REAL_PARAMETER_POINT_AND_ORIGINAL_CPU_REVIEW'
              and not out['errors'] and out['owner_seconds']<2100,'Completed original owner and complete real GPU plus CPU review')
    for label in ('GPU','CPU'):
        phase=p.load(label+'_owned_phase_outcome_v1.json')
        c.require(not phase['errors'] and phase['resources_closed'] and closed(phase['owned_cleanup']),
                  'Every original phase process/Job/physical handle closed')
        env=p.load(label+'_environment_before_framework_v1.json')
        contract=p.read(plan['worker_environment_contract_binding']['path'])
        c.require(env['environment']==contract['expected_'+label] and not env['frameworks_imported'],
                  'Actual original environment recorded before framework import in both phases')
    gpu=p.load('GPU_worker_result_v1.json');review=p.load('CPU_review_v1.json')
    for key in ('raw_binding','capture_binding','construction_binding'):binding(gpu[key])
    binding(review['details_binding']);binding(review['raw_binding'])
    c.require(gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800)
              and gpu['source_probe_restored'] and gpu['original_parameter_buffer_objects_and_versions_restored']
              and gpu['execution_state_hash_restored'] and gpu['state_hash_before']==gpu['state_hash_after']
              and gpu['new_parameter_points']==1 and gpu['new_VJP_calls']==gpu['new_JVP_calls']==gpu['optimizer_updates']==gpu['source_model_updates']==0,
              'One full original fixed-point rollout, zero updates/AD and complete source restoration')
    made=p.read(gpu['construction_binding']['path']);old=p.read('logs/e468_real_fixed_point_20261019/fixed_parameter_construction_receipt_v1.json')
    c.require(made==old and made['coefficient_binding']==plan['candidate_binding']
              and made['rounded_normalized_direction_named_digests']==plan['normalized_direction_named_digests'],
              'Same exact temporary parameter bytes/arithmetic/23 directions as consumed E468 construction; no repair or rescale')
    raw=arrays(gpu['raw_binding']['path']);physical=p.read(plan['physical_plan_binding']['path'])
    anchor_all=arrays(physical['inputs']['anchor_raw']['binding']['path'])
    anchor={k:v for k,v in anchor_all.items() if k.startswith('fixed_candidate_')}
    c.require(len(raw)==13 and set(raw)==set(anchor),'All original13 durable arrays')
    for key,v in raw.items():c.require(v[0]==anchor[key][0] and v[2]==anchor[key][2],'Every original saved array shape/dtype')
    for i in range(4):
        win=raw['fixed_candidate_window_'+str(i)][1];pre=raw['fixed_candidate_prefix_'+str(i)][1];mask=raw['fixed_candidate_mask_'+str(i)][1]
        c.require(mask.tobytes()==anchor['fixed_candidate_mask_'+str(i)][1].tobytes()
                  and all(win[k]==pre[k] for k,m in enumerate(mask) if m),'Original fixed masks and actual generated known values')
        if i:
            previous=raw['fixed_candidate_window_'+str(i-1)][1]
            c.require(pre[:20*192].tobytes()==previous[10*192:30*192].tobytes(),'All3 exact generated-history recurrences')
        else:c.require(not any(pre) and not any(mask),'Original empty initial history')
    committed=raw['fixed_candidate_committed'][1]
    chunks=[raw['fixed_candidate_window_0'][1][:30*192].tobytes()]+[raw['fixed_candidate_window_'+str(i)][1][20*192:30*192].tobytes() for i in range(1,4)]
    c.require(raw['fixed_candidate_committed'][0]==(1,60,192) and b''.join(chunks)==committed.tobytes(),'All11520 unique committed coordinates and exact original stitching')
    details=p.read(review['details_binding']['path']);native=details['native'];physical_gates=details['physical']
    model=p.read(physical['inputs']['model']['binding']['path']);rows=details['all5985_actual_values']
    c.require(len(rows)==5985 and all(x['index']==i and x['key']==model['primitive_rows'][i]['key'] for i,x in enumerate(rows)),
              'All original physical primitive identities and values')
    values=[F(x['value']) for x in rows];fail=[]
    for i,row in enumerate(model['primitive_rows']):
        for side,excess in [(2*i,values[i]-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-values[i])]:
            if excess>0:fail.append(dict(original_side_index=side,key=row['key'],excess=float(excess)))
    groups=[]
    for g in model['existential_obligations']:
        bound=F(D(g['bound_exact']));xs=[values[i] for i in g['candidate_primitive_indices']]
        count=sum(x>=bound for x in xs) if g['operator']=='some_cell_ge' else sum(x<=bound for x in xs)
        groups.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(xs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(fail==physical_gates['failed_physical_sides'] and groups==physical_gates['OR_groups']
              and physical_gates['original_physical_sides_checked']==11970
              and sum(x['candidate_count'] for x in groups)==13680,'Independent exact original11970 sides and7 OR groups/all13680 alternatives')
    metric_rows=native['all173_dual_reference_metric_rows'];region_rows=native['all42_region_rows'];floor_rows=native['full1440_floor_records']
    caps={x['metric']:x['original_native_cap'] for x in model['native173_original_direct_guards']}
    c.require(len(metric_rows)==173 and len(region_rows)==42 and len(floor_rows)==1440
              and set(caps)=={x['metric'] for x in metric_rows},'Complete original native guards')
    decisions={}
    for row in metric_rows:
        key=row['metric'];ok=row['value']<=caps[key]
        c.require(row['value']==native['profiles']['fixed_candidate'][key] and row['required_maximum']==caps[key]
                  and row['passed']==ok,'Every original native scalar and unchanged cap/decision')
        decisions[key]=ok
    canonical=0
    for row,g in zip(region_rows,model['canonical42_original_direct_guards']):
        c.require(row['metric']==g['metric'] and row['region']==g['region'] and row['passed']==decisions[g['metric']],
                  'Every original canonical region identity and native decision')
        canonical+=row['passed']
    floors=sum(values[g['primitive_index']]>=F(g['original_floor']['required_raw_floor']) for g in model['original1440_floor_links'])
    c.require(floors==sum(not x['current_lower_violation'] for x in floor_rows)==native['passed_lower_floors']==review['passed_floor1440']
              and canonical==native['passed_original42_regions']==review['passed_canonical42']
              and sum(decisions.values())==native['passed_original173_metrics']==review['passed_native173'],
              'All original173/42/1440 counts independently read back')
    changes=native['all173_actual_changes_from_E346'];resolved=[];kept=[];new_failures=[];all_worsened=[]
    for row in changes:
        key=row['metric'];base=native['profiles']['anchor_E346'][key];value=native['profiles']['fixed_candidate'][key]
        c.require(row['E346_value']==base and row['actual_candidate_value']==value and row['original_cap']==caps[key]
                  and row['was_passing']==(base<=caps[key]) and row['actual_passed']==decisions[key]
                  and row['actual_change']==value-base and row['worsened']==(value>base)
                  and row['new_failure']==(base<=caps[key] and not decisions[key]),'All173 gains and numerical regressions, unchanged original anchor')
        if not row['was_passing'] and row['actual_passed']:resolved.append(row)
        if row['was_passing'] and row['actual_passed']:kept.append(row)
        if row['new_failure']:new_failures.append(row)
        if row['worsened']:all_worsened.append(row)
    c.require(len(changes)==173 and sum(x['was_passing'] for x in changes)==147,
              'All147 originally passing guards and26 failed targets retained')
    c.require(native['scientific_tolerance']==0 and not native['training_authorized']
              and not native['checkpoint_promotion_authorized'] and not native['sealed_holdout_read'],
              'Zero scientific tolerance and no training/promotion/holdout')
    passed=bool(native['full_finite_gate_accepted'] and not fail and all(x['passed'] for x in groups))
    c.require(passed==details['actual_point_all_original_gates_passed']==review['actual_point_passed']==out['actual_point_passed'],
              'Scientific acceptance separate from complete execution')
    proxy=arrays(plan['physical_proxy_binding']['path'])['output_proxy_committed'][1]
    errors=[float(x)-float(y) for x,y in zip(committed,proxy)]
    max_error=max(map(abs,errors));square_error=math.fsum(x*x for x in errors)
    c.require(max_error==details['output_proxy_comparison']['maximum_absolute_coordinate_difference'],
              'Independent actual-output/proxy coordinate readback')
    record=p.save('independent_serialized_output_and_original_gates_readback_v1.json',dict(
        status='COMPLETE_INDEPENDENT_ACTUAL_OUTPUT_AND_ORIGINAL_GUARD_READBACK',raw_binding=gpu['raw_binding'],
        details_binding=review['details_binding'],constructed_parameter_digest=made['candidate_parameter_named_digest'],
        all13_shapes_masks_and_history_checked=True,committed_coordinates_checked=11520,
        original_physical_sides_checked=11970,all_failed_physical_sides=fail,OR_groups=groups,OR_alternatives=13680,
        all173_original_native_decisions=decisions,passed_native173=sum(decisions.values()),passed_canonical42=canonical,
        passed_floor1440=floors,actual_point_passed=passed,full_execution_complete=True,
        original_failed26_targets_resolved=resolved,original147_passing_guards_retained=kept,
        new_failed_original_passing_guards=new_failures,all173_actual_changes=changes,
        all173_numeric_worsenings=all_worsened,original147_numeric_worsenings=native['every_numeric_worsening_even_below_cap'],
        proxy_maximum_absolute_coordinate_difference=max_error,proxy_squared_difference_independent_fsum=square_error,
        difference_includes_parameter_rounding_and_network_nonlinearity=True,not_a_pure_network_Hessian_measurement=True,
        scientific_tolerance=0,training_authorized=False,checkpoint_promotion_authorized=False))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    next_scope=p.save('next_CPU_saved_real_point_diagnosis_scope_v1.json',dict(
        status='PREPARED_CPU_ONLY_SAVED_REAL_OUTPUT_AND_PROXY_COMPARISON_NO_NEW_POINT',
        actual_outcome_binding=c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],actual_CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        original_details_binding=review['details_binding'],actual_output_binding=gpu['raw_binding'],proxy_binding=plan['physical_proxy_binding'],
        parameter_construction_binding=gpu['construction_binding'],independent_readback_binding=record,
        original_execution_plan_binding=c.snapshot(p.NS+'/execution_plan_v1.json')['binding'],
        actual_point_passed=passed,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_solver_calls=0,new_optimizer_updates=0,
        scope='CPU-only analyze existing E470 actual output versus the immutable E463 saved-output proxy and original E346 anchor, using the same E461 coefficients and all original guards. Preserve every gain, numerical worsening and failed metric/physical side; quantify actual/proxy displacement and margin changes. Do not generate a new output/parameter point, rescale, solve, refit a model, run CUDA/model/AD/optimization/training or read sealed holdout. If this single development point passes, retain the need for independent wider-case confirmation and no checkpoint promotion. If it fails, diagnose the saved point without an automatic repair/retry. Parameter-construction rounding is included in the discrepancy and must not be called pure network Hessian curvature.'))
    text='\n'.join(['# E470 同一固定真实参数点与完整原始指标复核','',
        '**真实GPU前向与原始CPU复核已完成；同一固定参数点'+('通过' if passed else '未通过')+'全部原始守卫。**','',
        f'- 原四网络各800次场调用、4窗口、60个唯一提交帧完整结束，13数组已保存。原生成历史/掩码/拼接逐字节读回；源参数、缓冲、对象、版本、options/RNG复核完成，两个原生阶段的进程/Job/物理句柄关闭。owner {out["owner_seconds"]:.3f}秒，GPU worker {gpu["GPU_worker_seconds"]:.3f}秒，CPU复核{review["CPU_seconds"]:.3f}秒。',
        '- 原E46123系数及方向图不变。实际临时GPU参数摘要与E468已经构造的同一参数点完全一致；本次恢复原完整环境配置，并修复阶段Job工厂所有权，没有修正或缩放点。',
        f'- 实际原生指标{review["passed_native173"]}/173、区域{canonical}/42、下限{floors}/1440、OR组{sum(x["passed"] for x in groups)}/7通过；11970物理侧中{len(fail)}侧失败，13680 OR替代项完整核验，原界和科学容差0不变。',
        f'- 原26失败目标有{len(resolved)}项转为通过，原147通过指标保留{len(kept)}项，新增失败{len(new_failures)}项。全部173数值变差项{len(all_worsened)}项均保留，不只汇报改善或是否过界。',
        f'- 实际输出与原已通过代理的最大坐标差{max_error:.12g}，独立fsum平方差{square_error:.12g}。差异包括参数逐次Float64构造舍入及网络非线性，不当作纯网络Hessian测量。',
        '- 本例是单一开发案例的零优化器更新诊断，不是训练或泛化结论；无checkpoint晋升、默认推理修改、sealed holdout或后续GPU自动执行。旧E466/E468/E469停止全部保留。',
        '- 交互说明：用户直接表达“继续按方案推进”即可承接已说明范围，不要求固定口令。不得把禁止自动重试错误扩大为必须更换措辞；若确有范围限制，需说明具体未授权动作。','',
        '下一仅CPU读取现有真实输出与代理，逐项核对收益、退化和原界余量；不自动求解、缩放或重跑真实点。',
        '详情：[原始CPU全部指标](actual_native_and_physical_all_original_gates_v1.json)。',''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    notice='> **2026-10-20 E470真实固定参数点与完整CPU复核已完成**：实际'+str(review['passed_native173'])+'/173指标、'+str(canonical)+'/42区域、'+str(floors)+'/1440下限、'+str(sum(x['passed'] for x in groups))+'/7 OR通过，物理失败'+str(len(fail))+'侧；原26目标转通过'+str(len(resolved))+'、原147保护保留'+str(len(kept))+'、新增失败'+str(len(new_failures))+'。每网络800场/13输出完整，源状态恢复和资源闭；零训练，单例'+('通过' if passed else '未通过')+'，不自动重试。下一仅CPU分析现存真实输出与代理。见[真实结果与全部原界](logs/e470_real_fixed_point_20261020_v2/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        f=ROOT/name;body=f.read_text('utf8');c.require('E470真实固定参数点与完整CPU复核已完成' not in body,'Unique result delivery')
        pos=0 if name=='PROGRESS.md' else body.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        f.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    f=ROOT/'paper-workbench/experiments.md';body=f.read_text('utf8');c.require('| E-470 |' not in body,'Unique actual-point experiment');pos=body.index('| E-469 |')
    row='| E-470 | 单一固定真实参数点与完整原生CPU复核 | 原23系数/800场/4窗60帧/13数组，原173/42/1440/11970/7OR | '+str(review['passed_native173'])+'/173、'+str(canonical)+'/42、'+str(floors)+'/1440，'+str(len(fail))+'物理侧失败；源恢复、资源闭 | [真实结果与原始守卫](../logs/e470_real_fixed_point_20261020_v2/result_summary_zh.md) | 单例零更新'+('通过' if passed else '未通过')+'，不等于训练/泛化准入 | 下一仅CPU比较现存真实输出与代理，不重跑/求解 |\n'
    f.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(r.returncode==0,'Workbench '+action);commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped operational whitespace check')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    binding(gpu['raw_binding']);compile((ROOT/SOURCE).read_bytes(),SOURCE,'exec')
    receipt=p.save('post_delivery_checks_v1.json',dict(status='E470_COMPLETE_ACTUAL_POINT_AND_INDEPENDENT_ORIGINAL_GATE_READBACK_DELIVERED',
        actual_point_passed=passed,independent_readback_binding=record,next_CPU_scope_binding=next_scope,
        result_summary_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],finalizer_binding=c.snapshot(SOURCE)['binding'],
        workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),
        operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],
        original_inputs_coefficients_sources_protected_model_and_manuscript_files_unchanged=True,
        no_automatic_later_GPU_or_training=True))
    c.framework_free();print(json.dumps(dict(status='E470_DELIVERED',passed_native173=review['passed_native173'],actual_point_passed=passed,receipt=receipt)),flush=True)


if __name__=='__main__':main()
