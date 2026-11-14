"""Independent rational readback and delivery of a metadata-only reuse decision."""
from pathlib import Path
from fractions import Fraction as F
import json, os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e566_parameter_information_value_cost_20261020'
SOURCE='assets/finalize_e566_parameter_information_value_cost_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
SOURCES=[SOURCE,'assets/analyze_e566_parameter_information_value_cost_v1.py','assets/retained_case_span_e566_v1.py']


def save(name,value):
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pt','.pth'),'JSON/source delivery never opens map/array/model content')
    sys.addaudithook(audit)
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']:e.check(b)
    for k in ('retained_map_bound_binding','route_decision_binding','next_scope_binding'):e.check(done[k])
    bound=e.read(done['retained_map_bound_binding']['path']);cost=e.read(done['route_decision_binding']['path']);scope=e.read(done['next_scope_binding']['path'])
    e.require(done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30 and not done['arrays_or_maps_read'],'Original CPU90s/2GiB metadata-only completion')
    zeros=('new_GPU_calls','new_AD_calls','new_solver_calls','new_parameter_directions','new_parameter_points','new_coefficients','optimizer_updates')
    for row in (done,cost,scope):e.require(all(row[k]==0 for k in zeros),'No new scientific execution in assessment or selected design scope')
    for b in scope['input_bindings']:e.check(b)
    old=e.read(bound['input_old_span_binding']['path']);shared=e.read(bound['input_shared_review_binding']['path']);ref=e.read(bound['input_fourth_reference_binding']['path'])
    gram=e.read(old['input_Gram_binding']['path']);third=e.read(old['input_third_reference_binding']['path'])
    e.require(old['only_saved_binary_vectors_and_declared_stable_arithmetic_enclosures'] and shared['full_SHAs_verified'] and not shared['prefix_only']
        and shared['original_handles_closed'] and ref['full_raw_SHA_and_named_verified'] and not ref['prefix_only'] and ref['original_handle_closed'],'Previously admitted full stored arithmetic evidence')
    N=ref['coordinates'];n=F(ref['normalizer'])
    e.require(N==shared['coordinates']==third['coordinates']==156042224 and n>0 and ref['direction_sign']==-1,'Canonical coordinates and fourth sign/normalizer')
    e.require((F(ref['rounded_source_sum_squared_norm'])+F(ref['source_sum_norm_arithmetic_allowance']))/n**2<4,'Unrounded quotient norm below2')
    e.require(all(F(gram['products'][j])+F(gram['arithmetic_allowances'][j])<4 for j in (0,2))
        and F(third['rounded_direction_squared_norm'])+F(third['norm_arithmetic_allowance'])<4,'Old three vector norms below2')
    # Recompute from primitive metadata, without importing the original proof helper.
    round_error=F(2,2**53)+F(N,2**1075)
    cross=[(abs(F(shared['products'][f'rounded_sum_d{j}']))+F(shared['arithmetic_allowances'][f'rounded_sum_d{j}']))/n+2*round_error for j in range(3)]
    rows=[F(old['three_Gram_Gershgorin_row_lower_exact'][j])-cross[j] for j in range(3)]
    rows += [F(ref['rounded_direction_squared_norm'])-F(ref['norm_arithmetic_allowance'])-sum(cross,F(0))]
    L=min(rows);e.require(L>0,'Full4 Gram strictly positive')
    products=[F(shared['products'][f'Scott_d{j}']) for j in range(3)]+[F(ref['case_adjoints'][0])]
    errors=[F(shared['arithmetic_allowances'][f'Scott_d{j}']) for j in range(3)]+[F(ref['case_arithmetic_allowances'][0])]
    normlow=F(shared['products']['Scott_norm2'])-F(shared['arithmetic_allowances']['Scott_norm2'])
    numerator=sum(((abs(p)+a)**2 for p,a in zip(products,errors)),F(0));projection=numerator/L
    outside=normlow-projection;fraction=outside/normlow
    wants={'four_Gram_minimum_eigenvalue_lower_exact':L,'fourth_rounding_error_norm_upper_exact':round_error,
        'retained_case_squared_norm_lower_exact':normlow,'inside_span_squared_norm_upper_exact':projection,
        'outside_span_squared_norm_lower_exact':outside,'outside_span_squared_norm_fraction_lower_exact':fraction}
    e.require(all(F(bound[k])==v for k,v in wants.items()) and rows==list(map(F,bound['four_Gram_Gershgorin_row_lower_exact']))
        and cross==list(map(F,bound['fourth_cross_inner_product_absolute_upper_exact']))
        and products==list(map(F,bound['actual_four_pairings_exact'])) and errors==list(map(F,bound['actual_four_pairing_allowances_exact'])),'Independent exact rational reconstruction')
    e.require(F(8995,10000)<fraction<F(90,100) and bound['true_network_derivative_error_not_certified']
        and bound['new_mixed5_functional_response_on_retained_map_unknown'],'At least89.95 percent stored squared norm; no derivative/target claim')
    summary=e.read('logs/e557_two_case_native4_parameter_vjp_20261020/shared_current_parameter_information_summary_v1.json')
    maps=[x['map_row'] for x in summary['case_maps']]
    e.require(maps==[bound['retained_map_row'],bound['paired_Wayne_map_row']] and ref['source_gradient_bindings']==[x['binding'] for x in maps]
        and ref['source_gradient_named_digests']==[x['named_digest'] for x in maps],'Same original retained case maps and actual full reference')
    for row in maps:e.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Retained original map stat identity only')
    prior='logs/e565_two_case_mixed5_output_cotangent_20261020_r2'
    seed=e.read(cost['current_mixed_output_seed_binding']['path']);receipt=e.read(prior+'/post_delivery_check_v1.json')
    e.require(receipt['output_seed_admitted'] and receipt['actual_execution_complete'] and seed['fixed_point_state_hash']==summary['fixed_point_state_hash'],'Original actual admission at unchanged E521')
    # Reconcile metadata used here to prior delivered receipts, without opening raw payload bindings.
    checked=0
    for prefix in (prior,'logs/e557_two_case_native4_parameter_vjp_20261020','logs/e561_shared_gradient_two_case_response_20261020','logs/e558_shared_parameter_three_direction_span_20261020'):
        previous=e.read(prefix+'/post_delivery_check_v1.json');by_path={b['path']:b for b in previous['bindings']}
        for b in done['input_bindings']:
            if b['path'] in by_path:e.require(by_path[b['path']]==b,'Previously delivered metadata unchanged');checked+=1
    pairs=cost['actual_four_existing_joint_pairings'];e.require(len(pairs)==len(seed['combined_JVP_pairs'])==4,'All four actual mixed5 pairings')
    for a,b in zip(pairs,seed['combined_JVP_pairs']):
        e.require(F(a['actual_exact'])==F(b['output_AD_exact_product']) and F(a['rounded_coefficient_expectation_exact'])==F(b['expected_exact'])
            and a['original_agreement_limit']==b['numeric_limit'] and abs(F(a['actual_exact']))<=F(a['original_agreement_limit'])
            and abs(F(a['actual_exact'])-F(a['rounded_coefficient_expectation_exact']))<=F(a['original_agreement_limit']),'Original residuals and resolution scales preserved')
    route=cost['recommended_route'];deferred=cost['deferred_new_mixed5_gradient_route']
    vjp=e.read('logs/e557_two_case_native4_parameter_vjp_20261020/actual_outcome_v1.json');jvp=e.read('logs/e561_shared_gradient_two_case_response_20261020/actual_outcome_v1.json')
    e.require(route['future_parameter_VJPs']==route['future_new_gradient_map_exports']==0 and route['future_two_case_JVPs']==2
        and deferred['historical_parameter_VJP_owner_seconds']==vjp['owner_seconds']==cost['conditional_historical_owner_saving_seconds']
        and route['historical_comparable_reference_and_two_JVP_owner_seconds']==jvp['owner_seconds']
        and cost['conditional_avoided_new_raw_bytes']==sum(x['binding']['bytes'] for x in maps)==2496675584
        and cost['costs_are_historical_comparators_not_predictions_or_guarantees'],'Measured historical comparator, no promised duration or executed batch')
    e.require(scope['source_map_row']==maps[0] and scope['paired_old_Wayne_map_row']==maps[1] and scope['status']=='CPU_ONLY_DESIGN_ONE_REUSE_MAP_TWO_CASE_RESPONSE_CHECK'
        and scope['automatic_retries']==scope['new_parameter_VJPs']==0 and not cost['current_GPU_or_new_gradient_batch_authorized'],'Selected next scope onlyCPU design exactly one retained candidate')
    verified=save('independent_rational_and_metadata_readback_v1.json',dict(status='PASS_E566_INDEPENDENT_RETAINED_MAP_AND_COST_REVIEW',
        input_completion_binding=e.binding(NS+'/CPU_completion_v1.json'),exact_reconstructed_fields={k:str(v) for k,v in wants.items()},
        four_Gram_minimum_eigenvalue_lower=float(L),outside_squared_norm_fraction_lower=float(fraction),prior_delivered_metadata_bindings_reconciled=checked,
        full_parameter_or_output_data_read=False,retained_map_identity_only=True,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,
        new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        new_mixed5_response_UNKNOWN=True,finite_quality_improvement_UNKNOWN=True))
    lines=['# E566：优先复用已保存梯度，避免立即追加回传','',
        '**CPU收益成本评估与独立有理数复核完成：已有Scott单案例梯度至少89.95%的平方范数位于当前四个方向张成空间之外。下一步优先设计这张旧图的双案例响应检查，暂缓新mixed5参数梯度采集。**','',
        '这张图来自E557同E521的Scott native4参数回传，在两案例求和前已单独保存。它不是E565的新mixed5参数梯度。当前只是复用已准入完整扫描的JSON记录及源代码；未读大图或输出数组，未构造新方向。','',
        '## 独立复核','',
        '| 检查 | 结果 |','|---|---|',
        '| 当前四方向Gram最小特征值下界 | {:.16g} |'.format(float(L)),
        '| Scott图在四方向空间外的平方范数比例下界 | {:.12%} |'.format(float(fraction)),
        '| 方法 | 原完整稳定内积、第四方向实际舍入关系、Gershgorin与投影范数界；独立精确有理数重算 |',
        '| 本轮读取/执行 | 仅JSON与源代码；两原图只检查文件身份；0数组/图内容、0AD/GPU/求解/新方向/点/更新 |','',
        '上述界限适用于保存的Float64向量及声明的算术误差，不是真实网络导数误差证书。参数向量确有旧四方向之外的分量，并不保证新mixed5目标对它有响应、响应列独立、全部条件可行，或有限参数点质量提升。四个旧mixed5实测配对都低于原一致性尺度；不把微小非零舍入残差当成有用新响应。','',
        '## 最小成本路线','',
        '| 路线 | 新参数VJP | 后续案例JVP | 新原始梯度导出 |','|---|---:|---:|---:|',
        '| 优先：复用已保存Scott图 | 0 | 2 | 0 |','| 暂缓：重新采集mixed5双案例梯度后测响应 | 2 | 2 | 2,496,675,584字节 |','',
        '历史E557双案例回传及复核用时{:.3f}秒（约{:.2f}分钟）；E561完整参考加双案例JVP为{:.2f}秒（约{:.2f}分钟）。复用路线可能避免前一个阶段和约2.50GB新原始图导出。这是历史比较，不是新任务耗时或节省保证。'.format(vjp['owner_seconds'],vjp['owner_seconds']/60,jvp['owner_seconds'],jvp['owner_seconds']/60),
        '旧图仍需未来完整读取、原SHA/命名/EOF/身份检查及实际舍入方向参考，不能直接以理论负平方根替代实际伴随参考。两案例均需自身旧native4伴随核验，并另外测新mixed5五项/联合配对和全部原保护响应。','',
        '## 下一范围','',
        '下一步仅CPU、JSON/源代码设计这一张保留Scott图的最小双案例响应检查：固定数学来源与归一化配方、完整参考先于GPU、两例旧native4自身伴随以及新mixed5和原完整合同的分离核验。保留13原量/9切向、生成20帧历史、每例173指标与全部物理/下限/局部/OR条件。当前没有执行计划准入或新GPU调用。',
        '若未来这一个候选没有可分辨的目标响应，则停止该复用分支并重新评估成本，不自动轮换其他图、再回传、重新拟合旧四列、生成参数点或训练。',
        '**质量仍为Scott173/173、Wayne75/173。本轮发现的是可复用的参数信息，尚未获得质量改善。**','',
        '[精确界限](retained_Scott_information_outside_four_direction_span_v1.json) · [成本决策](minimum_parameter_information_routes_and_decision_v1.json) · [独立复核](independent_rational_and_metadata_readback_v1.json) · [下一CPU设计范围](next_CPU_retained_case_map_response_design_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E566保留梯度收益成本复核完成**：已保存Scott图至少89.95%平方范数在当前四方向空间外，独立精确复核通过；优先复用，可能避免历史约19分钟双VJP及2.50GB新图导出，非耗时保证。新mixed5响应仍未知；本轮仅JSON/源码、0图读取/AD/GPU/更新，质量173/75保持。下一仅CPU单图双案例响应设计。见[评估记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E566保留梯度收益成本复核完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-566 |' not in raw and raw.count(b'| E-565r2 |')==1,'Fresh experiment row')
    row=('| E-566 | 保留Scott图参数信息与采集成本 | 完整旧Gram/内积及第四方向舍入关系，独立有理数复核 | 至少89.95%平方范数在四方向外；优先0新VJP复用路线，0图内容读取/GPU | [评估记录](../'+NS+'/result_summary_zh.md) | 限保存向量；新mixed5响应/有限质量未知，质量173/75不变 | 下一仅CPU单图双案例响应设计，不自动梯度批次 |')
    path.write_bytes(raw.replace(b'| E-565r2 |',(row+nl).encode('utf8')+b'| E-565r2 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS+SOURCES);e.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+SOURCES
    save('post_delivery_check_v1.json',dict(status='PASS_E566_RETAINED_INFORMATION_COST_ASSESSMENT_DELIVERED',bindings=[e.binding(p) for p in files],
        independent_binding=verified,next_scope_binding=done['next_scope_binding'],workbench_update=update,workbench_check=check,diff_check=diff,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        arrays_or_maps_read=False,new_gradient_batch_started=False,training_admitted=False,manuscript_or_default_changed=False))
    print(json.dumps(dict(status='PASS_E566_DELIVERY',outside_squared_norm_fraction_lower=float(fraction),new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
