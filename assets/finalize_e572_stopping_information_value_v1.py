"""Independent arithmetic and source review of a scientific stopping decision."""
from pathlib import Path
from fractions import Fraction as F
import json,math,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e572_stopping_information_value_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e572_stopping_information_value_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.npy','.tar','.pt','.pth'),'Independent stopping review never opens scientific payload arrays/maps')
    sys.addaudithook(audit)
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done[k] for k in ('residual_bound_binding','attribution_binding','decision_binding','next_scope_binding')]:e.check(b)
    bound=e.read(done['residual_bound_binding']['path']);att=e.read(done['attribution_binding']['path']);decision=e.read(done['decision_binding']['path']);scope=e.read(done['next_scope_binding']['path'])
    e.require(done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30 and not done['arrays_or_maps_read'] and not done['new_execution_plan_issued'],'Bounded source/JSON analysis only')
    for row in (done,bound,att,decision,scope):e.require(all(row[k]==0 for k in a.ZERO),'No scientific execution or new parameters in stopping decision')
    shared=e.read(a.PATHS['shared_review']);h=e.read(a.PATHS['shared_reference']);s=e.read(a.PATHS['retained_reference']);maps=e.read(a.PATHS['maps']);hp=e.read(a.PATHS['shared_plan']);sp=e.read(a.PATHS['retained_plan'])
    e.require(h['source_gradient_bindings']==s['source_gradient_bindings']==[r['map_row']['binding'] for r in maps['case_maps']]
        and bound['original_case_maps']==[r['map_row'] for r in maps['case_maps']] and hp['named_layout']==sp['named_layout'],'Same saved original sources and canonical layout')
    registry_path='logs/e569_retained_Scott_two_case_response_20261020/saved_five_column_two_case_response_registry_v1.json';registry=e.read(registry_path)
    for case in registry['cases']:
        e.require(case['columns'][3]['column']=='current_shared_native4_negative_rounded_sum_gradient'
            and case['columns'][4]['column']=='current_retained_Scott_native4_negative_gradient'
            and case['columns'][3]['rounded_direction_named_digest']==h['rounded_direction_named_digest']
            and case['columns'][4]['rounded_direction_named_digest']==s['rounded_direction_named_digest'],'Actual two rounded vectors are registered current directions')
    recipe_paths=['assets/shared_gradient_reference_e560_v1.py','assets/retained_Scott_reference_e568_v1.py','assets/current_gradient_reference_e550_v1.py']
    extra=[e.binding(x) for x in recipe_paths]
    e.require('def rounded_direction(first,second,normalizer):return -(first+second)/normalizer' in (ROOT/recipe_paths[0]).read_text('utf8')
        and 'def rounded_direction(first,normalizer):return -first/normalizer' in (ROOT/recipe_paths[1]).read_text('utf8')
        and 'def rounded_direction(value,normalizer):return -value/normalizer' in (ROOT/recipe_paths[2]).read_text('utf8'),'Original measured arithmetic definitions, no source mixing')
    e.require(shared['full_SHAs_verified'] and not shared['prefix_only'] and shared['original_handles_closed']
        and all(x['full_raw_SHA_and_named_verified'] and not x['prefix_only'] and x['original_handle_closed'] for x in (h,s)),'Full original scans, not newly read maps')
    e.require(abs(F(h['rounded_source_sum_squared_norm'])-F(shared['products']['rounded_sum_norm2']))<=F(h['source_sum_norm_arithmetic_allowance'])+F(shared['arithmetic_allowances']['rounded_sum_norm2']),'Full shared-sum norm consistency')
    for i,k in enumerate(('Scott_norm2','Wayne_norm2')):
        e.require(abs(F(s['source_squared_norms'][i])-F(shared['products'][k]))<=F(s['source_norm_arithmetic_allowances'][i])+F(shared['arithmetic_allowances'][k]),'Same full source norms')
    nH=F(h['normalizer']);nS=F(s['normalizer']);N=s['coordinates']
    e.require(N==h['coordinates']==shared['coordinates']==156042224 and nH>0 and nS>0 and h['direction_sign']==s['direction_sign']==-1,'Same negative quotients and coordinates')
    e.require((F(h['rounded_source_sum_squared_norm'])+F(h['source_sum_norm_arithmetic_allowance']))<4*nH**2
        and F(s['source_squared_norms'][0])+F(s['source_norm_arithmetic_allowances'][0])<4*nS**2,'Exact quotient norms below2')
    low2=F(shared['products']['rounding_low_norm2'])+F(shared['arithmetic_allowances']['rounding_low_norm2'])
    root=F(bound['source_add_remainder_norm_upper_exact']);delta=F(1,2**52)+F(N,2**1075)
    e.require(root>=0 and root**2>=low2 and F(bound['source_add_remainder_squared_norm_upper_exact'])==low2,'Rational upper source-add remainder norm')
    residual=root+(nH+nS)*delta;normlow=F(s['source_squared_norms'][1])-F(s['source_norm_arithmetic_allowances'][1]);fraction=residual**2/normlow
    e.require(F(bound['each_quotient_rounding_norm_error_upper_exact'])==delta and F(bound['distance_to_existing_span_norm_upper_exact'])==residual
        and F(bound['Wayne_squared_norm_lower_exact'])==normlow and F(bound['outside_span_squared_norm_fraction_upper_exact'])==fraction
        and 0<fraction<F(1,10**29),'Independent exact triangle/residual upper-bound arithmetic')
    e.require(bound['upper_bound_not_claim_of_exact_linear_dependence'] and bound['parameter_residual_small_does_not_bound_JVP_without_Jacobian_operator_bound']
        and bound['does_not_prove_response_column_redundant'],'No zero-residual or network-response extrapolation')
    proof=e.read(a.PREV+'/exact_necessary_conjunction_obstruction_v1.json');old=e.read(a.PATHS['previous_proof']);details=e.read(a.PREV+'/actual_six_condition_semantics_and_rounding_v1.json')['support_details']
    negative=positive=F(0);by_case=[F(0),F(0)]
    for row in details:
        v=F(row['proof_weight_exact'])*F(row['current_slack_exact']);by_case[row['case_index']]+=v
        if v<0:negative+=v
        else:positive+=v
    e.require(att['support_details']==details and F(att['weighted_failed_negative_slacks_exact'])==negative and F(att['weighted_passed_nonnegative_slacks_exact'])==positive
        and negative+positive==F(att['weighted_total_exact'])==F(proof['weighted_constant_exact']) and att['case_contributions_exact']==list(map(str,by_case)),'Independent exact six-condition slack balance')
    old_ids={r['row_id'] for r in old['support_rows']};new_ids={r['row_id'] for r in proof['support_rows']}
    e.require(att['retained_old_support_row_ids']==sorted(old_ids&new_ids) and att['removed_old_support_row_ids']==sorted(old_ids-new_ids)
        and att['added_current_support_row_ids']==sorted(new_ids-old_ids),'Original certificate support change, not improvement in a comparable scalar')
    for name,row in decision['historical_costs'].items():
        e.check(row['binding']);original=e.read(row['binding']['path']);e.require(row['owner_seconds']==original['owner_seconds'] and not original['errors'],'Measured historical owner costs only')
    discovery_path=a.PREV+'/numerical_proof_support_discovery_v1.json';db=e.binding(discovery_path);extra.append(db)
    prior=e.read(a.PREV+'/post_delivery_check_v1.json');e.require(db in prior['bindings'] and decision['historical_costs']['five_column_CPU_proof']['solver_seconds']==e.read(discovery_path)['solver_seconds'],'Original delivered solver timing metadata')
    # Reconcile newly used recipe sources to the original delivered plans, without payload rehashes.
    reconciled=[]
    for folder in ('logs/e561_shared_gradient_two_case_response_20261020','logs/e568_retained_Scott_pipeline_preparation_20261020'):
        receipt=e.read(folder+'/post_delivery_check_v1.json');known={r['path']:r for r in receipt['bindings']}
        for b in extra:
            if b['path'] in known:e.require(known[b['path']]==b,'Original delivered arithmetic source unchanged');reconciled.append(b['path'])
    original_source_rows={r['binding']['path']:r['binding'] for r in sp['sources']}
    for b in extra:
        if b['path'] in original_source_rows:e.require(b==original_source_rows[b['path']],'Actual plan bound arithmetic source')
    e.require(decision['status']=='STOP_AUTOMATIC_LOCAL_COLUMN_EXPANSION_REORIENT_TO_END_TO_END_QUALITY_TEST_DESIGN'
        and decision['no_new_gradient_or_GPU_execution_plan_issued'] and decision['no_new_mixed6_output_seed_created'] and decision['no_automatic_retry_or_candidate_rotation']
        and scope['status']=='CPU_ONLY_DESIGN_MINIMUM_END_TO_END_QUALITY_TEST_OR_STOP' and scope['automatic_retries']==0,'Concrete branch stop and next CPU design only')
    verified=a.save('independent_stopping_decision_readback_v1.json',dict(status='PASS_E572_ORIGINAL_ARITHMETIC_COST_AND_SCIENTIFIC_STOP_DECISION',
        input_completion_binding=e.binding(NS+'/CPU_completion_v1.json'),additional_original_source_bindings=extra,prior_delivered_recipes_reconciled=reconciled,
        exact_residual_norm_upper=str(residual),exact_outside_squared_norm_fraction_upper=str(fraction),weighted_current_slack_exact=str(negative+positive),
        no_parameter_residual_to_network_response_extrapolation=True,no_new_execution_plan=True,automatic_local_expansion_stopped=True,**a.ZERO))
    publish(done,bound,att,decision,verified)


def publish(done,bound,att,decision,verified):
    costs=decision['historical_costs'];fraction=bound['outside_span_squared_norm_fraction_upper']
    lines=['# E572：结束自动扩方向循环，下一回到有限质量检验设计','',
        '**当前决定：停止重复拟合现有五列，也不自动轮换Wayne旧图、生成六项新种子或追加梯度批次。下一步仅CPU设计一个直接检验有限输出质量的最小实验，明确假设、基线、完整验收与停止条件。**','',
        '这结束的是当前局部方向扩张分支，不是宣称研究方法或整个参数空间无效。当前没有启动任何新的计算执行计划。','',
        '## 已获得的价值与仍未解决的问题','',
        '复用已存Scott图确实避免了新参数回传，并取得原四方向之外的实测响应，保存响应秩从4到5。但原质量仍Scott173/173、Wayne75/173；六条原始必要条件又形成五列精确局部矛盾。信息增加和质量改善是两个结论，不能混为一谈。',
        '旧四列与新五列的证据涉及不同Scott保护条件。不同证据的权重、负常数大小不能作为质量进展比较，也不能把权重当作因果重要性排序。已通过的保护和面部下界继续保留，没有放宽科学门槛。','',
        '## 为什么不直接再测Wayne旧图','',
        '完整旧记录提供`h=RN(gScott+gWayne)`及精确加法余项low；已测方向是`dH=RN(-h/nH)`、`dS=RN(-gScott/nS)`。因此可用两个已有方向的已知代数缩放`-nH*dH+nS*dS`近似gWayne，不需要拟合新系数或构造向量。',
        '独立有理数复核得到：与这个已有方向空间中向量的距离范数上界约 **{:.12g}**，空间外平方范数占比上界约 **{:.12g}**。本轮只读JSON/源码，未重读大图。'.format(bound['distance_to_existing_span_norm_upper'],fraction),
        '**这不是精确线性相关证明，也不是网络JVP接近零的上界。** 未知网络Jacobian可能放大参数残差；这里的决策仅是：没有证据支持再为这个候选购买一轮实测，故先延后，而不是把小数当零。','',
        '## 已测成本与路线决策','',
        '| 已完成任务 | owner耗时 |','|---|---:|',
        '| 原双案例参数VJP及复核 | {:.2f}分钟 |'.format(costs['old_two_VJP']['owner_seconds']/60),
        '| 合成方向完整参考与两JVP | {:.2f}分钟 |'.format(costs['old_shared_two_JVP']['owner_seconds']/60),
        '| 本次Scott复用方向完整参考与两JVP | {:.2f}分钟 |'.format(costs['retained_Scott_two_JVP']['owner_seconds']/60),
        '| 五列CPU必要条件检查 | {:.3f}秒，其中求解器{:.3f}秒 |'.format(costs['five_column_CPU_proof']['owner_seconds'],costs['five_column_CPU_proof']['solver_seconds']),'',
        '这些是历史实测比较，不是未来耗时保证。多一条方向可以推翻旧证据，但并未自动接近满足完整质量要求；因此不能仅因证据支持行变化就再启动约19分钟的采集。','',
        '| 路线 | 当前决定 |','|---|---|','| 继续调现有五列系数 | 停止：冻结局部模型已有精确矛盾 |',
        '| 自动轮换剩余Wayne旧图 | 延后：参数残差上界很小，尚无新响应收益证据 |',
        '| 自动生成mixed6输出种子和新VJP/JVP批次 | 停止自动扩张 |',
        '| 放松Scott/面部保护，或宣称全方法不可能 | 不接受：原条件保持，现有结论只限局部模型 |',
        '| 先设计最小有限质量实验 | 下一仅CPU设计，直接面向质量问题 |','',
        '## 下一CPU设计必须交付什么','',
        '只使用现有两案例及原有限输出/固定点记录的JSON与源代码，提出一个可证伪的质量假设、基线/对照、完整验收、可复用证据、真正缺失的信息与成本、明确停止规则。不能用导数下降或秩增加代替有限质量改善，也不能将重叠指标当独立样本。',
        '本轮不选择步长或生成参数点；下一设计也不创建新种子/方向/点/系数、求解、启动GPU或训练，不签发可执行GPU计划。若无法提出有价值且成本合理的检验，就记录科学停止决定，而不是自动回到扩方向循环。',
        '**当前无需GPU。本轮0数组/大图读取、0AD/求解器/新点/更新；质量仍173/75。**','',
        '[参数残差界](retained_Wayne_near_existing_span_bound_v1.json) · [六条件权衡](six_condition_tradeoff_and_evidence_boundary_v1.json) · [成本和停止决策](mainline_information_value_and_local_expansion_stop_v1.json) · [独立复核](independent_stopping_decision_readback_v1.json) · [下一CPU实验设计范围](next_CPU_minimum_end_to_end_quality_test_design_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E572停止自动局部扩方向决策完成**：剩余Wayne图相对已测两方向的参数残差占比仅有约7.45e-32上界，非精确依赖或网络响应界；原五列已精确受阻，停止同列系数搜索和自动轮换/新混合梯度批次。0大图读取/GPU/AD/求解，质量173/75不变；下一仅CPU最小有限质量实验设计。见[科学决策]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E572停止自动局部扩方向决策完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';e.require(b'| E-572 |' not in raw and raw.count(b'| E-571 |')==1,'Fresh ledger')
    row=('| E-572 | 局部扩方向停止及信息成本决策 | 旧Wayne图两已有方向残差上界/原六条件/历史成本 | 停止自动系数搜索和梯度轮换，下一转有限质量实验CPU设计；0GPU/AD/大图读取 | [科学决策](../'+NS+'/result_summary_zh.md) | 参数小残差非网络响应界，局部受阻非全方法无效 | 下一仅CPU最小端到端质量检验设计或科学停止 |')
    path.write_bytes(raw.replace(b'| E-571 |',(row+nl).encode('utf8')+b'| E-571 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[SOURCE,a.SOURCE]);e.require('broken links     : 0' in update['stdout'],'Workbench zero broken links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE,a.SOURCE]
    a.save('post_delivery_check_v1.json',dict(status='PASS_E572_LOCAL_EXPANSION_STOPPING_DECISION_DELIVERED',bindings=[e.binding(p) for p in files],independent_binding=verified,next_scope_binding=done['next_scope_binding'],
        local_column_expansion_stopped=True,new_ready_GPU_plan_issued=False,training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff,**a.ZERO))
    print(json.dumps(dict(status='PASS_E572_DELIVERY',automatic_local_column_expansion='STOP',new_GPU_calls=0,new_AD_calls=0,broken_links=0)))


if __name__=='__main__':main()
