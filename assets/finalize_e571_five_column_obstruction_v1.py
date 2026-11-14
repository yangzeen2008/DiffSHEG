"""Independent original-response/Cramer admission of one five-column CPU proof."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import permutations,combinations
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e571_five_column_obstruction_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.derive_e571_five_column_proof_v1 import verifier,executor,preparer,VERIFIER,EXECUTOR,PREPARER
NS=p.NS;SOURCE='assets/finalize_e571_five_column_obstruction_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def determinant(matrix):
    n=len(matrix);total=F(0)
    for order in permutations(range(n)):
        term=F((-1)**sum(order[i]>order[j] for i in range(n) for j in range(i+1,n)))
        for i in range(n):term*=matrix[i][order[i]]
        total+=term
    return total


def cramer_proof(rows):
    count=len(rows);p.c.require(0<count<=6 and all(len(r['slack_derivatives_exact'])==5 for r in rows),'At most6 original five-column rows')
    full=[[F(r['slack_derivatives_exact'][j]) for r in rows] for j in range(5)]+[[F(1)]*count];rhs=[F(0)]*5+[F(1)];chosen=None
    for indices in combinations(range(6),count):
        matrix=[full[i] for i in indices];denominator=determinant(matrix)
        if denominator:chosen=(indices,matrix,denominator);break
    p.c.require(chosen is not None,'Unique exact multiplier support')
    indices,matrix,denominator=chosen;weights=[]
    for j in range(count):
        replaced=[r[:] for r in matrix]
        for i,k in enumerate(indices):replaced[i][j]=rhs[k]
        weights.append(determinant(replaced)/denominator)
    residuals=[sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,rows)),F(0)) for j in range(5)]
    constant=sum((w*F(r['constant_exact']) for w,r in zip(weights,rows)),F(0))
    p.c.require(all(w>=0 for w in weights) and sum(weights)==1 and residuals==[F(0)]*5 and constant<0,'Independent original unscaled exact Cramer obstruction')
    return dict(proof_weights_exact=list(map(str,weights)),column_residuals_exact=list(map(str,residuals)),weighted_constant_exact=str(constant),
        support_matrix_determinant_exact=str(denominator),selected_equation_indices=list(indices))


def original_readback(support,weights,bank):
    execution=p.read('logs/e569_retained_Scott_two_case_response_20261020/execution_plan_v1.json');cb=execution['joint_contract_binding'];p.check(cb);contract=p.read(cb['path'])
    rb=p.bind('logs/e569_retained_Scott_two_case_response_20261020/saved_five_column_two_case_response_registry_v1.json');registry=p.read(rb['path'])
    tb=execution['physical_template_binding'];p.check(tb);template=p.read(tb['path'])
    p.c.require(registry['fixed_point_state_hash']==bank['fixed_point_state_hash'] and [r['column'] for r in registry['cases'][0]['columns']]==bank['columns'],'Original common E521 and all five columns')
    raw=[]
    for entry in registry['cases']:
        columns=[]
        for column in entry['columns']:
            p.check(column['response_binding']);r=p.read(column['response_binding']['path']);p.c.require(r['case_id']==entry['case_id'],'Own actual response case');columns.append(r)
        p.c.require(len(columns)==5 and all(x['actual_case_decision']==columns[0]['actual_case_decision'] for x in columns),'All five same-case current decisions')
        raw.append(columns)
    independent=[];details=[]
    for row,weight in zip(support,weights):
        ci=row['case_index'];case=contract['cases'][ci];kind=row['kind'];actual=[];analytic=[];values=[];lineage=None
        for column in raw[ci]:
            if kind in ('native','stricter_local'):
                source=next(x for x in column['native_rows'] if x['metric']==row['metric']);value=F(source['value']);original=next(x for x in case['native173'] if x['metric']==row['metric'])
                p.c.require(source['cap']==original['cap'],'Own original scientific cap')
                bound=F(original['cap']) if kind=='native' else F(row['original_local_cap']);sense='upper';constant=bound-value
                actual.append(-F(source['plus_derivative']));analytic.append(str(-F(source['independent_plus'])))
                branch={k:v for k,v in source['branch'].items() if k!='energy_slope'}
                if row.get('current_branch') is not None:p.c.require(branch==row['current_branch'],'Original current branch')
            else:
                i=row['primitive_index'];source=column['primitive_rows'][i];value=F(source['value']);original=case['physical_primitives'][i]
                p.c.require(source['index']==i and source['key']==original['key'],'Own original physical primitive')
                lineage=template['primitive_rows'][i]['lineage']
                if kind=='floor':sense='lower';bound=F(row['original_floor']['required_raw_floor'])
                else:
                    p.c.require(kind=='physical' and row['original_side_index']//2==i,'Original side identity')
                    sense='upper' if row['original_side_index']%2==0 else 'lower';bound=F(Decimal(original[sense+'_exact']))
                sign=-1 if sense=='upper' else 1;constant=bound-value if sense=='upper' else value-bound
                actual.append(sign*F(source['plus_derivative']));analytic.append(str(sign*F(source['independent_plus'])))
            p.c.require(constant==F(row['constant_exact']),'Original exact current margin');values.append(value)
        p.c.require(all(v==values[0] for v in values) and actual==list(map(F,row['slack_derivatives_exact'])),'Actual support equals all five original measured responses')
        independent.append(dict(row,slack_derivatives_exact=analytic))
        details.append(dict(row_id=row['row_id'],case_index=ci,case_id=registry['cases'][ci]['case_id'],kind=kind,metric_or_primitive=row.get('metric',row.get('primitive_key')),
            current_value=float(values[0]),current_value_exact=str(values[0]),bound_sense=sense,original_bound=float(bound),original_bound_exact=str(bound),current_slack=float(F(row['constant_exact'])),
            current_slack_exact=row['constant_exact'],proof_weight_exact=weight,proof_weight=float(F(weight)),weighted_slack_exact=str(F(weight)*F(row['constant_exact'])),
            slack_derivatives=list(map(float,actual)),current_native_branch=row.get('current_branch'),primitive_lineage=lineage))
    return independent,details,[cb,rb,tb]


def main():
    p.c.framework_free();out=p.read(NS+'/actual_outcome_v1.json');plan=p.read(NS+'/execution_plan_v1.json');worker=p.read(NS+'/CPU_worker_result_v1.json')
    for path,text in ((VERIFIER,verifier()),(EXECUTOR,executor()),(PREPARER,preparer())):p.c.require((ROOT/path).read_text('utf8')==text,'Exact reproducible five-column source derivation')
    for b in plan['input_bindings']:p.check(b)
    token=p.read(NS+'/run_consumed_v1.json');p.check(token['plan_binding']);owned=p.read(NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(owned['owned_cleanup']) and out['new_solver_calls']==1 and out['owner_seconds']<120
        and all(out[k]==0 for k in ('new_GPU_calls','new_coefficients','new_parameter_points','optimizer_updates')),'One original bounded CPU proof call and resources closed')
    p.check(worker['numerical_discovery_binding']);consumed=p.read(NS+'/solver_call_consumed_v1.json')
    p.c.require(consumed['actual_call_index']==consumed['maximum_solver_calls']==1 and consumed['owner_nonce']==token['nonce'],'Exactly one consumed solver call')
    p.c.require(plan['solver_seconds']==plan['protocol']['options']['time_limit']==20 and worker['CPU_seconds']<90 and worker['CPU_peak_RSS_bytes']<2<<30,'Actual unchanged20s solver/90s worker/2GiB bounds')
    proc=owned['owned_cleanup']['popen_close']['original_process'];exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']));guard_exits=[]
    for mode,condition in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
        guard=p.read(p.PREP+'/'+mode+'_owned_outcome_v1.json');result=p.read(p.PREP+'/'+mode+'_guard_result_v1.json');descriptor=p.read(p.PREP+'/'+mode+'_guard_token_v1.json')
        p.c.require(not guard['errors'] and guard['resources_closed'] and p.closed(guard['owned_cleanup']) and result['condition']==condition and result['solver_calls']==0
            and descriptor['owner_deadline_ns']-descriptor['owner_start_ns']==120*10**9,'Real shared CPU STOP/deadline and cleanup')
        proc=guard['owned_cleanup']['popen_close']['original_process'];guard_exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    save=lambda name,value:p.save(ROOT/NS,name,value)
    proof=None;details=[];extra_bindings=[];scientific=[];independent_result=None;independent_reason=None
    if worker['exact_proof_binding']:
        p.check(worker['exact_proof_binding']);proof=p.read(worker['exact_proof_binding']['path']);bank=p.read(plan['exact_contract_binding']['path']);support=[bank['conjunction_rows'][i] for i in proof['support_indices']]
        p.c.require(out['status']==worker['status']=='EXACT_SAVED_LOCAL_MODEL_OBSTRUCTION' and support==proof['support_rows'],'Admitted original support from full contract')
        original=cramer_proof(support)
        p.c.require(all(original[k]==proof[k] for k in ('proof_weights_exact','column_residuals_exact','weighted_constant_exact')),'Independent Cramer equals original Gaussian proof')
        independent_rows,details,extra_bindings=original_readback(support,proof['proof_weights_exact'],bank)
        try:independent_result=cramer_proof(independent_rows)
        except ValueError as exc:independent_reason=str(exc)
        verified=save('independent_original_and_output_geometry_proof_readback_v1.json',dict(status='PASS_E571_ORIGINAL_ROWS_AND_INDEPENDENT_CRAMER',
            actual_proof_binding=worker['exact_proof_binding'],original_saved_columns_Cramer_proof=original,independent_output_geometry_columns_Cramer_proof=independent_result,
            independent_output_geometry_obstruction_passed=independent_result is not None,independent_geometry_reason_if_not_passed=independent_reason,
            independent_formula_support_rows=independent_rows,support_details=details,original_process_exit_fact=exit_fact,original_guard_process_exit_facts=guard_exits,
            all_original_AND_and_OR_preserved=True,new_solver_calls=0,true_network_derivative_error_not_bounded=True,no_finite_or_full_space_impossibility_claim=True))
        rounded=[F(float(F(w))) for w in proof['proof_weights_exact']]
        semantics=save('actual_six_condition_semantics_and_rounding_v1.json',dict(status='CPU_ONLY_SIX_ORIGINAL_CONDITIONS_ATTRIBUTION',support_details=details,
            exact_proof_weights=proof['proof_weights_exact'],exact_violation_combination=str(-F(proof['weighted_constant_exact'])),rounded_Float64_weights_exact=list(map(str,rounded)),
            Float64_weight_sum_exact=str(sum(rounded)),Float64_weighted_slack_exact=str(sum((w*F(r['constant_exact']) for w,r in zip(rounded,support)),F(0))),
            Float64_weight_column_residuals_exact=[str(sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(rounded,support)),F(0))) for j in range(5)],
            rounding_residuals_not_filled_zero=True,source_case_caps_and_physical_lower_sense_preserved=True,no_new_output_or_parameter_cotangent=True,
            not_unique_cause_or_full_space_explanation=True))
        oldp='logs/e563_four_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json';previous=p.read(oldp)
        old_ids={r['row_id'] for r in previous['support_rows']};new_ids={r['row_id'] for r in proof['support_rows']}
        comparison=save('previous_four_and_current_five_column_support_comparison_v1.json',dict(status='CPU_ONLY_ORIGINAL_CERTIFICATE_SUPPORT_COMPARISON',
            original_four_column_proof_binding=p.bind(oldp),current_five_column_proof_binding=worker['exact_proof_binding'],retained_row_ids=sorted(old_ids&new_ids),
            removed_old_support_row_ids=sorted(old_ids-new_ids),added_current_support_row_ids=sorted(new_ids-old_ids),
            rank_increased_and_new_target_response_measured=True,current_full_contract_still_obstructed_in_saved_five_column_model=True,
            change_of_support_is_not_a_unique_causal_explanation=True,no_new_solver_or_gradient_proposed_here=True))
        scientific=[worker['exact_proof_binding'],verified,semantics,comparison]+extra_bindings
    else:
        p.c.require(out['status']==worker['status']=='UNDECIDED_NO_EXACT_OBSTRUCTION','No certificate means UNDECIDED, never feasible')
        verified=save('independent_undecided_readback_v1.json',dict(status='PASS_ORIGINAL_CPU_UNDECIDED_READBACK',reason=worker['reason_if_undecided'],no_feasibility_claim=True,
            original_process_exit_fact=exit_fact,guard_process_exit_facts=guard_exits,new_solver_calls=0));scientific=[verified]
    next_scope=save('next_CPU_five_column_stopping_and_information_decision_scope_v1.json',dict(status='CPU_ONLY_STOPPING_AND_INFORMATION_BENEFIT_COST_DECISION',
        input_bindings=[p.bind(NS+'/actual_outcome_v1.json'),plan['exact_contract_binding']]+scientific,
        scope=('CPU-only assess the exact original six-condition five-column obstruction and compare previous four-column certificate/support, already observed target response, costs and same-point saved information. Stop correction-coordinate searches in these five columns; their frozen local model is already exactly obstructed. Make a concrete benefit/cost/stopping decision before any further information acquisition; explicitly distinguish added response rank from quality, protection tradeoffs, finite nonlinear and full-parameter limitations. Preserve every original own-case cap and full AND/aliases/floor/local/OR duty. Do not automatically create a new mixed6 output seed or VJP/JVP batch or rotate through retained maps. No GPU/AD, new cotangent/map/direction/point/coefficient fitting/solver/step/training/extra case/retry or batch.' if proof else
            'CPU-only inspect original UNDECIDED result and costs/limits, preserve all original AND/OR support, do not infer feasibility or retry. Design smallest useful information/stopping decision without GPU/AD/solver/new direction/point/coefficient fitting/step/training/extra case or batch.'),
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0))
    publish(out,worker,proof,details,verified,next_scope,exit_fact,guard_exits,extra_bindings,independent_result is not None)


def publish(out,worker,proof,details,verified,next_scope,exit_fact,guard_exits,extra_bindings,analytic_passed):
    lines=['# E571：五列必要条件的单次CPU精确检查','']
    if proof:
        brief='一次CPU搜索找到六条原约束的精确矛盾，五列零残差/负常数，原始响应与独立Cramer复核通过'
        lines+=['**现有五列保存的一阶模型仍无法同时满足完整条件。本次找到六条原始必要约束的精确矛盾证据；继续只调整这五列的坐标，不能解决这份冻结模型。**','',
            '| 案例与条件 | 当前值 | 原界限 | 当前余量 | 证明乘子约值 |','|---|---:|---:|---:|---:|']
        for row in details:lines.append('| {} / {} {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(('Scott','Wayne')[row['case_index']],row['metric_or_primitive'],'下界' if row['bound_sense']=='lower' else '上界',row['current_value'],row['original_bound'],row['current_slack'],row['proof_weight']))
        lines+=['','六个精确乘子非负、和严格为1；五列的加权余量导数全部严格为0，加权当前余量约 **{:.12g}**，严格为负。因此任何五个抽象坐标都不能使这六条必要仿射条件同时满足。本轮求的是证明乘子，没有拟合参数修正坐标。'.format(float(F(proof['weighted_constant_exact']))),'',
            '## 卡点现在更具体了','',
            'Scott的保护涉及40:50嘴颌幅度、40:50左臂幅度和50:60右臂幅度；Wayne仍涉及整段左手指幅度与内部jerk，另有自身原始面部下界。这些当前已通过的保护不能为了降低Wayne误差而移除。',
            '新增第五列确有独立响应，也打破了旧四列那组证明；但出现另一组六条约束，说明新增信息尚未使完整要求可兼容。旧证据保留，新旧支持行的交并已单独记录。证明乘子大小受指标单位影响，不能当作因果重要性排序。','',
            '独立从十份原始实测响应及各自原界限重建支持行。Cramer行列式算法与工作进程的有理数高斯消元得到完全相同的原始精确乘子、五列严格零残差和负常数。独立解析输出公式的支持行是否也取得精确矛盾：**{}**。'.format(analytic_passed),
            '完整27168条AND、84别名、14OR组及27360备选全部保留。必要AND已矛盾，因此不能通过挑选OR见证修复这份局部模型；没有放宽阈值或换案例。','',
            '## 下一步与结论边界','',
            '结论仅针对同E521点、当前分支和五列保存响应组成的冻结仿射模型；不证明有限非线性变化、其他方向或全参数空间不可能。独立解析一致也不等于真实网络导数误差界。精确乘子与Float64舍入权重及五列残差分开保存。',
            '下一仅CPU做停止与收益成本决策：综合六条证据、新旧支持变化、已保存信息和实际采集成本，再决定是否存在值得做的最小信息检查。停止重复搜索这五列修正系数，不自动生成新六项输出种子、继续回传、遍历梯度或训练。','']
    else:
        brief='一次CPU搜索未获得可准入精确证明，UNDECIDED，不推断可行、不重试'
        lines+=['**'+brief+'。**','',str(worker['reason_if_undecided']),'']
    discovery=p.read(worker['numerical_discovery_binding']['path'])
    lines+=['## 成本与资源','',
        '一次CPU求解器用时{:.3f}秒，owner共{:.3f}秒，工作进程峰值{:.2f}MiB。两个实际STOP/截止守卫及本次工作进程、Job、物理句柄均已关闭并独立确认退出。'.format(discovery['solver_seconds'],out['owner_seconds'],worker['CPU_peak_RSS_bytes']/(1<<20)),
        '**本轮0GPU/AD、0新参数方向/点/更新。质量仍Scott173/173、Wayne75/173；没有有限质量改善实测。**','',
        '[原始执行](actual_outcome_v1.json) · [数值发现](numerical_proof_support_discovery_v1.json) · [独立复核]('+verified['path'].split('/')[-1]+') · [下一CPU决策范围](next_CPU_five_column_stopping_and_information_decision_scope_v1.json)','']
    if proof:lines+=['[精确六条证据](exact_necessary_conjunction_obstruction_v1.json) · [条件语义及舍入](actual_six_condition_semantics_and_rounding_v1.json) · [新旧支持比较](previous_four_and_current_five_column_support_comparison_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E571五列必要条件精确检查完成**：'+brief+'。仅冻结局部模型，非有限非线性/全空间结论；原资源闭、0GPU/新点，质量173/75保持。下一仅CPU停止与收益成本决策，不自动新增混合种子/梯度批次。见[实际证据]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E571五列必要条件精确检查完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';p.c.require(b'| E-571 |' not in raw and raw.count(b'| E-570 |')==1,'Fresh ledger')
    row=('| E-571 | 五列必要条件CPU精确检查 | 一次27168行证明乘子搜索/至多6支持行/原始与Cramer复核 | '+brief+' | [实际证据](../'+NS+'/result_summary_zh.md) | 仅保存局部模型，非有限非线性/全空间结论 | 下一CPU停止与成本决策，不自动新梯度批次 |')
    path.write_bytes(raw.replace(b'| E-570 |',(row+nl).encode('utf8')+b'| E-570 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);sources=[SOURCE,PREPARER,EXECUTOR,VERIFIER,'assets/derive_e571_five_column_proof_v1.py']
    diff=command(['git','diff','--check','--']+DOCS+sources);p.c.require('broken links     : 0' in update['stdout'],'Workbench zero broken links')
    plan=p.read(NS+'/execution_plan_v1.json')
    for b in plan['input_bindings']+extra_bindings:p.check(b)
    paths=[x.relative_to(ROOT).as_posix() for folder in (ROOT/NS,ROOT/p.PREP) for x in sorted(folder.iterdir()) if x.is_file()]+DOCS+sources
    p.save(ROOT/NS,'post_delivery_check_v1.json',dict(status='PASS_E571_ACTUAL_FIVE_COLUMN_CPU_CHECK_DELIVERED',bindings=[p.bind(x) for x in paths],independent_binding=verified,next_scope_binding=next_scope,
        exact_obstruction_admitted=proof is not None,independent_analytic_obstruction_passed=analytic_passed,original_process_exit_fact=exit_fact,original_guard_process_exit_facts=guard_exits,
        all_original_resources_closed=True,new_solver_calls=1,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E571_DELIVERY',exact_saved_five_column_obstruction=proof is not None,independent_analytic_obstruction_passed=analytic_passed,
        support_rows=len(details),new_solver_calls=1,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
