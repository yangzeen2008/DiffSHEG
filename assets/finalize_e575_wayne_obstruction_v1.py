"""Admit the one Wayne proof from original rows and independent output formulas."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from assets import execute_e575_wayne_obstruction_v1 as p
from assets.e575_wayne_contract_v1 import verify_selection, require_wayne_support, CASE_ID
from assets.finalize_e571_five_column_obstruction_v1 import cramer_proof
from assets.derive_e575_wayne_executor_v1 import executor
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS = p.NS
SOURCE = 'assets/finalize_e575_wayne_obstruction_v1.py'
DOCS = ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
SOURCES = [SOURCE, p.SOURCE, 'assets/prepare_e575_wayne_obstruction_v1.py', 'assets/derive_e575_wayne_executor_v1.py',
    'assets/e575_wayne_contract_v1.py', 'assets/finalize_e571_five_column_obstruction_v1.py', 'assets/five_column_affine_proof_e571_v1.py']
ZERO = dict(new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)


def original_Wayne_readback(support, weights, bank):
    source = 'logs/e569_retained_Scott_two_case_response_20261020/'
    execution = p.read(source+'execution_plan_v1.json'); cb = execution['joint_contract_binding']; p.check(cb)
    contract = p.read(cb['path']); rb = p.bind(source+'saved_five_column_two_case_response_registry_v1.json'); registry = p.read(rb['path'])
    entry = registry['cases'][1]
    p.c.require(entry['case_id'] == CASE_ID and registry['fixed_point_state_hash'] == bank['fixed_point_state_hash']
        and [x['column'] for x in entry['columns']] == bank['columns'], 'Original own Wayne five-column identity at E521')
    raw = []; extra = [cb,rb]
    for column in entry['columns']:
        p.check(column['response_binding']); r = p.read(column['response_binding']['path'])
        p.c.require(r['case_id'] == CASE_ID, 'Own original actual response'); raw.append(r); extra.append(column['response_binding'])
    p.c.require(len(raw) == 5 and all(x['actual_case_decision'] == raw[0]['actual_case_decision'] for x in raw), 'Same Wayne current decision across all5 responses')
    template = None; independent = []; details = []
    for row, weight in zip(support, weights):
        p.c.require(row['case_index'] == 1, 'No Scott support in own-case proof')
        case = contract['cases'][1]; kind = row['kind']; actual = []; analytic = []; values = []; lineage = None
        for column in raw:
            if kind in ('native','stricter_local'):
                r = next(x for x in column['native_rows'] if x['metric'] == row['metric']); value = F(r['value'])
                original = next(x for x in case['native173'] if x['metric'] == row['metric'])
                p.c.require(r['cap'] == original['cap'], 'Unchanged own scientific cap')
                bound = F(original['cap']) if kind == 'native' else F(row['original_local_cap']); sense = 'upper'; constant = bound-value
                actual.append(-F(r['plus_derivative'])); analytic.append(str(-F(r['independent_plus'])))
                branch = {k:v for k,v in r['branch'].items() if k != 'energy_slope'}
                if row.get('current_branch') is not None: p.c.require(branch == row['current_branch'], 'Unchanged original current branch')
            else:
                if template is None:
                    tb = execution['physical_template_binding']; p.check(tb); extra.append(tb); template = p.read(tb['path'])
                i = row['primitive_index']; r = column['primitive_rows'][i]; value = F(r['value']); original = case['physical_primitives'][i]
                p.c.require(r['index'] == i and r['key'] == original['key'], 'Original own physical primitive')
                lineage = template['primitive_rows'][i]['lineage']
                if kind == 'floor': sense = 'lower'; bound = F(row['original_floor']['required_raw_floor'])
                else:
                    p.c.require(kind == 'physical' and row['original_side_index']//2 == i, 'Original own side')
                    sense = 'upper' if row['original_side_index']%2 == 0 else 'lower'; bound = F(Decimal(original[sense+'_exact']))
                sign = -1 if sense == 'upper' else 1; constant = bound-value if sense == 'upper' else value-bound
                actual.append(sign*F(r['plus_derivative'])); analytic.append(str(sign*F(r['independent_plus'])))
            p.c.require(constant == F(row['constant_exact']), 'Exact original own current margin'); values.append(value)
        p.c.require(all(v == values[0] for v in values) and actual == list(map(F,row['slack_derivatives_exact'])), 'All five original measured responses exactly reconstruct the support')
        independent.append(dict(row,slack_derivatives_exact=analytic))
        details.append(dict(row_id=row['row_id'], case_index=1, case_id=CASE_ID, kind=kind,
            metric_or_primitive=row.get('metric',row.get('primitive_key')), current_value=float(values[0]), current_value_exact=str(values[0]),
            bound_sense=sense, original_bound=float(bound), original_bound_exact=str(bound),
            current_slack=float(F(row['constant_exact'])), current_slack_exact=row['constant_exact'],
            proof_weight_exact=weight,proof_weight=float(F(weight)),slack_derivatives=list(map(float,actual)),
            current_native_branch=row.get('current_branch'),primitive_lineage=lineage))
    return independent, details, extra


def main():
    p.c.framework_free()
    p.c.require((ROOT/p.SOURCE).read_text('utf8') == executor(), 'Exact frozen executor derivation')
    out = p.read(NS+'/actual_outcome_v1.json'); plan = p.read(NS+'/execution_plan_v1.json'); worker = p.read(NS+'/CPU_worker_result_v1.json')
    for b in plan['input_bindings']: p.check(b)
    selected = p.read(plan['exact_contract_binding']['path']); full_binding = plan['original_full_contract_binding']; full = p.read(full_binding['path'])
    verify_selection(selected,full,full_binding)
    owned = p.read(NS+'/CPU_owned_outcome_v1.json'); token = p.read(NS+'/run_consumed_v1.json'); p.check(token['plan_binding'])
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(owned['owned_cleanup']) and out['new_solver_calls'] == 1
        and out['owner_seconds'] < 120 and all(out[k] == 0 for k in ('new_GPU_calls','new_coefficients','new_parameter_points','optimizer_updates')), 'One bounded CPU call and all actual original resources closed')
    consumed = p.read(NS+'/solver_call_consumed_v1.json')
    p.c.require(consumed['actual_call_index'] == consumed['maximum_solver_calls'] == 1 and consumed['owner_nonce'] == token['nonce'], 'Exactly one consumed solver call')
    p.c.require(plan['solver_seconds'] == plan['protocol']['options']['time_limit'] == 20 and worker['CPU_seconds'] < 90
        and worker['CPU_peak_RSS_bytes'] < 2<<30, 'Original20s solver/90s worker/2GiB bounds')
    proc = owned['owned_cleanup']['popen_close']['original_process']
    exit_fact = not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])); guard_exits = []
    for mode, condition in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
        guard = p.read(p.PREP+'/'+mode+'_owned_outcome_v1.json'); result = p.read(p.PREP+'/'+mode+'_guard_result_v1.json')
        descriptor = p.read(p.PREP+'/'+mode+'_guard_token_v1.json')
        p.c.require(not guard['errors'] and guard['resources_closed'] and p.closed(guard['owned_cleanup']) and result['condition'] == condition
            and result['solver_calls'] == 0 and descriptor['owner_deadline_ns']-descriptor['owner_start_ns'] == 120*10**9, 'Actual STOP/deadline production resources closed')
        proc = guard['owned_cleanup']['popen_close']['original_process']
        guard_exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    p.check(worker['numerical_discovery_binding']); save = lambda name,value:p.save(ROOT/NS,name,value)
    proof = None; analytic = None; analytic_reason = None; details = []; extra = []
    if worker['exact_proof_binding']:
        p.check(worker['exact_proof_binding']); proof = p.read(worker['exact_proof_binding']['path'])
        support = [selected['conjunction_rows'][i] for i in proof['support_indices']]
        require_wayne_support(support,full)
        positions = [selected['selection_lineage']['original_conjunction_positions'][i] for i in proof['support_indices']]
        p.c.require(out['status'] == worker['status'] == 'EXACT_SAVED_LOCAL_MODEL_OBSTRUCTION' and support == proof['support_rows']
            and positions == proof['original_joint_support_indices'] and [full['conjunction_rows'][i] for i in positions] == support,
            'Subset support and original full joint indices both reconstruct only Wayne')
        original = cramer_proof(support)
        p.c.require(all(original[k] == proof[k] for k in ('proof_weights_exact','column_residuals_exact','weighted_constant_exact')), 'Independent Cramer agrees exactly with Gaussian proof')
        independent_rows, details, extra = original_Wayne_readback(support,proof['proof_weights_exact'],selected)
        try: analytic = cramer_proof(independent_rows)
        except (ValueError,RuntimeError,ArithmeticError) as exc: analytic_reason = str(exc)
        verified = save('independent_Wayne_original_and_output_geometry_proof_readback_v1.json',dict(status='PASS_E575_ORIGINAL_WAYNE_AND_CRAMER',
            proof_binding=worker['exact_proof_binding'],original_saved_columns_Cramer_proof=original,
            independent_output_geometry_Cramer_proof=analytic, independent_output_geometry_obstruction_passed=analytic is not None,
            independent_geometry_reason_if_not_passed=analytic_reason,independent_formula_support_rows=independent_rows,
            support_details=details,original_joint_support_indices=positions,extra_original_response_bindings=extra,
            original_worker_exit_fact=exit_fact,original_guard_exit_facts=guard_exits,
            all13583_original_Wayne_AND_and7_OR_13680_alternatives_preserved=True,
            no_cross_case_cancellation_or_Scott_rows=True,true_network_derivative_error_not_bounded=True,
            no_global_or_nonlinear_impossibility_claim=True,new_solver_calls=0,**ZERO))
        rounded = [F(float(F(w))) for w in proof['proof_weights_exact']]
        save('original_Wayne_support_semantics_and_actual_rounding_v1.json',dict(status='SIX_ORIGINAL_OWN_CASE_CONDITIONS',
            support_details=details,exact_weighted_constant=proof['weighted_constant_exact'],
            rounded_Float64_weights_exact=list(map(str,rounded)),rounded_weight_sum_exact=str(sum(rounded)),
            rounded_weighted_constant_exact=str(sum(w*F(r['constant_exact']) for w,r in zip(rounded,support))),
            rounded_five_column_residuals_exact=[str(sum(w*F(r['slack_derivatives_exact'][j]) for w,r in zip(rounded,support))) for j in range(5)],
            rounded_residuals_not_replaced_with_zero=True,proof_weights_are_not_correction_coordinates=True,
            proof_weight_magnitudes_are_not_causal_importance=True,new_solver_calls=0,**ZERO))
        decision = save('basis_only_condition_gate_local_repair_route_stopping_decision_v1.json',dict(
            status='STOP_EXISTING_FIVE_DIRECTION_BASIS_ONLY_FIRST_ORDER_GATE_REPAIR_AT_E521',
            proof_binding=worker['exact_proof_binding'],independent_binding=verified,
            reason='Even arbitrary Wayne-only coefficients cannot satisfy its necessary saved five-column affine conditions. A deployable conditional gate over exactly this basis cannot repair that local model; cross-case coupling is not the only obstruction.',
            allowed_conclusion='Reject the basis-only first-order correction gate as the proposed local repair route at E521.',
            not_concluded=['Nonlinear finite corrections are impossible','All conditional models or gates are impossible','The full parameter space is infeasible','A representation factorization will work','The six rows identify unique causes'],
            physical_floor_alias_and_OR_obligations_not_relaxed=True,train_or_gate_implementation_started=False,
            no_automatic_option_B_or_new_basis_expansion=True,quality_counts_unchanged=dict(Scott=173,Wayne=75,total_per_case=173),
            new_solver_calls=0,**ZERO))
    else:
        p.c.require(out['status'] == worker['status'] == 'UNDECIDED_NO_EXACT_OBSTRUCTION', 'No certificate means UNDECIDED')
        verified = save('independent_undecided_readback_v1.json',dict(status='PASS_UNDECIDED_NOT_FEASIBILITY',
            reason=worker['reason_if_undecided'],original_worker_exit_fact=exit_fact,original_guard_exit_facts=guard_exits,
            no_retry_or_gate_training=True,new_solver_calls=0,**ZERO)); decision = verified
    next_scope = save('next_CPU_research_route_stop_or_representation_decision_scope_v1.json',dict(
        status='CPU_ONLY_SCIENTIFIC_STOP_OR_REPRESENTATION_CHANGE_DECISION',
        input_bindings=[p.bind(NS+'/actual_outcome_v1.json'),worker['numerical_discovery_binding'],plan['exact_contract_binding'],full_binding,verified,decision,
            p.bind('logs/e574_conditional_method_decision_20261020/two_source_grounded_method_options_v1.json'),
            p.bind('logs/e574_conditional_method_decision_20261020/conditional_gate_bounded_implementation_spec_not_ready_v1.json'),
            p.bind('logs/e573_minimum_finite_quality_test_design_20261020/minimum_finite_quality_test_and_already_known_verdict_v1.json')]+extra,
        scope='CPU-only decide whether to stop the present correction-method route or justify a separately specified representation investigation. Use the original own-case six-condition obstruction, already known finite failures and model/source evidence to identify the minimum missing mechanism and a falsifiable cheap audit, or state no justified next experiment. Do not turn certificate supports into causal claims. No repeat solver/coefficient fit, direction expansion, gate or optionB implementation, training, GPU/AD, model/array/map load, finite point, new case or manuscript. A representation proposal is not efficacy or novelty evidence; require a concrete cost/benefit and stopping decision before any further experiment.',
        maximum_method_options=1,new_solver_calls=0,automatic_retries=0,**ZERO))
    publish(out,worker,proof,details,verified,decision,next_scope,exit_fact,guard_exits,extra,analytic is not None)


def publish(out,worker,proof,details,verified,decision,next_scope,exit_fact,guard_exits,extra,analytic_passed):
    brief = ('Wayne自身六条原约束已精确冲突；停止现有五方向的门控局部修复路线' if proof else '单次搜索未得可准入证明，UNDECIDED，不推断可行')
    lines = ['# E575：Wayne单案例五方向必要机制检查','', '**'+brief+'。**','']
    if proof:
        lines += ['即使允许Wayne单独选择任意五方向坐标，当前保存的一阶模型也不能同时满足它自身的六条必要条件。这次证明不含Scott约束，不能再把冲突仅归因于两案例共用同一组系数。','',
            '| Wayne原条件 | 当前值 | 自身原上限 | 当前余量 | 证明乘子约值 |','|---|---:|---:|---:|---:|']
        for r in details: lines.append('| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(r['metric_or_primitive'],r['current_value'],r['original_bound'],r['current_slack'],r['proof_weight']))
        lines += ['', '六个原始有理数乘子非负、和严格为1；五列加权导数全部严格为0，加权当前余量为 **{:.12g}**，严格为负。只求证明乘子，没有求修正系数、创建参数点或改变输出。'.format(float(F(proof['weighted_constant_exact']))),'',
            '从原完整联合合同的位置和未改写行ID分别恢复这六行，并从Wayne五份真实响应JSON逐列重建。独立Cramer算法与工作进程有理数高斯消元完全一致；独立解析输出公式的精确矛盾也通过：**{}**。Float64舍入权重及其非零残差另存，未冒充精确权重。'.format(analytic_passed),'',
            '全部13583条Wayne必要AND、42个别名、7OR组/13680备选保持原顺序、原阈值和当前分支。必要AND已矛盾，因此无需挑OR见证。Scott自身13585条AND在现有起点均通过，本轮没有重新计算起点或生成任何候选。','',
            '## 这对主线的决定','',
            '停止“给现有五方向加部署条件门控，就能修复当前一阶问题”的路线，不实现或训练该门控，也不自动轮换梯度继续扩方向。保留的强度/形态表示候选仍未获得有效性证据，不能因本路线失败便直接实施。','',
            '证据只排除了E521点、当前分支、现有五个保存方向的一阶局部修复。它不证明有限非线性变化、其他表示或全参数空间不可能；也没有真实网络导数误差界。六个支持条件不是唯一根因，乘子大小受单位影响，不能当重要性排序。','']
    discovery = p.read(worker['numerical_discovery_binding']['path'])
    lines += ['## 成本与接续范围','',
        '单次CPU求解器{:.3f}秒，owner共{:.3f}秒，工作进程峰值{:.2f}MiB。两次实际STOP/截止守卫和本次工作进程、Job及原物理句柄均已关闭，PID与创建时间独立复核退出。'.format(discovery['solver_seconds'],out['owner_seconds'],worker['CPU_peak_RSS_bytes']/(1<<20)),
        '**0GPU/AD、0新方向/修正点/更新。质量仍为Scott173/173、Wayne75/173，未获得新的质量改善。**','',
        '下一仅CPU做一次科研路线决策：对照原代码和已有有限质量结果，判断是否有足够依据提出一个可证伪的表示机制审计；若没有，就明确停止当前修正路线。此范围不包含新求解、GPU、实现、训练或论文撰写。','',
        '[真实执行](actual_outcome_v1.json) · [独立复核]('+verified['path'].split('/')[-1]+') · [路线决定]('+decision['path'].split('/')[-1]+') · [下一CPU决策范围](next_CPU_research_route_stop_or_representation_decision_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f: f.write('\n'.join(lines))
    notice = '> **2026-10-20 E575单例必要机制实测完成**：'+brief+'。原始五响应/Cramer与独立解析复核通过；全部自身原门槛保留。仅同点冻结局部结论，非全空间/非线性不可能；资源闭、0GPU/新点，质量173/75不变。下一仅CPU停止或表示机制决策，不自动实施候选B。见[单例证据]({link})。'
    if not analytic_passed: notice = notice.replace('与独立解析复核通过','复核完成，独立解析未准入')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path = ROOT/file; raw = path.read_bytes(); p.c.require('E575单例必要机制实测完成' not in raw.decode('utf8'), 'Fresh stage notice')
        nl = '\r\n' if b'\r\n' in raw else '\n'; link = ('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        add = (notice.format(link=link)+nl+nl).encode('utf8')
        if file == 'PROGRESS.md': raw = add+raw
        else: i = raw.index(b'\n')+1; raw = raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path = ROOT/'paper-workbench/experiments.md'; raw = path.read_bytes(); nl = '\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-575 |' not in raw and raw.count(b'| E-574 |') == 1, 'Fresh ledger row')
    row = '| E-575 | Wayne单例五列必要机制检查 | 一次13583行CPU证明搜索/最多6支持行/原始响应及独立Cramer | '+brief+' | [实际证据](../'+NS+'/result_summary_zh.md) | 同点五列局部模型，非有限/全空间结论 | 下一CPU停止或表示机制决策，不自动GPU/实现/训练 |'
    path.write_bytes(raw.replace(b'| E-574 |',(row+nl).encode('utf8')+b'| E-574 |',1))
    def command(args):
        result = subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(result.returncode == 0,'Delivery command '+args[-1]); return dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
    python = str(ROOT/'.venv/Scripts/python.exe')
    update = command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    checked = command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff = command(['git','diff','--check','--']+DOCS+SOURCES)
    p.c.require('broken links     : 0' in update['stdout'], 'Workbench zero broken links')
    plan = p.read(NS+'/execution_plan_v1.json')
    for b in plan['input_bindings']+extra: p.check(b)
    paths = [x.relative_to(ROOT).as_posix() for folder in (ROOT/NS,ROOT/p.PREP) for x in sorted(folder.iterdir()) if x.is_file()]+DOCS+SOURCES
    p.save(ROOT/NS,'post_delivery_check_v1.json',dict(status='PASS_E575_WAYNE_NECESSARY_SCREEN_DELIVERED',
        bindings=[p.bind(x) for x in paths],independent_binding=verified,decision_binding=decision,next_scope_binding=next_scope,
        exact_Wayne_only_obstruction_admitted=proof is not None,independent_analytic_obstruction_passed=analytic_passed,
        original_worker_exit_fact=exit_fact,original_guard_exit_facts=guard_exits,all_original_resources_closed=True,
        selected_Wayne_AND=13583,selected_Wayne_OR_groups=7,selected_Wayne_OR_alternatives=13680,
        new_solver_calls=1,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=checked,diff_check=diff,**ZERO))
    print(json.dumps(dict(status='PASS_E575_DELIVERY',exact_Wayne_only_obstruction=proof is not None,
        independent_analytic_obstruction_passed=analytic_passed,support_rows=len(details),new_solver_calls=1,new_GPU_calls=0,broken_links=0)))


if __name__ == '__main__': main()
