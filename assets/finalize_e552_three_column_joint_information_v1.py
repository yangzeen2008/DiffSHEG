"""Independent full saved-row readback and operational publication of E552."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import permutations
from collections import Counter
import json, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e552_three_column_joint_information_v1 as a
e = a.e; NS = a.NS
SOURCE = 'assets/finalize_e552_three_column_joint_information_v1.py'
DOCS = ['PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md',
        'paper-workbench/experiments.md', 'paper-workbench/DASHBOARD.md']


def det(matrix):
    total = F(0)
    for p in permutations(range(3)):
        inversions = sum(p[i] > p[j] for i in range(3) for j in range(i+1, 3))
        value = F(-1 if inversions % 2 else 1)
        for i in range(3): value *= matrix[i][p[i]]
        total += value
    return total


def main():
    complete = e.read(NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete['contract_binding'], complete['review_binding'], complete['protocol_binding']]: e.check(b)
    e.require(complete['CPU_seconds'] < 90 and complete['CPU_peak_RSS_bytes'] < 2 << 30
        and not complete['framework_imported'] and not complete['parameter_material_read'], 'Actual bounded JSON-only analysis')
    for key in ('new_GPU_calls', 'new_AD_calls', 'new_solver_calls', 'new_parameter_directions',
                'new_parameter_points', 'new_coefficients', 'optimizer_updates'):
        e.require(complete[key] == 0, 'Actual zero new execution '+key)
    prior = e.read(a.PREV+'/post_delivery_check_v1.json')
    for b in prior['bindings']:
        if b['path'].startswith(a.PREV+'/'): e.check(b)
    registry = e.read(a.PREV+'/saved_three_column_two_case_response_registry_v1.json')
    plan = e.read(a.PREV+'/execution_plan_v1.json'); contract = e.read(plan['joint_contract_binding']['path'])
    bank = e.read(complete['contract_binding']['path']); review = e.read(complete['review_binding']['path'])
    proof = e.read(a.PROOF); e.check(proof['contract_binding'])
    old = e.read(proof['contract_binding']['path'])
    e.require(len(bank['conjunction_rows']) == len(old['conjunction_rows']) == 27168
        and bank['fixed_point_state_hash'] == old['fixed_point_state_hash'] == registry['fixed_point_state_hash'], 'Same exact original anchor and row count')
    for r, previous in zip(bank['conjunction_rows'], old['conjunction_rows']):
        e.require(r['row_id'] == previous['row_id'] and r['constant_exact'] == previous['constant_exact']
            and r['slack_derivatives_exact'][:2] == previous['slack_derivatives_exact'], 'Every old AND row and column unchanged')
    e.require(bank['canonical_aliases'] == old['canonical_aliases'], 'All84 canonical aliases unchanged')
    rows = {r['row_id']: r for r in bank['conjunction_rows']}; matrices = []; counts = []
    for ci, (case, entry, recorded) in enumerate(zip(contract['cases'], registry['cases'], review['case_summaries'])):
        raw = []
        for c in entry['columns']:
            e.check(c['response_binding']); raw.append(e.read(c['response_binding']['path']))
        native = [{r['metric']: r for r in x['native_rows']} for x in raw]
        e.require(all(x['case_id'] == case['case_id'] for x in raw), 'Actual per-case identity')
        for r in bank['conjunction_rows']:
            if r['case_index'] != ci: continue
            expected = []
            for column, n in zip(raw, native):
                kind = r['kind']
                if kind in ('native', 'stricter_local'):
                    value = n[r['metric']]['value']; slope = -F(n[r['metric']]['plus_derivative'])
                    cap = n[r['metric']]['cap'] if kind == 'native' else r['original_local_cap']
                    constant = F(cap)-F(value)
                else:
                    i = r['primitive_index']; p = column['primitive_rows'][i]; value = F(p['value'])
                    slope = F(p['plus_derivative'])
                    if kind == 'floor': constant = value-F(r['original_floor']['required_raw_floor'])
                    else:
                        upper = r['original_side_index'] % 2 == 0; physical = case['physical_primitives'][i]
                        constant = F(Decimal(physical['upper_exact']))-value if upper else value-F(Decimal(physical['lower_exact']))
                        if upper: slope = -slope
                e.require(F(r['constant_exact']) == constant, 'Independent current margin')
                expected.append(str(slope))
            e.require(r['slack_derivatives_exact'] == expected, 'Every actual three-column row derivative')
        groups = [g for g in bank['OR_groups'] if g['case_index'] == ci]
        previous_groups = [g for g in old['OR_groups'] if g['case_index'] == ci]
        for g, previous, original in zip(groups, previous_groups, case['OR7']):
            e.require(g['group_id'] == previous['group_id'] and g['metric'] == previous['metric'] == original['metric']
                and g['original_operator'] == original['operator'] and not g['witness_selected'], 'Every original OR group')
            e.require([r['primitive_index'] for r in g['alternatives']] == original['candidate_primitive_indices'], 'All OR candidates in original order')
            sign = -1 if original['operator'] == 'some_cell_le' else 1; bound = F(Decimal(original['bound_exact']))
            for r, prev in zip(g['alternatives'], previous['alternatives']):
                e.require(r['constant_exact'] == prev['constant_exact'] and r['slack_derivatives_exact'][:2] == prev['slack_derivatives_exact'], 'Every old OR row and columns unchanged')
                for j, column in enumerate(raw):
                    p = column['primitive_rows'][r['primitive_index']]
                    constant = bound-F(p['value']) if sign < 0 else F(p['value'])-bound
                    e.require(F(r['constant_exact']) == constant and F(r['slack_derivatives_exact'][j]) == sign*F(p['plus_derivative']), 'Every original OR margin and measured column')
        case_rows = [r for r in rows.values() if r['case_index'] == ci]
        for kind, signs in recorded['new_column_slack_signs_by_kind'].items():
            recalculated = Counter()
            for r in case_rows:
                if r['kind'] != kind: continue
                s, d = F(r['constant_exact']), F(r['slack_derivatives_exact'][2])
                recalculated[('failed' if s < 0 else 'boundary' if s == 0 else 'positive_slack')+'/'+
                             ('improves' if d > 0 else 'erodes' if d < 0 else 'unchanged')] += 1
            e.require(dict(recalculated) == signs, 'Independent reported trend counts')
        e.require(len(groups) == 7 and sum(len(g['alternatives']) for g in groups) == 13680, 'Complete OR support')
        counts.append(dict(case_id=case['case_id'], AND_rows=len(case_rows), native_passed=raw[0]['actual_case_decision']['passed_native173'],
            all_current_OR_groups_passed=all(any(F(r['constant_exact']) >= 0 for r in g['alternatives']) for g in groups)))
        if ci == 1:
            matrices = [[-F(n[r['metric']]['independent_plus']) for n in native] for r in proof['support_rows']]
        del raw, native
    projection = review['old_exact_proof_projection']; support = [rows[k] for k in proof['row_ids']]
    weights = list(map(F, proof['proof_weights_exact']))
    residual = [sum(w*F(r['slack_derivatives_exact'][j]) for w, r in zip(weights, support)) for j in range(3)]
    actual_det = det([list(map(F, r['slack_derivatives_exact'])) for r in support]); independent_det = det(matrices)
    e.require(list(map(str, residual)) == projection['exact_residuals'] and residual[:2] == [F(0), F(0)]
        and residual[2] > 0 and str(actual_det) == projection['saved_three_row_determinant_exact']
        and actual_det != 0 and independent_det != 0, 'Independent exact proof projection and response rank3')
    e.require(counts[0]['native_passed'] == 173 and counts[1]['native_passed'] == 75
        and all(c['all_current_OR_groups_passed'] for c in counts), 'Original quality and OR decisions')
    next_scope = e.read(NS+'/next_CPU_three_column_proof_execution_scope_v1.json')
    e.require(next_scope['maximum_solver_calls'] == 1 and next_scope['new_coefficients'] == 0, 'One proof-only next scope')
    independent = a.save('independent_full_three_column_readback_v1.json', dict(status='PASS_E552_FULL_ORIGINAL_THREE_COLUMN_READBACK',
        contract_binding=complete['contract_binding'], case_counts=counts, AND_rows=27168, canonical_aliases=84,
        OR_groups=14, OR_alternatives=27360, old_two_column_AND_and_OR_rows_exactly_preserved=True,
        every_actual_three_column_derivative_read_back=True, old_proof_column_residuals_exact=list(map(str, residual)),
        saved_three_row_determinant_exact=str(actual_det), independent_formula_three_row_determinant_exact=str(independent_det),
        joint_feasibility='NOT_SOLVED', true_network_error_not_bounded=True))
    lines = ['# E552：三列响应联合检查与下一CPU证明设计', '',
        '**新方向提供了第三列独立的保存响应，但单独沿它前进仍无法满足完整局部条件。下一步应先做一次CPU三列必要条件检查，无需追加GPU。**', '',
        '旧双列矛盾涉及Wayne的右臂末段幅度、整段幅度、other_face接缝速度三项。新方向对三项的原生误差导数分别为−6.3013934053、−4.4023090305、−0.6867041036，均呈改善趋势。旧精确乘子在前两列余量导数上的加权投影仍严格为0，在新增列为+4.7723451028，因此旧证明仍排除原双列模型，却不能直接排除三列模型。', '',
        '这三行的保存三列响应行列式约为4.2678208513，精确有理数非零；独立输出公式的三阶行列式也非零。这证明保存的响应矩阵秩为3，并非整个参数空间的秩或真实导数误差认证。行列式保留原单位，只用于非零判定，不用大小比较指标重要性。', '',
        '| 新方向的当前一阶趋势 | Scott | Wayne |', '|---|---:|---:|',
        '| 已失败原生指标：趋好 / 趋差 | 无当前失败 | 82 / 16 |',
        '| 已通过原生指标：余量增加 / 侵蚀 | 60 / 113 | 17 / 58 |',
        '| 已失败物理侧：趋好 / 趋差 | 无当前失败 | 82 / 18 |',
        '| 原始下限：当前失败项及趋势 | 无当前失败 | 1项，趋好 |', '',
        '16项原生失败与18个物理侧失败存在重叠，不能相加当作独立样本。对任何正的抽象单向坐标，这些负余量且继续趋差的行都无法被该新列单独修复；这只是保存的局部线性模型结论，不是有限非线性步或组合方向不可能。', '',
        '## 两项Scott严格局部保护', '', '| 指标 | 当前余量 | 新列余量导数 |', '|---|---:|---:|']
    for r in review['all_stricter_local_rows']:
        lines.append('| {} | {:.12g} | {:.12g} |'.format(r['metric'], float(F(r['constant_exact'])), float(F(r['slack_derivatives_exact'][2]))))
    lines += ['', '嘴部接缝保护余量被侵蚀，右手指接缝速度保护余量增加；两者目前均有正余量。侵蚀符号本身不等于已失败。本轮未计算余量/斜率比例，也未选步长或系数。Wayne唯一失败下限仍为相对帧索引29（从0开始）的eyeLookDownRight，新增列对其余量导数约+0.009772343883，尚无有限步通过结果。', '',
        '## 完整条件与最小下一检查', '',
        '逐项独立读回复核27,168条AND行（346原生、23,940物理上下侧、2,880原始下限、2严格局部上界）、84区域别名、14组OR及27,360备选。旧两列所有精确余量和导数保持，第三列来自两案例真实实测；没有挑选OR见证。346个当前原生分支均唯一、未处于绝对值折点，三列正反导数互为负数。有限移动后分支仍可能改变。', '',
        '下一项只用现有三列和全部27,168条必要AND行做一次CPU证明乘子搜索，数值发现至多20秒。准备并验收隔离执行、STOP/截止及原进程/Job/句柄清理后，最多调用一次求解器。候选至多4行，必须回到原未缩放有理数，严格满足非负乘子、和为1、三列残差均为0、加权余量负，才接受保存局部模型矛盾。', '',
        '全部OR保留：若必要AND已矛盾，则任何OR扩展均不成立；否则只能写未定，不能写可行。候选不合格、超时或错误同样未定，不自动重试或换求解器。此设计不拟合修正系数，不生成方向或参数点。', '',
        '**本轮仅CPU保存JSON分析，0求解器、0GPU/AD、0参数点或更新。质量仍为Scott173/173、Wayne75/173。三列联合可行性尚未求解，数值一致性尺度不是真实网络导数误差界。**', '',
        '[完整三列合同](exact_three_column_full_first_order_contract_v1.json) · [联合信息](three_column_joint_information_review_v1.json) · [独立完整读回](independent_full_three_column_readback_v1.json) · [单次CPU检查设计](next_one_CPU_three_column_obstruction_design_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x', encoding='utf8', newline='\n') as f: f.write('\n'.join(lines))
    notice = ('> **2026-10-20 E552三列联合信息与完整合同复核完成**：三关键行保存响应秩3，旧双列证明不再消去新增列；'
        '新列仍使Wayne16原生/18物理失败趋差，单列不足，Scott两项严格局部保护一侵蚀一改善。'
        '27168AND/84别名/14OR及27360备选全保留，质量173/75保持。0求解/0GPU；下一仅一次有界CPU三列必要条件证明检查。见[联合检查]({link})。')
    for file in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/file; raw = path.read_bytes()
        e.require('E552三列联合信息与完整合同复核完成' not in raw.decode('utf8'), 'Fresh E552 notice')
        nl = '\r\n' if b'\r\n' in raw else '\n'
        link = ('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition = (notice.format(link=link)+nl+nl).encode('utf8')
        if file == 'PROGRESS.md': raw = addition+raw
        else:
            i = raw.index(b'\n')+1; raw = raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path = ROOT/'paper-workbench/experiments.md'; raw = path.read_bytes(); nl = '\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-552 |' not in raw and raw.count(b'| E-551 |') == 1, 'Fresh E552 experiment row')
    row = ('| E-552 | 三列联合信息及完整精确合同 | 同E521两例三实测列、全27168AND/14OR、旧证明新列投影 | '
        '保存响应秩3；原生/物理/下限/严格局部保护逐项读回；0GPU/0求解 | [联合检查](../'+NS+'/result_summary_zh.md) | '
        '新列单独不足；非三列可行性、有限步或网络误差证书 | 下一一次有界CPU三列必要条件证明搜索，保留全部OR |')
    path.write_bytes(raw.replace(b'| E-551 |', (row+nl).encode('utf8')+b'| E-551 |', 1))
    def command(args):
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode == 0, 'Delivery command '+args[-1])
        return dict(exit_code=r.returncode, stdout=r.stdout, stderr=r.stderr)
    python = str(ROOT/'.venv/Scripts/python.exe')
    update = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'update'])
    check = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'check'])
    diff = command(['git', 'diff', '--check', '--']+DOCS+[a.SOURCE, SOURCE])
    e.require('broken links     : 0' in update['stdout'], 'No broken workbench links')
    for b in complete['input_bindings']: e.check(b)
    paths = [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+[a.SOURCE, SOURCE]+DOCS
    a.save('post_delivery_check_v1.json', dict(status='PASS_E552_FULL_THREE_COLUMN_INFORMATION_AND_DESIGN_DELIVERED',
        bindings=[e.binding(p) for p in paths], independent_binding=independent, old_original_response_artifacts_unchanged=True,
        workbench_update=update, workbench_check=check, diff_check=diff, new_GPU_calls=0, new_AD_calls=0,
        new_solver_calls=0, new_coefficients=0, new_parameter_points=0, optimizer_updates=0,
        training_admitted=False, manuscript_or_default_changed=False,
        next_work='One bounded CPU proof-only necessary conjunction check after real owned worker preflight; no correction coordinates.'))
    print(json.dumps(dict(status='PASS_E552_DELIVERY', all_original_AND_rows=27168, all_original_OR_alternatives=27360,
        exact_saved_response_rank=3, new_GPU_calls=0, new_solver_calls=0, broken_links=0)))


if __name__ == '__main__': main()
