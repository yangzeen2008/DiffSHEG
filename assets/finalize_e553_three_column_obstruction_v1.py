"""Independent Cramer readback of the one actual CPU proof and publish boundaries."""
from pathlib import Path
from fractions import Fraction as F
from itertools import permutations
import json, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from assets import execute_e553_three_column_obstruction_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS = p.NS
SOURCE = 'assets/finalize_e553_three_column_obstruction_v1.py'
DOCS = ['PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md', 'paper-workbench/experiments.md', 'paper-workbench/DASHBOARD.md']


def determinant(matrix):
    n = len(matrix); total = F(0)
    for permutation in permutations(range(n)):
        inversions = sum(permutation[i] > permutation[j] for i in range(n) for j in range(i+1, n))
        product = F(-1 if inversions % 2 else 1)
        for i in range(n): product *= matrix[i][permutation[i]]
        total += product
    return total


def cramer_proof(rows):
    p.c.require(len(rows) == 4 and all(len(r['slack_derivatives_exact']) == 3 for r in rows), 'Actual four-row three-column support')
    matrix = [[F(r['slack_derivatives_exact'][j]) for r in rows] for j in range(3)]+[[F(1)]*4]
    denominator = determinant(matrix)
    p.c.require(denominator != 0, 'Unique exact support multipliers')
    rhs = [F(0), F(0), F(0), F(1)]; weights = []
    for j in range(4):
        replaced = [r[:] for r in matrix]
        for i in range(4): replaced[i][j] = rhs[i]
        weights.append(determinant(replaced)/denominator)
    residuals = [sum(w*F(r['slack_derivatives_exact'][j]) for w, r in zip(weights, rows)) for j in range(3)]
    constant = sum(w*F(r['constant_exact']) for w, r in zip(weights, rows))
    p.c.require(all(w >= 0 for w in weights) and sum(weights) == 1
        and residuals == [F(0)]*3 and constant < 0, 'Independent Cramer exact obstruction')
    return dict(proof_weights_exact=list(map(str, weights)), column_residuals_exact=list(map(str, residuals)),
                weighted_constant_exact=str(constant), support_matrix_determinant_exact=str(denominator))


def main():
    p.c.framework_free()
    out = p.read(NS+'/actual_outcome_v1.json'); plan = p.read(NS+'/execution_plan_v1.json')
    for b in plan['input_bindings']: p.check(b)
    token = p.read(NS+'/run_consumed_v1.json'); p.check(token['plan_binding'])
    owned = p.read(NS+'/CPU_owned_outcome_v1.json'); worker = p.read(NS+'/CPU_worker_result_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(owned['owned_cleanup'])
        and out['new_solver_calls'] == worker['new_solver_calls'] == 1 and out['new_GPU_calls'] == 0
        and out['new_coefficients'] == 0 and out['new_parameter_points'] == 0 and out['optimizer_updates'] == 0,
        'Actual single proof-only CPU attempt and all original resources closed')
    consumed = p.read(NS+'/solver_call_consumed_v1.json')
    p.c.require(consumed['actual_call_index'] == consumed['maximum_solver_calls'] == 1 and consumed['owner_nonce'] == token['nonce'], 'Actual one-call consumption')
    proc = owned['owned_cleanup']['popen_close']['original_process']
    exit_fact = not_live(dict(pid=proc['pid'], native_birth_100ns=proc['native_create_time_100ns']))
    for name in ('numerical_discovery_binding', 'exact_proof_binding'): p.check(worker[name])
    proof = p.read(worker['exact_proof_binding']['path']); bank = p.read(plan['exact_contract_binding']['path'])
    support = [bank['conjunction_rows'][i] for i in proof['support_indices']]
    p.c.require(out['status'] == worker['status'] == 'EXACT_SAVED_LOCAL_MODEL_OBSTRUCTION'
        and support == proof['support_rows'] and len(support) == 4, 'Actual exact four-row support')
    admitted = cramer_proof(support)
    p.c.require(all(admitted[k] == proof[k] for k in ('proof_weights_exact', 'column_residuals_exact', 'weighted_constant_exact')), 'Cramer matches worker Gaussian admission')
    registry = p.read('logs/e551_current_gradient_two_case_response_20261020/saved_three_column_two_case_response_registry_v1.json')
    original_contract = p.read('logs/e528_two_case_finite_contract_20261020_r2/two_case_finite_acceptance_contract_v1.json')
    originals = []
    for entry in registry['cases']:
        columns = []
        for col in entry['columns']:
            p.check(col['response_binding']); raw = p.read(col['response_binding']['path'])
            p.c.require(raw['case_id'] == entry['case_id'], 'Own case original saved response')
            columns.append({r['metric']: r for r in raw['native_rows']})
        originals.append(columns)
    independent_rows = []; details = []
    for row, weight in zip(support, proof['proof_weights_exact']):
        ci = row['case_index']; key = row['metric']; native = [n[key] for n in originals[ci]]
        guard = next(r for r in original_contract['cases'][ci]['native173'] if r['metric'] == key)
        p.c.require(row['kind'] == 'native' and all(r['value'] == native[0]['value'] and r['cap'] == guard['cap'] for r in native), 'Unchanged own-case native values and caps')
        p.c.require(F(row['constant_exact']) == F(guard['cap'])-F(native[0]['value'])
            and list(map(F, row['slack_derivatives_exact'])) == [-F(r['plus_derivative']) for r in native], 'Actual support matches all measured columns')
        independent_rows.append(dict(row, slack_derivatives_exact=[str(-F(r['independent_plus'])) for r in native]))
        details.append(dict(case_id=registry['cases'][ci]['case_id'], case_index=ci, metric=key, value=native[0]['value'], cap=guard['cap'],
            exact_slack=row['constant_exact'], slack_float=float(F(row['constant_exact'])), weight_exact=weight, weight_float=float(F(weight)),
            slack_derivatives=[float(F(x)) for x in row['slack_derivatives_exact']], current_branch=row['current_branch']))
    independent = cramer_proof(independent_rows)
    p.c.require({r['case_index'] for r in details} == {0, 1}, 'Actual support involves both original cases')
    save = lambda name, value: p.save(ROOT/NS, name, value)
    verified = save('independent_original_and_output_geometry_proof_readback_v1.json', dict(status='PASS_E553_ORIGINAL_ROWS_AND_INDEPENDENT_CRAMER_PROOF',
        actual_proof_binding=worker['exact_proof_binding'], original_saved_columns_Cramer_proof=admitted,
        independent_output_geometry_columns_Cramer_proof=independent, independent_formula_support_rows=independent_rows,
        support_details=details, original_process_exit_fact=exit_fact, new_solver_calls=0,
        all_original_conditions_and_OR_preserved=True, true_network_derivative_error_not_bounded=True,
        no_finite_or_full_parameter_space_impossibility_claim=True))
    # Keep exact proof multipliers separate from any future Float64 native functional.
    weights64 = [F(float(F(w))) for w in proof['proof_weights_exact']]
    residual64 = [sum(w*F(r['slack_derivatives_exact'][j]) for w, r in zip(weights64, support)) for j in range(3)]
    weighted64 = sum(w*F(r['constant_exact']) for w, r in zip(weights64, support))
    semantics = save('actual_four_condition_semantics_and_rounding_v1.json', dict(status='CPU_ONLY_SAVED_FOUR_CONDITION_ATTRIBUTION',
        support_details=details, exact_native_violation_combination=str(-F(proof['weighted_constant_exact'])),
        description='Scott left-finger10:20 amplitude and right-arm seam pose protections coexist with Wayne other-face full acceleration and mouth-jaw interior velocity requirements in this actual obstruction.',
        not_a_unique_or_full_space_causal_explanation=True, Scott_rows_have_positive_current_slack=True, Wayne_rows_have_negative_current_slack=True,
        exact_proof_weights=proof['proof_weights_exact'], proposed_float64_weights_exact=list(map(str, weights64)),
        float64_weight_sum_exact=str(sum(weights64)), float64_weighted_slack_exact=str(weighted64),
        float64_weight_column_residuals_exact=list(map(str, residual64)),
        rounding_residuals_not_replaced_with_zero=True, no_new_output_or_parameter_cotangent=True))
    next_scope = save('next_CPU_cross_case_certificate_information_scope_v1.json', dict(status='CPU_ONLY_CROSS_CASE_INFORMATION_DESIGN_OR_STOP',
        input_bindings=[p.bind(NS+'/actual_outcome_v1.json'), verified, semantics, worker['exact_proof_binding'], plan['exact_contract_binding'],
            p.bind('logs/e551_current_gradient_two_case_response_20261020/saved_three_column_two_case_response_registry_v1.json')],
        scope='Using the actual four-row cross-case obstruction, design the smallest current-point information check that accounts for both Scott protections and Wayne deficits. Preserve exact proof versus Float64 scalar rounding. Assess a true case-specific native-output cotangent and weighted shared-parameter gradient route versus any already-same-point information; no assumed old-anchor slopes. Keep all original two-case native/physical/floor/local/OR duties. This CPU design performs no new solver, output AD, parameter VJP/JVP, parameter direction/point, coefficient fitting, step radius, GPU, training, new case or batch. Stop expanding the existing three-column model: it already has an exact saved-model obstruction.',
        new_solver_calls=0, new_GPU_calls=0, new_AD_calls=0, new_coefficients=0,
        new_parameter_directions=0, new_parameter_points=0, optimizer_updates=0, automatic_retries=0))
    lines = ['# E553：三列模型的跨案例四条件精确矛盾', '',
        '**一次CPU检查找到精确四行证据：现有三列保存的一阶模型无法同时满足以下Scott保护和Wayne误差要求。新增方向解决了旧证据的消去关系，但完整三列模型仍有另一组矛盾。**', '',
        '| 案例 / 条件 | 当前值 | 原上界 | 当前余量 | 证明乘子 |', '|---|---:|---:|---:|---:|']
    for r in details:
        label = 'Scott' if r['case_index'] == 0 else 'Wayne'
        lines.append('| {} / {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(label, r['metric'], r['value'], r['cap'], r['slack_float'], r['weight_float']))
    lines += ['', '四个精确非负乘子的和严格为1；三列加权余量导数均严格为0，而加权当前余量为{:.12g}，严格小于0。因此，无论三个抽象方向坐标取何值，这四个必要条件都不能在该保存仿射模型内同时成立。未求修正系数。'.format(float(F(proof['weighted_constant_exact']))), '',
        '## 与研究主线的关系', '',
        '此前只针对Wayne旧三项条件生成的负梯度，确实提供了独立新信息。但这次证据把Scott两项已通过保护与Wayne另两项未通过要求同时纳入，说明继续只调现有三列系数无法满足这份完整保存模型。它提示下一项信息设计必须考虑两案例共同保护；没有证明某一条指标是唯一根因，也没有证明两案例各自单独可行。', '',
        'Scott证据为左手指10:20幅度误差、右臂接缝姿态MSE，当前余量均为正；Wayne证据为other_face全段加速度MSE、mouth_jaw内部速度MSE，当前余量为负。这是具体动作与面部要求之间、在现有方向空间内的取舍。', '',
        '独立读回原六份实测响应和各案例自身上界，使用与工作进程高斯消元不同的Cramer行列式算法复核精确乘子；独立输出几何公式的同四行也重新得到非负乘子、三列零残差和严格负常数。两套公式均支持保存模型矛盾，但仍不是真实网络导数误差界。', '',
        '全部27,168条AND、84区域别名、14组OR和27,360备选保持。必要AND已矛盾，所以这份保存模型的任何OR见证组合都不能挽救它；没有挑选有利OR或改阈值。', '',
        '## 证据边界与下一步', '',
        '结论只涉及同E521点的三列已保存数值响应、一阶局部仿射模型。不能推为有限非线性移动、其他方向、整个参数空间或论文方法无效。当前分支唯一不保证有限移动后分支仍相同。数值一致性限没有被当作真实导数误差界。', '',
        '已单独保存精确证明乘子转换为Float64后的和、原生组合及三列残差；不把舍入残差填成0，也不把未来组合原生误差与线性输出内积混为同一标量。', '',
        '下一步仅CPU设计：针对这四项跨案例条件，核对各案例原生输出余切及共享参数信息需求，保留全部原保护。暂不追加GPU，不继续搜索现有三列组合，不生成方向、参数点或训练。', '',
        '## 实际成本与资源', '',
        '一次LP用时{:.3f}秒；共享owner用时{:.3f}秒；CPU工作进程峰值{:.2f}MiB。此前真实跨进程STOP及截止测试通过，两个守卫进程与实际工作进程的原进程、Job及物理句柄均核验关闭。'.format(
            p.read(worker['numerical_discovery_binding']['path'])['solver_seconds'], out['owner_seconds'], worker['CPU_peak_RSS_bytes']/(1 << 20)), '',
        '**GPU/新参数方向/参数点/参数更新均为0。实际质量仍为Scott173/173、Wayne75/173；本轮是诊断证据进展，没有质量提升实测。**', '',
        '[精确四行证据](exact_necessary_conjunction_obstruction_v1.json) · [独立原始与双公式复核](independent_original_and_output_geometry_proof_readback_v1.json) · [语义与舍入](actual_four_condition_semantics_and_rounding_v1.json) · [实际执行](actual_outcome_v1.json) · [下一CPU范围](next_CPU_cross_case_certificate_information_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x', encoding='utf8', newline='\n') as f: f.write('\n'.join(lines))
    notice = ('> **2026-10-20 E553三列跨案例精确矛盾检查完成**：一次CPU证明乘子LP找到Scott两保护与Wayne两误差的四行证据，'
        '三列残差严格0、负常数；独立Cramer及输出公式复核通过。只排除保存三列一阶模型，非有限步/全空间结论。'
        '0GPU/0参数点，原资源闭、质量173/75保持；下一仅CPU跨案例信息设计。见[实际证据]({link})。')
    for file in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/file; raw = path.read_bytes()
        p.c.require('E553三列跨案例精确矛盾检查完成' not in raw.decode('utf8'), 'Fresh E553 publication')
        nl = '\r\n' if b'\r\n' in raw else '\n'
        link = ('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition = (notice.format(link=link)+nl+nl).encode('utf8')
        if file == 'PROGRESS.md': raw = addition+raw
        else:
            i = raw.index(b'\n')+1; raw = raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path = ROOT/'paper-workbench/experiments.md'; raw = path.read_bytes(); nl = '\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-553 |' not in raw and raw.count(b'| E-552 |') == 1, 'Fresh experiment row')
    row = ('| E-553 | 三列跨案例必要条件矛盾 | 一次27168行CPU证明乘子搜索、四行原始精确及独立Cramer/输出公式 | '
        'Scott两保护/Wayne两误差构成保存三列矛盾；原STOP/截止/资源闭，0GPU | [实际证据](../'+NS+'/result_summary_zh.md) | '
        '只限保存局部模型；非有限非线性或全空间不可能 | 下一CPU跨案例原生余切/共享参数信息设计，不重试LP/新GPU |')
    path.write_bytes(raw.replace(b'| E-552 |', (row+nl).encode('utf8')+b'| E-552 |', 1))
    def command(args):
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode == 0, 'Delivery command '+args[-1])
        return dict(exit_code=r.returncode, stdout=r.stdout, stderr=r.stderr)
    python = str(ROOT/'.venv/Scripts/python.exe')
    update = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'update'])
    check = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'check'])
    diff = command(['git', 'diff', '--check', '--']+DOCS+[p.SOURCE, SOURCE, 'assets/three_column_affine_proof_e553_v1.py', 'assets/prepare_e553_three_column_obstruction_v1.py'])
    p.c.require('broken links     : 0' in update['stdout'], 'No broken links')
    for b in plan['input_bindings']: p.check(b)
    paths = [x.relative_to(ROOT).as_posix() for folder in (ROOT/NS, ROOT/p.PREP) for x in sorted(folder.iterdir()) if x.is_file()]
    paths += DOCS+[SOURCE, p.SOURCE, 'assets/three_column_affine_proof_e553_v1.py', 'assets/prepare_e553_three_column_obstruction_v1.py']
    save('post_delivery_check_v1.json', dict(status='PASS_E553_ACTUAL_THREE_COLUMN_EXACT_OBSTRUCTION_DELIVERED',
        bindings=[p.bind(x) for x in paths], independent_binding=verified, next_scope_binding=next_scope,
        exact_obstruction_admitted=True, original_process_exit_fact=exit_fact, new_solver_calls=1, new_GPU_calls=0,
        new_coefficients=0, new_parameter_directions=0, new_parameter_points=0, optimizer_updates=0,
        training_admitted=False, manuscript_or_default_changed=False, workbench_update=update, workbench_check=check, diff_check=diff))
    print(json.dumps(dict(status='PASS_E553_DELIVERY', exact_saved_three_column_obstruction=True,
        support_rows=4, cases_in_support=2, new_solver_calls=1, new_GPU_calls=0, broken_links=0)))


if __name__ == '__main__': main()
