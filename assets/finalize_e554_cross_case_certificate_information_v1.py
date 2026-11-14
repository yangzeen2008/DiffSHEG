"""Independently freeze the exact cross-case output-cotangent specification."""
from pathlib import Path
from fractions import Fraction as F
import json, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from assets import design_e554_cross_case_certificate_information_v1 as d
e = d.e; NS = d.NS
SOURCE = 'assets/finalize_e554_cross_case_certificate_information_v1.py'
DOCS = ['PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md', 'paper-workbench/experiments.md', 'paper-workbench/DASHBOARD.md']


def main():
    complete = e.read(NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete['attribution_binding'], complete['comparison_binding'], complete['cotangent_design_binding']]: e.check(b)
    e.require(not complete['binary_arrays_or_parameter_maps_read'] and complete['CPU_seconds'] < 90
        and complete['CPU_peak_RSS_bytes'] < 2 << 30, 'Actual metadata-only CPU completion')
    for key in ('new_AD_calls', 'new_GPU_calls', 'new_solver_calls', 'new_parameter_VJPs', 'new_parameter_directions', 'new_parameter_points', 'new_coefficients', 'optimizer_updates'):
        e.require(complete[key] == 0, 'Zero new execution '+key)
    attribution = e.read(complete['attribution_binding']['path']); design = e.read(complete['cotangent_design_binding']['path'])
    routes = e.read(complete['comparison_binding']['path']); proof = e.read(d.PREV+'/exact_necessary_conjunction_obstruction_v1.json')
    plan = e.read('logs/e551_current_gradient_two_case_response_20261020/execution_plan_v1.json')
    registry = e.read('logs/e551_current_gradient_two_case_response_20261020/saved_three_column_two_case_response_registry_v1.json')
    exact = [F(0)]*3; machine = [F(0)]*3; exact_scalar = F(0); machine_scalar = F(0); terms = []
    for ci, case in enumerate(design['cases']):
        current = e.read(registry['cases'][ci]['columns'][2]['response_binding']['path'])
        context = {r['metric']: r for r in current['current_branch_context']['native_guard_rows']}
        raw = [e.read(c['response_binding']['path']) for c in registry['cases'][ci]['columns']]
        native = [{r['metric']: r for r in x['native_rows']} for x in raw]
        ce = [F(0)]*3; cm = [F(0)]*3; se = F(0); sm = F(0)
        for term in case['primitive_terms']:
            index = term['support_index']; original = proof['support_rows'][index]; lam = F(proof['proof_weights_exact'][index]); rounded = F(float(lam)); key = term['key']
            e.require(original['case_index'] == ci and original['metric'] == key and term['current_metric_context'] == context[key], 'Exact original case-specific context')
            e.require(term['exact_certificate_multiplier'] == str(lam) and term['coefficient_binary_exact'] == str(rounded)
                and term['coefficient_rounding_exact'] == str(rounded-lam), 'Original exact proof and independently rounded coefficient')
            e.require(F(term['actual_native_value'])-F(term['native_cap']) == -F(original['constant_exact']), 'Own native value and cap')
            for j in range(3):
                derivative = F(native[j][key]['plus_derivative'])
                e.require(F(term['native_plus_slopes'][j]) == derivative == -F(original['slack_derivatives_exact'][j]), 'All12 original native products')
                ce[j] += lam*derivative; cm[j] += rounded*derivative
            se += lam*(-F(original['constant_exact'])); sm += rounded*(-F(original['constant_exact']))
            terms.append(term)
        e.require(list(map(str, ce)) == case['exact_certificate_native_plus_moments'] and list(map(str, cm)) == case['Float64_weight_native_plus_moments_exact'], 'Own-case exact and rounded three-column products')
        e.require(str(se) == case['exact_case_native_violation'] and str(sm) == case['Float64_case_native_violation_exact'], 'Own-case native scalar')
        for j in range(3): exact[j] += ce[j]; machine[j] += cm[j]
        exact_scalar += se; machine_scalar += sm
        expected_arrays = [plan['case_specs'][ci]['fixed_primal_reference_binding'], plan['case_specs'][ci]['scoring_only_inputs_binding']]
        for previous in ('logs/e534_strict_common_anchor_direction00_20261020', 'logs/e538_strict_common_anchor_direction01_20261020', 'logs/e551_current_gradient_two_case_response_20261020'):
            expected_arrays.append(e.read(previous+'/'+('Scott_GPU' if ci == 0 else 'Wayne_GPU')+'/GPU_worker_result_v1.json')['raw_binding'])
        e.require(case['array_bindings'] == expected_arrays and len(expected_arrays) == 5, 'Each original reference/own GT/three captures, metadata only')
    e.require(exact == [F(0)]*3 and exact_scalar == -F(proof['weighted_constant_exact'])
        and str(machine_scalar) == design['expected_joint_native_violation_exact']
        and list(map(str, machine)) == design['expected_combined_JVP_products_exact'], 'Independent shared exact and rounded scalar/products')
    e.require([t['mean_entries'] for t in terms] == [1800, 12, 1392, 1512], 'Actual18 finger joints,4 arm joints,24/27 face groups and original means')
    e.require(len(design['future_array_bindings']) == 10 and design['maximum_CPU_output_autograd_calls'] == 1
        and design['total_output_coordinates'] == 23040, 'Ten original archives and exactly one prospective two-leaf CPU AD')
    # Existing helper unconditionally takes min(margins); the new Wayne case has no rotation-log terms.
    geometry = (ROOT/'assets/native3_output_geometry_e543_v1.py').read_text('utf8')
    e.require('minimum_principal_log_pi_gap=min(margins)' in geometry and 'face_acceleration' not in geometry,
        'Confirm actual source gaps before implementation')
    implementation = d.save('required_CPU_implementation_changes_v1.json', dict(status='CPU_DESIGN_REQUIRED_SOURCE_CHANGES_NOT_IMPLEMENTED',
        base_geometry_binding=e.binding('assets/native3_output_geometry_e543_v1.py'),
        requirements=['Extend actual forward/analytic helper for repeated-difference face_acceleration with58x24 entries and overlap-safe transpose accumulation.',
            'Handle Wayne face-only packet explicitly: no selected rotation logs, so report no_rotation_logs=True and minimum_principal_log_pi_gap=None; never call min(empty). Keep Scott actual SO3 branch checks.',
            'Use two case-local packets and two output leaves. Do not retain the old Wayne-only hardcoded term-count/channel-count/reference-index assertions.',
            'Extend actual archive boundary to10 fixed original inputs and one exclusive output archive with two anchors/two AD seeds/two independent seeds. No other binary files or model/parameter imports.',
            'Parameter VJP executor is not ready: current code hardcodes case_specs[1]. Future case-aware version must bind own features, own reference/seed and restore original state per case.',
            'A prospective shared-parameter norm is norm(gScott+gWayne)^2, not norm(gScott)^2+norm(gWayne)^2. Check common552 names/shapes/offsets and stable cross-case cancellation before any new direction.'],
        source_gap_is_not_an_executed_failure=True, AD_calls=0, GPU_calls=0))
    review = d.save('independent_cross_case_semantic_design_review_v1.json', dict(status='PASS_E554_NATIVE4_DESIGN_AND_EXACT_ROUNDING',
        design_binding=complete['cotangent_design_binding'], required_implementation_binding=implementation,
        exact_joint_native_products=list(map(str, exact)), Float64_joint_native_products_exact=list(map(str, machine)),
        exact_joint_native_violation=str(exact_scalar), Float64_joint_native_violation_exact=str(machine_scalar),
        mean_entries=[t['mean_entries'] for t in terms], own_case_packet_count=2, original_archive_count=10,
        future_output_coordinates=23040, parameter_gradient_cancellation_still_unknown=True,
        no_new_AD_GPU_solver_or_binary_reads=True))
    old_scope = e.read(NS+'/next_CPU_two_case_native4_cotangent_scope_v1.json')
    next_scope = d.save('next_CPU_two_case_native4_execution_scope_v1.json', dict(old_scope,
        input_bindings=[review, implementation]+old_scope['input_bindings'],
        admitted_implementation_requirements_binding=implementation,
        replaces_design_only_scope='next_CPU_two_case_native4_cotangent_scope_v1.json'))
    lines = ['# E554：四条件跨案例信息与最小下一检查', '',
        '**下一步先在CPU同时核对Scott与Wayne的输出余切；不需要立即开启GPU。已有Wayne三项组合梯度不能代替这次跨案例四项组合。** 本轮只读取JSON和源码，未读取输出数组或完整参数图，没有AD、求解器或参数更新。', '',
        '## 已确定的真实指标定义', '', '| 案例 / 条件 | 原支持与均值 | 当前状态 |', '|---|---|---|',
        '| Scott左手指幅度 | 10:20的全部10×10有序帧对×18关节，共1800个向量范数平方取均值后开方，再对自身目标取绝对误差 | 低于自身目标，原生指标通过 |',
        '| Scott右臂接缝姿态 | 30/40/50三帧×4关节，共12个SO3误差向量范数平方的均值 | 原生指标通过 |',
        '| Wayne other_face全段加速度 | 2至59端点，共58个三帧差分×24通道=1392项 | 原生指标失败 |',
        '| Wayne mouth_jaw内部速度 | 1至59端点剔除30/40/50，共56个双帧差分×27通道=1512项 | 原生指标失败 |', '',
        '面部速度按dt=1/15差分；加速度保持原实现先一次diff/dt再一次diff/dt，解析转置需正确累加重叠帧。不能用接缝速度代替内部速度，也不能将姿态向量范数均值再除以3。已有余切助手缺少加速度分支；Wayne此次只有面部项，还需处理没有旋转日志时的空列表，避免无条件min(empty)。这是执行前发现的实现需求，本轮没有AD执行失败。', '',
        '## 为什么必须核对两案例', '',
        '精确证明乘子只在两案例相加后消去三列。原生误差组合在Scott上的三列投影约为−0.0600355965183、+0.00161716295789、+0.0336888269104；Wayne为相反方向。只检查合计会掩盖两案例互相抵消，故下一检查需保留各案例和合计两层记录。', '',
        '证明乘子先精确保存，再独立转换Float64，不能重新归一化。Float64组合的三列投影约为{:.12g}、{:.12g}、{:.12g}，保持真实舍入残差。原生组合值约{:.12g}，不是未来线性q·Y的值，也不是质量评分。'.format(*[float(x) for x in machine], float(machine_scalar)), '',
        'E547的同点完整梯度来自Wayne另一组三项，和此次四项没有同名指标；缺少两案例各自的信息。下一CPU任务拟只调用一次输出autograd，以两个60×192输出作为叶子，共23040坐标；先核对4项值和12项独立原生JVP配对，再核对两份完整余切、6项案例组合配对及3项联合配对。三列响应均已存在，无需重测JVP。', '',
        '## 后续参数信息需求与成本边界', '',
        'CPU余切通过后才可能准备两个顺序执行的同E521参数VJP，每例使用自身的参考、特征、输出种子及完整20帧历史。两图必须在相同552张参数的名称/形状/坐标上相加；不能拼成两个独立参数块，也不能用各自范数平方之和替代合成梯度范数平方。参数梯度可能跨案例抵消，输出余切非零不保证合成参数梯度非零。', '',
        '历史单例Wayne VJP共享owner约450.844秒、GPU工作约378.328秒，主存峰值约{:.2f}GiB、CUDA分配峰值约{:.2f}GiB；两案例实际成本还未测量。这是历史成本参考，不能作为新任务耗时或内存保证。每完整梯度图1248337792字节，两个组件图合计2496675584字节；可以流式核对合成量而不额外保存第三张图。旧GPU执行器硬编码Wayne参考索引，尚不能直接用于Scott，当前没有GPU就绪声明。'.format(routes['prospective_parameter_stage']['historical_one_Wayne_CPU_peak_RSS_bytes']/(1 << 30), routes['prospective_parameter_stage']['historical_one_Wayne_CUDA_peak_allocated_bytes']/(1 << 30)), '',
        '下一范围仅CPU实现、预检及最多一次双叶输出AD：120秒owner、90秒工作、2GiB主存，真实STOP/截止/原进程Job和句柄清理、固定10输入与唯一输出边界。遇错误停止，不自动重试。没有模型/参数AD、GPU、新梯度图、方向、参数点、求解或训练。', '',
        '即便未来采得证据之外的新信息，仍不等于完整条件可行；所有Scott/Wayne原生、物理侧、下限、严格局部与OR条件继续保留。质量仍Scott173/173、Wayne75/173。', '',
        '[四条件精确定义与配对](actual_four_condition_native_semantics_and_pairings_v1.json) · [已有信息与成本](existing_information_and_minimum_new_measurement_v1.json) · [CPU余切设计](two_case_native4_output_cotangent_design_v1.json) · [独立语义复核](independent_cross_case_semantic_design_review_v1.json) · [下一CPU执行范围](next_CPU_two_case_native4_execution_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x', encoding='utf8', newline='\n') as f: f.write('\n'.join(lines))
    notice = ('> **2026-10-20 E554跨案例四条件信息设计完成**：各自GT/目标/上界、1800/12/1392/1512原生支持及三列配对固定；'
        '原Wayne旧梯度不可替代，未来共享参数梯度须相加复核抵消。加速度/面部独占空旋转日志与旧Wayne硬编码已列实现需求。'
        '本轮JSON/源码只读、0AD/0GPU，质量173/75保持；下一仅CPU双叶余切实现/预检及最多一次输出AD。见[信息设计]({link})。')
    for file in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/file; raw = path.read_bytes()
        e.require('E554跨案例四条件信息设计完成' not in raw.decode('utf8'), 'Fresh E554 notice')
        nl = '\r\n' if b'\r\n' in raw else '\n'; link = ('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition = (notice.format(link=link)+nl+nl).encode('utf8')
        if file == 'PROGRESS.md': raw = addition+raw
        else:
            i = raw.index(b'\n')+1; raw = raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path = ROOT/'paper-workbench/experiments.md'; raw = path.read_bytes(); nl = '\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-554 |' not in raw and raw.count(b'| E-553 |') == 1, 'Fresh E554 experiment')
    row = ('| E-554 | 跨案例四条件最小信息设计 | 自身支持/目标、Float64残差、三列逐例与联合配对、共享参数抵消 | '
        '均值1800/12/1392/1512核验；一次双叶CPU余切方案；0数组读取/0AD/0GPU | [信息设计](../'+NS+'/result_summary_zh.md) | '
        '既有Wayne梯度不可替代；输出非零不保证合成参数梯度非零 | 下一CPU实施预检并最多一次两案例输出AD，不新点/求解/训练 |')
    path.write_bytes(raw.replace(b'| E-553 |', (row+nl).encode('utf8')+b'| E-553 |', 1))
    def command(args):
        r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode == 0, 'Delivery command '+args[-1])
        return dict(exit_code=r.returncode, stdout=r.stdout, stderr=r.stderr)
    python = str(ROOT/'.venv/Scripts/python.exe')
    update = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'update'])
    check = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'check'])
    diff = command(['git', 'diff', '--check', '--']+DOCS+[SOURCE, d.SOURCE])
    e.require('broken links     : 0' in update['stdout'], 'No broken workbench links')
    for b in complete['input_bindings']: e.check(b)
    paths = [x.relative_to(ROOT).as_posix() for x in sorted((ROOT/NS).iterdir()) if x.is_file()]+DOCS+[SOURCE, d.SOURCE]
    d.save('post_delivery_check_v1.json', dict(status='PASS_E554_CROSS_CASE_INFORMATION_DESIGN_DELIVERED',
        bindings=[e.binding(x) for x in paths], independent_binding=review, next_scope_binding=next_scope,
        new_AD_calls=0, new_GPU_calls=0, new_parameter_VJPs=0, new_solver_calls=0, new_parameter_directions=0,
        new_parameter_points=0, new_coefficients=0, optimizer_updates=0, training_admitted=False,
        binary_arrays_or_parameter_maps_read=False, manuscript_or_default_changed=False,
        workbench_update=update, workbench_check=check, diff_check=diff))
    print(json.dumps(dict(status='PASS_E554_DELIVERY', own_cases=2, native_terms=4, prospective_output_coordinates=23040,
        new_AD_calls=0, new_GPU_calls=0, broken_links=0)))


if __name__ == '__main__': main()
