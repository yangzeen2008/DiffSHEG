"""Describe saved common-point responses and exact margins; never solve a step."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from collections import Counter, defaultdict
import hashlib, json, math, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/e535_saved_two_case_direction00_analysis_20261020'
PREV = 'logs/e534_strict_common_anchor_direction00_20261020'
SOURCE = 'assets/analyze_e535_saved_two_case_direction00_v1.py'
BEGAN = time.monotonic()
import psutil
PROC = psutil.Process()
PEAK = 0


def require(test, message):
    if not test: raise ValueError(message)


def budget():
    global PEAK
    PEAK = max(PEAK, PROC.memory_info().rss)
    require(time.monotonic()-BEGAN < 90 and PEAK < 2 << 30, 'CPU90s/2GiB budget')
    require(not any(x in sys.modules for x in ('torch', 'numpy', 'scipy')), 'No scientific framework or model')


def binding(path):
    budget(); raw = (ROOT/path).read_bytes()
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def check(row):
    require(binding(row['path']) == row, 'Exact saved input '+row['path'])


def read(path):
    budget(); return json.loads((ROOT/path).read_text(encoding='utf8'))


def save(name, value):
    budget()
    with (ROOT/NS/name).open('x', encoding='utf8', newline='\n') as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    return binding(NS+'/'+name)


def sign(x):
    require(math.isfinite(x), 'Finite derivative')
    return 'negative' if x < 0 else 'positive' if x > 0 else 'zero'


def screened(d, independent, rules):
    # The old agreement tolerance is a descriptive resolution screen, NOT an error bound.
    limit = rules['slope_abs'] + rules['slope_rel']*abs(independent)
    require(abs(d-independent) <= limit, 'Saved independent derivative agreement')
    resolved = sign(d) == sign(independent) and min(abs(d), abs(independent)) > limit
    return dict(raw_sign=sign(d), independent_sign=sign(independent), original_agreement_limit=limit,
                exceeds_agreement_scale=resolved, certified_sign=False)


def counts(rows, failed_key, derivative_key, beneficial_positive=False):
    result = Counter()
    for row in rows:
        d = row[derivative_key]
        category = ('improves' if (d > 0 if beneficial_positive else d < 0) else
                    'worsens' if d else 'zero')
        result[('failed' if row[failed_key] else 'passed')+'/'+category] += 1
    return dict(result)


def main():
    scope_path = PREV+'/next_CPU_saved_direction00_analysis_scope_v1.json'
    scope = read(scope_path)
    require(scope['new_GPU_calls'] == scope['new_parameter_points'] == scope['new_coefficients'] == 0, 'Saved CPU-only scope')
    inputs = [binding(scope_path), binding(SOURCE)] + scope['input_bindings']
    for row in inputs: check(row)
    plan = read(PREV+'/execution_plan_v1.json')
    for key in ('joint_contract_binding', 'response_numeric_binding'):
        check(plan[key]); inputs.append(plan[key])
    outcome = read(PREV+'/actual_outcome_v1.json')
    require(outcome['status'] == 'COMPLETE_TWO_CASE_COMMON_E521_DIRECTION00' and not outcome['errors']
            and outcome['new_JVPs_completed'] == 2, 'Two fully admitted saved JVPs')
    contract = read(plan['joint_contract_binding']['path']); rules = read(plan['response_numeric_binding']['path'])
    responses = [read(PREV+'/'+phase+'/case173_and5985_directional_response_v1.json') for phase in ('Scott_CPU','Wayne_CPU')]
    (ROOT/NS).mkdir(exist_ok=False)
    def audit(event, args):
        require(event not in ('subprocess.Popen', 'socket.__new__'), 'No analysis children or network')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            require(not path.suffix.lower() in ('.bin','.npz','.tar','.pt','.pth'), 'Saved JSON only, no model/output-array/map reads')
    sys.addaudithook(audit)
    cases = []; native_tables = []; physical_tables = []; local_rows = []; floor_rows = []; OR_rows = []
    for case, response in zip(contract['cases'], responses):
        require(case['case_id'] == response['case_id'] and case['scientific_tolerance'] == 0, 'Own case and unchanged caps')
        guards = {r['metric']:r for r in case['native173']}; native = []
        for row in response['native_rows']:
            cap = guards[row['metric']]['cap']; slack = F(cap)-F(row['value'])
            require(cap == row['cap'] and (slack >= 0) == row['passed'], 'Exact native decision')
            item = dict(row, exact_slack=str(slack), slack_float=float(slack), failed=slack < 0,
                        plus_screen=screened(row['plus_derivative'],row['independent_plus'],rules),
                        minus_screen=screened(row['minus_derivative'],row['independent_minus'],rules))
            native.append(item)
        require(len(native) == len(guards) == 173, 'All173 native metrics')
        table = {r['metric']:r for r in native}; native_tables.append(table)
        primitives = response['primitive_rows']; sides = []
        require(len(primitives) == len(case['physical_primitives']) == 5985, 'All5985 primitive identities')
        for row in response['physical_sides']:
            i = row['original_side_index']//2; upper = row['original_side_index']%2 == 0
            primitive = primitives[i]; expected = case['physical_primitives'][i]
            require(i == primitive['index'] == expected['index'] and row['key'] == primitive['key'] == expected['key'], 'Exact side identity')
            slack = F(Decimal(expected['upper_exact']))-F(primitive['value']) if upper else F(primitive['value'])-F(Decimal(expected['lower_exact']))
            d = -primitive['plus_derivative'] if upper else primitive['plus_derivative']
            di = -primitive['independent_plus'] if upper else primitive['independent_plus']
            require(slack == F(row['current_exact_slack']) and row['failed'] == (slack < 0)
                    and row['plus_slack_derivative'] == d and row['minus_slack_derivative'] == -d, 'Exact saved side and responses')
            sides.append(dict(row, slack_float=float(slack), family=expected['family'], side='upper' if upper else 'lower',
                              plus_screen=screened(d,di,rules),minus_screen=screened(-d,-di,rules)))
        require(len(sides) == 11970 and sum(r['failed'] for r in sides) == len(response['actual_case_decision']['failed_physical_sides']), 'All11970 sides')
        physical_tables.append({r['original_side_index']:r for r in sides})
        for local in case['local_caps']:
            row = table[local['metric']]; slack = F(local['local_prediction_upper'])-F(row['value'])
            require(local['actual_scientific_cap'] == row['cap'], 'Original stricter local cap separate from scientific cap')
            local_rows.append(dict(case_id=case['case_id'],**local,value=row['value'],exact_local_slack=str(slack),
                local_slack_float=float(slack),passed=slack>=0,plus_derivative=row['plus_derivative'],minus_derivative=row['minus_derivative']))
        for link in case['floor1440']:
            i = link['primitive_index']; row = physical_tables[-1][2*i+1]
            # Original floor need not be identical to the effective physical lower bound.
            value = primitives[i]['value']; slack = F(value)-F(link['original_floor']['required_raw_floor'])
            floor_rows.append(dict(case_id=case['case_id'],**link,actual=value,exact_slack=str(slack),failed=slack<0,
                plus_slack_derivative=primitives[i]['plus_derivative'],minus_slack_derivative=primitives[i]['minus_derivative']))
        original_groups = {r['metric']:r for r in case['OR7']}; grouped = defaultdict(list)
        for row in response['OR_alternatives']:
            group = original_groups[row['metric']]; i = row['primitive_index']; primitive = primitives[i]
            require(i in group['candidate_primitive_indices'], 'Original OR candidate')
            le = group['operator'] == 'some_cell_le'; bound = F(Decimal(group['bound_exact']))
            slack = bound-F(primitive['value']) if le else F(primitive['value'])-bound
            d = -primitive['plus_derivative'] if le else primitive['plus_derivative']
            require(slack == F(row['exact_slack']) and row['satisfied'] == (slack>=0) and row['plus_slack_derivative'] == d, 'Exact OR side')
            grouped[row['metric']].append(row)
        for key, rows in grouped.items():
            group = original_groups[key]; satisfied = [r for r in rows if r['satisfied']]
            require(len(rows) == len(group['candidate_primitive_indices']) and len(satisfied)>0, 'Complete OR alternatives and present pass')
            OR_rows.append(dict(case_id=case['case_id'],metric=key,candidate_count=len(rows),satisfying_count=len(satisfied),
                plus_counts_on_satisfied=dict(Counter(sign(r['plus_slack_derivative']) for r in satisfied)),
                minus_counts_on_satisfied=dict(Counter(sign(r['minus_slack_derivative']) for r in satisfied)),
                maximum_exact_current_slack=str(max(F(r['exact_slack']) for r in rows)),witness_selected=False))
        families = {}
        for family in sorted({r['metric'].split('/')[0] for r in native}):
            subset = [r for r in native if r['metric'].startswith(family+'/')]
            families[family] = {o:counts(subset,'failed',o+'_derivative') for o in ('plus','minus')}
        case_summary = dict(case_id=case['case_id'],native_orientation_counts={o:counts(native,'failed',o+'_derivative') for o in ('plus','minus')},
            physical_orientation_counts={o:counts(sides,'failed',o+'_slack_derivative',True) for o in ('plus','minus')},native_families=families,
            native_failed_unresolved_by_agreement_scale={o:sum(r['failed'] and not r[o+'_screen']['exceeds_agreement_scale'] for r in native) for o in ('plus','minus')},
            physical_failed_unresolved_by_agreement_scale={o:sum(r['failed'] and not r[o+'_screen']['exceeds_agreement_scale'] for r in sides) for o in ('plus','minus')})
        cases.append(case_summary)
        save(('Scott' if len(cases)==1 else 'Wayne')+'_all_native_and_physical_margins_v1.json',dict(case_id=case['case_id'],native_rows=native,physical_sides=sides))
    require(len(local_rows)==2 and all(r['passed'] for r in local_rows) and len(floor_rows)==2880 and len(OR_rows)==14, 'All local/floor/OR obligations')
    trades = []
    for key, wayne in native_tables[1].items():
        scott = native_tables[0][key]
        if not wayne['failed']: continue
        for orientation in ('plus','minus'):
            if wayne[orientation+'_derivative']<0 and scott[orientation+'_derivative']>0:
                trades.append(dict(metric=key,orientation=orientation,Wayne_exact_deficit=str(-F(wayne['exact_slack'])),
                    Wayne_derivative=wayne[orientation+'_derivative'],Scott_exact_slack=scott['exact_slack'],Scott_slack_float=scott['slack_float'],
                    Scott_derivative=scott[orientation+'_derivative'],
                    both_exceed_original_agreement_scale=all(r[orientation+'_screen']['exceeds_agreement_scale'] for r in (scott,wayne))))
    require(Counter(r['orientation'] for r in trades) == Counter(plus=29,minus=6), 'Reconciles E534 raw benefit/protection counts')
    summary = dict(status='COMPLETE_E535_SAVED_DIRECTION00_MARGIN_AND_TRADEOFF_DESCRIPTION',cases=cases,
        all_benefit_protection_tradeoffs=trades,local_protection_rows=local_rows,all_floor_links=floor_rows,all_OR_group_summaries=OR_rows,
        original_OR_alternatives_preserved_in_bound_inputs=True,OR_witness_selected=False,
        resolution_screen='Same-sign independent output-geometry formulas with magnitude greater than original agreement tolerance; descriptive only, not a certified derivative error interval.',
        raw_signs_do_not_certify_finite_motion=True,scientific_tolerance=0,finite_step_selected=False,coefficient_fit=False,
        joint_feasibility='UNKNOWN_ONE_COLUMN_ONLY',new_GPU_calls=0,new_network_AD_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)
    result = save('saved_two_case_margin_and_tradeoff_analysis_v1.json',summary)
    save('next_CPU_common_anchor_information_scope_v1.json',dict(status='CPU_ONLY_NEXT_INFORMATION_DESIGN',input_bindings=[result]+inputs,
        scope='Use the saved two-case direction0 evidence and metadata of existing direction catalog to define the next information requirement at the exact E521 anchor. Distinguish existing parameter directions from missing case/anchor responses. Preserve all two-case original and local/OR protections; specify minimal additional common-point measurement and numerical verification before any solve. No new direction vectors, gradient/JVP execution, coefficient fitting, finite step, training or other cases.',
        automatic_GPU_execution=False,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    for row in inputs: check(row)
    lines = ['# E535：双案例方向0的余量与取舍', '',
        '**方向0两个朝向都同时改善和恶化Wayne的部分失败项；仅凭改善项数量不能选修正方向。** 本次只用已保存JSON做CPU分析，未运行模型或GPU，未求系数或选择步长。', '',
        '| 朝向 | Wayne失败指标改善/恶化 | Wayne物理失败侧改善/恶化 | 改善Wayne但侵蚀Scott同名指标 |', '|---|---:|---:|---:|']
    for o in ('plus','minus'):
        n=cases[1]['native_orientation_counts'][o]; s=cases[1]['physical_orientation_counts'][o]
        lines.append('| {} | {}/{} | {}/{} | {} |'.format(o,n.get('failed/improves',0),n.get('failed/worsens',0),s.get('failed/improves',0),s.get('failed/worsens',0),sum(r['orientation']==o for r in trades)))
    lines += ['', '这里的改善/恶化是当前点原始导数符号。没有把导数符号当作有限移动结果，也没有把指标/物理侧/下限等重叠义务相加当独立样本。', '',
        'Scott在这些取舍项上仍有正余量，故响应符号相反不等于两例不可兼容。全部精确余量以有理数保存，未用浮点容差改写通过条件。', '',
        '| Scott更严格局部保护 | 当前值 | 局部上界 | 剩余余量 | 正向导数 |', '|---|---:|---:|---:|---:|']
    for r in local_rows: lines.append('| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(r['metric'],r['value'],r['local_prediction_upper'],r['local_slack_float'],r['plus_derivative']))
    lines += ['', '两项正向均侵蚀、反向均增加局部余量。它们是保留的更严格局部保护，不能只检查173项科学上界而漏掉。', '',
        '独立输出几何公式的符号与既有误差尺度筛查已逐项记录。该尺度原本用于数值一致性验收，并非网络参数导数的严格误差界，不能据此宣称符号已认证。', '',
        '复核范围：346项原生精确余量、23940物理侧、2880原下限、两项Scott局部上界、14组OR及全部27360备选。OR未挑选固定见证。Scott173/173、Wayne75/173保持，联合条件仍未通过。', '',
        '下一步只在CPU明确还缺哪些同E521参数点、同一方向的跨案例响应信息，再准备最小必要测量。当前单列不能证明全空间可行或不可行，不启动新JVP、求解、参数点、训练或其余案例。', '',
        '[完整余量与取舍](saved_two_case_margin_and_tradeoff_analysis_v1.json) · [下一CPU信息需求](next_CPU_common_anchor_information_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    save('CPU_completion_v1.json',dict(status='COMPLETE_E535_CPU_ANALYSIS',input_bindings=inputs,result_binding=result,
        CPU_seconds=time.monotonic()-BEGAN,CPU_peak_RSS_bytes=PEAK,no_framework_or_model=True,no_children_or_network=True,
        exact_inputs_unchanged=True,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E535_CPU_ANALYSIS',cases=cases,tradeoffs=len(trades),CPU_seconds=time.monotonic()-BEGAN,CPU_peak_RSS_bytes=PEAK)))


if __name__ == '__main__': main()
