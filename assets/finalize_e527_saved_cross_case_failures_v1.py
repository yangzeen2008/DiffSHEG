# -*- coding: utf-8 -*-
"""Independently reconcile and publish saved-case descriptive analysis."""
from pathlib import Path
from collections import Counter
import json, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e527_saved_cross_case_failures_v1 as e
p, a = e.p, e.a
SOURCE = 'assets/finalize_e527_saved_cross_case_failures_v1.py'
DOCS = ['PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md',
        'paper-workbench/experiments.md', 'paper-workbench/DASHBOARD.md']


def main():
    a.budget()
    completion = p.read(e.NS + '/CPU_completion_v1.json')
    p.c.require(completion['status'] == 'COMPLETE_E527_CPU_ANALYSIS' and not completion['framework_imported']
        and completion['no_child_process_started'] and completion['CPU_seconds'] < 90
        and completion['CPU_peak_RSS_bytes'] < 2 << 30, 'One completed framework-free CPU analysis')
    p.binding_check(completion['result_binding'])
    data = p.read(completion['result_binding']['path'])
    for binding in data['input_bindings']: p.binding_check(binding)
    for namespace in (e.OLD, a.NS):
        receipt = p.read(namespace + '/post_delivery_check_v1.json')
        for binding in receipt['bindings']:
            if binding['path'].startswith(namespace + '/'): p.binding_check(binding)
    rows = data['all173_cross_case_rows']; p.c.require(len(rows) == 173, 'All173 rows included')
    native = [r['new_Wayne'] for r in rows]
    methods = {}
    for label, key in (('B1', 'new_B1'), ('CFM', 'new_CFM'), ('fixed_E521', 'fixed_E521')):
        methods[label] = sum(r[key] <= min(r['new_B1'], r['new_CFM']) for r in native)
    causes = Counter()
    for row in native:
        a1, b1, v = row['new_B1'], row['new_CFM'], row['fixed_E521']
        if v > min(a1, b1): causes['both' if v > a1 and v > b1 else 'B1_only' if v > a1 else 'CFM_only'] += 1
    p.c.require(dict(causes) == data['failed_reference_causes'] and sum(causes.values()) == 98
        and methods['fixed_E521'] == 75 and all(r['old_Scott']['passed'] for r in rows), 'All native counts independently reconciled')
    counts = Counter(x['family']+'/'+x['side'] for x in data['all100_physical_failures'])
    p.c.require(dict(counts) == data['physical_family_and_side_counts'] and sum(counts.values()) == 100,
                'All physical side counts independently reconciled')
    p.c.require(len(data['all40_amplitude_failure_directions']) == 40
        and sum(x['direction']=='too_low_for_interval' for x in data['all40_amplitude_failure_directions']) == 31
        and sum(x['direction']=='too_high_for_interval' for x in data['all40_amplitude_failure_directions']) == 9,
        'Both actual amplitude failure directions retained')
    pose = [r for r in native if r['metric'].startswith('component_mse/gesture_pose/')]
    p.c.require(len(pose) == 15 and not any(r['passed'] for r in pose), 'All15 gesture pose MSE conditions failed')
    next_scope = p.read(e.NS+'/next_CPU_two_case_acceptance_preparation_scope_v1.json')
    p.c.require(not next_scope['automatic_GPU_execution'] and next_scope['new_GPU_calls'] == 0
        and next_scope['new_coefficients'] == 0 and next_scope['predicted_joint_feasibility']=='UNKNOWN_NO_WAYNE_RESPONSE_MATRIX',
        'Future work remains CPU preparation, no speculative response reuse')
    independent = e.save('independent_descriptive_counts_v1.json', dict(
        status='PASS_E527_SAVED_COUNTS_INDEPENDENTLY_RECONCILED', analysis_binding=completion['result_binding'],
        new_Wayne_native_passed_under_same_paired_caps=methods, failed_reference_causes=dict(causes),
        gesture_pose_MSE_failed=15, gesture_pose_MSE_total=15, physical_side_counts=dict(counts),
        B1_and_CFM_are_reference_points_not_required_to_dominate_each_other=True,
        no_case_average_no_independent_sample_inference=True, no_new_model_or_framework=True))
    report = e.OUT/'result_summary_zh.md'
    with report.open('a', encoding='utf8', newline='\n') as f:
        f.write('\n独立计数补充：在同一新Wayne双参考最小门槛下，B1为{}/173、原固定CFM为{}/173、固定E521为75/173。参考点各自不保证胜过另一个参考；这些是单例描述计数，不是独立样本成功率，也没有改变完整通过条件。\n'.format(methods['B1'], methods['CFM']))
    notice = ('> **2026-10-20 E527跨案例失败定位完成**：Wayne98项失败分为B1单侧65/CFM单侧7/双侧26；'
        '幅度31下界与9上界越界，15/15手势姿态MSE失败，六区域组均受影响，不能只归因接缝或统一缩幅。'
        '两例参数身份一致，原Scott173/173保持；下一仅CPU准备各案例条件的联合验收与缺失响应清单，'
        '不重调系数、不GPU或自动余7例/训练。见[失败定位](\u007blink\u007d)。')
    for file in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path=ROOT/file; raw=path.read_bytes()
        p.c.require('E527跨案例失败定位完成' not in raw.decode('utf8'), 'Fresh E527 publication')
        nl='\r\n' if b'\r\n' in raw else '\n'
        link=('../' if file.startswith('paper-workbench/') else '')+e.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md': raw=addition+raw
        else:
            i=raw.index(b'\n')+1; raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md'; raw=path.read_bytes()
    p.c.require(b'| E-527 |' not in raw and raw.count(b'| E-526 |')==1, 'One new experiment row')
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-527 | 保存的Scott/Wayne失败定位 | 同固定参数与173指标/物理侧分层对齐，无原误差跨例平均 | '
        '98失败=65 B1单侧+7 CFM单侧+26双侧；31幅度下/9上，15姿态MSE全失败；0GPU | '
        '[完整定位](../'+e.NS+'/result_summary_zh.md) | 案例相关折衷，非已证根因/联合可行性 | '
        '下一CPU两例联合验收合同/缺失证据，不求解、不调系数、无其他案例/训练 |')
    path.write_bytes(raw.replace(b'| E-526 |',(row+nl).encode('utf8')+b'| E-526 |',1))

    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    paths=[x.relative_to(ROOT).as_posix() for x in sorted(e.OUT.rglob('*')) if x.is_file()]+[e.SOURCE,SOURCE]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in paths),'Fresh E527 delivery receipt')
    for binding in data['input_bindings']: p.binding_check(binding)
    e.save('post_delivery_check_v1.json', dict(status='PASS_E527_SAVED_FAILURE_ANALYSIS_DELIVERED',
        bindings=[e.bind(x) for x in paths], independent_counts_binding=independent,
        original_Scott_and_Wayne_results_preserved=True, no_network_outputs_changed=True,
        old_Scott_native_passed=173, new_Wayne_native_passed=75, new_GPU_calls=0, new_outputs=0,
        new_coefficients=0, new_parameter_points=0, optimizer_updates=0, remaining_cases_started=False,
        training_admitted=False, manuscript_or_default_changed=False, next_work='CPU two-case condition preparation only',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E527_DELIVERY',new_Wayne_native_counts=methods,
        failed_reference_causes=dict(causes),new_GPU_calls=0,broken_links=0)))


if __name__=='__main__': main()
