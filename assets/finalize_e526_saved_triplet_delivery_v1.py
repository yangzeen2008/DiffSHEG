# -*- coding: utf-8 -*-
"""Publish the closed saved-output readback without altering the E525 stop."""
from pathlib import Path
import json, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import triplet_runtime_e524_v1 as p
from assets import audit_e526_saved_first_triplet_v1 as a

DOCS = ['PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md',
        'paper-workbench/experiments.md', 'paper-workbench/DASHBOARD.md']
SOURCE = 'assets/finalize_e526_saved_triplet_delivery_v1.py'


def main():
    p.c.framework_free()
    completion = p.read(a.NS + '/CPU_completion_v1.json')
    p.c.require(completion['status'] == 'COMPLETE_E526_CPU_READBACK'
        and not completion['framework_imported'] and not completion['GPU_initialized']
        and completion['no_child_process_started'] and completion['CPU_seconds'] < 90
        and completion['CPU_peak_RSS_bytes'] < 2 << 30, 'Closed bounded framework-free CPU review')
    p.binding_check(completion['result_binding'])
    result = p.read(completion['result_binding']['path'])
    p.binding_check(result['original_E525_stop_binding'])
    old = p.read(p.NS + '/actual_outcome_v1.json')
    p.c.require(old['status'] == 'STOP_FIRST_TRIPLET_NO_RETRY' and result['original_E525_stop_preserved']
        and result['CPU_only'] and not result['actual_point_passed'] and result['passed_native173'] == 75
        and result['passed_canonical42'] == 14 and result['passed_floor1440'] == 1439
        and len(result['physical_failed_sides']) == 100 and len(result['OR_groups']) == 7
        and all(x['passed'] for x in result['OR_groups']), 'Honest saved-case failure retained')
    archived = p.read(p.NS + '/post_delivery_check_v1.json')
    for row in archived['bindings']:
        if row['path'].startswith(p.NS + '/'):
            p.binding_check(row)
    for row in result['all_raw_bindings'] + [result['reference_contract_binding'], result['details_binding']]:
        p.binding_check(row)
    brief = ('> **2026-10-20 E526首例跨片段结果已独立复核**：新Wayne固定E521为75/173、14/42、1439/1440，'
        '100物理侧失败，7/7 OR通过；原Scott173/173保持。E525首窗Float32空前缀被读回器误判，'
        '已只用保存输出纠正类型检查，原停止记录保留；39数组/11970侧及全部原门复核一致，无GPU重跑。'
        '各计算资源已闭，下一仅CPU比较已存跨案例失败，不自动余7例或调系数/训练。见[独立结果]({link})。')
    for file in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT / file; raw = path.read_bytes()
        p.c.require('E526首例跨片段结果已独立复核' not in raw.decode('utf8'), 'Fresh E526 publication')
        nl = '\r\n' if b'\r\n' in raw else '\n'
        link = ('../' if file.startswith('paper-workbench/') else '') + a.NS + '/result_summary_zh.md'
        addition = (brief.format(link=link) + nl + nl).encode('utf8')
        if file == 'PROGRESS.md': raw = addition + raw
        else:
            i = raw.index(b'\n') + 1; raw = raw[:i] + nl.encode() + addition + raw[i:]
        path.write_bytes(raw)
    path = ROOT / 'paper-workbench/experiments.md'; raw = path.read_bytes()
    p.c.require(b'| E-526 |' not in raw and raw.count(b'| E-525 |') == 1, 'One E526 experiment row')
    nl = '\r\n' if b'\r\n' in raw else '\n'
    row = ('| E-526 | 已保存Wayne三方法独立CPU复核 | 保留E525 STOP，按原首窗Float32/后窗Float64核验39数组与全部门 | '
        '75/173、14/42、1439/1440、100侧失败、7/7 OR；0.328秒CPU，无GPU重跑 | '
        '[独立完整结果](../' + a.NS + '/result_summary_zh.md) | 固定单例修正未完整迁移，开发暴露，非泛化证明 | '
        '原GPU/CPU资源闭；下一CPU已有两案例失败比较，无余7例/系数修改/训练 |')
    path.write_bytes(raw.replace(b'| E-525 |', (row + nl).encode('utf8') + b'| E-525 |', 1))

    def command(args):
        run = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding='utf8',
            timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(run.returncode == 0, 'Delivery command passed: ' + args[-1])
        return dict(exit_code=run.returncode, stdout=run.stdout, stderr=run.stderr)

    python = str(ROOT / '.venv/Scripts/python.exe')
    update = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'update'])
    check = command([python, '-B', '-X', 'utf8', 'paper-workbench/tools/workbench.py', 'check'])
    diff = command(['git', '-c', 'core.quotepath=false', 'diff', '--check', '--'] + DOCS)
    p.c.require('broken links     : 0' in update['stdout'], 'No broken workbench links')
    gpu = command(['nvidia-smi', '--query-gpu=uuid,name,memory.free', '--format=csv,noheader,nounits'])
    p.binding_check(result['original_E525_stop_binding'])
    for row in archived['bindings']:
        if row['path'].startswith(p.NS + '/'):
            p.binding_check(row)
    paths = [x.relative_to(ROOT).as_posix() for x in sorted(a.OUT.rglob('*')) if x.is_file()]
    paths += [a.SOURCE, SOURCE] + DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in paths), 'Fresh E526 delivery')
    a.save('post_delivery_check_v1.json', dict(status='PASS_E526_SAVED_FIRST_TRIPLET_DELIVERED',
        bindings=[a.bind(x) for x in paths], actual_point_passed=False, passed_native173=75,
        passed_canonical42=14, passed_floor1440=1439, physical_failed_sides=100, OR_groups_passed=7,
        original_E525_stop_and_all_saved_artifacts_preserved=True, all_original_phase_resources_closed=True,
        original_process_exit_facts=result['original_process_exit_facts'], new_GPU_calls=0, GPU_retries=0,
        new_outputs=0, new_coefficients=0, new_parameter_points=0, optimizer_updates=0,
        remaining_seven_cases_started=False, checkpoint_promoted=False, default_changed=False,
        historical_val_exposure_disclosed=True, training_admitted=False,
        workbench_update=update, workbench_check=check, diff_check=diff, post_cleanup_nvidia=gpu))
    print(json.dumps(dict(status='PASS_E526_DELIVERY', actual_point_passed=False,
        passed_native173=75, old_Scott_passed_native173=173, broken_links=0,
        original_stop_preserved=True, new_GPU_calls=0)))


if __name__ == '__main__':
    main()
