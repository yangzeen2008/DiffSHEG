"""Deliver E466 real startup stop and E467 CPU bootstrap repair evidence."""
from pathlib import Path
import json, subprocess, sys
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import prepare_e467_gpu_bootstrap_fix_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c = p.c
SOURCE = 'assets/finalize_e467_gpu_bootstrap_fix_v1.py'


def main():
    c.framework_free()
    summary = p.read(p.NS + '/preparation_summary_v1.json')
    probe = p.read(summary['CPU_probe_binding']['path'])
    actual = p.read(p.FAILED + '/actual_outcome_v1.json')
    phase = p.read(p.FAILED + '/GPU_owned_phase_outcome_v1.json')
    stop = p.read(summary['E466_stop_binding']['path'])
    scope = p.read(summary['next_scope_binding']['path'])
    plan = p.read(scope['prepared_execution_plan_binding']['path'])
    c.require(actual['actual_point_passed'] is None and closed(phase['owned_cleanup'])
              and phase['resources_closed'] and stop['actual_parameter_points_constructed'] == 0,
              'Stopped actual task remains unassessed and original resources closed')
    for row in stop['failed_attempt_files'] + plan['sources'] + plan['protected'] + plan['small_inputs']:
        c.verify(row)
    for item in probe['probes']:
        for key in ('stdout_binding', 'stderr_binding'):
            c.require(c.snapshot(item[key]['path'])['binding'] == item[key], 'Original actual bootstrap trace SHA')
    fixed = json.loads((ROOT/p.NS/'fixed_CPU_bootstrap_stdout.txt').read_bytes())
    c.require(probe['probes'][0]['returncode'] == 1 and probe['probes'][1]['returncode'] == 0
              and fixed['source_binding'] == scope['executor_binding']
              and not fixed['CUDA_initialized'] and fixed['original_material_reads'] == []
              and not (ROOT/'logs/e468_real_fixed_point_20261019').exists(),
              'Real old/fixed isolated CPU import probes, no new actual-point attempt')
    text = '\n'.join([
        '# E466 启动停止与 E467 依赖顺序修复', '',
        '**本机资源已达标，但 E466 在 GPU/模型启动前因执行器依赖顺序错误停止。E467 已通过真实隔离 CPU 启动核验；完整 GPU 验证尚未重跑。**', '',
        '- 启动前检查：空闲显存10763 MiB、可用主存约17.72 GiB；正式资源预检也通过。原E466尝试已消耗，不能把它当作尚未启动的资源等待。',
        f'- 原worker约{phase["phase_seconds"]:.3f}秒退出。实际异常为 `ModuleNotFoundError: No module named \'psutil\'`，位置为原GPU worker第30行。隔离解释器带 `-I -S`，项目依赖目录在psutil导入之后才接入；此前编译和静态检查没有覆盖这条真实启动路径。',
        '- 异常发生时尚未导入Torch/NumPy、初始化CUDA、加载模型或构造固定参数点；没有场调用、输出、CPU质量复核或优化器更新。父记录的“attempted=1”表示一次启动尝试，不表示真实参数点已构造。原Job为空，Job句柄和原进程物理句柄关闭，清理failure_facts为空。',
        '- 原执行器和全部失败文件保持原样。新E468执行器只提前接入同一项目site-packages目录，其余修改限于独立命名空间/nonce；移除该一条语句后GPU worker完整AST与原版一致，CPU守卫、预算、停止、清理和禁止自动重试逻辑也保持。参数组合helper、23系数、原始方向图、checkpoint、默认推理和论文正文均未修改。',
        f'- E467使用同一个基础Python和 `-I -S -B -X utf8` 实际运行两次短CPU导入检查：原启动片段按预期重现缺少psutil；修复后的真实启动片段及NumPy/Torch/SciPy、实际评估模块导入成功，修复probe {fixed["seconds"]:.3f}秒。不是模拟回调：没有替换模型/评估函数，也没有调用完整GPU worker。',
        '- CPU检查明确禁止打开原checkpoint/数据/参数图内容，禁止子进程；CUDA未初始化、模型/训练模块未导入、参数点与模型调用均0。这里只证明依赖启动路径通过，不证明完整GPU前向或指标通过。',
        '- 已固定独立E468的后续执行计划：同一E461唯一系数点、原800场调用/4窗口/60帧，以及原173指标/42区域/1440下限/11970物理侧/7OR完整CPU复核；原2100秒owner、1800秒worker与原资源门槛保留。遵守原方案禁止自动重试，本轮不启动E468；下一次明确继续时使用新命名空间，不覆盖E466，也无需重新申请分钟授权。',
        '- 科学状态保持：输出代理173/173通过；真实网络仍为原147/173，未重测。不训练、不晋升checkpoint、不读取sealed holdout。', '',
        '原失败：[E466 stderr](../e466_real_fixed_point_20261019/GPU_stderr.txt)。',
        '修复检查：[真实隔离CPU核验](CPU_actual_isolated_bootstrap_review_v1.json)。',
        '后续范围：[E468独立执行协议](next_one_GPU_fixed_parameter_forward_scope_v1.json)。', ''
    ])
    target = p.OUT/'result_summary_zh.md'
    with target.open('x', encoding='utf8') as f:
        f.write(text)
    review = p.save('independent_stop_and_bootstrap_readback_v1.json', dict(
        status='PASS_E466_STOP_AND_E467_REAL_BOOTSTRAP_IMPORT_EVIDENCE_READBACK',
        actual_outcome_binding=c.snapshot(p.FAILED+'/actual_outcome_v1.json')['binding'],
        original_cleanup_binding=c.snapshot(p.FAILED+'/GPU_owned_phase_outcome_v1.json')['binding'],
        CPU_probe_binding=summary['CPU_probe_binding'], next_scope_binding=summary['next_scope_binding'],
        prepared_executor_binding=scope['executor_binding'], actual_real_point_not_evaluated=True,
        original_failed_attempt_all_files_unchanged=True, original_scientific_logic_AST_unchanged=True,
        complete_GPU_runtime_exercised=False, automatic_actual_retry_performed=False))
    notice = '> **2026-10-19 E466资源达标后启动停止，E467真实依赖导入修复通过**：隔离worker在接入项目依赖前导入psutil而于约0.266秒退出；CUDA/模型/参数点均未启动，原Job与物理句柄闭。原失败保留，修复版同隔离Python真实CPU导入通过，完整GPU流程尚未验证。独立E468方案已固定，本轮不自动重试；代理173/173保持，真实147/173未重测。见[启动停止与修复证据](logs/e467_gpu_worker_bootstrap_fix_20261019/result_summary_zh.md)。'
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        file = ROOT/name
        body = file.read_text('utf8')
        c.require('E466资源达标后启动停止' not in body, 'Unique operational delivery')
        pos = 0 if name == 'PROGRESS.md' else body.index('\n')+1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:], 'utf8')
        changed.append(name)
    file = ROOT/'paper-workbench/experiments.md'
    body = file.read_text('utf8')
    c.require('| E-466 |' not in body and '| E-467 |' not in body, 'Unique actual stop and repair stages')
    rows = ('| E-467 | E466隔离依赖顺序修复及真实CPU导入核验 | 同基础Python与-I -S、原失败复现、固定启动片段与真实依赖模块 | 旧失败复现、修复probe通过；CUDA/模型/参数点0；E468仅准备 | [启动修复与边界](../logs/e467_gpu_worker_bootstrap_fix_20261019/result_summary_zh.md) | 完整GPU/CPU质量流程未运行；真实147/173未重测 | 原禁止自动重试保留；下一明确继续时独立E468单点 |\n'
            '| E-466 | 唯一固定真实参数点启动尝试 | 资源达标、隔离GPU worker | 0.266秒psutil导入错误；CUDA/模型/参数点前停止，原资源闭 | [原始stderr](../logs/e466_real_fixed_point_20261019/GPU_stderr.txt) / [停止事实](../logs/e467_gpu_worker_bootstrap_fix_20261019/result_summary_zh.md) | 实际点与质量未评估；原失败保留 | 未自动重试，E467仅修复与CPU启动核验 |\n')
    pos = body.index('| E-465 |')
    file.write_text(body[:pos]+rows+body[pos:], 'utf8')
    changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update', 'check'):
        r = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'), '-B', '-X', 'utf8',
            str(ROOT/'paper-workbench/tools/workbench.py'), action], cwd=ROOT,
            capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=r.returncode, stdout=r.stdout, stderr=r.stderr))
        c.require(r.returncode == 0, 'Workbench ' + action)
    c.require('broken links     : 0' in commands[0]['stdout'], 'No broken workbench links')
    diff = subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],
        cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
    c.require(diff.returncode == 0, 'Scoped operational whitespace check')
    for row in stop['failed_attempt_files'] + plan['sources'] + plan['protected'] + plan['small_inputs']:
        c.verify(row)
    for source in (SOURCE, p.SOURCE, p.NEW):
        compile((ROOT/source).read_bytes(), source, 'exec')
    c.require(not (ROOT/'logs/e468_real_fixed_point_20261019').exists(), 'No automatic actual retry during delivery')
    receipt = p.save('post_delivery_checks_v1.json', dict(
        status='PASS_E466_STOP_PRESERVED_E467_BOOTSTRAP_REPAIRED_E468_UNEXECUTED',
        independent_readback_binding=review, finalizer_binding=c.snapshot(SOURCE)['binding'],
        readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        workbench_commands=commands, scoped_git_diff_check=dict(returncode=diff.returncode, stdout=diff.stdout, stderr=diff.stderr),
        operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],
        failed_attempt_and_all_original_scientific_inputs_protected_files_unchanged=True,
        new_GPU_attempts_during_repair=0, real_quality='147/173_NOT_REEVALUATED'))
    print(json.dumps(dict(status='E466_STOP_E467_REPAIR_DELIVERED', receipt=receipt)), flush=True)


if __name__ == '__main__':
    main()
