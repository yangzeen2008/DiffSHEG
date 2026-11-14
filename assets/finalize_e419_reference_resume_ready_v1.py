# coding: utf-8
"""Independent receipt admission for genuine prepared, unconsumed continuation."""
from pathlib import Path
import ast
import json
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e419_direction_resume_v1 as p

SOURCE = 'assets/finalize_e419_reference_resume_ready_v1.py'


def main():
    p.common.framework_free()
    began = time.monotonic()
    protocol = p.load('protocol_v1.json')
    pre = p.load('preflight_v1.json')
    outcome = p.load('preflight_outcome_v1.json')
    p.require(outcome['status'] == 'PASS_E419_REFERENCE_REUSE_AND_GENUINE_CAPTURE_PREFLIGHT'
              and not outcome['errors']
              and pre['status'] == 'PASS_E419_ACTUAL_REFERENCE_REUSE_AND_ARCHIVED_CAPTURE'
              and pre['parameter_map_open_audit_hook_installed']
              and pre['parameter_file_opens'] == pre['new_GPU_calls'] == pre['new_actual_JVPs'] == 0
              and not pre['new_direction_materialized'], 'Actual historical replay, no new capture')
    clean = outcome['owned_cleanup']
    h = clean['popen_close']
    p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts']
              and h['physical_handle_closed'] and h['primary_failure'] is None
              and not h['secondary_failures'], 'Original CPU Job and physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    original = h['original_process']
    exit_fact = not_live(dict(pid=original['pid'],
                             native_birth_100ns=original['native_create_time_100ns']))
    # Compare actual future network execution and the physical review functions,
    # not a simulated callback. Only namespace/status labels may differ.
    pairs = [('assets/probe_e417_direction_v1.py', 'assets/probe_e419_direction_resume_v1.py'),
             ('assets/audit_e417_direction_v1.py', 'assets/audit_e419_direction_resume_v1.py'),
             ('assets/column_protection_e417_v1.py', 'assets/column_protection_e419_v1.py')]
    same_functions = []
    for oldpath, newpath in pairs:
        old = (ROOT/oldpath).read_text('utf8')
        new = (ROOT/newpath).read_text('utf8')
        new = new.replace('probe_e419_direction_resume_v1', 'probe_e417_direction_v1')
        new = new.replace('audit_e419_direction_resume_v1', 'audit_e417_direction_v1')
        new = new.replace('column_protection_e419_v1', 'column_protection_e417_v1')
        new = new.replace('COMPLETE_ONE_E419_', 'COMPLETE_ONE_E417_')
        new = new.replace('E419_ONE_DIRECTION_STOP_', 'E417_ONE_DIRECTION_STOP_')
        new = new.replace('PASS_E419_REFERENCE_FIRST_REAL_JVP30_', 'PASS_E417_REFERENCE_FIRST_REAL_JVP30_')
        new = new.replace('PASS_E419_ACTUAL_RESPONSE_REVIEW', 'PASS_E417_ACTUAL_RESPONSE_REVIEW')
        oldtree = ast.parse(old)
        newtree = ast.parse(new)
        original_functions = {x.name: ast.dump(x, include_attributes=False)
                              for x in oldtree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
        current_functions = {x.name: ast.dump(x, include_attributes=False)
                             for x in newtree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
        p.require(original_functions == current_functions, 'Entire genuine functions unchanged: '+newpath)
        same_functions.append(dict(original=oldpath, resumed=newpath,
                                   all_function_ASTs_equal_after_namespace_only=True))
    lineage = protocol['reference_reuse']
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    for name, key in [('stable_parameter_reference_v1.json', 'original_reference_binding'),
                      ('CPU_reference_plan_v1.json', 'original_reference_plan_binding')]:
        bound = lineage[key]
        p.require(p.snapshot(bound['path'])['binding'] == bound
                  and (p.OUT/name).read_bytes() == (ROOT/bound['path']).read_bytes(),
                  'Frozen reference and reference plan both byte-identical')
    admission_binding = lineage['independent_admission_binding']
    p.require(p.snapshot(admission_binding['path'])['binding'] == admission_binding,
              'Original independent admission binding')
    plan = p.load('CPU_reference_plan_v1.json')
    for row in plan['parameter_maps']:
        p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path'])) == row['identity'],
                  'All originally fully hashed map identities unchanged')
    p.require(pre['actual2100_descriptor']['wall_seconds'] == 2100
              and pre['exact_frozen_reference_binding']
                  == p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding'],
              'Actual real native clock and exact pre-output reference copy')
    absent = ('root_attempt_v1.json', 'pipeline_deadline_v1.json', 'run_consumed_v1.json',
              'request_v1.json', 'worker_result_v1.json', 'direction_capture_v1.json',
              'direction_primal_and_tangent_v1.npz', 'author_review_v1.json')
    p.require(not any((p.OUT/name).exists() for name in absent),
              'Resource waiting has not consumed actual launch')
    inventories = [json.loads(line) for line in (p.OUT/'resource_wait_inventory_v1.jsonl').read_bytes().splitlines()]
    p.require(inventories and all(x['exact_device'] and not x['GPU_gate_passed']
              and x['required_free_MiB'] == 10240 and x['model_calls'] == 0 for x in inventories),
              'Only real unchanged inventory gate observations')
    newest = inventories[-1]
    independent = p.save('independent_prepared_admission_v1.json', dict(
        status='PASS_E419_REFERENCE_REUSE_EXECUTOR_READY_GPU_LAUNCH_UNCONSUMED',
        source_binding=p.snapshot(SOURCE)['binding'],
        preflight_binding=p.snapshot(p.NS+'/preflight_v1.json')['binding'],
        preflight_outcome_binding=p.snapshot(p.NS+'/preflight_outcome_v1.json')['binding'],
        original_reference_binding=lineage['original_reference_binding'],
        byte_identical_ref_and_plan=True, all22_original_parameter_identities_preserved=True,
        real_execution_functions=same_functions, original_CPU_process_exit=exit_fact,
        all_original_CPU_Job_and_handle_closed=True, actual2100_native_clock_checked=True,
        original_E417_STOP_preserved=True, prelaunch_gate_checks=len(inventories),
        latest_free_MiB=newest['free_MiB'], required_free_MiB=10240,
        launch_consumed=False, new_actual_GPU_calls=0, new_parameter_VJPs=0,
        full_parameter_rereads=0, new_parameter_points=0, new_solves=0, new_updates=0,
        response_shape=[173,21], quality='147/173', training_authorized=False,
        CPU_seconds=time.monotonic()-began))
    title = 'E419冻结参考续接执行器及真实旧输出预检完成'
    summary = p.save('execution_summary_20261018_v1.json', dict(
        status='PASS_E419_REUSE_READY_WAIT_GPU_RESOURCE_GATE',
        independent_admission_binding=independent,
        entry_source_binding=p.snapshot('assets/resume_e419_frozen_reference_v1.py')['binding'],
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        original_reference_binding=lineage['original_reference_binding'],
        launch_command='.venv/Scripts/python.exe -B -X utf8 assets/resume_e419_frozen_reference_v1.py --launch',
        same_unused_real_JVP_scope=1, reference_full_rereads=0,
        latest_observed_free_MiB=newest['free_MiB'], required_free_MiB=10240,
        resource_gate_not_duration_permission_is_blocker=True,
        repeated_duration_confirmation_required=False, launch_consumed=False,
        actual_new_JVPs=0, new_parameter_points=0, new_solves=0, new_updates=0,
        response_shape=[173,21], quality='147/173', training_authorized=False))
    body = '\n'.join(['# E419 冻结参考续接', '',
        '已实现可执行续接入口。原CPU参考及计划逐字节保留，原22份参数图只核对文件身份，不重复读取27.46GB，也不改原E417停止记录。实际网络工作函数、30伴随复核和完整物理保护函数在仅归一化命名后，全部函数AST与原执行器相同。', '',
        'CPU预检回放已有真实方向20的13原始输出、3个内部历史切向和28项伴随，未模拟网络回调。打开参数大文件由审计钩子禁止；预检实际原生2100秒时钟可构造，原CPU进程、Job与物理句柄已关闭。', '',
        f'资源检查共{len(inventories)}次，最后一次空闲显存{newest["free_MiB"]}MiB，固定门槛10240MiB。未记录root_attempt、未创建GPU工作进程、未启动模型、没有新JVP、没有消耗启动次数。资源不足现在只写等待记录；达标后入口才开始同一方向的一次真实JVP，后续必须通过全部30伴随、173指标与原子保护/22项证书检查。', '',
        '用户已允许执行时长，无须再次为分钟数确认。仍保留预算、停止、资源和清理机制；不扩大为参数点、求解、训练或后续批次。矩阵仍173×21、质量仍147/173，新列尚未知。', '',
        '启动入口：`.venv/Scripts/python.exe -B -X utf8 assets/resume_e419_frozen_reference_v1.py --launch`。入口先做只读资源检查；本报告是准备完成与资源等待记录，不是GPU执行成功。', ''])
    with (p.OUT/'result_summary_zh.md').open('x', encoding='utf8') as handle:
        handle.write(body)
    notice = f'> **2026-10-18 {title}**：原全量参考/计划逐字节复用、22图身份保持，禁止打开参数图，无27.46GB重读；真实旧JVP的13原值/3历史/28伴随回放及实际2100时钟检查通过，CPU原进程/Job/句柄闭。实际工作/复核/物理保护函数AST仅命名变化，未模拟网络；资源检查{len(inventories)}次、最新{newest["free_MiB"]}/10240MiB，未消耗启动、未建GPU工作进程。可执行入口达标才启动同一一次JVP和30伴随/完整保护复核，不再因时长询问；原STOP保留、矩阵173×21、质量147/173，无点/求解/训练/正文修改。见[续接执行器与独立验收]({summary["path"]})。'
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/name
        original = path.read_text('utf8')
        p.require(title not in original, 'Unique E419 delivery')
        pos = 0 if name == 'PROGRESS.md' else original.index('\n')+1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        addition = '\n'+local+'\n\n'
        if name.endswith('tasks.md'):
            addition += '- [x] P1 完成E419冻结参考续接入口、真实旧输出预检和独立验收；显存不足不消耗启动、不重读27.46GB，保留原STOP及全部门限，无新GPU/求解/点/训练。\n\n'
        path.write_text(original[:pos]+addition+original[pos:], 'utf8')
        changed.append(name)
    path = ROOT/'paper-workbench/experiments.md'
    original = path.read_text('utf8')
    p.require('| E-419 |' not in original, 'Unique E419 ledger row')
    pos = original.index('| E-418 |')
    row = f'| E-419 | 冻结参考续接执行器 | 参考/计划原字节复用/真实旧输出回放/新旧函数AST/资源先行 | CPU预检与资源闭通过，最新{newest["free_MiB"]}/10240MiB，启动未消耗 | [续接执行器与独立验收](../{summary["path"]}) | 新JVP列未知，矩阵173×21、质量147/173 | 资源达标后直接执行已接受单JVP/30伴随/完整保护，不再为分钟数询问 |\n'
    path.write_text(original[:pos]+row+original[pos:], 'utf8')
    changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update', 'check'):
        run = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'), '-B', '-X', 'utf8',
            str(ROOT/'paper-workbench/tools/workbench.py'), action], cwd=ROOT,
            capture_output=True, text=True, encoding='utf8', timeout=60)
        p.require(run.returncode == 0, 'Workbench refresh/check')
        commands.append(dict(action=action, returncode=run.returncode, stdout=run.stdout, stderr=run.stderr))
    p.require('broken links     : 0' in commands[0]['stdout'], 'No broken workbench links')
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    p.save('post_delivery_checks_v1.json', dict(status='PASS_E419_PREPARED_RESUME_DELIVERED',
        summary_binding=summary, workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed, 'paper-workbench/DASHBOARD.md')],
        frozen_sources_and_protected_manuscripts_unchanged=True,
        actual_new_JVPs=0, new_parameter_points=0, new_solves=0, new_updates=0,
        training_authorized=False))
    print(json.dumps(dict(status='PASS_E419_PREPARED_RESUME_DELIVERED', summary=summary)), flush=True)


if __name__ == '__main__':
    main()
