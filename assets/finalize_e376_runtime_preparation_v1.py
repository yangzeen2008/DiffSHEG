# -*- coding: utf-8 -*-
"""Deliver the CPU repair/preflight; never consume another GPU authorization."""
from pathlib import Path
import ast
import json
import subprocess
import sys

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e376_saved_anchor_fixed_point_v1 as p
from assets import probe_e375_current28_fixed_point_v1 as old

SOURCE = 'assets/finalize_e376_runtime_preparation_v1.py'
COORD = 'logs/run_e376_saved_anchor_fixed_point_pipeline_20261018_v1.py'


def main():
    p.common.framework_free()
    protocol, ready, prepared, replay, smoke = (p.load(x) for x in ('protocol_v1.json', 'startup_acceptance_v1.json', 'prepared_review_v1.json', 'native_gate_preflight_v1.json', 'native_smoke_result_v1.json'))
    stop = old.load('actual_execution_result_20261018_v1.json')
    p.check(protocol)
    for row in protocol['protected']:
        p.verify(row)
    p.require(stop['status'] == 'E375_EXECUTION_DEADLINE_STOP_NO_AUTOMATIC_RETRY'
        and stop['original_all_process_handles_physically_closed'] and stop['original_inner_outer_Jobs_empty_closed']
        and not stop['finite_output_file_present'], 'Prior stopped attempt preserved, no actual candidate quality claimed')
    p.require(ready['status'] == 'PASS_FIXED_POINT_STARTUP_CHECKS_GPU_NOT_STARTED' and not ready['GPU_started']
        and ready['protocol_binding'] == p.snapshot(p.NS + '/protocol_v1.json')['binding']
        and ready['anchor_forwards'] == 0 and ready['field_calls_per_network'] == 800
        and ready['prior_anchor_parity_binding'] == protocol['prior_anchor_parity_binding']
        and prepared['original_CPU_preflight_handle_close']['physical_handle_closed']
        and smoke['owned_cleanup']['job_empty'] and smoke['owned_cleanup']['job_close']['closed']
        and smoke['owned_cleanup']['popen_close']['physical_handle_closed'] and not smoke['errors'],
        'Candidate-only runtime, original CPU preflight/real native lifecycle resources closed')
    p.require(replay['passed_original173_metrics'] == 147 and replay['passed_original42_regions'] == 41
        and replay['passed_lower_floors'] == 1440 and replay['existential_upper_guard_passed']
        and replay['all147_passing_guards_evaluated'] and replay['canonical42_direct_native_errors'],
        'Actual saved E346 CPU gates unchanged; no simulated candidate or quality gain')
    p.require(protocol['whole_case_seconds'] == 600 and protocol['worker_seconds'] == 480
        and protocol['watchdog_seconds'] == 500 and protocol['CPU_seconds'] == 80
        and protocol['cleanup_reserve_seconds'] == 20 and protocol['guard_output_scan_period_seconds'] == .1,
        'Concrete new600sec budget: GPU480/500, CPU80/580, final20 cleanup')
    source = (ROOT / p.SOURCE).read_text('utf8')
    tree = ast.parse(source)
    worker = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'worker')
    budget = next(x for x in worker.body if isinstance(x, ast.FunctionDef) and x.name == 'budget')
    direct = [ast.get_source_segment(source, node) for node in budget.body if isinstance(node, ast.Expr)]
    p.require(any("'Worker deadline'" in x for x in direct) and any("'Owned STOP'" in x for x in direct)
        and any(isinstance(x, ast.If) and ast.get_source_segment(source, x.test) == 'tick>=next_scan_tick' for x in budget.body),
        'Deadline and STOP remain unconditional on every callback; only directory accounting is throttled')
    p.require(source.index("save('candidate_output_capture_v1.json'") < source.index("require(digest(model.state_dict())==point_hash")
        and 'UNADMITTED_CAPTURE_AWAITING_POST_FORWARD_HASH_AND_SOURCE_RESTORATION' in source
        and "load('candidate_output_capture_v1.json')['raw_binding']==snapshot(" in source,
        'Durable unadmitted capture before expensive post-check; exact saved bytes rechecked after restoration')
    p.require(not any((p.OUT / x).exists() for x in ('user_authorization_v1.json', 'pipeline_deadline_v1.json', 'run_consumed_v1.json', 'finite_point_outputs_v1.npz')),
        'New prepared case has no authorization, execution, deadline consumption or actual outputs')
    fields = dict(scope='ONE_E376_SAVED_ANCHOR_FIXED_POINT_AND_CPU_600_SECONDS',
        protocol_binding=ready['protocol_binding'], CPU_plan_binding=ready['CPU_plan_binding'],
        startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'],
        orchestrator_binding=p.snapshot(COORD)['binding'], candidate_binding=ready['candidate_binding'])
    future = p.save('future_human_authorization_requirements_v1.json', dict(
        status='NOT_AUTHORIZATION_NEW_HUMAN_ACCEPTANCE_REQUIRED', direct_human_reply_confirmed=False,
        previous_once_only_authorization_consumed=True, automatic_retry_authorized=False,
        future_receipt_path=p.NS + '/user_authorization_v1.json', required_receipt_fields=fields,
        proposal='新的一次最多10分钟，只运行原E374固定候选（800场/网络），复用本次已核验的E346起点；含原173指标、42直接原生区域、1440下限/上界CPU复核及清理。输出立即保存后仍须通过完整状态哈希与恢复检查，不训练、不重新求解/调系数/备用点/自动重试。',
        owner_seconds=600, GPU_supervisor_owner_seconds=480, independent_GPU_stop_owner_seconds=500,
        CPU_seconds=80, CPU_stop_owner_seconds=580, cleanup_reserve_seconds=20,
        root_guard_seconds=610, root_guard_not_deadline_extension=True,
        fresh_GPU_host_disk_preflight_required=True, partial_capture_admitted=False,
        future_launch_command=[p.BASE, '-I', '-S', '-B', '-X', 'utf8', 'assets/start_e376_saved_anchor_fixed_point_v1.py', '--launch'],
        training_authorized=False))
    summary = dict(status='PASS_E376_CANDIDATE_ONLY_DURABLE_CAPTURE_EXECUTOR_CPU_PREFLIGHT_NO_GPU',
        prior_STOP_binding=old.snapshot(old.NS + '/actual_execution_result_20261018_v1.json')['binding'],
        prior_anchor_parity_binding=protocol['prior_anchor_parity_binding'], immutable_candidate_binding=ready['candidate_binding'],
        unchanged_candidate_state_hash=protocol['candidate_state_hash'], protocol_binding=ready['protocol_binding'],
        CPU_plan_binding=ready['CPU_plan_binding'], startup_acceptance_binding=p.snapshot(p.NS + '/startup_acceptance_v1.json')['binding'],
        native_CPU_gate_replay_binding=p.snapshot(p.NS + '/native_gate_preflight_v1.json')['binding'],
        native_Job_stop_binding=p.snapshot(p.NS + '/native_smoke_result_v1.json')['binding'],
        future_human_authorization_requirements_binding=future, fresh_anchor_forwards=0, candidate_forwards=1,
        field_calls_per_network=800, full_deadline_and_STOP_checks_every_callback=True,
        output_directory_scan_period_seconds=.1, durable_unadmitted_capture_before_post_hash=True,
        all_post_forward_hashes_source_RNG_options_objects_restoration_required=True,
        all_original173_canonical42_1440_and_upper_mandatory=True, every147_passing_guard_worsening_recorded=True,
        saved_anchor_CPU_replay=dict(passed_metrics=147, total_metrics=173, passed_regions=41, total_regions=42,
            passed_floors=1440, upper_passed=True, CPU_seconds=replay['CPU_seconds']),
        future_shared_budget_seconds=600, GPU_started=False, future_case_consumed=False,
        new_candidate_quality_not_evaluated=True, original_E375_case_not_retried=True,
        no_new_solve_or_coefficients=True, training_authorized=False, paper_files_edited=False)
    binding = p.save('execution_summary_20261018_v1.json', summary); target = binding['path']
    notice = (f'> **2026-10-18 E376执行器修复与CPU启动检查完成，未重跑GPU**：E375在GPU owner420秒截止，候选推理后的参数哈希检查未完成且输出尚在内存；停止和清理共{stop["total_GPU_CPU_cleanup_seconds"]:.2f}秒，起点800场/网络及全部13数组精确复现已保留。'
        '新执行器复用该起点，只跑同一个E374固定候选800场/网络；完整13原始数组先fsync保存为未验收捕获，随后全部哈希、源/RNG/对象恢复及CPU门仍强制，部分输出不得算通过。'
        '每次哈希回调仍检查截止/STOP，输出目录核算改为0.1秒一次，监督器独立核算与嵌套Job硬停止保留。'
        f'新共享600秒预算：GPU监督器480/独立500、CPU最多80且owner580截止、末20清理；真实E346 CPU{replay["CPU_seconds"]:.3f}秒重放147/173、41/42、1440/1440及上界，原生停止/原句柄关闭检查通过。'
        '新候选质量仍未测，新案未获授权/未消费；旧单次授权不自动重试，需新的单次接受。无训练/新求解/缩放/备用候选/回传/默认模型变更/论文修改。'
        f'见[具体修复与待执行方案]({target})。')
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        f = ROOT / name; text = f.read_text('utf8')
        p.require('E376执行器修复与CPU启动检查完成' not in text, 'Unique CPU repair/preparation delivery')
        pos = 0 if name == 'PROGRESS.md' else text.index('\n') + 1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        add = '\n' + local + '\n\n'
        if name.endswith('tasks.md'):
            add += '- [x] P1 完成E376候选单点执行器CPU修复/预检：复用已核验起点，原始输出先持久保存，保留全哈希与恢复及原生资源停止；无新GPU执行。\n\n'
        f.write_text(text[:pos] + add + text[pos:], 'utf8'); changed.append(name)
    f = ROOT / 'paper-workbench/experiments.md'; text = f.read_text('utf8')
    p.require('| E-376 |' not in text, 'Unique preparation experiment')
    pos = text.index('| E-375 |')
    row = (f'| E-376 | 停止后候选单点执行器CPU修复/准备 | 原候选800场，复用精确起点；先保存未验收输出，再全哈希/恢复 | CPU真实原生门147/173、41/42、1440/1440及上界，原生停止通过 | '
        f'[修复及具体新单次方案](../{target}) | 新单次最多600秒，GPU480/500、CPU80/580、清理20；不把保存当验收 | 新GPU未启动/授权未消费；无新求解/训练/论文修改 |\n')
    f.write_text(text[:pos] + row + text[pos:], 'utf8'); changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update', 'check'):
        r = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-B', '-X', 'utf8', str(ROOT / 'paper-workbench/tools/workbench.py'), action], cwd=ROOT, capture_output=True, text=True, encoding='utf8', timeout=60)
        commands.append(dict(action=action, returncode=r.returncode, stdout=r.stdout, stderr=r.stderr));p.require(r.returncode == 0, 'Workbench update/check passed')
    p.require('27 open / 362 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'], 'One CPU repair/preparation delivered, no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:] == ['  - missing chapter: 致谢', '  - task board contains 27 open tasks'], 'Only existing workbench warnings')
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    receipt = p.save('post_delivery_checks_v1.json', dict(status='PASS_E376_CPU_EXECUTOR_REPAIR_DELIVERED_GPU_NOT_STARTED',
        summary_binding=binding, finalizer_binding=p.snapshot(SOURCE)['binding'], workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed, 'paper-workbench/DASHBOARD.md')],
        all_frozen_runtime_sources_and_protected_files_unchanged=True, original_resources_closed=True,
        GPU_started=False, automatic_retry=False, training_authorized=False, paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'], binding=receipt)), flush=True)


if __name__ == '__main__':
    main()
