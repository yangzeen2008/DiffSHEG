"""Admit the completed CPU reference, preserving the resource-gate STOP.

No GPU, parameter reread, output derivative, solve, finite point or training.
"""
from pathlib import Path
from fractions import Fraction
import json
import math
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e417_direction_v1 as p

SOURCE = 'assets/finalize_e418_reference_ready_GPU_blocked_v1.py'


def unpack(value):
    return Fraction(int(value['numerator']), int(value['denominator']))


def closed_original_handle(observation):
    p.require(observation['physical_handle_closed']
              and observation['primary_failure'] is None
              and not observation['secondary_failures'], 'Original handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    original = observation['original_process']
    return not_live(dict(pid=original['pid'],
                         native_birth_100ns=original['native_create_time_100ns']))


def main():
    p.common.framework_free()
    began = time.monotonic()
    protocol = p.load('protocol_v1.json')
    plan = p.load('CPU_reference_plan_v1.json')
    ref = p.load('stable_parameter_reference_v1.json')
    co = p.load('coordinator_result_v1.json')
    root = p.load('root_coordinator_outcome_v1.json')
    gpu = p.load('actual_outcome_v1.json')
    inventory = p.load('resource_inventory_before_worker_v1.json')
    authorization = p.load('user_authorization_v1.json')
    p.require(root['status'] == 'STOP_E417_ROOT_NO_RETRY'
              and co['status'] == 'STOP_E417_REFERENCE_FIRST_NO_RETRY'
              and co['stage_returncodes'] == dict(reference_CPU=0, GPU=1)
              and co['total_seconds'] < 2100, 'Original STOP retained')
    p.require(gpu['status'] == 'E417_ONE_DIRECTION_STOP_NO_RETRY'
              and gpu['inner_resources_never_constructed']
              and gpu['owned_cleanup'] is None and gpu['result'] is None
              and gpu['errors'] == [dict(type='RuntimeError',
                  message='Fresh exact original GPU with10GiB free')],
              'Resource gate was the actual failure before inner construction')
    forbidden_outputs = ('run_consumed_v1.json', 'request_v1.json',
        'worker_entry_before_input_hashes_v1.json', 'worker_result_v1.json',
        'direction_capture_v1.json', 'direction_primal_and_tangent_v1.npz',
        'signed_direction_materialization_v1.json', 'author_review_v1.json')
    p.require(not any((p.OUT / name).exists() for name in forbidden_outputs),
              'No worker, new direction, JVP or physical response admitted')
    row = [x.strip() for x in inventory['stdout'].strip().split(',')]
    free = int(row[2])
    p.require(inventory['returncode'] == 0 and row[:2] == [p.UUID, p.GPU_NAME]
              and inventory['model_calls'] == 0
              and inventory['required_free_MiB'] == 10240 and free == 10180,
              'Actual exact-device snapshot and unchanged 10 GiB gate')
    clean = co['outer_owned_cleanup']
    p.require(clean['job_empty'] and clean['job_close']['closed']
              and not clean['failure_facts']
              and [x['stage'] for x in co['coordinator_owned_handle_closures']]
                  == ['reference_CPU', 'GPU'], 'Outer Job and original stages closed')
    exits = [closed_original_handle(root['original_coordinator_handle_close'])]
    exits += [closed_original_handle(x['result'])
              for x in co['coordinator_owned_handle_closures']]
    p.require(ref['status'] == 'PASS_E417_FULL_PARAMETER_REFERENCE_FROZEN_BEFORE_JVP'
              and ref['all22_full_SHA_and_named_verified']
              and ref['complete_coordinates'] == 156042224
              and ref['fully_read_bytes'] == 27463431424
              and ref['all_input_handles_closed'] and ref['raw_JVP_not_observed']
              and ref['new_GPU_calls'] == ref['new_parameter_VJPs'] == 0
              and ref['CPU_seconds'] < 1300 and ref['CPU_peak_RSS_bytes'] < 2 << 30,
              'Completed full CPU reference within original stage budget')
    p.require(ref['protocol_binding'] == authorization['protocol_binding']
              == p.snapshot(p.NS + '/protocol_v1.json')['binding']
              and ref['source_binding'] == p.snapshot(
                  'assets/reference_e417_before_jvp_v1.py')['binding']
              and ref['source_gradient_binding'] == protocol['signed_gradient_binding']
              and ref['positive_raw_normalizer'] == protocol['direction_raw_norm']
              and ref['full22_file_bindings'] == [x['binding'] for x in plan['parameter_maps']],
              'Original frozen reference bindings and complete map order')
    p.require(co['original_deadline_descriptor'] == p.load('pipeline_deadline_v1.json')['descriptor']
              and ref['freeze_sample']['tick']
                  < p.load('GPU_phase_deadline_v1.json')['start_sample']['tick'],
              'Reference frozen before attempted GPU inventory in same QPC domain')
    for binding in protocol['sources'] + protocol['protected']:
        p.verify(binding)
    for binding in protocol['materials'] + plan['parameter_maps']:
        if binding['binding']['bytes'] < 4 << 20:
            p.verify(p.clean_row(binding))
        else:
            p.require(p.common.identity(p.common.plain(ROOT / binding['binding']['path']))
                      == binding['identity'], 'Original large file identity unchanged')
    spec = p.read(plan['normal_spec_binding']['path'])
    expected = []
    p.require(len(ref['native28']) == 28 and len(ref['raw20']) == 20
              and len(ref['arithmetic_allowances']) == 23,
              'All actual stable reference dimensions')
    for index, native in enumerate(ref['native28']):
        exact = Fraction(spec['native_chain_factors'][index]) * sum(
            (Fraction(a) * Fraction(b) for a, b in zip(
                spec['recovery28_from_current20'][index], ref['raw20'])), Fraction(0))
        p.require(unpack(native['exact_recovery']) == exact
                  and native['stable_expected_native_adjoint'] == float(exact)
                  and not native['zero_filled'], 'Independent exact 28-row recovery')
        expected.append(dict(metric=native['metric'], expected=float(exact)))
    p.require(math.isclose(ref['direction_squared_norm'], 1., rel_tol=0, abs_tol=1e-10)
              and abs(ref['new_composite_adjoint'] + protocol['direction_raw_norm'])
                  <= 1e-12 + 1e-10 * protocol['direction_raw_norm'],
              'Actual rounded direction norm/self reference consistency')
    sample_binding = ref['sample_binding']
    p.require(p.snapshot(sample_binding['path'])['binding'] == sample_binding,
              'Original actual coordinate sample SHA')
    samples = p.read(sample_binding['path'])
    p.require(samples['no_synthetic_inputs'] and len(samples['checks']) == 5888
              and all(unpack(x['exact_product']) == unpack(x['expanded_product'])
                      and unpack(x['difference']) == 0 for x in samples['checks']),
              'All 5888 saved exact actual-coordinate product samples')
    p.require(authorization['subsequent_human_duration_instruction']
              == '不要再问我了，多少分钟都允许', 'Latest human duration instruction recorded')
    p.common.framework_free()
    receipt = p.save('CPU_reference_independent_admission_v1.json', dict(
        status='PASS_E418_COMPLETED_CPU_REFERENCE_ONLY_GPU_RESOURCE_GATE_STOP',
        source_binding=p.snapshot(SOURCE)['binding'],
        original_reference_binding=p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding'],
        original_coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],
        original_GPU_STOP_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],
        original_root_STOP_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],
        actual_inventory_binding=p.snapshot(p.NS+'/resource_inventory_before_worker_v1.json')['binding'],
        observed_free_MiB=free, required_free_MiB=10240, deficit_MiB=10240-free,
        original_process_exits=exits, outer_Job_empty_and_closed=True,
        GPU_worker_and_inner_Job_never_constructed=True,
        full22_SHA_and_named_verification_by_original_reference_stage=True,
        independent_receipt_full_parameter_rereads=0,
        independent28_exact_recovery=expected, saved5888_product_samples_exact=True,
        actual_rounded_direction_digest=ref['rounded_direction_named_digest'],
        CPU_reference_seconds=ref['CPU_seconds'], original_total_seconds=co['total_seconds'],
        independent_CPU_seconds=time.monotonic()-began,
        STOP_not_reclassified=True, new_actual_JVPs=0, new_parameter_VJPs=0,
        new_parameter_points=0, new_solves=0, new_updates=0,
        current_response_shape=[173,21], original_quality='147/173',
        physical_JVP_adjoint_and_new_column_still_unknown=True,
        training_authorized=False, manuscript_edits=False))
    future = p.save('next_CPU_reuse_frozen_reference_scope_v1.json', dict(
        status='CPU_PREPARATION_SCOPE_ONLY_NO_GPU_RETRY',
        independently_admitted_reference_binding=receipt,
        frozen_reference_binding=p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding'],
        scope='Prepare a separately named continuation which reuses the fully checked reference. Verify sources, original input identities, named layout/normalizer/digest, and reference-before-output lineage. Wait for the unchanged 10240 MiB resource gate before consuming a launch; do not repeat the 27.46GB reference unless an input identity changes. Do not rewrite or retry the stopped E417 case. Keep the same one real JVP, 30 adjoints and complete173/atomic response checks. Preparation does not execute a GPU/model call, solve, finite point or training.',
        duration_policy=dict(direct_human_instruction='不要再问我了，多少分钟都允许',
            no_repeat_permission_for_minutes=True,
            operator_selects_and_records_resource_budget=True,
            not_training_or_finite_point_authorization=True),
        original_scientific_and_numeric_thresholds_unchanged=True,
        original_GPU_free_MiB=10240, new_GPU_calls=0, full_parameter_rereads=0,
        automatic_retry_of_original_case=False, training_authorized=False))
    title = 'E418完整CPU参考已验收，GPU因显存门槛未启动'
    summary = p.save('actual_execution_summary_20261018_v1.json', dict(
        status='CPU_REFERENCE_ADMITTED_GPU_NOT_STARTED_RESOURCE_GATE_STOP',
        independent_admission_binding=receipt, next_CPU_scope_binding=future,
        reference_files=22, reference_bytes=27463431424,
        reference_coordinates=156042224, CPU_reference_seconds=ref['CPU_seconds'],
        original_total_seconds=co['total_seconds'], actual_GPU_calls=0,
        observed_free_MiB=free, required_free_MiB=10240,
        original_STOP_preserved=True, response_shape=[173,21], quality='147/173',
        new_parameter_points=0, new_solves=0, new_updates=0, training_authorized=False))
    body = '\n'.join(['# E418 真实执行结果', '',
        f'参数侧稳定参考已完成：22文件27,463,431,424字节，552命名张量、156,042,224坐标，CPU耗时{ref["CPU_seconds"]:.3f}秒。完整SHA和命名布局由原参考阶段核验；本次独立复核未重复读取27.46GB参数文件，复核原文件身份、28行有理数恢复及5888个已保存精确乘积样本。', '',
        'GPU启动前实测空闲显存10180MiB，低于固定10240MiB门槛60MiB；GPU父阶段0.078秒停止，未创建工作进程、内部Job、模型或新方向。原案共576.020秒，外部Job和原三进程句柄均已关闭，原STOP保留。', '',
        '新JVP、30项真实伴随及新证书列仍未取得；矩阵仍173×21，原质量仍147/173。不能把CPU参考完成写成新方向验收或质量改善。没有参数点、求解、更新、训练或论文正文修改。', '',
        '已记录用户“不要再问我了，多少分钟都允许”。后续不再为时长重复确认，由执行器记录预算并保留停止/清理机制；不把时长授权扩大为训练或参数点授权。下一CPU准备从已冻结参考续接，在资源达标后才消耗新启动，避免重跑完整参考；原案不自动重试。', ''])
    with (p.OUT/'actual_result_summary_zh.md').open('x', encoding='utf8') as handle:
        handle.write(body)
    notice = f'> **2026-10-18 {title}**：真实参考CPU{ref["CPU_seconds"]:.3f}秒，全读22文件27.46GB/552张量/1.56亿坐标并核验SHA；28有理恢复与5888真实乘积样本独立复核通过。GPU预检实测10180/10240MiB，少60MiB，模型/工作进程/新JVP均未创建；原案576.020秒STOP保留，外Job/原句柄已关闭。已冻结参考供续接，避免重复全读；后续时长由执行器记录、不重复询问。新列仍未知、矩阵173×21、质量147/173，无点/求解/训练/正文修改。见[实际停止与CPU参考验收]({summary["path"]})。'
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/name
        original = path.read_text('utf8')
        p.require(title not in original, 'Unique actual result delivery')
        pos = 0 if name == 'PROGRESS.md' else original.index('\n')+1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        extra = '\n'+local+'\n\n'
        if name.endswith('tasks.md'):
            extra += '- [x] P1 完成E418真实全量CPU参考与独立验收，GPU显存门槛停止事实入账；参考保留供续接，不重试原案，不以CPU成功替代JVP验收。\n\n'
        path.write_text(original[:pos]+extra+original[pos:], 'utf8')
        changed.append(name)
    path = ROOT/'paper-workbench/experiments.md'
    original = path.read_text('utf8')
    p.require('| E-418 |' not in original, 'Unique actual experiment row')
    row = f'| E-418 | 参考先行实际执行 | 全量22文件参考/28有理恢复/5888样本/显存门槛 | CPU575.203秒完成；GPU10180/10240MiB预检STOP、实际JVP0，资源闭 | [真实停止与CPU验收](../{summary["path"]}) | 新列未知，矩阵173×21、质量147/173 | 复用已冻结参考准备续接；后续时长不重复询问，不重试原案 |\n'
    pos = original.index('| E-417 |')
    path.write_text(original[:pos]+row+original[pos:], 'utf8')
    changed.append('paper-workbench/experiments.md')
    commands = []
    for action in ('update', 'check'):
        result = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'), '-B', '-X', 'utf8',
            str(ROOT/'paper-workbench/tools/workbench.py'), action], cwd=ROOT,
            capture_output=True, text=True, encoding='utf8', timeout=60)
        p.require(result.returncode == 0, 'Workbench refresh/check')
        commands.append(dict(action=action, returncode=result.returncode,
                             stdout=result.stdout, stderr=result.stderr))
    p.require('broken links     : 0' in commands[0]['stdout'], 'No broken links')
    for row in protocol['sources']+protocol['protected']:
        p.verify(row)
    p.save('actual_post_delivery_checks_v1.json', dict(
        status='PASS_E418_CPU_REFERENCE_ONLY_AND_RESOURCE_STOP_DELIVERED',
        summary_binding=summary, workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in
                              (*changed, 'paper-workbench/DASHBOARD.md')],
        original_STOP_and_frozen_sources_preserved=True,
        new_GPU_calls=0, new_parameter_points=0, new_solves=0,
        new_updates=0, manuscript_edits=False, training_authorized=False))
    print(json.dumps(dict(status='PASS_E418_CPU_REFERENCE_AND_GPU_RESOURCE_STOP_RECORDED',
                          summary=summary, total_CPU_seconds=time.monotonic()-began)), flush=True)


if __name__ == '__main__':
    main()
