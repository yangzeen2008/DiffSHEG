# coding: utf-8
"""Independently admit saved real JVP receipts, no network or parameter reread."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal, localcontext
import json
import math
import subprocess
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e419_direction_resume_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays

SOURCE = 'assets/finalize_e420_saved_actual_direction_v1.py'


def unpack(value):
    return F(int(value['numerator']), int(value['denominator']))


def pack(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))


def closed_handle(observation):
    p.require(observation['physical_handle_closed'] and observation['primary_failure'] is None
              and not observation['secondary_failures'], 'Original physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    original = observation['original_process']
    return not_live(dict(pid=original['pid'], native_birth_100ns=original['native_create_time_100ns']))


def closed_job(cleanup):
    p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'],
              'Actual original Job empty and physically closed')


def admit():
    p.common.framework_free()
    began = time.monotonic()
    protocol = p.load('protocol_v1.json')
    auth = p.load('user_authorization_v1.json')
    root = p.load('root_coordinator_outcome_v1.json')
    coordinator = p.load('coordinator_result_v1.json')
    gpu = p.load('actual_outcome_v1.json')
    worker = p.load('worker_result_v1.json')
    review = p.load('author_review_v1.json')
    ref = p.load('stable_parameter_reference_v1.json')
    p.require(root['status'] == 'PASS_E419_ROOT_AND_HANDLE_CLOSED' and not root['errors']
              and coordinator['status'] == 'PASS_E419_REUSED_REFERENCE_REAL_JVP30_AND_FULL_PROTECTION'
              and not coordinator['errors'] and coordinator['stage_returncodes'] == dict(GPU=0, response_CPU=0)
              and coordinator['reference_full_rereads'] == 0 and coordinator['actual_JVPs'] == 1,
              'Actual single JVP and full CPU review completed without a repeated reference')
    p.require(coordinator['total_seconds'] < 2100 and gpu['outer_elapsed_seconds'] < 480
              and review['CPU_seconds'] < 240
              and worker['status'] == gpu['status'] == 'COMPLETE_ONE_E419_DIRECTION_CAPTURE_NO_ADMISSION'
              and not gpu['errors']
              and review['status'] == 'PASS_E419_REFERENCE_FIRST_REAL_JVP30_AND_ALL_PROTECTIONS',
              'Original scientific and inclusive runtime gates passed')
    p.require(auth['direct_human_reply_confirmed']
              and auth['protocol_binding'] == p.snapshot(p.NS+'/protocol_v1.json')['binding'],
              'Current same-direction continuation authorized')
    closed_job(coordinator['outer_owned_cleanup'])
    closed_job(gpu['owned_cleanup'])
    exits = [closed_handle(root['original_coordinator_handle_close']),
             closed_handle(gpu['owned_cleanup']['popen_close'])]
    p.require([x['stage'] for x in coordinator['coordinator_owned_handle_closures']] == ['GPU', 'response_CPU'],
              'Both original stage handles accounted for')
    exits += [closed_handle(x['result']) for x in coordinator['coordinator_owned_handle_closures']]
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exits.append(not_live(worker))
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    for row in protocol['materials'] + p.load('CPU_reference_plan_v1.json')['parameter_maps']:
        if row['binding']['bytes'] < 4 << 20:
            p.verify(p.clean_row(row))
        else:
            p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path'])) == row['identity'],
                      'Original fully checked large file identity preserved')
    lineage = protocol['reference_reuse']
    original_ref = lineage['original_reference_binding']
    p.require(p.snapshot(original_ref['path'])['binding'] == original_ref
              and (p.OUT/'stable_parameter_reference_v1.json').read_bytes() == (ROOT/original_ref['path']).read_bytes()
              and ref['protocol_binding'] == lineage['original_protocol_binding']
              and ref['all22_full_SHA_and_named_verified'] and ref['fully_read_bytes'] == 27463431424
              and ref['complete_coordinates'] == 156042224 and ref['all_input_handles_closed']
              and ref['raw_JVP_not_observed'], 'Original complete reference immutable and reused')
    ref_binding = p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding']
    reuse = p.load('reference_reuse_verified_before_GPU_v1.json')
    request = p.load('request_v1.json')
    descriptor = coordinator['original_deadline_descriptor']
    p.require(ref_binding == worker['reference_binding'] == review['reference_binding']
              and request['descriptor'] == descriptor
              and ref['freeze_sample']['tick'] < reuse['sample']['tick'] < request['case_start_sample']['tick'],
              'Actual reference frozen and rechecked before output in same raw QPC domain')
    construction = p.read(worker['signed_direction_binding']['path'])
    p.require(p.snapshot(worker['signed_direction_binding']['path'])['binding'] == worker['signed_direction_binding']
              and construction['rounded_direction_named_digest'] == ref['rounded_direction_named_digest']
              and construction['positive_raw_normalizer'] == ref['positive_raw_normalizer'] == protocol['direction_raw_norm'],
              'Actual GPU and original CPU named rounded direction bytes identical')
    p.require(worker['actual_counts'] == dict.fromkeys(('joint', 'audio', 'expression', 'gesture'), 800)
              and worker['parameter_directions'] == 1
              and worker['parameter_VJPs'] == worker['new_parameter_points'] == worker['optimizer_updates'] == 0
              and worker['state_hash_before'] == worker['state_hash_after'] == protocol['derived_encoder_hash']
              and worker['source_probe_restored'] and worker['temporary_E346_and_B1_restored']
              and worker['original_parameter_and_buffer_objects_and_versions_restored']
              and worker['durable_capture_before_post_hash'], 'Actual AD counts and original model/RNG/object restoration')
    p.require(p.snapshot(worker['raw_binding']['path'])['binding'] == worker['raw_binding'], 'Actual capture SHA')
    materials = {row['role']: row['binding']['path'] for row in protocol['materials']}
    capture = arrays(worker['raw_binding']['path'])
    anchor = {key[16:]: value for key, value in arrays(materials['anchor_raw']).items()
              if key.startswith('fixed_candidate_')}
    p.require(len(capture) == 22 and len(anchor) == 13, 'All13 primal and9 tangent arrays')
    for name, (shape, value, dtype) in anchor.items():
        current = capture['primal_'+name]
        p.require(current[0] == shape and current[2] == dtype and current[1].tobytes() == value.tobytes(),
                  'Independent original13 arrays exact bytes and dtype')
    tangent = capture['tangent_committed'][1]
    normals = arrays(materials['normals'])['normals'][1]
    spec = p.read(materials['normal_spec'])
    size = len(tangent)
    checks = []
    with localcontext() as context:
        context.prec = 100
        raw_dots = []
        for index in spec['permutation_archive_rows_to_current20']:
            normal = normals[index*size:(index+1)*size]
            raw_dots.append(sum((Decimal.from_float(a)*Decimal.from_float(b)
                                 for a, b in zip(normal, tangent)), Decimal(0)))
        for index, row in enumerate(review['native28_rows']):
            coeff = [F(spec['native_chain_factors'][index])*F(a)
                     for a in spec['recovery28_from_current20'][index]]
            exact = sum((a*F(b) for a, b in zip(coeff, ref['raw20'])), F(0))
            want = float(exact)
            observed = Decimal.from_float(spec['native_chain_factors'][index])*sum(
                (Decimal.from_float(a)*b for a, b in zip(spec['recovery28_from_current20'][index], raw_dots)), Decimal(0))
            limit = 1e-10 + 1e-7*abs(want)
            p.require(unpack(ref['native28'][index]['exact_recovery']) == exact
                      and want == ref['native28'][index]['stable_expected_native_adjoint']
                      == row['expected_existing_VJP_adjoint']
                      and row['numerical_tolerance'] == limit and row['passed']
                      and row['observed_JVP_adjoint'] == float(observed)
                      and abs(float(observed)-want) <= limit, 'Independent28 adjoints at original numeric gates')
            checks.append(dict(metric=row['metric'], expected=want, Decimal100_observed=str(observed),
                               absolute_error=abs(float(observed)-want), original_limit=limit))
        for role, key in [('old_output_seed', 'old_composite_adjoint'), ('new_output_seed', 'new_composite_adjoint')]:
            q = arrays(materials[role])['cotangent'][1]
            observed = sum((Decimal.from_float(a)*Decimal.from_float(b) for a, b in zip(q, tangent)), Decimal(0))
            want = ref[key]
            limit = 1e-10 + 1e-7*abs(want)
            p.require(abs(float(observed)-want) <= limit, 'Independent actual composite output/parameter pair')
            checks.append(dict(metric=key, expected=want, Decimal100_observed=str(observed),
                               absolute_error=abs(float(observed)-want), original_limit=limit))
    sample = p.read(ref['sample_binding']['path'])
    p.require(p.snapshot(ref['sample_binding']['path'])['binding'] == ref['sample_binding']
              and len(sample['checks']) == 5888
              and all(unpack(x['exact_product']) == unpack(x['expanded_product'])
                      and unpack(x['difference']) == 0 for x in sample['checks']),
              'All5888 original exact actual-coordinate samples')
    p.require(review['all30_adjoint_checks_passed'] and review['all13_primal_arrays_exact']
              and review['all3_internal_prefix_tangents_checked']
              and review['all173_and_atomic_protection_checked'] and review['certificate_new_column_checked'],
              'All actual native and physical protection admission flags')
    for key in ('protection_binding', 'certificate_binding'):
        bound = review[key]
        p.require(p.snapshot(bound['path'])['binding'] == bound, 'Complete actual physical/certificate report SHA')
    protection = p.read(review['protection_binding']['path'])
    certificate = p.read(review['certificate_binding']['path'])
    packet = p.read(materials['certificate_packet'])
    original_certificate = p.read(materials['certificate'])
    model = p.read(materials['primitive_model'])
    for key, count in [('native_rows', 173), ('canonical42', 42), ('peak_transitions', 2773),
                       ('raw_face_coordinates', 3060), ('original1440_floors', 1440), ('existential_obligations', 7)]:
        p.require(len(protection[key]) == count, 'Full physical dimensions: '+key)
    from assets.certificate_new_column_e403_v1 import selected_slopes
    slopes = selected_slopes(protection, packet, p.require)
    exact, machine, rhs = F(0), F(0), F(0)
    old = [F(0) for _ in range(21)]
    for term, raw, side, slope in zip(packet['primitive_terms'], original_certificate['multipliers'],
                                      original_certificate['original_side_indices'], slopes):
        multiplier = unpack(raw)
        sign = 1 if side % 2 == 0 else -1
        p.require(multiplier >= 0 and side == term['original_side_index'] and sign == term['sign'],
                  'Original exact nonnegative certificate weights and signs')
        exact += multiplier*sign*F(slope)
        machine += F(term['actual_signed_Float64_scalar_coefficient'])*F(slope)
        rhs += multiplier*F(model['conjunctive_rhs_exact'][side])
        for j in range(21):
            old[j] += multiplier*sign*F(term['original21_primitive_response'][j])
    p.require(len(slopes) == 22 and exact == unpack(certificate['exact_certificate_new_entry']) != 0
              and machine == unpack(certificate['actual_machine_coefficient_new_entry'])
              and rhs == unpack(original_certificate['weighted_original_RHS_exact']) < 0
              and all(x == 0 for x in old) and certificate['negative_at_inherited_numeric_agreement_limits'],
              'Exact old21 annihilation and new selected-primitive column separation witness')
    qpc, *_ = p.helpers()
    clock = qpc.clock_module().NativeQPC()
    owner_seconds = (qpc.require_domain(descriptor, clock.sample())-descriptor['owner_start_tick'])/descriptor['frequency_hz']
    p.require(owner_seconds < 2100, 'Small saved-data audit inside original continuation clock')
    independent = p.save('actual_independent_receipt_admission_v1.json', dict(
        status='PASS_E420_ACTUAL_JVP30_AND_NEW_SELECTED_PRIMITIVE_COLUMN',
        source_binding=p.snapshot(SOURCE)['binding'], original_process_exits=exits,
        all_original_jobs_and_handles_closed=True, independent30_actual_adjoint_checks=checks,
        original13_primals_bit_identical=True, original5888_coordinate_samples_exact=True,
        CPU_GPU_rounded_direction_named_digest=ref['rounded_direction_named_digest'],
        original21_exact_certificate_entries=[pack(x) for x in old],
        new_exact_certificate_entry=pack(exact), new_machine_coefficient_entry=pack(machine),
        original_negative_RHS=pack(rhs),
        new_selected22_primitive_column_outside_original21_span=True,
        native173_rank_not_evaluated=True, parameter_Gram_rank_not_evaluated=True,
        expanded_feasibility_unknown=True, finite_quality_unknown=True,
        continuation_owner_seconds=owner_seconds, independent_CPU_seconds=time.monotonic()-began,
        full_parameter_rereads=0, new_parameter_points=0, new_solves=0,
        new_updates=0, training_authorized=False))
    return protocol, coordinator, gpu, worker, review, ref, protection, exact, independent, owner_seconds


def publish_result(protocol, coordinator, gpu, worker, review, ref, protection,
                   exact, independent, owner_seconds):
    oldpath = 'logs/e408_saved_full_protection_20261018/admitted_native_projected_columns21_v1.json'
    old = p.read(oldpath)
    p.require(old['direction_indices'] == list(range(21)) and len(old['metric_order']) == 173,
              'Original actual21 response registry')
    native = {row['metric']: row for row in protection['native_rows']}
    plus, minus = [], []
    for index, metric in enumerate(old['metric_order']):
        plus.append(old['plus_response_rows'][index] + [native[metric]['plus_unit_direction_derivative']])
        minus.append(old['minus_response_rows'][index] + [native[metric]['minus_unit_direction_derivative']])
        p.require(all(a.hex() == b.hex() for a, b in zip(plus[-1][:21], old['plus_response_rows'][index]))
                  and all(a.hex() == b.hex() for a, b in zip(minus[-1][:21], old['minus_response_rows'][index])),
                  'Every original21 native response Float64 bit preserved')
    admitted = p.save('admitted_native_projected_columns22_v1.json', dict(
        status='ACTUAL21_PLUS_REFERENCE_FIRST_NEW_DIRECTION22_ADMITTED',
        original21_registry_binding=p.snapshot(oldpath)['binding'], independent_admission_binding=independent,
        direction_indices=list(range(22)), metric_order=old['metric_order'],
        plus_response_rows=plus, minus_response_rows=minus,
        original_column_reports=old['original_column_reports'] + [dict(index=21, binding=review['protection_binding'])],
        new_direction=dict(index=21, sign=-1, positive_raw_normalizer=protocol['direction_raw_norm'],
            source_gradient_binding=protocol['signed_gradient_binding'],
            actual_construction_binding=worker['signed_direction_binding'],
            rounded_direction_named_digest=ref['rounded_direction_named_digest']),
        specific_old_certificate_new_entry=pack(exact),
        specific_old_certificate_no_longer_annihilates_expanded_primitive_matrix=True,
        selected22_primitive_column_span_increment_witness=independent,
        native173_rank_not_evaluated=True, expanded_feasibility_unknown=True,
        finite_quality_unknown=True, original_quality='147/173',
        no_step_coefficients_margin_or_radius_selected=True))
    future = p.save('next_CPU_complete_affine22_scope_v1.json', dict(
        status='PREPARED_CPU_COMPLETE_AFFINE22_NO_SOLVE',
        admitted22_registry_binding=admitted, actual_response_binding=review['protection_binding'],
        independent_admission_binding=independent,
        original21_model_binding=next(row['binding'] for row in protocol['materials'] if row['role'] == 'primitive_model'),
        original_certificate_binding=next(row['binding'] for row in protocol['materials'] if row['role'] == 'certificate'),
        scope='CPU only rebuild and independently audit the complete22-direction native and atomic affine model from saved actual22 columns. Preserve all original11970 sides, RHS/gates,1440 floors, upper/OR obligations and E346 anchor. Verify every old21 coefficient bit-identical and the exact old-certificate nonzero22nd entry. No LP/Gram/correction solve, coefficient/sign/margin/radius selection, parameter point, new derivative/network/GPU batch, update/training or holdout. Do not invent a22-direction Gram matrix.',
        maximum_CPU_seconds=90, parent_seconds=110, CPU_RSS_bytes=2 << 30,
        full_parameter_map_reads=0, new_GPU_calls=0, new_network_calls=0,
        new_AD_calls=0, new_parameter_points=0, new_solves=0, new_updates=0,
        training_authorized=False))
    title = 'E420真实JVP与30伴随复核完成，第22方向已验收'
    lines = ['# E420 真实新方向响应结果', '',
        f'一次真实完整网络JVP通过原28项与旧/新两个组合共30项伴随复核，取得第22个完整响应方向。固定旧22项证书在新列上的精确投影为{float(exact):.15g}，原21列仍精确抵消，因此这份固定旧证书在扩展原子响应矩阵上失效。', '',
        '同一个线性函数证明：这22个所选原子量构成的新响应列不在其旧21列的线性张成中，从而完整原子响应取得新信息。该证明不等于173原生指标矩阵秩的计算，不等于参数Gram秩或空间外范数证明，也不证明全部扩展约束可行。', '',
        '直接复用已完成的22文件27.46GB稳定参考，参考及计划原字节保持、输入身份核对通过；没有重复完整参数读取。实际GPU构造方向与原CPU参考的552命名张量字节摘要相同，原28项参考、两个组合、自伴随和单位范数仍取实际舍入方向，不用理论值替代。', '',
        '全部伴随沿用原1e-10+1e-7|预期|门限；独立Decimal100输出恢复、28行有理数参数恢复及5888个原真实坐标精确乘积复核通过。13原始输出逐位保持，3个内部生成历史切向传递通过。已保存并复核全部173指标、42区域、2773过渡能量、3060表情坐标/6120界、1440下限和7组OR。', '',
        f'本次GPU父阶段{gpu["outer_elapsed_seconds"]:.3f}秒，响应CPU{review["CPU_seconds"]:.3f}秒，续接全流程{coordinator["total_seconds"]:.3f}秒，独立验收在续接原时钟{owner_seconds:.3f}/2100秒完成。历史参考CPU{ref["CPU_seconds"]:.3f}秒已在E417完成，不重复计为本次执行。每网络800场调用，无参数回传；原模型状态/RNG/对象及临时E346/B1已恢复，全部原进程、内外Job和物理句柄已关闭。', '',
        '实际原生响应注册表173×21扩展为173×22，旧21列Float64逐位保持。新列只解除这份固定冲突证书，仍可能存在其他冲突；尚无修正点或实际质量改善。原质量仍147/173，无求解、参数更新、训练或论文正文修改。', '',
        '下一步仅CPU重建并独立复核22方向完整仿射模型，保留所有原始约束，不启动新GPU或求解。', '']
    with (p.OUT/'actual_result_summary_zh.md').open('x', encoding='utf8') as handle:
        handle.write('\n'.join(lines))
    summary = p.save('actual_execution_summary_20261018_v1.json', dict(
        status='PASS_E420_REAL_JVP30_AND22_DIRECTION_RESPONSES_ADMITTED',
        worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],
        reference_binding=p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding'],
        CPU_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],
        GPU_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],
        coordinator_binding=p.snapshot(p.NS+'/coordinator_result_v1.json')['binding'],
        root_outcome_binding=p.snapshot(p.NS+'/root_coordinator_outcome_v1.json')['binding'],
        independent_admission_binding=independent, admitted22_registry_binding=admitted,
        protection_binding=review['protection_binding'], certificate_binding=review['certificate_binding'],
        readable_result_binding=p.snapshot(p.NS+'/actual_result_summary_zh.md')['binding'],
        next_CPU_scope_binding=future, actual_new_JVPs=1, actual_field_calls_per_network=800,
        actual_parameter_VJPs=0, actual_adjoint_checks=30, current_response_matrix_shape=[173,22],
        original21_coefficient_bits_preserved=True, specific_old_certificate_invalidated=True,
        actual_new_certificate_entry=float(exact), selected22_primitive_column_span_increment=True,
        native173_rank_not_evaluated=True, expanded_feasibility_unknown=True, finite_quality_unknown=True,
        GPU_parent_seconds=gpu['outer_elapsed_seconds'], CPU_response_seconds=review['CPU_seconds'],
        total_seconds=coordinator['total_seconds'], receipt_owner_seconds=owner_seconds,
        historical_reference_CPU_seconds=ref['CPU_seconds'], repeated_full_parameter_reference_reads=0,
        original_resources_closed=True, original_source_state_RNG_and_objects_restored=True,
        new_parameter_points=0, new_solves=0, new_updates=0, original_quality='147/173',
        training_authorized=False, paper_files_edited=False))
    notice = (
        f'> **2026-10-18 {title}**：复用原全量稳定参考而不重读27.46GB，'
        'CPU/GPU实际方向命名字节一致；一次800场每网络真实JVP、30伴随/13原值/3历史/'
        '完整173与原子保护及精确22证书复核通过。'
        f'旧证书新列投影{float(exact):.10g}、原21列仍精确零：取得所选原子响应空间新信息，'
        '使这份旧证书失效，非可行/质量提升或原生173秩证明。矩阵173×21→173×22，旧值逐位保持。'
        f'GPU父{gpu["outer_elapsed_seconds"]:.3f}秒、响应CPU{review["CPU_seconds"]:.3f}秒、'
        f'续接共{coordinator["total_seconds"]:.3f}秒；原状态/Job/句柄恢复关闭。'
        '无参数回传/点/求解/更新/训练，质量147/173；下一仅CPU完整22方向模型，无新GPU或求解。'
        f'见[真实JVP与独立验收]({summary["path"]})。')
    changed = []
    for name in ('PROGRESS.md', 'PAPER_WORKBENCH.md', 'paper-workbench/tasks.md'):
        path = ROOT/name
        original = path.read_text('utf8')
        p.require(title not in original, 'Unique E420 delivery')
        pos = 0 if name == 'PROGRESS.md' else original.index('\n')+1
        local = notice.replace('](logs/', '](../logs/') if name.startswith('paper-workbench/') else notice
        addition = '\n'+local+'\n\n'
        if name.endswith('tasks.md'):
            addition += '- [x] P1 完成E420真实JVP、30伴随/完整保护与精确证书复核，响应173×22且旧值保持；固定旧证书失效，资源闭，无修正点/求解/训练。\n\n'
        path.write_text(original[:pos]+addition+original[pos:], 'utf8')
        changed.append(name)
    path = ROOT/'paper-workbench/experiments.md'
    original = path.read_text('utf8')
    p.require('| E-420 |' not in original, 'Unique E420 ledger')
    pos = original.index('| E-419 |')
    row = (
        '| E-420 | 复用参考真实单方向JVP | 原参考字节/30伴随/完整保护/精确证书 | '
        f'续接{coordinator["total_seconds"]:.3f}秒、资源闭；矩阵173×22、固定旧证书新列非零 | '
        f'[真实新列与独立验收](../{summary["path"]}) | 原子响应新信息，非可行/质量提升；147/173 | '
        '下一CPU完整22方向模型，无新GPU/求解/点或训练 |\n')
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
    p.save('actual_post_delivery_checks_v1.json', dict(status='PASS_E420_ACTUAL_MAINLINE_DELIVERED',
        summary_binding=summary, workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed, 'paper-workbench/DASHBOARD.md')],
        frozen_sources_and_protected_manuscripts_unchanged=True,
        no_follow_on_GPU_solve_or_training=True))
    print(json.dumps(dict(status='PASS_E420_ACTUAL_MAINLINE_DELIVERED', summary=summary,
                          new_certificate_entry=float(exact))), flush=True)


def main():
    values = admit()
    publish_result(*values)


if __name__ == '__main__':
    main()
