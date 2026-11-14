"""Independent CPU review of E154 outputs; never imports torch or runs a model.

The E154 packet saves committed frames but not the entry warmup history. Thus
self-history order-zero terms and all interior derivative terms can be checked;
its entry-boundary full/seam derivatives cannot be independently reconstructed.
Reported gradient/state assertions are checked for internal consistency only:
the packet does not contain parameter gradients, RNG states or final weights.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PROTOCOL_SHA256 = '646343905eaf343b20d3934925417fdcb1ed3f071da01cd5c48e2cd8bc6f2309'
COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk',
              'face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')
GRADIENTS = ('cfm_main', 'original_total') + COMPONENTS
MODULES = ('audio', 'expression', 'gesture', 'other')
DT = 1 / 15
# Compare RMS units so tolerances have a physical interpretation. The relative
# tolerance is 0.02%; the absolute allowance is 2e-6 * 15**order in RMS units.
RMS_RTOL, RMS_ATOL = 2e-4, 2e-6


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    def reject(value):
        raise ValueError('Nonfinite JSON value: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject)


def digest_string(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(child) for child in value.values())
    if isinstance(value, list):
        return all(finite_tree(child) for child in value)
    return not isinstance(value, float) or math.isfinite(value)


def literal_constant(path, name):
    """Read only a literal layout, without importing the datasets package."""
    for node in ast.parse(Path(path).read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('Missing literal layout: ' + name)


def groups(root=ROOT):
    names = literal_constant(root / 'datasets/beat_bvh_layout.py', 'CANONICAL_SPINE_NECK_141_JOINTS')
    faces = literal_constant(root / 'utils/deployment_contract.py', 'FACIAL_CHANNELS')
    gesture = {'all': list(range(47))}
    for side, prefix in (('left', 'L'), ('right', 'R')):
        gesture[side + '_arm'] = [names.index(prefix + part) for part in ('Shoulder', 'Arm', 'Arm1', 'Hand')]
        gesture[side + '_fingers'] = [i for i, name in enumerate(names)
                                     if name.startswith(prefix + 'Hand') and name != prefix + 'Hand']
    mouth = [i for i, name in enumerate(faces) if name.startswith(('mouth', 'jaw'))]
    return gesture, {'face': list(range(51)), 'mouth_jaw': mouth,
                     'other_face': [i for i in range(51) if i not in mouth]}


def support(mode, order):
    count = 60 if mode == 'cold_start' else 40
    seams = (30, 40, 50) if mode == 'cold_start' else (0, 10, 20, 30)
    full = list(range(order if mode == 'cold_start' else 0, count))
    seam = [end for end in full if any(end == at if order == 0 else end - order < at <= end for at in seams)]
    return {'full': full, 'seam': seam, 'interior': [end for end in full if end not in seam]}


def physical(motion, bank):
    # Match the original float32 denormalization before independent SciPy SO(3).
    x = np.asarray(motion, dtype=np.float32).reshape(-1, 192)
    aa = x[:, :141] * np.maximum(bank['aa_std'], np.float32(.01)) + bank['aa_mean']
    matrix = Rotation.from_rotvec(aa.reshape(-1, 3).astype(np.float64)).as_matrix().reshape(-1, 47, 3, 3)
    face = (x[:, 141:] * bank['face_std'] + bank['face_mean']).astype(np.float64)
    return matrix, face


def log_vectors(matrix):
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(matrix.shape[:-2] + (3,))


def squared_errors(prediction, target, bank):
    rp, fp = physical(prediction, bank)
    rt, ft = physical(target, bank)
    pose = np.sum(log_vectors(np.swapaxes(rp, -1, -2) @ rt) ** 2, axis=-1)
    avp = log_vectors(np.swapaxes(rp[:-1], -1, -2) @ rp[1:]) / DT
    avt = log_vectors(np.swapaxes(rt[:-1], -1, -2) @ rt[1:]) / DT
    gesture = [pose, np.sum((avp - avt) ** 2, axis=-1)]
    for _ in range(2):
        avp, avt = np.diff(avp, axis=0) / DT, np.diff(avt, axis=0) / DT
        gesture.append(np.sum((avp - avt) ** 2, axis=-1))
    face = [(fp - ft) ** 2]
    for _ in range(3):
        fp, ft = np.diff(fp, axis=0) / DT, np.diff(ft, axis=0) / DT
        face.append((fp - ft) ** 2)
    return dict(zip(COMPONENTS, gesture + face))


def independent_metrics(prediction, target, bank, mode, gesture_groups, face_groups):
    errors, output, omitted = squared_errors(prediction, target, bank), {}, []
    for index, name in enumerate(COMPONENTS):
        order = index % 4
        group = gesture_groups if index < 4 else face_groups
        output[name] = {}
        for region, endpoints in support(mode, order).items():
            if any(end < order for end in endpoints):
                omitted.append(name + '/' + region + ': unsaved prediction entry history required')
                continue
            # Error arrays start at endpoint=order in committed coordinates.
            local = errors[name][np.asarray(endpoints, dtype=int) - order]
            output[name][region] = {key: float(local[:, ids].mean()) if len(endpoints) else None
                                    for key, ids in group.items()}
    return output, omitted


def paired_distances(first, second, bank, gesture_groups, face_groups):
    r1, f1 = physical(first, bank)
    r2, f2 = physical(second, bank)
    errors = np.sum(log_vectors(np.swapaxes(r1, -1, -2) @ r2) ** 2, axis=-1)
    return {'gesture_rms_radians': {name: float(np.sqrt(errors[:, ids].mean())) for name, ids in gesture_groups.items()},
            'face_rms_coefficients': {name: float(np.sqrt(((f1[:, ids] - f2[:, ids]) ** 2).mean()))
                                      for name, ids in face_groups.items()}}


def amplitude_blocks(rotation, face, gesture_groups, face_groups, block_frames):
    blocks = []
    for start in range(0, len(face), block_frames):
        stop = min(start + block_frames, len(face))
        r, f = rotation[start:stop], face[start:stop]
        relative = np.swapaxes(r[:, None], -1, -2) @ r[None, :]
        pair_mse = np.sum(log_vectors(relative) ** 2, axis=-1)
        variance = (f - f.mean(axis=0, keepdims=True)) ** 2
        blocks.append({'start': start, 'stop': stop, 'sample_span_seconds': (stop-start-1)*DT,
                       'gesture_pairwise_rms_radians': {name: float(np.sqrt(pair_mse[..., ids].mean()))
                                                        for name, ids in gesture_groups.items()},
                       'face_temporal_std_coefficients': {name: float(np.sqrt(variance[:, ids].mean()))
                                                         for name, ids in face_groups.items()}})
    return blocks


def independent_auxiliary_metrics(prediction, target, bank, mode, gesture_groups, face_groups,
                                  *, target_history=None):
    """Metrics of saved commits; only target entry history is available from GT.

    No prediction warmup is inferred from another branch. Self-history maximum
    adjacency over full/seam regions remains unavailable for the prediction.
    """
    output = {'amplitude': {}, 'full_unit_amplitude': {}, 'face_range': {},
              'max_adjacent_angle_radians': {}}
    omitted = []
    for label, motion in (('prediction', prediction), ('target', target)):
        rotation, face = physical(motion, bank)
        output['amplitude'][label] = amplitude_blocks(rotation, face, gesture_groups, face_groups, 10)
        output['full_unit_amplitude'][label] = amplitude_blocks(rotation, face, gesture_groups, face_groups, len(face))[0]
        output['face_range'][label] = {name: {'min': float(face[:, ids].min()), 'max': float(face[:, ids].max())}
                                      for name, ids in face_groups.items()}
        first_endpoint = 1
        if mode == 'self_history' and label == 'target' and target_history is not None:
            history_rotation, _ = physical(target_history, bank)
            rotation = np.concatenate((history_rotation[-1:], rotation))
            first_endpoint = 0
        angles = np.linalg.norm(log_vectors(np.swapaxes(rotation[:-1], -1, -2) @ rotation[1:]), axis=-1)
        regions = output['max_adjacent_angle_radians'][label] = {}
        for region, endpoints in support(mode, 1).items():
            if any(end < first_endpoint for end in endpoints):
                omitted.append('max_adjacent_angle_radians/' + label + '/' + region
                               + ': unsaved prediction entry history required')
                continue
            selected = angles[np.asarray(endpoints, dtype=int) - first_endpoint]
            regions[region] = {name: float(selected[:, ids].max()) for name, ids in gesture_groups.items()}
    return output, omitted


class Audit:
    def __init__(self):
        self.checked = 0
        self.failures, self.pending, self.numeric = [], [], []

    def check(self, condition, label, detail=None):
        self.checked += 1
        if not condition:
            self.failures.append({'check': label, 'detail': detail})
        return bool(condition)

    def compare(self, actual, expected, label, *, order=0, squared=False, nonnegative=True):
        if actual is None or expected is None:
            self.check(actual is expected, label, 'Empty support must remain null')
            return
        if not self.check(finite(actual) and finite(expected)
                          and (not nonnegative or (actual >= 0 and expected >= 0)), label + ':numeric_domain'):
            return
        a, e = (math.sqrt(actual), math.sqrt(expected)) if squared else (actual, expected)
        limit = RMS_ATOL / DT ** order + RMS_RTOL * abs(e)
        passed = abs(a - e) <= limit
        self.check(passed, label, {'reported': actual, 'independent': expected, 'rms_difference': abs(a-e), 'allowed': limit})
        self.numeric.append({'check': label, 'reported': actual, 'independent': expected,
                             'rms_difference': abs(a-e), 'allowed': limit, 'matches': passed})


def compare_auxiliary_metrics(actual, expected, audit, prefix):
    for label in ('prediction', 'target'):
        for family in ('amplitude', 'full_unit_amplitude'):
            before = actual[family][label]
            after = expected[family][label]
            before, after = (before, after) if family == 'amplitude' else ([before], [after])
            audit.check(len(before) == len(after), prefix + '/' + family + '/' + label + '/block_count')
            for index, (reported, computed) in enumerate(zip(before, after)):
                base = prefix + '/' + family + '/' + label + '/' + str(index)
                audit.check(all(reported[key] == computed[key] for key in ('start', 'stop', 'sample_span_seconds')),
                            base + '/physical_frame_support')
                for kind in ('gesture_pairwise_rms_radians', 'face_temporal_std_coefficients'):
                    audit.check(set(reported[kind]) == set(computed[kind]), base + '/' + kind + '/group_coverage')
                    for group, value in computed[kind].items():
                        audit.compare(reported[kind][group], value, base + '/' + kind + '/' + group)
        for group, values in expected['face_range'][label].items():
            for kind, value in values.items():
                audit.compare(actual['face_range'][label][group][kind], value,
                              prefix + '/face_range/' + label + '/' + group + '/' + kind, nonnegative=False)
        for region, values in expected['max_adjacent_angle_radians'][label].items():
            for group, value in values.items():
                audit.compare(actual['max_adjacent_angle_radians'][label][region][group], value,
                              prefix + '/max_adjacent_angle_radians/' + label + '/' + region + '/' + group)


def verify_gradients(report, audit, prefix):
    gradients = report['gradients']
    components = gradients['components']
    audit.check(set(components) == set(GRADIENTS), prefix + '/10_gradient_components')
    audit.check(gradients['parameter_tensor_count'] == 552, prefix + '/552_parameter_tensors')
    audit.check(gradients.get('zero_or_unused_gradients_are_reported_not_filled_with_fake_connections') is True,
                prefix + '/unused_gradient_semantics')
    for name, value in components.items():
        base = prefix + '/' + name
        audit.check(finite(value['loss']) and value['loss'] >= 0 and finite(value['l2']) and value['l2'] >= 0,
                    base + '/finite_nonnegative_loss_and_gradient')
        audit.check(set(value['groups']) == set(MODULES), base + '/module_coverage')
        count, energy = 0, 0.
        for module, group in value['groups'].items():
            count += group['parameter_tensors']
            energy += group['l2'] ** 2
            audit.check(0 <= group['nonzero_tensors'] <= group['connected_tensors'] <= group['parameter_tensors']
                        and finite(group['l2']) and group['l2'] >= 0,
                        base + '/' + module + '/connectivity_and_norm')
        audit.check(count == 552 and math.isclose(value['l2'] ** 2, energy, rel_tol=1e-10, abs_tol=1e-18),
                    base + '/norm_and_parameter_count_consistency')
    expected_pairs = {frozenset(pair) for pair in itertools.combinations(GRADIENTS, 2)}
    pairs = gradients['pairwise']
    actual_pairs = [frozenset((p['left'], p['right'])) for p in pairs]
    audit.check(len(pairs) == 45 and len(set(actual_pairs)) == 45 and set(actual_pairs) == expected_pairs,
                prefix + '/45_unique_pairs')
    for pair in pairs:
        a, b = components[pair['left']], components[pair['right']]
        audit.check(set(pair['groups']) == {'all', *MODULES}, prefix + '/pair_module_coverage')
        for module, values in pair['groups'].items():
            an = a['l2'] if module == 'all' else a['groups'][module]['l2']
            bn = b['l2'] if module == 'all' else b['groups'][module]['l2']
            cosine, ratio = values['cosine'], values['right_to_left_norm_ratio']
            ok_cos = cosine is None if an == 0 or bn == 0 else finite(cosine) and -1 <= cosine <= 1
            ok_ratio = ratio is None if an == 0 else finite(ratio) and math.isclose(ratio, bn/an, rel_tol=1e-9, abs_tol=1e-15)
            audit.check(ok_cos and ok_ratio, prefix + '/pair/' + pair['left'] + '/' + pair['right'] + '/' + module)


def verify_case(case, report, generated, bank, protocol, audit, gesture_groups, face_groups):
    prefix, mode = case['case_id'], case['mode']
    cold = mode == 'cold_start'
    length, calls = (60, 800) if cold else (40, 1000)
    audit.check(finite_tree(report), prefix + '/all_report_numbers_finite')
    audit.check(report['case'] == case, prefix + '/case_identity')
    audit.check(report.get('protocol_sha256') == FROZEN_PROTOCOL_SHA256, prefix + '/protocol_identity')
    audit.check(report.get('state_unchanged') is True and report.get('optimizer_updates') == 0
                and report.get('quality_admission') == 'NOT_EVALUATED', prefix + '/reported_zero_update_state')
    audit.check(digest_string(report.get('execution_state_sha256')), prefix + '/execution_state_digest_present')
    audit.check(report.get('window_seeds') == [case['seed'] + i for i in case['warmup_window_indices'] + case['window_indices']],
                prefix + '/window_seed_identity')
    audit.check(generated.shape == (1, length, 192) and generated.dtype == np.float32 and np.isfinite(generated).all(),
                prefix + '/committed_shape_dtype_finite')
    parity = report['parity_max_abs_by_window']
    audit.check(len(parity) == 4 and all(finite(v) and 0 <= v <= 1e-5 for v in parity), prefix + '/paired_RK4_parity')
    expected_l1 = [5760, 1920, 1920, 1920] if cold else [1920] * 4
    ownership = report['local_gradient_ownership']
    audit.check(len(ownership) == 4 and [v['local_gradient_l1'] for v in ownership] == expected_l1
                and all(v['lookahead_output_gradient_max'] == 0 for v in ownership), prefix + '/direct_gradient_ownership')
    history = report['later_to_earlier_history_gradient_l1']
    audit.check(len(history) == 3 and all(finite(v) and v > 0 for v in history), prefix + '/cross_window_history_gradients')
    counts = report['sampler_counts']
    audit.check(counts['rk4_steps_per_window'] == 50 and counts['nfe_per_complete_window'] == 200
                and counts['gradient_windows'] == 4 and counts['warmup_windows'] == int(not cold)
                and counts['forward_network_calls'] == calls and counts['model_forward_calls_total'] > calls,
                prefix + '/sampler_call_accounting')
    audit.check(0 <= report['gradients']['cpu_storage_bytes'] <= protocol['budget']['cpu_gradient_storage_bytes'],
                prefix + '/cpu_gradient_cap')
    definition = report['objective_definition']
    audit.check(definition['unit_kind'] == mode and definition['dt_seconds'] == DT
                and definition['history_frames'] == (0 if cold else 20)
                and definition['committed_frames'] == length and definition['quality_thresholds'] is None
                and definition['angular_convention'] == 'preceding_body_log_then_untransported_component_differences'
                and definition['gesture_reduction'] == 'mean_squared_vector_norm'
                and definition['face_reduction'] == 'coefficient_mse'
                and definition['amplitude_block_frames'] == 10
                and definition['seams_in_committed'] == ([30, 40, 50] if cold else [0, 10, 20, 30]),
                prefix + '/objective_definition')
    verify_gradients(report, audit, prefix)
    for i, name in enumerate(COMPONENTS):
        expected = {region: {'count': len(ends), 'committed_endpoints': ends}
                    for region, ends in support(mode, i % 4).items()}
        audit.check(report['supports'][name] == expected, prefix + '/' + name + '/exact_support')
        full = report['metrics']['component_mse'][name]['full']['all' if i < 4 else 'face']
        audit.check(math.isclose(full, report['gradients']['components'][name]['loss'], rel_tol=1e-12),
                    prefix + '/' + name + '/reported_loss_consistency')
    for key, log_key in (('cfm_main', 'loss_model_pred'), ('original_total', 'final_loss')):
        audit.check(report['gradients']['components'][key]['loss'] == report['cfm_loss_log'][log_key],
                    prefix + '/' + key + '/original_trainer_log_consistency')
    start, end = case['score_relative_frames']
    target = bank['gt_normalized'][case['source_index'], start:end][None]
    expected, omitted = independent_metrics(generated, target, bank, mode, gesture_groups, face_groups)
    for i, name in enumerate(COMPONENTS):
        for region, values in expected[name].items():
            for group, value in values.items():
                audit.compare(report['metrics']['component_mse'][name][region][group], value,
                              prefix + '/' + name + '/' + region + '/' + group, order=i % 4, squared=True)
    auxiliary, auxiliary_omitted = independent_auxiliary_metrics(
        generated, target, bank, mode, gesture_groups, face_groups,
        target_history=None if cold else bank['gt_normalized'][case['source_index'], 10:30][None])
    compare_auxiliary_metrics(report['metrics'], auxiliary, audit, prefix)
    return {'case_id': prefix, 'independently_recomputed_component_mse': expected,
            'independently_recomputed_auxiliary_metrics': auxiliary,
            'zero_total_gradient_components': [name for name, value in report['gradients']['components'].items()
                                               if value['l2'] == 0],
            'not_recomputed': omitted + auxiliary_omitted, 'report_sha256': None, 'committed_sha256': None}


def verify_same_seed_overlap(cases, outputs, audit):
    checks = []
    for source in (0, 1):
        for seed in sorted({case['seed'] for case in cases}):
            selected = {case['mode']: case['case_id'] for case in cases
                        if case['source_index'] == source and case['seed'] == seed}
            cold, continuation = selected.get('cold_start'), selected.get('self_history')
            if cold not in outputs or continuation not in outputs:
                continue
            difference = float(np.abs(outputs[cold][:, 30:60] - outputs[continuation][:, :30]).max())
            audit.check(math.isfinite(difference) and difference <= 1e-5,
                        cold + '/same_physical_frames_with_self_history', difference)
            checks.append({'cold_case': cold, 'self_history_case': continuation,
                           'cold_committed_slice': [30, 60], 'self_history_committed_slice': [0, 30],
                           'max_abs_normalized_difference': difference, 'tolerance': 1e-5,
                           'unsaved_warmup_history_independently_verified': False})
    return checks


def review(run_dir, protocol_path):
    audit = Audit()
    run_dir, protocol_path = Path(run_dir).resolve(), Path(protocol_path).resolve()
    protocol = read(protocol_path)
    audit.check(sha(protocol_path) == FROZEN_PROTOCOL_SHA256, 'frozen_protocol_sha256')
    declared = (protocol_path.parent / 'protocol.sha256').read_text(encoding='ascii').split()
    audit.check(declared == [FROZEN_PROTOCOL_SHA256, 'protocol.json'], 'adjacent_protocol_digest')
    audit.check(protocol.get('experiment') == 'E-154' and len(protocol['cases']) == 8, 'frozen_e154_eight_cases')
    source_bindings = protocol['source_sha256']
    for path in ('datasets/beat_bvh_layout.py', 'utils/deployment_contract.py'):
        audit.check(sha(ROOT / path) == source_bindings[path], 'layout_source_identity/' + path)
    inputs_path = protocol_path.parent / 'inputs.npz'
    audit.check(sha(inputs_path) == protocol['inputs_sha256'], 'packed_inputs_identity')
    if audit.failures:
        return {'status': 'VERIFICATION_FAILED', 'failures': audit.failures, 'training_authorized': False}, 1
    with np.load(inputs_path, allow_pickle=False) as source:
        bank = {key: source[key] for key in source.files}
    gesture_groups, face_groups = groups()
    case_reviews, outputs, reports = [], {}, {}
    expected_paths = set()
    for case in protocol['cases']:
        key = case['case_id']
        path = run_dir / (key + '.json')
        generated_path = path.with_suffix('.npy')
        expected_paths.update((path, generated_path))
        if not path.is_file() or not generated_path.is_file():
            audit.pending.append(key + ': missing case JSON or committed NPY')
            continue
        try:
            report = read(path)
            generated = np.load(generated_path, allow_pickle=False)
            item = verify_case(case, report, generated, bank, protocol, audit, gesture_groups, face_groups)
            item['report_sha256'], item['committed_sha256'] = sha(path), sha(generated_path)
            case_reviews.append(item)
            outputs[key], reports[key] = generated, report
        except (KeyError, ValueError, TypeError, IndexError, OverflowError) as exc:
            audit.check(False, key + '/malformed_or_unverifiable_case', str(exc))
    unexpected = [str(path.relative_to(run_dir)) for path in run_dir.rglob('*')
                  if path.is_file() and path.suffix == '.npy' and path not in expected_paths]
    audit.check(not unexpected, 'no_unexpected_model_output_files', unexpected)
    overlap_checks = verify_same_seed_overlap(protocol['cases'], outputs, audit)
    terminal = None
    result_path = run_dir / 'result.json'
    if result_path.is_file():
        terminal = read(result_path)
        audit.check(finite_tree(terminal), 'all_terminal_numbers_finite')
        audit.check(terminal.get('status') == 'STAGE0_COMPLETE_REQUIRES_REVIEW'
                    and terminal.get('case_count') == terminal.get('expected_cases') == 8
                    and terminal.get('all_cases_completed') is True and len(reports) == 8,
                    'terminal_complete_eight_cases')
        audit.check(terminal.get('protocol_sha256') == FROZEN_PROTOCOL_SHA256
                    and terminal.get('optimizer_updates') == 0
                    and terminal.get('training_authorized') is False
                    and terminal.get('quality_admission') == 'NOT_EVALUATED', 'terminal_identity_and_no_training')
        audit.check(set(terminal['state_identities']) == {'model', 'adam'}
                    and all(digest_string(v) for v in terminal['state_identities'].values()), 'model_and_adam_digest_presence')
        budget = protocol['budget']
        for value, cap in (('elapsed_worker_seconds', 'wall_time_seconds'),
                           ('peak_host_rss_bytes', 'host_rss_bytes'), ('peak_cuda_allocated_bytes', 'cuda_allocated_bytes')):
            audit.check(finite(terminal[value]) and 0 <= terminal[value] <= budget[cap], 'resource_cap/' + value)
        expected_calls = sum(r['sampler_counts']['forward_network_calls'] + r['sampler_counts']['model_forward_calls_total']
                             for r in reports.values())
        audit.check(terminal['rollout_field_calls_including_recompute'] == expected_calls, 'global_call_accounting')
        pairs = terminal['paired_seed_diagnostics']
        expected_pairs = {frozenset(c['case_id'] for c in protocol['cases'] if c['source_index'] == i and c['mode'] == mode)
                          for i in (0, 1) for mode in ('cold_start', 'self_history')}
        audit.check(len(pairs) == 4 and {frozenset(p['cases']) for p in pairs} == expected_pairs, 'four_paired_seed_groups')
        for pair in pairs:
            first, second = pair['cases']
            if first not in outputs or second not in outputs:
                continue
            expected = paired_distances(outputs[first], outputs[second], bank, gesture_groups, face_groups)
            audit.check(pair['distances']['quality_thresholds'] is None, 'paired_seed_no_quality_threshold')
            for kind, values in expected.items():
                for group, value in values.items():
                    audit.compare(pair['distances'][kind][group], value, 'seed_pair/' + first + '/' + kind + '/' + group)
    else:
        audit.pending.append('No terminal result.json; completed eight-case execution has not been established')
    stops = {}
    for name in ('stopped.json', 'watchdog_stop.json'):
        path = run_dir / name
        if path.is_file():
            stops[name] = read(path)
            audit.pending.append(name + ': execution stopped incomplete')
    if terminal is not None and stops:
        audit.check(False, 'conflicting_complete_and_stopped_terminal_files')
    complete = not audit.failures and not audit.pending
    status = 'VERIFIED_WITH_RECORDED_LIMITATIONS' if complete else ('VERIFICATION_FAILED' if audit.failures else 'INCOMPLETE_NOT_VERIFIED')
    result = {'status': status, 'run_directory': str(run_dir), 'protocol_sha256': FROZEN_PROTOCOL_SHA256,
              'verifier_sha256': sha(__file__), 'checks_performed': audit.checked,
              'case_files_reviewed': len(case_reviews), 'expected_cases': 8,
              'checked': ['Frozen packet identity and declared frame/seed/case coverage',
                          'Reported state, gradients, supports and resource accounting consistency',
                          'Independent NumPy/SciPy SO(3), body-log finite differences and raw-face components',
                          'Independent fixed-block and full-unit amplitudes, face ranges and available maximum adjacency regions',
                          'Independent same-condition two-seed distances when terminal pairs are available'],
              'limitations': ['No parameter gradient vectors or final model/Adam/RNG payloads were saved: state/gradient claims are report consistency checks, not an independent replay.',
                              'Self-history warmup is not saved: derivative full/seam terms touching entry history cannot be independently recomputed; all interior terms and order-zero terms can.',
                              'Self-history prediction full/seam maximum adjacency needs the unsaved entry history; its interior maximum and all GT maxima are independently recomputed.',
                              'This reviewer establishes engineering evidence only; no quality threshold or training admission exists.'],
              'numeric_tolerance': {'comparison_units': 'RMS; square root of component MSE',
                                    'rtol': RMS_RTOL, 'atol_rule': '2e-6 * 15**derivative_order',
                                    'physical_denormalization': 'float32, then SciPy rotations and differences in float64'},
              'case_reviews': case_reviews, 'numeric_comparisons': audit.numeric,
              'same_seed_overlap_checks': overlap_checks,
              'failures': audit.failures, 'pending': audit.pending, 'stop_records': stops,
              'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}
    return result, 0 if complete else (1 if audit.failures else 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result, code = review(args.run_dir, args.protocol)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        result, code = {'status': 'VERIFICATION_FAILED', 'reason': str(exc),
                        'error_type': type(exc).__name__, 'quality_admission': 'NOT_EVALUATED',
                        'training_authorized': False}, 1
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'out': str(args.out.resolve()),
                      'case_files_reviewed': result.get('case_files_reviewed', 0),
                      'failures': len(result.get('failures', [])), 'pending': len(result.get('pending', [])),
                      'training_authorized': False}))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
