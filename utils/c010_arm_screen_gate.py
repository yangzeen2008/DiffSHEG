"""JSON-only consumer of the frozen regional-arm screen, never a motion scorer.

This module imports no model, tensor framework, runner, or dataset. It evaluates
complete producer-supplied metric records. It does not authenticate the producer
or prove that those records were measured correctly. Synthetic fixtures never
receive a real development-pass status. Missing evidence fails closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'logs/c010_arm_residual_bounded_screen_20261024/screen_protocol_v1.json'
PROTOCOL_SHA256 = 'ab60945e962347d7b44218958d6546f68b7ed52bc330bcc1ecd00b4eb5194def'
SCHEMA = 'c010_arm_screen_evidence_v1'
REGIONS = ('full', 'seam', 'interior')
ARMS = ('left_arm', 'right_arm')
GESTURES = ('all', 'left_arm', 'right_arm', 'left_fingers', 'right_fingers')
FACES = ('face', 'mouth_jaw', 'other_face')
GESTURE_COMPONENTS = ('gesture_pose', 'gesture_velocity', 'gesture_acceleration', 'gesture_jerk')
FACE_COMPONENTS = ('face_reconstruction', 'face_velocity', 'face_acceleration', 'face_jerk')
BLOCKS = tuple(f'{i}:{i+10}' for i in range(0, 60, 10))
FULL_AMPLITUDE = 'amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/'


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def native_fields():
    """Exact cold60/10-frame-block profile emitted by the existing scorer."""
    fields = {f'component_mse/{q}/{r}/{g}'
              for qs, groups in ((GESTURE_COMPONENTS, GESTURES), (FACE_COMPONENTS, FACES))
              for q in qs for r in REGIONS for g in groups}
    fields |= {f'max_adjacent_angle_radians/{r}/{g}' for r in REGIONS for g in GESTURES}
    fields |= {f'face_range_absolute_error/{g}/{edge}' for g in FACES for edge in ('min', 'max')}
    fields |= {f'amplitude_absolute_error/{kind}/{span}/{quantity}/{g}'
               for kind, spans in (('block', BLOCKS), ('full', ('0:60',)))
               for span in spans
               for quantity, groups in (('gesture_pairwise_rms_radians', GESTURES),
                                        ('face_temporal_std_coefficients', FACES))
               for g in groups}
    return fields


def self_fields():
    return {f'{family}_{q}/{r}/{g}'
            for family, groups in (('gesture', GESTURES), ('face', FACES))
            for q in ('velocity', 'acceleration', 'jerk') for r in REGIONS for g in groups}


def segment_fields():
    # Additional coverage required by the protocol, not provided by native173.
    return {f'{q}/{segment}/{g}'
            for qs, groups in ((GESTURE_COMPONENTS, GESTURES), (FACE_COMPONENTS, FACES))
            for q in qs for segment in ('first_0:30', 'later_30:60') for g in groups}


def world_fields():
    # Canonical names for future FK measurement export; all are GT errors,
    # never a request to suppress raw hand motion toward zero.
    fields = {f'{quantity}/{r}/{hand}'
              for quantity in ('position_RMS_error_cm', 'speed_RMS_absolute_GT_error_m_s',
                               'acceleration_RMS_absolute_GT_error_m_s2',
                               'jerk_RMS_absolute_GT_error_m_s3')
              for r in REGIONS for hand in ('LeftHand', 'RightHand')}
    fields |= {f'{quantity}/{span}/{hand}'
               for quantity in ('pairwise_RMS_absolute_GT_error_cm',
                                'max_pairwise_absolute_GT_error_cm')
               for span in BLOCKS + ('0:60',) for hand in ('LeftHand', 'RightHand')}
    return fields


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            f'Finite nonnegative numeric evidence required: {label}')
    return float(value)


def integer(value, expected, label):
    require(type(value) is int and value == expected, f'Exact {label}={expected} required')


def digest(value, label):
    require(isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value), f'SHA256 required: {label}')
    return value


def numeric_profile(value, expected, label):
    require(isinstance(value, dict) and set(value) == expected,
            f'Complete exact field coverage required: {label}')
    return {key: number(v, f'{label}/{key}') for key, v in value.items()}


def nested_rms(rows, clips, seeds, getter):
    # RMS fields are pooled in energy, first seeds inside source then sources.
    energy = math.fsum(math.fsum(getter(rows[clip, seed]) for seed in seeds[clip])
                       / len(seeds[clip]) for clip in clips) / len(clips)
    return math.sqrt(energy)


def nested_mean(rows, clips, seeds, getter):
    return math.fsum(math.fsum(getter(rows[clip, seed]) for seed in seeds[clip])
                     / len(seeds[clip]) for clip in clips) / len(clips)


def load_protocol():
    raw = PROTOCOL.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256, 'Frozen protocol identity changed')
    return json.loads(raw)


def _validate(payload, protocol):
    require(isinstance(payload, dict) and payload.get('schema') == SCHEMA, 'Evidence schema required')
    require(payload.get('origin') in ('synthetic_fixture', 'prospective_run'), 'Explicit evidence origin required')
    require(payload.get('protocol_sha256') == PROTOCOL_SHA256, 'Protocol binding required')
    require(payload.get('parent_checkpoint_sha256') == protocol['parent']['expected_checkpoint_sha256_from_archive'],
            'E9 parent identity required')
    require(payload.get('precision') == 'float32', 'No silent precision fallback')
    require(payload.get('motion_cache_id') == protocol['data']['motion_cache_id'], 'Bound motion cache required')
    definition = payload.get('definition')
    require(isinstance(definition, dict) and definition == dict(
        unit_kind='cold_start', dt_seconds=1/15, committed_frames=60, seams=[30, 40, 50],
        amplitude_block_frames=10,
        angular_convention='preceding_body_log_then_untransported_component_differences'),
        'Exact physical support and units required')
    runtime = payload.get('runtime')
    require(isinstance(runtime, dict), 'Runtime evidence required')
    integer(runtime.get('optimizer_updates'), 8, 'updates')
    integer(runtime.get('discarded_smoke_updates'), 0, 'discarded updates')
    integer(runtime.get('endpoint_update'), 8, 'endpoint')
    require(runtime.get('errors') == [] and runtime.get('resources_closed') is True,
            'Successful runtime and owned-resource cleanup required')
    require(runtime.get('candidate_full_history_gradient') is True
            and runtime.get('reference_independent') is True
            and runtime.get('parent_parameters_and_buffers_unchanged') is True,
            'Full arm-history graph, independent reference and frozen parent required')
    for key, cap in (('owner_seconds', 7200), ('worker_seconds', 6900),
                     ('training_seconds', 3600), ('development_seconds', 2400),
                     ('peak_GPU_allocated_bytes', 6 << 30), ('peak_GPU_reserved_bytes', 8 << 30),
                     ('peak_tree_RSS_bytes', 8 << 30), ('output_bytes', 4 << 30), ('log_bytes', 32 << 20)):
        require(number(runtime.get(key), key) <= cap, f'Runtime cap exceeded: {key}')
    require(runtime['owner_seconds'] >= runtime['worker_seconds']
            >= runtime['training_seconds'] + runtime['development_seconds'],
            'Single owner/worker clock must include all phase times')
    count = runtime.get('actual_full_field_calls_including_recompute')
    require(type(count) is int and 44800 <= count <= 64000, 'Complete forward accounting required')
    monitor_steps = runtime.get('training_monitor_updates')
    require(monitor_steps == [0, 4, 8] and all(type(n) is int for n in monitor_steps),
            'Fixed0/4/8 training monitoring required')
    require(runtime.get('update_source_speaker_ids') == protocol['schedule']['update_source_speaker_ids']
            and all(type(n) is int for n in runtime['update_source_speaker_ids']), 'Fixed update schedule required')
    dev = protocol['data']['development']
    clips = [s['clip'] for s in dev]
    seeds = {s['clip']: s['noise_seeds'] for s in dev}
    expected = {(clip, seed) for clip in clips for seed in seeds[clip]}
    cases = payload.get('cases')
    require(isinstance(cases, list) and len(cases) == len(expected) == 16, 'All16 endpoint cases required')
    indexed = {}
    for row in cases:
        require(isinstance(row, dict), 'Case object required')
        require(isinstance(row.get('clip'), str) and type(row.get('seed')) is int, 'Typed case identity required')
        key = row['clip'], row['seed']
        require(key in expected and key not in indexed, 'Unknown or duplicate case identity')
        source = next(s for s in dev if s['clip'] == row['clip'])
        integer(row.get('source_speaker_id'), source['source_speaker_id'], 'source speaker')
        require(row.get('window_indices') == source['window_indices']
                and all(type(n) is int for n in row['window_indices']), 'Exact selected source windows required')
        integer(row.get('endpoint_update'), 8, 'case endpoint')
        coverage = row.get('protected_coverage')
        require(isinstance(coverage, dict), 'Protected coverage evidence required')
        for field, count in (('committed', 60*168), ('history', 3*20*168), ('stages', 4*200*34*168)):
            integer(coverage.get(field), count, f'protected {field} values')
        # False equality is a regression, absent/non-boolean evidence is incomplete.
        require(type(row.get('protected_values_equal')) is bool, 'Protected equality result required')
        for arm in ('baseline', 'candidate'):
            metric = row.get(arm)
            require(isinstance(metric, dict), 'Paired metrics required')
            for name in ('target_sha256', 'conditions_sha256', 'noise_sha256', 'capture_sha256'):
                digest(metric.get(name), name)
            numeric_profile(metric.get('native173'), native_fields(), arm+'/native173')
            numeric_profile(metric.get('segment_errors'), segment_fields(), arm+'/segment_errors')
            numeric_profile(metric.get('world_hand_errors'), world_fields(), arm+'/world_hand_errors')
            motion = metric.get('self_motion')
            require(isinstance(motion, dict) and set(motion) == self_fields(), 'All72 self-motion fields required')
            for name, values in motion.items():
                require(isinstance(values, dict) and set(values) == {'prediction_energy', 'target_energy'},
                        'Raw self-motion energies required; ratios alone are insufficient')
                for kind, value in values.items():
                    number(value, f'{arm}/{name}/{kind}')
        a, b = row['baseline'], row['candidate']
        for name in ('target_sha256', 'conditions_sha256', 'noise_sha256'):
            require(a[name] == b[name], f'Mismatched paired {name}')
        for name in self_fields():
            require(a['self_motion'][name]['target_energy'] == b['self_motion'][name]['target_energy'],
                    'Mismatched paired GT energy')
        indexed[key] = row
    # The target and conditions are seed-independent for a source, not just
    # matched between treatment arms. This blocks mismatched labels per seed.
    for clip in clips:
        first = indexed[clip, seeds[clip][0]]['baseline']
        for seed in seeds[clip][1:]:
            other = indexed[clip, seed]['baseline']
            for name in ('target_sha256', 'conditions_sha256'):
                require(first[name] == other[name], 'Same source must retain target/condition across seeds')
            for name in self_fields():
                require(first['self_motion'][name]['target_energy'] == other['self_motion'][name]['target_energy'],
                        'Same source must retain GT energies across seeds')
    return indexed, clips, seeds


def _decision(payload, protocol):
    rows, clips, seeds = _validate(payload, protocol)
    regressions = []
    for key, row in rows.items():
        if not row['protected_values_equal']:
            regressions.append(dict(clip=key[0], seed=key[1], metric='protected_values_equal'))
        for profile in ('native173', 'segment_errors', 'world_hand_errors'):
            for name, baseline in row['baseline'][profile].items():
                candidate = row['candidate'][profile][name]
                if candidate > baseline:
                    regressions.append(dict(clip=key[0], seed=key[1], metric=profile+'/'+name,
                                            baseline=baseline, candidate=candidate))
    if regressions:
        return dict(gate_decision='REGRESSION_STOP', regressions=regressions, benefit_checks=[])
    checks = []
    for arm in ARMS:
        field = f'gesture_jerk/interior/{arm}'
        values = [nested_rms(rows, clips, seeds,
                            lambda row, name=name: row[name]['self_motion'][field]['prediction_energy'])
                  for name in ('baseline', 'candidate')]
        checks.append(dict(metric=field, baseline=values[0], candidate=values[1],
                           passed=values[0] > 0 and values[1] <= 0.95*values[0],
                           reduction=None if values[0] == 0 else 1-values[1]/values[0]))
        field = FULL_AMPLITUDE + arm
        values = [nested_mean(rows, clips, seeds, lambda row, name=name: row[name]['native173'][field])
                  for name in ('baseline', 'candidate')]
        checks.append(dict(metric=field, baseline=values[0], candidate=values[1],
                           passed=values[1] <= 0.95*values[0],
                           reduction=None if values[0] == 0 else 1-values[1]/values[0],
                           zero_baseline_preserved=values[0] == values[1] == 0))
    values = [nested_rms(rows, clips, seeds,
                        lambda row, name=name: math.fsum(row[name]['native173'][
                            f'component_mse/gesture_pose/full/{arm}'] for arm in ARMS)/2)
              for name in ('baseline', 'candidate')]
    checks.append(dict(metric='combined_arm_pose_RMS', baseline=values[0], candidate=values[1],
                       passed=values[0] > 0 and values[1] <= 0.95*values[0],
                       reduction=None if values[0] == 0 else 1-values[1]/values[0]))
    return dict(gate_decision=('DEVELOPMENT_SCREEN_PASS_ONLY' if all(c['passed'] for c in checks)
                               else 'NO_MEANINGFUL_JOINT_GAIN_STOP'),
                regressions=[], benefit_checks=checks, source_count=8, nested_seed_case_count=16)


def evaluate(payload, protocol):
    """Evaluate complete records; malformed evidence never yields success."""
    origin = payload.get('origin') if isinstance(payload, dict) else None
    try:
        result = _decision(payload, protocol)
    except (EvidenceError, TypeError, KeyError, OverflowError) as exc:
        result = dict(gate_decision='INCOMPLETE_OR_RUNTIME_STOP', errors=[str(exc)],
                      regressions=[], benefit_checks=[])
    result.update(status=('SYNTHETIC_TEST_ONLY' if origin == 'synthetic_fixture'
                          else result['gate_decision']),
                  evidence_origin=origin,
                  protocol_sha256=PROTOCOL_SHA256, naturalness='NOT_MEASURED',
                  coordination='NOT_ESTABLISHED', independent_confirmation=False,
                  default_promotion=False, automatic_training_extension=False,
                  producer_authenticated=False, motion_measurements_recomputed=False,
                  evaluator_model_calls=0, evaluator_optimizer_updates=0)
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'Duplicate JSON object key: '+key)
        result[key] = value
    return result


def _read_raw(path):
    with Path(path).open('rb') as stream:
        raw = stream.read((8 << 20)+1)
    require(len(raw) <= 8 << 20, 'JSON input limit is8MiB')
    return raw


def _parse_json(raw):
    def reject_constant(value):
        raise EvidenceError('Non-finite JSON constant: '+value)
    return json.loads(raw.decode('utf-8'),
                      object_pairs_hook=_unique_object, parse_constant=reject_constant)


def read_json(path):
    return _parse_json(_read_raw(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(args.input.suffix.lower() == args.out.suffix.lower() == '.json', 'JSON files only')
    require(not args.out.exists(), 'Exclusive output required; never overwrite old evidence')
    protocol = load_protocol()
    raw = _read_raw(args.input)
    try:
        result = evaluate(_parse_json(raw), protocol)
    except (EvidenceError, ValueError) as exc:
        result = evaluate({}, protocol)
        result['errors'] = [str(exc)]
    result['input_sha256'] = hashlib.sha256(raw).hexdigest()
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(status=result['status'], gate_decision=result['gate_decision'])))


if __name__ == '__main__':
    main()
