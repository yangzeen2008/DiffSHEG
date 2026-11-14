# -*- coding: utf-8 -*-
"""Materialize an independent pairing-only design from exposed E9 arrays. CPU only."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import time
import wave

import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/c010_E9_pairing_readability_20261021'
OUT = ROOT / NS
SEEDS = (144123, 244123)
START = time.monotonic()


def read(path):
    return json.loads((ROOT / path).read_text('utf8'))


def bind(path):
    p = ROOT / path
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return dict(path=path, bytes=p.stat().st_size, sha256=h.hexdigest())


def check(binding):
    assert bind(binding['path']) == binding, binding['path']


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def digest(a):
    a = np.ascontiguousarray(a)
    return dict(shape=list(a.shape), dtype=a.dtype.str,
                sha256=hashlib.sha256(a.tobytes()).hexdigest())


def opaque(kind, *parts):
    return kind + '_' + hashlib.sha256(('C010_E9_pairing_v1|' + kind + '|' +
            '|'.join(map(str, parts))).encode()).hexdigest()[:20]


def budget():
    assert time.monotonic() - START < 120
    assert psutil.Process().memory_info().rss < 512 << 20
    assert not (OUT / 'STOP.json').exists()


def main():
    assert not OUT.exists()
    assert psutil.virtual_memory().available > 512 << 20
    proto_path = 'bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1/protocol.json'
    prior_path = 'logs/c010_E9_six_source_motion_20261021/result_v1.json'
    boundary_path = 'logs/c010_E9_six_source_motion_20261021/boundary_acceleration_readback_v1.json'
    old48_path = 'logs/c010_coordination_pretest_protocol_retry1_20261021/protocol_v1.json'
    proto = read(proto_path)
    card_b = proto['inputs']['expanded_data_card']
    check(card_b)
    card = read(card_b['path'])
    prior = read(prior_path)
    assert prior['source_count'] == 6 and not prior['sealed_holdout_outputs_read']
    for b in prior['input_bindings'] + [prior['output_binding']]:
        check(b)
    boundary = read(boundary_path)
    inputs = [bind('assets/prepare_c010_E9_pairing_readability_v1.py'), bind(proto_path),
              card_b, bind(prior_path), bind(boundary_path), bind(old48_path)]
    groups = {}
    model_hashes = []
    for group, experiment, batch in [('E148', 'e172', 4), ('E149', 'e169', 2)]:
        completion_b = proto['inputs'][experiment + '_runtime_completion']
        check(completion_b)
        completion = read(completion_b['path'])
        assert completion['completed'] and completion['state_unchanged'] and completion['replay_accepted']
        assert completion['model_hash_before'] == completion['model_hash_after']
        model_hashes.append(completion['model_hash_before'])
        output_b = dict(completion['inventory']['normalized_outputs.npz'],
                        path=(Path(completion_b['path']).parent / 'normalized_outputs.npz').as_posix())
        bank_b = next(g['input_bank'] for g in card['groups'] if g['group'] == group)
        for b in (completion_b, output_b, bank_b):
            check(b)
            inputs.append(b)
        with np.load(ROOT / output_b['path'], allow_pickle=False) as z:
            prediction = z['step_50'].copy()
        assert prediction.shape == (2, batch, 16, 34, 192)
        assert prediction.dtype == np.float32 and np.isfinite(prediction).all()
        assert np.array_equal(prediction[:, :, 1:, :20], prediction[:, :, :-1, 10:30])
        with np.load(ROOT / bank_b['path'], allow_pickle=False) as z:
            stats = {k: z[k].copy() for k in ('aa_mean', 'aa_std', 'face_mean', 'face_std')}
        groups[group] = dict(prediction=prediction, stats=stats, output_binding=output_b,
                             bank_binding=bank_b)
    assert len(set(model_hashes)) == 1
    assert len(card['clips']) == 6 and card['support']['seed_bases'] == list(SEEDS)
    assert len(card['identity']['joint_names']) == 47 and len(card['identity']['facial_names']) == 51
    for key in ('aa_mean', 'aa_std', 'face_mean', 'face_std'):
        assert np.array_equal(groups['E148']['stats'][key], groups['E149']['stats'][key])

    # Freeze the design before constructing conditions; this is not a human-study preregistration.
    OUT.mkdir()
    save('plan_v1.json', dict(status='CPU_MATERIALIZATION_ONLY', source_count=6,
        speakers=4, all_sources_retained=True, generation_seeds=list(SEEDS), steps=50, solver='rk4',
        frames=60, fps=15, physical_frame_interval_half_open=[100, 160], duration_seconds=4,
        trials=12, compositions=24, unique_expression_components=12, unique_gesture_components=12,
        split='141 axis-angle body coordinates including head/fingers + 51 expression channels',
        pairing='For each source, compare E1/G1 against E1/G2 and E2/G2 against E2/G1.',
        side_rule='Original is A iff (source_index + anchor_seed_index) modulo 2 is zero.',
        timing='No shift, resampling, smoothing, amplitude rescaling, or cross-source swap.',
        independent_of_old48=True, human_participants=0, ratings=0, render_calls=0,
        CPU_seconds=120, RSS_limit_bytes=512 << 20, no_model_or_weights=True))

    payload = {}
    sources = []
    component_rows = []
    public_trials = []
    private_trials = []
    composition_rows = []
    marginal_rows = []
    contrasts = []
    original_side_counts = Counter()
    speaker_side_counts = Counter()
    for s, clip in enumerate(card['clips']):
        budget()
        assert clip['source_start_frame15'] == 100 and clip['common_frames'] == 180
        assert clip['clip'] == prior['per_source'][s]['clip']
        group = groups[clip['historical_group']]
        bi = clip['historical_batch_position']
        stats = group['stats']
        source_id = opaque('source', clip['clip'])
        audio_id = opaque('audio', clip['clip'], 100, 160)
        wav_path = clip['wave'].replace('\\', '/')
        wb = bind(wav_path)
        assert wb['sha256'] == clip['sha256'][clip['wave']]
        inputs.append(wb)
        with wave.open(str(ROOT / wav_path), 'rb') as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) == (1, 2, 16000, 'NONE')
            sample_interval = [100 * 16000 // 15, 100 * 16000 // 15 + 64000]
            assert sample_interval[1] <= wav.getnframes()
            audio_header = dict(channels=1, sample_width_bytes=2, sample_rate=16000,
                                source_samples=wav.getnframes(), PCM_sample_interval_half_open=sample_interval,
                                crop_start_rule='floor(source_start_frame15 * 16000 / 15)',
                                crop_start_rounding_seconds=sample_interval[0] / 16000 - 100 / 15,
                                export_status='NOT_EXPORTED_THIS_PLAN')
        normalized = []
        component_ids = []
        for si, seed in enumerate(SEEDS):
            raw = group['prediction'][si, bi]
            joined = np.concatenate([raw[0, :30], raw[1, 20:30], raw[2, 20:30], raw[3, 20:30]])
            assert joined.shape == (60, 192) and joined.dtype == np.float32
            normalized.append(joined)
            expression_id = opaque('expression', clip['clip'], seed)
            gesture_id = opaque('gesture', clip['clip'], seed)
            component_ids.append((expression_id, gesture_id))
            expression = joined[:, 141:].copy()
            gesture = joined[:, :141].copy()
            payload[expression_id] = expression
            payload[gesture_id] = gesture
            # Render inputs use exact archived float32 statistics cast to float64, not refitted stats.
            payload[expression_id + '_raw'] = expression.astype(float) * stats['face_std'].astype(float) + stats['face_mean'].astype(float)
            payload[gesture_id + '_raw'] = (gesture.astype(float) * stats['aa_std'].astype(float) + stats['aa_mean'].astype(float)).reshape(60, 47, 3)
            component_rows.append(dict(source_id=source_id, clip=clip['clip'], seed=seed,
                seed_axis=si, batch_axis=bi, group=clip['historical_group'],
                archive_binding=group['output_binding'], normalization_binding=group['bank_binding'],
                archive_array='step_50', commit_slices=[[0, 0, 30], [1, 20, 30], [2, 20, 30], [3, 20, 30]],
                expression_id=expression_id, gesture_id=gesture_id,
                expression=digest(expression), gesture=digest(gesture),
                raw_expression=digest(payload[expression_id + '_raw']), raw_gesture=digest(payload[gesture_id + '_raw'])))

        # Both seed components must actually differ. This is numerical contrast, not perceptibility.
        face_delta = payload[component_ids[0][0] + '_raw'] - payload[component_ids[1][0] + '_raw']
        g0 = payload[component_ids[0][1] + '_raw'].reshape(-1, 3)
        g1 = payload[component_ids[1][1] + '_raw'].reshape(-1, 3)
        angle = np.rad2deg((Rotation.from_rotvec(g0).inv() * Rotation.from_rotvec(g1)).magnitude())
        assert np.count_nonzero(face_delta) > 0 and np.max(angle) > 0
        contrasts.append(dict(source_id=source_id, clip=clip['clip'],
            between_seed_expression_RMSE=float(np.sqrt(np.mean(face_delta ** 2))),
            between_seed_pose_rotation_RMS_degrees=float(np.sqrt(np.mean(angle ** 2))),
            perceptibility_accepted=False))

        usage = dict(original=Counter(), swapped=Counter())
        source_sides = Counter()
        for anchor in range(2):
            trial_id = opaque('trial', clip['clip'], SEEDS[anchor])
            original_side = 'A' if (s + anchor) % 2 == 0 else 'B'
            original_side_counts[original_side] += 1
            speaker_side_counts[(clip['speaker'], original_side)] += 1
            source_sides[original_side] += 1
            side_rows = {}
            for condition, gesture_seed_index in [('original', anchor), ('swapped', 1 - anchor)]:
                eid = component_ids[anchor][0]
                gid = component_ids[gesture_seed_index][1]
                cid = opaque('composition', clip['clip'], SEEDS[anchor], SEEDS[gesture_seed_index])
                composition = np.concatenate([payload[gid], payload[eid]], axis=1)
                assert np.array_equal(composition[:, :141], normalized[gesture_seed_index][:, :141])
                assert np.array_equal(composition[:, 141:], normalized[anchor][:, 141:])
                if condition == 'original':
                    assert np.array_equal(composition, normalized[anchor])
                payload[cid] = composition
                side = original_side if condition == 'original' else ('B' if original_side == 'A' else 'A')
                side_rows[side] = cid
                usage[condition].update([eid, gid])
                composition_rows.append(dict(composition_id=cid, trial_id=trial_id, side=side,
                    condition=condition, source_id=source_id, expression_id=eid, gesture_id=gid,
                    expression_seed=SEEDS[anchor], gesture_seed=SEEDS[gesture_seed_index],
                    normalized_composition=digest(composition), audio_id=audio_id))
            assert np.array_equal(payload[side_rows['A']][:, 141:], payload[side_rows['B']][:, 141:])
            assert not np.array_equal(payload[side_rows['A']][:, :141], payload[side_rows['B']][:, :141])
            public_trials.append(dict(trial_id=trial_id, source_group_id=source_id,
                A=dict(stimulus_id=side_rows['A'], media_status='NOT_RENDERED'),
                B=dict(stimulus_id=side_rows['B'], media_status='NOT_RENDERED'),
                audio_id=audio_id, frames=60, fps=15, duration_seconds=4))
            private_trials.append(dict(trial_id=trial_id, source_id=source_id, source_index=s,
                clip=clip['clip'], speaker=clip['speaker'], anchor_seed=SEEDS[anchor],
                original_side=original_side, audio_id=audio_id, A=side_rows['A'], B=side_rows['B']))
        assert source_sides == Counter(A=1, B=1)
        assert usage['original'] == usage['swapped']
        assert set(usage['original'].values()) == {1}
        marginal_rows.append(dict(source_id=source_id, original_component_counts=dict(usage['original']),
                                  swapped_component_counts=dict(usage['swapped']), counts_equal=True,
                                  expression_constant_within_each_trial=True, both_gestures_used_per_trial=True))
        q = prior['per_source'][s]
        b_rows = [r for r in boundary['rows'] if r['source_index'] == s and r['joint'] in ('LeftHand', 'RightHand')]
        sources.append(dict(source_id=source_id, source_index=s, clip=clip['clip'], speaker=clip['speaker'],
            audio_id=audio_id, audio_binding=wb, audio_header=audio_header,
            quality_notes=dict(amplitude_GT_ratio=q['amplitude_GT_ratio'],
                hand_step_GT_ratios={j:q['joints'][j]['step_GT_ratio'] for j in ('LeftHand', 'RightHand')},
                hand_acceleration_GT_ratios={j:q['joints'][j]['acceleration_GT_ratio'] for j in ('LeftHand', 'RightHand')},
                hand_interior_acceleration_GT_ratios={r['joint']:r['interior_acceleration_GT_ratio'] for r in b_rows},
                clearly_low_amplitude_example=clip['clip'] in ('2_scott_0_101_101', '3_solomon_0_57_57'),
                retained=True, quality_accepted=False)))

    assert len(public_trials) == 12 and len(composition_rows) == 24
    assert len({r['composition_id'] for r in composition_rows}) == 24
    assert original_side_counts == Counter(A=6, B=6)
    for speaker in set(c['speaker'] for c in card['clips']):
        assert speaker_side_counts[speaker, 'A'] == speaker_side_counts[speaker, 'B']
    for b in inputs:
        check(b)
    assert not any(k in sys.modules for k in ('torch', 'bpy', 'models', 'trainers'))
    budget()
    with (OUT / 'component_and_composition_arrays_v1.npz').open('xb') as f:
        np.savez(f, **payload)
    save('private_components_and_answers_v1.json', dict(sources=sources, components=component_rows,
        compositions=composition_rows, trials=private_trials, contrasts=contrasts,
        joint_order=card['identity']['joint_names'], facial_channel_order=card['identity']['facial_names'],
        source_BVH_channels=card['identity']['bvh_channels'], encoder_state_SHA256=model_hashes[0]))
    save('public_trial_metadata_v1.json', dict(status='UNRENDERED_LOCAL_DESIGN_NOT_FOR_PARTICIPANTS',
        question='在同一段语音下，哪一侧的面部表情与头部、手势配合得更协调？',
        instruction='请比较各部分的相互配合，不猜生成方式，也不要只按动作幅度大小或某一侧单独的流畅程度选择。没有明显差异可选“差不多”；看不清、听不清或不理解任务可选“无法判断”。',
        choices=['A', 'B', 'tie', 'cannot_judge'], trials=public_trials))
    save('protocol_v1.json', dict(status='INDEPENDENT_E9_PAIRING_DESIGN_CPU_CHECKED_NOT_HUMAN_READY',
        input_bindings=inputs, plan_binding=bind(NS + '/plan_v1.json'),
        payload_binding=bind(NS + '/component_and_composition_arrays_v1.npz'),
        private_binding=bind(NS + '/private_components_and_answers_v1.json'),
        public_metadata_binding=bind(NS + '/public_trial_metadata_v1.json'),
        purpose='C-010 pairing/readability feasibility using existing E9, not a new-method or training-effect evaluation.',
        aggregation=dict(unit='six clips nested in four speakers',
            within_trial='Original choice +1; swapped -1; tie 0; cannot_judge missing with reason retained.',
            within_source='Mean of both anchor scores only if both judgments interpretable; retain missingness and separate tie/cannot rates.',
            across_sources='Describe six source means equally; show all six and speaker grouping. No pseudo-replication by seeds/windows/raters.',
            inference='No confirmatory test, power claim or acceptance threshold fixed. No recruitment/sample-size/schedule authorized by this artifact.'),
        crossover='Seed-specific gesture main preference cancels algebraically across two opposite anchors when stable; this does not guarantee observer behavior or eliminate visibility/interaction confounds.',
        retained_limitations=[
            'All six clips retained, including Scott101/Solomon57 low-amplitude examples and residual acceleration excess in all six.',
            'Identical marginal parameter arrays across original/swapped conditions do not guarantee identical marginal pixels: head pose, occlusion and clamping can change visible expression.',
            'Gesture block includes head, torso, arms, hands and fingers. This is not an isolated hand-only intervention.',
            'Source frame100-159 fixed before pairing. No shift or best-looking source selection.',
            'Audio headers and full source hashes checked; six synchronized PCM crops and paired videos are not exported or decoded here.',
            'Opaque IDs separate local presentation metadata from answers; repository files are not secure blinding or a public service.',
            'Old 48-trial three-recipe plan, ratings target and schedule remain unchanged and are not reused.',
            'Readability, naturalness and coordination benefit remain unassessed. E580/E583 PILOT_NOT_PROMISING unchanged.'],
        pending=['CPU renderer mapping/clamp sensitivity for all24 compositions and source audio crop consistency.',
                 'Then a single fixed first-source/first-anchor original-versus-swapped diagnostic preview, followed by visual/decoded-audio QA; no batch rendering now.',
                 'Independent participant protocol and material readiness decision before any recruitment or scoring.'],
        human_study_ready=False, quality_accepted=False, ratings=0, new_model_calls=0, new_updates=0,
        render_calls=0, weights_loaded=0, sealed_holdout_outputs_read=False, manuscript_edited=False))
    save('construction_verification_v1.json', dict(status='PASS_REAL_EXISTING_ARRAY_CONSTRUCTION',
        marginal_checks=marginal_rows, original_side_counts=dict(original_side_counts),
        speaker_side_counts={f'{sp}_{side}':count for (sp, side), count in speaker_side_counts.items()},
        source_count=6, trial_count=12, composition_count=24, distinct_component_seed_pairs=12,
        actual_archive_shape_and_full_own_history_checked=True, input_hashes_rechecked=True,
        payload_roundtrip_pending=True, numerical_contrasts=contrasts,
        elapsed_seconds=time.monotonic() - START, RSS_bytes=psutil.Process().memory_info().rss))
    print(json.dumps(dict(status='CPU_DESIGN_AND_REAL_ARRAYS_CREATED', trials=12, compositions=24,
        source_count=6, original_side_counts=dict(original_side_counts), seconds=time.monotonic() - START)))


if __name__ == '__main__':
    main()
