# -*- coding: utf-8 -*-
"""Independent roundtrip of pairing payload against original E169/E172 archives."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import time

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/c010_E9_pairing_readability_20261021'
OUT = ROOT / NS


def read(path):
    return json.loads((ROOT / path).read_text('utf8'))


def binding(path):
    p = ROOT / path
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return dict(path=path, bytes=p.stat().st_size, sha256=h.hexdigest())


def descriptor(a):
    return dict(shape=list(a.shape), dtype=a.dtype.str,
                sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())


def main():
    start = time.monotonic()
    protocol = read(NS + '/protocol_v1.json')
    for b in protocol['input_bindings'] + [protocol[k] for k in
            ('plan_binding', 'payload_binding', 'private_binding', 'public_metadata_binding')]:
        assert binding(b['path']) == b
    private = read(protocol['private_binding']['path'])
    public = read(protocol['public_metadata_binding']['path'])
    assert [s['clip'] for s in private['sources']] == [
        '1_wayne_0_22_22', '2_scott_0_101_101', '3_solomon_0_57_57',
        '4_lawrence_0_6_6', '2_scott_0_26_26', '4_lawrence_0_108_108']
    assert len(private['sources']) == 6 and len(private['components']) == 12
    assert len(private['trials']) == len(public['trials']) == 12
    assert len(private['compositions']) == 24
    archives = {}
    banks = {}
    expected_keys = set()
    checks = []
    with np.load(ROOT / protocol['payload_binding']['path'], allow_pickle=False) as payload:
        for component in private['components']:
            ab = component['archive_binding']
            nb = component['normalization_binding']
            if ab['path'] not in archives:
                assert binding(ab['path']) == ab and binding(nb['path']) == nb
                with np.load(ROOT / ab['path'], allow_pickle=False) as original:
                    archives[ab['path']] = original['step_50'].copy()
                with np.load(ROOT / nb['path'], allow_pickle=False) as original:
                    banks[nb['path']] = {k:original[k].copy() for k in
                                        ('aa_mean', 'aa_std', 'face_mean', 'face_std')}
            original = archives[ab['path']][component['seed_axis'], component['batch_axis']]
            # Independently index the physical committed frames without using the preparer's helper.
            frame_map = [(0, i) for i in range(30)] + [
                (window, i) for window in range(1, 4) for i in range(20, 30)]
            reference = np.stack([original[w, f] for w, f in frame_map])
            e = component['expression_id']
            g = component['gesture_id']
            assert np.array_equal(payload[e], reference[:, 141:])
            assert np.array_equal(payload[g], reference[:, :141])
            bank = banks[nb['path']]
            raw_face = reference[:, 141:].astype(np.float64) * bank['face_std'].astype(np.float64) + bank['face_mean'].astype(np.float64)
            raw_pose = (reference[:, :141].astype(np.float64) * bank['aa_std'].astype(np.float64) + bank['aa_mean'].astype(np.float64)).reshape(60, 47, 3)
            assert np.array_equal(payload[e + '_raw'], raw_face)
            assert np.array_equal(payload[g + '_raw'], raw_pose)
            for key, desc_key in [(e, 'expression'), (g, 'gesture'),
                                  (e + '_raw', 'raw_expression'), (g + '_raw', 'raw_gesture')]:
                assert np.isfinite(payload[key]).all()
                assert descriptor(payload[key]) == component[desc_key]
                expected_keys.add(key)
            checks.append(dict(source_id=component['source_id'], seed=component['seed'],
                               normalized_bitwise_equal=True, raw_render_input_bitwise_equal=True))
        compositions = {c['composition_id']:c for c in private['compositions']}
        assert len(compositions) == 24
        for c in compositions.values():
            full = payload[c['composition_id']]
            assert full.shape == (60, 192) and full.dtype == np.float32
            assert np.array_equal(full[:, :141], payload[c['gesture_id']])
            assert np.array_equal(full[:, 141:], payload[c['expression_id']])
            assert descriptor(full) == c['normalized_composition']
            expected_keys.add(c['composition_id'])
        assert set(payload.files) == expected_keys and len(expected_keys) == 72
        side_counts = Counter()
        anchor_side = Counter()
        source_checks = []
        for source in private['sources']:
            trials = [t for t in private['trials'] if t['source_id'] == source['source_id']]
            assert len(trials) == 2 and {t['anchor_seed'] for t in trials} == {144123, 244123}
            counts = {'original': Counter(), 'swapped': Counter()}
            combinations = set()
            for t in trials:
                a, b = compositions[t['A']], compositions[t['B']]
                assert a['source_id'] == b['source_id'] == t['source_id']
                assert a['audio_id'] == b['audio_id'] == t['audio_id'] == source['audio_id']
                assert a['expression_id'] == b['expression_id']
                assert a['gesture_id'] != b['gesture_id']
                assert a['expression_seed'] == b['expression_seed'] == t['anchor_seed']
                assert a['gesture_seed'] != b['gesture_seed']
                for c in (a, b):
                    expected_condition = 'original' if c['expression_seed'] == c['gesture_seed'] else 'swapped'
                    assert c['condition'] == expected_condition
                    assert (c['side'] == t['original_side']) == (expected_condition == 'original')
                    counts[expected_condition].update([c['expression_id'], c['gesture_id']])
                    combinations.add((c['expression_seed'], c['gesture_seed']))
                pub = next(p for p in public['trials'] if p['trial_id'] == t['trial_id'])
                assert set(pub) == {'trial_id', 'source_group_id', 'A', 'B', 'audio_id', 'frames', 'fps', 'duration_seconds'}
                assert pub['source_group_id'] == t['source_id'] and pub['audio_id'] == t['audio_id']
                assert pub['A'] == dict(stimulus_id=t['A'], media_status='NOT_RENDERED')
                assert pub['B'] == dict(stimulus_id=t['B'], media_status='NOT_RENDERED')
                assert (pub['frames'], pub['fps'], pub['duration_seconds']) == (60, 15, 4)
                side_counts[t['original_side']] += 1
                anchor_side[t['anchor_seed'], t['original_side']] += 1
            assert combinations == {(144123, 144123), (144123, 244123),
                                    (244123, 144123), (244123, 244123)}
            assert {t['original_side'] for t in trials} == {'A', 'B'}
            assert counts['original'] == counts['swapped'] and set(counts['original'].values()) == {1}
            assert source['quality_notes']['retained'] and not source['quality_notes']['quality_accepted']
            source_checks.append(dict(source_id=source['source_id'], four_seed_combinations_once=True,
                                      equal_component_marginals=True, same_audio_time=True,
                                      both_original_sides_once=True, quality_notes_retained=True))
        assert side_counts == Counter(A=6, B=6)
        assert set(anchor_side.values()) == {3} and len(anchor_side) == 4
    assert not protocol['human_study_ready'] and not protocol['quality_accepted']
    assert not any(k in sys.modules for k in ('torch', 'bpy', 'models', 'trainers'))
    for b in protocol['input_bindings']:
        assert binding(b['path']) == b
    result = dict(status='PASS_INDEPENDENT_ARCHIVE_TO_PAYLOAD_ROUNDTRIP',
        protocol_binding=binding(NS + '/protocol_v1.json'),
        verifier_binding=binding('assets/verify_c010_E9_pairing_readability_v1.py'),
        component_checks=checks, source_checks=source_checks, payload_arrays=72,
        trials=12, compositions=24, all_inputs_unchanged=True,
        public_trial_field_allowlist_checked=True, original_side_counts=dict(side_counts),
        original_sides_per_anchor={f'{seed}_{side}':n for (seed, side), n in anchor_side.items()},
        elapsed_seconds=time.monotonic() - start, RSS_bytes=psutil.Process().memory_info().rss,
        new_model_calls=0, new_updates=0, render_calls=0, ratings=0, weights_loaded=0)
    with (OUT / 'independent_roundtrip_verification_v1.json').open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k:result[k] for k in ('status', 'payload_arrays', 'trials', 'compositions', 'elapsed_seconds')}))


if __name__ == '__main__':
    main()
