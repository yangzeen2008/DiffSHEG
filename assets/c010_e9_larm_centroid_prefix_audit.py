"""Test prefix sign stability using the two saved wrist trajectories."""
import json
import math
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_exit_vector_distance as vec


ROOT, CURRENT = vec.ROOT, vec.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_centroid_support_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '7cf56b4efbbd077b3aa151ee2d7f78df0030467cc160562bef9570e7aa1f032b'
OUT = ROOT / 'logs/c010_fm_e9_larm_centroid_prefix_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_TRANSFER_CENTROID_PREFIX_SIGN_AUDIT'
LIMIT = 30


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def difference(a, b):
    return tuple(x-y for x, y in zip(a, b))


def analyze(geometry, support):
    results = {}
    for case, data in geometry['rows'].items():
        positions = data['left_wrist_positions_cm']
        assert len(positions) == 10 and len(data['wrist_tangent_cm']) == 3
        rows = []
        for n in range(3, 11):
            pairs = math.comb(n, 2)
            deltas = [difference(positions[i], positions[j]) for j in range(n) for i in range(j)]
            rms = math.sqrt(math.fsum(vec.dot(d, d) for d in deltas)/pairs)
            assert rms > 0
            projections = []
            for k, tangent in enumerate(data['wrist_tangent_cm']):
                terms = [vec.dot(difference(positions[k], p), tangent) for p in positions[:n]]
                projection = math.fsum(terms)
                if case == '04000':
                    stored = support['rows'][k]['projections_cm2'][case]['per_frame']
                    assert math.isclose(projection/9, math.fsum(stored[:n]), rel_tol=1e-10, abs_tol=1e-12)
                projections.append(projection/(pairs*rms))
            assert all(abs(v) > 1e-9 for v in projections)
            rows.append(dict(frames=n, rms_cm=rms, derivatives_cm=projections, signs=[1 if v > 0 else -1 for v in projections]))
        full = rows[-1]
        assert math.isclose(full['rms_cm'], data['rms_cm'], rel_tol=1e-12)
        assert all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
                   for a, b in zip(full['derivatives_cm'], data['gradient_cm']))
        for row in rows:
            row['mismatching_anchor_frames'] = [k+30 for k, (a, b) in enumerate(zip(row['signs'], full['signs'])) if a != b]
        matched = [row['frames'] for row in rows if not row['mismatching_anchor_frames']]
        stable = 1+max((row['frames'] for row in rows if row['mismatching_anchor_frames']), default=2)
        results[case] = dict(prefixes=rows, matching_lengths=matched, stable_from=stable)
    shared = sorted(set.intersection(*(set(row['matching_lengths']) for row in results.values())))
    return dict(rows=results, shared_matching_lengths=shared, stable_shared_from=max(row['stable_from'] for row in results.values()),
                hypothesis_supported=any(n <= 6 for n in shared))


def main():
    started = time.monotonic()
    raw = SOURCE.read_bytes()
    assert vec.sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert vec.sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=vec.sha(Path(__file__).read_bytes()), cases=['03000/1234', '04000/1234'],
        anchor_frames=[30, 31, 32], prefix_lengths=list(range(3, 11)), reference='Same-case ten-frame derivative, same saved tangent',
        hypothesis='At least one shared prefix of length 3–6 reproduces all six full-window derivative signs.',
        costs=['Each prefix RMS, signed derivative, failing anchors and stability length', 'Prior physical costs retained, no new motion'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, sign resolution, full-window parity or time failure. Preserve STOP.'))
    try:
        for key in vec.INHERITED:
            vec.bound(state[key])
        tangent_state = json.loads(vec.bound(state['source_state']))
        result = analyze(json.loads(vec.bound(tangent_state['result'])), json.loads(vec.bound(state['result'])))
        elapsed = time.monotonic()-started
        assert elapsed <= LIMIT
        save('result.json', dict(status='COMPLETE_LARM_TRANSFER_CENTROID_PREFIX_SIGN_AUDIT', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
