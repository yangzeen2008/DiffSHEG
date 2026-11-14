"""Locate the temporal support of the centroid effect from v899."""
import json
import math
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_exit_vector_distance as vec


ROOT, CURRENT = vec.ROOT, vec.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_transfer_tangent_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'f5aa266cf93cb6bb05f9c98135791ed130c9a5971bef5261befa4898b5f54bbf'
OUT = ROOT / 'logs/c010_fm_e9_larm_centroid_support_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_TRANSFER_CENTROID_TEMPORAL_SUPPORT'
LIMIT = 30


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def analyze(source):
    original, exchanged = (source['rows'][case] for case in ('04000', '03000'))
    rows = []
    for k in range(3):
        tangent = original['wrist_tangent_cm'][k]
        projections = {}
        for case, data in (('04000', original), ('03000', exchanged)):
            positions = data['left_wrist_positions_cm']
            components = []
            for j in range(10):
                displacement = [a-b for a, b in zip(positions[k], positions[j])]
                components.append(vec.dot(displacement, tangent)/9)
            assert close(math.fsum(components), vec.dot(data['centroid_gap_cm'][k], tangent))
            projections[case] = dict(per_frame=components, early=math.fsum(components[:3]), late=math.fsum(components[3:]))
        native, other = (projections[case] for case in ('04000', '03000'))
        cells = {name: early+late for name, early, late in (
            ('native', native['early'], native['late']),
            ('early_only', other['early'], native['late']),
            ('late_only', native['early'], other['late']),
            ('both', other['early'], other['late']),
        )}
        anchor = source['by_frame'][k]['cells']
        assert close(cells['native'], anchor['04000_04000']['dot_cm2'])
        assert close(cells['both'], anchor['03000_04000']['dot_cm2'])
        assert close(cells['both']-cells['native'], (cells['early_only']-cells['native'])+(cells['late_only']-cells['native']))
        rows.append(dict(frame=k+30, projections_cm2=projections, cells_cm2=cells,
                         derivatives_cm={key: val/(5*original['rms_cm']) for key, val in cells.items()}))
    first = rows[0]['cells_cm2']
    checks = dict(late_exchange_reverses=first['late_only'] < 0, early_exchange_retains_sign=first['early_only'] > 0)
    return dict(rows=rows, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    raw = SOURCE.read_bytes()
    assert vec.sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert vec.sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=vec.sha(Path(__file__).read_bytes()), cases=['03000/1234', '04000/1234'],
        anchor_frames=[30, 31, 32], early=[30, 31, 32], late=list(range(33, 40)), controls='04000 tangent and positive RMS denominator fixed',
        hypothesis='At frame 30 the late-only centroid replacement reverses the derivative, while early-only preserves its positive sign.',
        costs=['Per-frame signed products and additive group exchanges', 'v894 and v897 physical costs carried without new motion'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, additive closure or time failure. Preserve STOP.'))
    try:
        for key in vec.INHERITED:
            vec.bound(state[key])
        result = analyze(json.loads(vec.bound(state['result'])))
        elapsed = time.monotonic()-started
        assert elapsed <= LIMIT
        save('result.json', dict(status='COMPLETE_LARM_TRANSFER_CENTROID_TEMPORAL_SUPPORT', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
