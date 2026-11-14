"""Enumerate the original C-010 field supports at the v905 observation limit."""
from collections import Counter
import os
import time

from assets import c010_e9_larm_commit_feedback_admission as admission


pair, med, joint = admission.pair, admission.med, admission.joint
ROOT, CURRENT = admission.ROOT, admission.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_feedback_d3_support_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '9e0619ff5fa596b0c18388f4a045db2d946c03a552d3b86f5a050144ef128295'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_partial_metric_support_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_PARTIAL_METRIC_SUPPORT_AUDIT'
LIMIT = 30


def analyze(gate, support, boundary):
    components = gate.GESTURE_COMPONENTS + gate.FACE_COMPONENTS
    orders = {name: i % 4 for i, name in enumerate(components)}
    world_orders = {'position_RMS_error_cm': 0, 'speed_RMS_absolute_GT_error_m_s': 1,
                    'acceleration_RMS_absolute_GT_error_m_s2': 2, 'jerk_RMS_absolute_GT_error_m_s3': 3}
    regions = {}
    for order in range(4):
        original = support('cold_start', order)
        regions[order] = {name: original['endpoints'][mask].tolist() for name, mask in original['masks'].items()}

    def endpoints(order, region):
        return regions[order][region], 'endpoints'

    def span(value, kind='frames'):
        start, stop = map(int, value.split(':'))
        return list(range(start, stop)), kind

    def row(source, kind):
        observed = [frame for frame in source if frame < boundary]
        new_support = [frame for frame in observed if frame >= 40]
        def count(frames):
            n = len(frames)
            if kind == 'ordered_pairs':
                return n*n
            if kind == 'unordered_pairs':
                return n*(n-1)//2
            return n

        return dict(classification='exact' if observed == source else ('truncated' if observed else 'missing'),
                    support_kind=kind, original_frames=source, observed_frames=observed, new_frames=new_support,
                    original_temporal_count=count(source), observed_temporal_count=count(observed))

    result = {}
    for family, names in (('native173', gate.native_fields()), ('segment_errors', gate.segment_fields()),
                          ('world_hand_errors', gate.world_fields()), ('self_motion', gate.self_fields())):
        rows = {}
        for name in sorted(names):
            key = name.split('/')
            head = key[0]
            if family == 'segment_errors':
                source, kind = endpoints(orders[head], 'full')
                source = [frame for frame in source if (frame < 30) == (key[1] == 'first_0:30')]
            elif family == 'self_motion':
                source, kind = endpoints(('velocity', 'acceleration', 'jerk').index(head.split('_')[1])+1, key[1])
            elif family == 'world_hand_errors':
                source, kind = endpoints(world_orders[head], key[1]) if head in world_orders else span(key[1], 'unordered_pairs')
            elif head == 'component_mse':
                source, kind = endpoints(orders[key[1]], key[2])
            elif head == 'max_adjacent_angle_radians':
                source, kind = endpoints(1, key[1])
            elif head == 'face_range_absolute_error':
                source, kind = span('0:60')
            else:
                pair.require(head == 'amplitude_absolute_error', 'Unexpected native field')
                kind = 'ordered_pairs' if key[3] == 'gesture_pairwise_rms_radians' else 'frames'
                source, kind = span(key[2], kind)
            rows[name] = row(source, kind)
        result[family] = rows

    counts = {family: dict(Counter(item['classification'] for item in rows.values())) for family, rows in result.items()}
    exact_new = [name for rows in result.values() for name, item in rows.items()
                 if item['classification'] == 'exact' and item['new_frames']]
    pair.require(counts == {'native173': {'exact': 40, 'truncated': 125, 'missing': 8},
                            'segment_errors': {'exact': 32, 'truncated': 32},
                            'world_hand_errors': {'exact': 20, 'truncated': 28, 'missing': 4},
                            'self_motion': {'truncated': 72}} and len(exact_new) == 12 and
                 all('40:50' in name for name in exact_new), 'Frozen 289+72 support hypothesis')
    pair.require(regions[3]['seam'] == [30, 31, 32, 40, 41, 42, 50, 51, 52] and
                 result['native173']['amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/all']['observed_temporal_count'] == 2500 and
                 result['world_hand_errors']['pairwise_RMS_absolute_GT_error_cm/0:60/LeftHand']['observed_temporal_count'] == 1225,
                 'D3 and pair-count parity')
    return dict(fields=result, counts=counts, exact_new=sorted(exact_new), available_global=[0, boundary],
                observed_new_commit=[40, boundary], original_global=[0, 60])


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v910')
    state = joint.read(SOURCE)
    contract = med.bound_json(state['contract'])
    plan = med.bound_json(contract['result'])
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(plan['design']['decision_commit_global'] == [40, 50] and plan['scoring']['artificial_seam_50_excluded'] and
                 not plan['lifecycle']['execution_budget_active'], 'Frozen 50-frame boundary')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_larm_feedback_partial_metric_support.py'),
        scorer=admission.digest(ROOT/'utils/c010_arm_screen_metrics.py'), gate=admission.digest(ROOT/'utils/c010_arm_screen_gate.py'),
        hypothesis='92 of 289 costs retain exact support (12 touch the changed commit); 185 are truncated, 12 are missing. All 72 diagnostics truncate.',
        controls='Actual cold60 supports and original schema versus 50 observed frames, with no synthetic tail.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        deps = metric._dependencies()
        result = analyze(metric.gate, deps['support'], 50)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_PARTIAL_METRIC_SUPPORT_AUDIT', **result,
            seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
