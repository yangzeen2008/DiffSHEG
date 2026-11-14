"""Compare all published full-history costs and bound two-policy randomized regret."""
from collections import Counter
from math import isfinite
from time import monotonic

from assets import c010_e9_full_history_next_target_cost as prior
from utils import c010_arm_screen_gate as gate

pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT, BIND = prior.ROOT, prior.CURRENT, prior.BIND
SOURCE = ROOT / 'logs/c010_fm_e9_full_history_next_d3_common_target_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '9ae21ab6b0970818682ec1d3cc51867ef0d27e0fb57e6375186b25f8f2d27dea'
OUT = ROOT / 'logs/c010_fm_e9_full_history_paired_tradeoff_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_PAIRED_COST_TRADEOFF_SCREEN'
LIMIT = 10
LEFT_SEAM = 'native173/component_mse/gesture_jerk/seam/left_arm'
RIGHT_SEAM = 'native173/component_mse/gesture_jerk/seam/right_arm'
KEYS = (
    LEFT_SEAM, RIGHT_SEAM,
    'native173/component_mse/gesture_pose/full/left_arm',
    'native173/component_mse/gesture_pose/full/right_arm',
    'segment_errors/gesture_jerk/later_30:60/left_arm',
    'world_hand_errors/pairwise_RMS_absolute_GT_error_cm/40:50/LeftHand',
    'world_hand_errors/pairwise_RMS_absolute_GT_error_cm/40:50/RightHand',
    'world_hand_errors/pairwise_RMS_absolute_GT_error_cm/0:60/LeftHand',
    'world_hand_errors/pairwise_RMS_absolute_GT_error_cm/0:60/RightHand',
)


def sign(value):
    return 'higher' if value > 0 else ('lower' if value < 0 else 'equal')


def analyze(published):
    case_ids = ('03000', '04000')
    families = dict(native173=gate.native_fields(), segment_errors=gate.segment_fields(), world_hand_errors=gate.world_fields())
    expected = {f'{family}/{key}' for family, names in families.items() for key in names}
    record = {case: published['results'][case]['costs']['history_propagation'] for case in case_ids}
    pair.require(len(expected) == 289 and all(set(rows) == expected for rows in record.values()), 'Exact published cost support')
    pair.require(all(isfinite(x) for rows in record.values() for x in rows.values()), 'Finite original costs')
    by_key = {key: {case: record[case][key] for case in case_ids} for key in sorted(expected)}
    classes = {key: '/'.join(sign(row[case]) for case in case_ids) for key, row in by_key.items()}
    counts = Counter(classes.values())
    counts_by_family = {family: dict(Counter(classes[f'{family}/{key}'] for key in names)) for family, names in families.items()}
    expression = [key for key in by_key if 'face' in key or 'mouth' in key]
    pair.require(bool(expression) and all(classes[key] == 'equal/equal' for key in expression), 'Exact published expression parity')
    pair.require(all(row[LEFT_SEAM] > 0 > row[RIGHT_SEAM] for row in record.values()), 'Conflicting joint seam costs')

    # E[C] = C_baseline + p * (C_own - C_baseline). Normalize regret by the
    # distance between the two endpoints for each nonconstant cost.
    mixture = {}
    for case in case_ids:
        left, right = record[case][LEFT_SEAM], record[case][RIGHT_SEAM]
        mixture[case] = dict(left_regret_at_half=left/2, right_regret_at_half=-right/2,
            left_no_regression_requires_p=0, right_no_regression_requires_p=1,
            min_max_endpoint_normalized_regret=0.5, minimax_p=0.5)
    return dict(fields=by_key, direction_by_field=classes, counts=dict(counts), counts_by_family=counts_by_family,
                key_costs={key: by_key[key] for key in KEYS}, expression_equal_fields=len(expression),
                mixture=mixture, published_cost_count=578, mixture_simultaneous_no_regression=False)


def main():
    started = monotonic()
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(prior.SCORES) == prior.SCORE_SHA, 'Frozen states')
    state, scored = joint.read(SOURCE), joint.read(prior.SCORES)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256'] and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=BIND(SOURCE), scores=BIND(prior.SCORES), contract=state['contract'],
        implementation=BIND(ROOT/'assets/c010_e9_full_history_paired_tradeoff.py'),
        hypothesis='A mixture of the two observed policies can retain both preferred endpoint seam costs in expectation in each case.',
        controls='Original fixed-prefix, same-target and same-draw paired costs. Mixture chooses one whole existing policy for a clip.',
        limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, support, finite costs or time failure. Preserve STOP.'))
    try:
        for key in (*prior.prior.admission.INHERITED,'feedback_attention_first_stop','centroid_preflight_stop','centroid_serialization_stop'):
            pair.read_bound(state[key])
        result = analyze(med.bound_json(scored['result']))
        elapsed = monotonic()-started
        pair.require(elapsed <= LIMIT, 'Bounded JSON analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_PAIRED_COST_TRADEOFF_SCREEN', **result,
            hypothesis_supported=result['mixture_simultaneous_no_regression'], seconds=round(elapsed,3),
            quality_rows=0, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(monotonic()-started,3), retry=False))
        raise


if __name__ == '__main__':
    main()
