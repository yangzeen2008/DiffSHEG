"""Audit which published C-010 costs constrain the missing history cell."""
from math import isfinite
from time import monotonic

from assets import c010_e9_full_history_paired_tradeoff as prior
from utils import c010_arm_screen_gate as gate

pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT, BIND = prior.ROOT, prior.CURRENT, prior.BIND
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'dc350c112db1b01a8c7f68d70d8580d22ce924aa079b52249e45cbf230fb8592'
OUT = ROOT / 'logs/c010_fm_e9_history_partition_published_support_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_HISTORY_PARTITION_PUBLISHED_SUPPORT_AUDIT'
LIMIT = 10


def analyze(scored, published, physical, history, complement):
    row = scored['results']['04000']
    oracle = row['oracle_packet']
    delta = row['costs']['history_propagation']
    b = {f'{family}/{key}': value for family in ('native173', 'segment_errors', 'world_hand_errors')
         for key, value in oracle[family].items()}
    pair.require(len(b) == 289 and set(b) == set(delta), 'Original matched cost set')
    pair.require(all(isfinite(b[key]) and isfinite(delta[key]) and min(b[key], b[key]+delta[key]) >= 0 for key in b),
                 'Nonnegative source and reconstructed own-history costs')
    pair.require(history['complete_new_captures'] == 1 and history['complete_windows'] == 5 and
                 history['quality_rows'] == complement['score_rows'] == 0 and not complement['active_run'] and
                 not complement['resource_admission']['owner_started'] and
                 complement['carried_right'] == history['right_history_capture'], 'Open right arm only and closed full screen')
    pair.require(physical['face_exact'] and physical['full_quality_pending'], 'Observed target-free right-arm evidence')
    pair.require(published['published_cost_count'] == 578 and all(row['04000'] == delta[key] for key,row in published['fields'].items()),
                 'Original signed deltas match v931')
    cold = set(gate.BLOCKS[:3])
    fixed = {key for key in b if '/first_0:30/' in key or any(f'/{span}/' in key for span in cold)}
    pair.require(len(fixed) == 68 and all(delta[key] == 0 for key in fixed), 'First 30 frame support and parity')
    field_rows = {}
    for key in sorted(b):
        common = key in fixed
        field_rows[key] = dict(baseline_history=b[key], own_history=b[key]+delta[key],
            right_history_target_cost=b[key] if common else None,
            complement_target_cost=b[key] if common else None,
            support='fixed_first_30' if common else 'complement_unobserved')
    pair.require(sum(row['complement_target_cost'] is None for row in field_rows.values()) == 221, 'Missing complement fields')
    keys = (prior.LEFT_SEAM, prior.RIGHT_SEAM)
    thresholds = {key:min(b[key],b[key]+delta[key]) for key in keys}
    pair.require(all(value > 0 for value in thresholds.values()), 'Positive preferred endpoint costs')
    compatible_costs = dict(both_retained={key: value*.5 for key,value in thresholds.items()},
                            neither_retained={key: value*1.5 for key,value in thresholds.items()})
    pair.require(all(compatible_costs['both_retained'][key] < value <
                     compatible_costs['neither_retained'][key] for key,value in thresholds.items()),
                 'Both decisions allowed by metricwise constraints')
    return dict(fields=field_rows, fixed_support_fields=len(fixed), complement_unobserved_fields=len(b)-len(fixed),
        right_history_new_target_rows=0, complement_target_rows=0, complement_conditionals_identified=False,
        preferred_seam_endpoint_costs=thresholds, metricwise_witnesses=compatible_costs,
        can_exclude_preserving_both_seam_costs=False,
        right_history_target_free_readback=dict(raw_support=physical['raw_support'],
            left_arm_local_difference=physical['group_distances']['left_arm'],
            wrist_position_differences_cm=physical['wrist_position_distances_cm']),
        scope='Fixed first-30 support and nonnegative scalar cost relaxation only. No common-trajectory feasibility claim.')


def main():
    started = monotonic()
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(prior.prior.SCORES) == prior.prior.SCORE_SHA,
                 'Frozen source states')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256'] and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    history_path = ROOT/'logs/c010_fm_e9_rhand_history_arm_partition_meta_LOCAL_20261112_v1/final_state.json'
    pair.require(pair.file_hash(history_path) == 'c5dc37eefc39b971fa7615a7ecded1c1dcfd9a91c5f228187b88d9462fcd7e90',
                 'Original right-history STOP state')
    history = joint.read(history_path)
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=BIND(SOURCE), scores=BIND(prior.prior.SCORES), contract=state['contract'],
        implementation=BIND(ROOT/'assets/c010_e9_history_partition_published_support.py'), history=BIND(history_path),
        hypothesis='The three open histories exclude a complement that retains both preferred measured seam costs under published scalar constraints.',
        controls='Matched 04000 history contrast, common saved first 30, exact field schema and no label or motion payload reads.',
        limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, shared support or arithmetic failure. Preserve STOP.'))
    try:
        for key in (*prior.prior.prior.admission.INHERITED,'feedback_attention_first_stop','centroid_preflight_stop','centroid_serialization_stop'):
            pair.read_bound(state[key])
        pair.read_bound(history['stop'])
        scored = joint.read(prior.prior.SCORES)
        result = analyze(med.bound_json(scored['result']), med.bound_json(state['result']),
            med.bound_json(history['partial_target_free']), history, med.bound_json(state['deferred_complement']))
        elapsed = monotonic()-started
        pair.require(elapsed <= LIMIT, 'Bounded JSON analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_HISTORY_PARTITION_PUBLISHED_SUPPORT_AUDIT', **result,
            hypothesis_supported=False, seconds=round(elapsed,3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(monotonic()-started,3), retry=False))
        raise


if __name__ == '__main__':
    main()
