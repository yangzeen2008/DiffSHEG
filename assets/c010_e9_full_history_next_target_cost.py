"""Align published v839 target costs with the v923 full-history contrast."""
from collections import Counter
from math import isclose, isfinite
from time import monotonic

from assets import c010_e9_full_history_next_wrist_transfer as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'f716f3a1d508c52821123936bb64ee71f71ac4e8bb2b706547807658d0da802f'
SCORES = ROOT / 'logs/c010_fm_e9_rhand_history_mediation_LOCAL_20261112_v1/final_state.json'
SCORE_SHA = '8c5defc16df7f7c6b2c271459cdefd427cf656c17de0b2496edcd126743c14b2'
OUT = ROOT / 'logs/c010_fm_e9_full_history_next_target_cost_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_NEXT_TARGET_COST_RECONCILIATION'
LIMIT = 10
BIND = prior.admission.digest


def summarize(geometry, scores):
    result = {}
    for case in ('03000', '04000'):
        record = scores['results'][case]
        values = record['costs']['history_propagation']
        packet = record['oracle_packet']
        families = ('native173', 'segment_errors', 'world_hand_errors')
        keys = {f'{family}/{key}' for family in families for key in packet[family]}
        pair.require(set(values) == keys and len(keys) == 289 and all(isfinite(x) for x in values.values()), 'Full original cost set')

        def counts(fields):
            return dict(Counter('increase' if x > 0 else 'decrease' if x < 0 else 'equal' for x in fields.values()))

        full_counts = counts(values)
        pair.require(full_counts == record['counts']['history_propagation'], 'Original signed counts')
        blocks = {}
        for start in (30, 40):
            span = f'{start}:{start+10}'
            block = {key: value for key, value in values.items() if f'/{span}/' in key}
            pair.require(len(block) == 12, 'Exact block field support')
            wrists = {}
            for side, hand in (('left', 'LeftHand'), ('right', 'RightHand')):
                name = f'pairwise_RMS_absolute_GT_error_cm/{span}/{hand}'
                cost_before = packet['world_hand_errors'][name]
                cost_delta = block['world_hand_errors/'+name]
                cost_after = cost_before+cost_delta
                wrist = geometry['rows'][case][str(start)]['nodes'][side+'_wrist']
                amplitude_delta = wrist['amplitude_delta']
                pair.require(isclose(abs(cost_delta), abs(amplitude_delta), rel_tol=0, abs_tol=2e-8) and
                             min(cost_before, cost_after) > abs(amplitude_delta), 'Common target and definite residual side')
                wrists[side] = dict(predicted_amplitude_before_cm=wrist['amplitude_before'], predicted_amplitude_after_cm=wrist['amplitude_after'],
                    absolute_error_before_cm=cost_before, absolute_error_after_cm=cost_after, absolute_error_change_cm=cost_delta,
                    residual_side='over' if cost_delta*amplitude_delta > 0 else 'under',
                    raw_d3_energy_change=wrist['native_d3_delta'], matched_d3_energy_change=wrist['matched_d3_delta'])
            blocks[str(start)] = dict(fields=block, counts=counts(block), wrists=wrists)
        result[case] = dict(blocks=blocks, costs=values, counts=full_counts,
                            counts_by_family={family:counts({k:v for k,v in values.items() if k.startswith(family+'/')})
                                              for family in families},
                            published_left_angular_d3_bands=record['left_and_other_gesture_d3']['left_arm']['history_propagation'],
                            next_interior_target_d3='UNKNOWN_NOT_ISOLATED')
    left = [r['blocks']['40']['wrists']['left'] for r in result.values()]
    pair.require(all(x['raw_d3_energy_change'] < 0 for x in left), 'v923 same-sign D3 contrast')
    return dict(cases=result, target_amplitude_error_same_direction=left[0]['absolute_error_change_cm']*left[1]['absolute_error_change_cm'] > 0)


def main():
    started = monotonic()
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(SCORES) == SCORE_SHA, 'Frozen source states')
    state, scored = joint.read(SOURCE), joint.read(SCORES)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256'] and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=BIND(SOURCE), scores=BIND(SCORES), contract=state['contract'],
        implementation=BIND(ROOT/'assets/c010_e9_full_history_next_target_cost.py'),
        hypothesis='Both lower native wrist D3 values accompany same-direction next-window target wrist RMS error changes.',
        controls='Existing v839 history propagation and v923 exact geometry contrast, fixed case, half-open 40:50 block.',
        limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, field support, residual-side or time failure. Preserve STOP.'))
    try:
        for key in (*prior.admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        result = summarize(med.bound_json(state['result']), med.bound_json(scored['result']))
        elapsed = monotonic()-started
        pair.require(elapsed <= LIMIT, 'Bounded JSON analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_NEXT_TARGET_COST_RECONCILIATION',
            **result, existing_cost_deltas=578, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
