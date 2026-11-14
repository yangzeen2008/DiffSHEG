"""Bound next-window D3 target-error changes from published aggregates only."""
from math import isclose
from time import monotonic

from assets import c010_e9_full_history_next_target_cost as prior

pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT, BIND = prior.ROOT, prior.CURRENT, prior.BIND
SOURCE = ROOT / 'logs/c010_fm_e9_full_history_wrist_centroid_alignment_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'ee58a1d3b67e40e948f8b9e0431cf931e42e08a4f2d62558fe9f691c90a489c9'
OUT = ROOT / 'logs/c010_fm_e9_full_history_next_target_d3_bounds_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_NEXT_TARGET_D3_PARTIAL_IDENTIFICATION'
LIMIT = 10


def analyze(published):
    rows = {}
    suffix_interior = [e for e in range(33, 60) if e not in (40, 41, 42, 50, 51, 52)]
    wanted = list(range(43, 50))
    remaining = [e for e in suffix_interior if e not in wanted]
    pair.require(len(suffix_interior) == 21 and len(remaining) == 14, 'Exact D3 stencil support')
    for case in ('03000', '04000'):
        row = published['results'][case]
        packet = row['oracle_packet']
        delta = row['costs']['history_propagation']
        first_key = 'gesture_jerk/first_0:30/left_arm'
        later_key = 'gesture_jerk/later_30:60/left_arm'
        band = 'component_mse/gesture_jerk/interior/left_arm'
        seam = 'component_mse/gesture_jerk/seam/left_arm'
        full = 'component_mse/gesture_jerk/full/left_arm'
        first = packet['segment_errors'][first_key]*27
        pair.require(delta['segment_errors/'+first_key] == 0, 'Common first-segment target error')
        oracle_sum = packet['native173'][band]*48-first
        own_sum = oracle_sum+48*delta['native173/'+band]
        bands = row['left_and_other_gesture_d3']['left_arm']['history_propagation']
        seam_diff = 9*delta['native173/'+seam]-30*bands['first_cross_seam']
        pair.require(isclose(own_sum-oracle_sum+seam_diff, 30*bands['inside_suffix'], abs_tol=1e-7) and
                     isclose(48*delta['native173/'+band]+9*delta['native173/'+seam],57*delta['native173/'+full],abs_tol=1e-7) and
                     isclose(30*sum(bands.values()),30*delta['segment_errors/'+later_key],abs_tol=1e-7),
                     'Published D3 aggregate closure')
        pair.require(min(oracle_sum, own_sum)>0, 'Positive interior budgets')
        witnesses = {}
        for name, q0, q1 in (('decrease', oracle_sum, 0.), ('increase', 0., own_sum)):
            allocation = dict(oracle_wanted_sum=q0, own_wanted_sum=q1,
                              oracle_remaining_sum=oracle_sum-q0, own_remaining_sum=own_sum-q1)
            pair.require(min(allocation.values())>=0 and
                         isclose(q0+allocation['oracle_remaining_sum'],oracle_sum,abs_tol=1e-8) and
                         isclose(q1+allocation['own_remaining_sum'],own_sum,abs_tol=1e-8), 'Feasible relaxed allocation')
            witnesses[name] = dict(**allocation, wanted_mean_difference=(q1-q0)/len(wanted))
        rows[case] = dict(oracle_suffix_interior_sum=oracle_sum, own_suffix_interior_sum=own_sum,
                         next_interior_mean_delta_bounds=[-oracle_sum/len(wanted), own_sum/len(wanted)],
                         suffix_seam_sum_difference=seam_diff, witnesses=witnesses,
                         full_cost_fields=len(delta), target_direction='UNKNOWN')
    return dict(rows=rows, wanted_endpoints=wanted, remaining_endpoints=remaining,
                identification_scope='Published local angular D3 aggregate constraints, relaxed to nonnegative endpoint squared errors.')


def main():
    started = monotonic()
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA and pair.file_hash(prior.SCORES)==prior.SCORE_SHA, 'Frozen states')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256'] and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    scored = joint.read(prior.SCORES)
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=BIND(SOURCE), scores=BIND(prior.SCORES), contract=state['contract'],
        implementation=BIND(ROOT/'assets/c010_e9_full_history_next_target_d3_bounds.py'),
        hypothesis='The published aggregate supports alone determine a sign of the mean local left-arm D3 target-error change at endpoints 43..49.',
        controls='Keep exact published local D3 seam/interior/full and first/later aggregates, and relax to nonnegative endpoint errors.',
        limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding or aggregate closure failure; preserve STOP.'))
    try:
        for key in (*prior.prior.admission.INHERITED,'feedback_attention_first_stop','centroid_preflight_stop','centroid_serialization_stop'):
            pair.read_bound(state[key])
        result = analyze(med.bound_json(scored['result']))
        elapsed = monotonic()-started
        pair.require(elapsed <= LIMIT, 'Bounded metadata analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_NEXT_TARGET_D3_PARTIAL_IDENTIFICATION',
            **result, hypothesis_supported=False, seconds=round(elapsed,3), quality_rows=0,
            full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(monotonic()-started,3),retry=False))
        raise


if __name__ == '__main__':
    main()
