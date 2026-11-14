"""Recover the target projection from existing paired D3 energy and error deltas."""
import math
import time

from assets import c010_e9_terminal_warm_window_owner as owner


pair, med, joint = owner.pair, owner.med, owner.joint
ROOT, CURRENT = owner.ROOT, owner.CURRENT
SOURCE = owner.OUT / 'final_state.json'
SOURCE_SHA = '6e54aa84ba4c822ffc5ab5fbbc30abe922223fed88535957cda28c5973d456e9'
OUT = ROOT / 'logs/c010_fm_e9_first_warm_d3_target_direction_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_FIRST_WARM_D3_TARGET_DIRECTION_ATTRIBUTION'
CASES = ('03000', '04000')
PROFILES = ('first', 'next_two', 'both')
GROUPS = ('left_arm', 'right_arm')
LIMIT = 15


def components(self_delta, gt_delta):
    # With D=P_new-P_old, the change in ||P-alpha*T||^2 is S-alpha*U.
    target_projection = self_delta - gt_delta
    threshold = self_delta / target_projection if target_projection else None
    return dict(self_delta=self_delta, twice_target_dot_change=target_projection,
                gt_delta=gt_delta, positive_target_scale_zero=threshold if threshold is not None and threshold > 0 else None)


def main():
    started = time.monotonic()
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v862')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live v862 with no active run')
    pair.read_bound(state['prior_stop'])
    source = state
    for _ in range(3):
        source = med.bound_json(source['source_state'])
    v859 = source
    v858 = med.bound_json(v859['source_state'])
    scored = med.bound_json(v859['result'])
    physical = med.bound_json(v858['result'])
    pair.require(scored['cost_fields'] == 289 and scored['packets'] == physical['factorial_cells'] == 8, 'Matched complete factorials')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=CASES,profiles=PROFILES,groups=GROUPS,endpoints=[30,40],limit_seconds=LIMIT,
        hypothesis='With the self-energy delta fixed, swapping only the observed scalar target projections flips the 03000 endpoint-32 GT delta for both first and both.',
        controls='All endpoints, both arms and all fixed splices. Scalar swaps are sensitivity checks, not target or motion swaps.',
        stop='Failed source, paired delta, or time check. Keep STOP.',label_reads=0,training_steps=0,full_model_calls=0,transfer_bytes=0))
    try:
        rows = {}
        for case in CASES:
            observed = physical['results'][case]
            target = scored['results'][case]['rows']
            pair.require(tuple(sorted(observed['rows'])) == tuple(sorted(target)) and observed['observed_suffix_expression_equal'], 'Matched profiles and expression')
            rows[case] = {}
            for profile in PROFILES:
                rows[case][profile] = {}
                for group in GROUPS:
                    p = observed['deltas'][profile][group]
                    q = target[profile]['endpoint_d3_gt_delta'][group]
                    pair.require(len(p) == len(q) == 10, 'All ten warm endpoints')
                    summary = [components(s,g) for s,g in zip(p,q)]
                    pair.require(all(math.isclose(x['self_delta']-x['twice_target_dot_change'],x['gt_delta'],rel_tol=1e-10,abs_tol=1e-9)
                                     for x in summary), 'Exact signed energy decomposition')
                    rows[case][profile][group] = summary
        counterfactuals = {}
        for profile in PROFILES:
            a,b = (rows[case][profile]['right_arm'][2] for case in CASES)
            sa,sb = a['self_delta'],b['self_delta']
            ua,ub = a['twice_target_dot_change'],b['twice_target_dot_change']
            crossed = [sa-ub,sb-ua]
            counterfactuals[profile] = dict(cases=CASES,observed=[a['gt_delta'],b['gt_delta']],
                scalar_target_terms_swapped=crossed,common_term_03000=[sa-ua,sb-ua],common_term_04000=[sa-ub,sb-ub],
                flips_03000=bool(a['gt_delta']*crossed[0]<0))
        pair.require(time.monotonic()-started <= LIMIT, 'Bounded scalar analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_D3_TARGET_DIRECTION_ATTRIBUTION',rows=rows,
            right_endpoint32_counterfactuals=counterfactuals,source_costs=v859['result'],source_physics=v858['result'],
            primary_supported=all(counterfactuals[key]['flips_03000'] for key in ('first','both')),
            decomposed_rows=2*3*2*10,seconds=round(time.monotonic()-started,3),quality_rows=0,label_reads=0,
            training_steps=0,full_model_calls=0,transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__ == '__main__':
    main()
