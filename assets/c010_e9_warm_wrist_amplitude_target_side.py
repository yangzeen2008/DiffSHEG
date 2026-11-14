"""Recover target wrist amplitude from existing raw amplitudes and absolute errors."""
import time

from assets import c010_e9_first_warm_d3_target_direction as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'a2338391d7231b6b2ee4c4ed352cc02505aac06eabdab697babb2f88b03a74a9'
OUT = ROOT / 'logs/c010_fm_e9_warm_wrist_amplitude_target_side_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_WRIST_AMPLITUDE_TARGET_SIDE'
TOLERANCE = 1e-7
LIMIT = 15
PROFILES = ('none', 'first', 'next_two', 'both')
SIDES = ('Left', 'Right')


def identify(observations):
    intervals = [(0.0, float('inf'))]
    for measured, error in observations:
        choices = (measured-error, measured+error)
        intersections = sorted((max(lo,center-TOLERANCE),min(hi,center+TOLERANCE))
                               for lo,hi in intervals for center in choices
                               if max(lo,center-TOLERANCE) <= min(hi,center+TOLERANCE))
        intervals = []
        for lo,hi in intersections:
            if intervals and lo <= intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], max(hi,intervals[-1][1]))
            else:
                intervals.append((lo,hi))
    pair.require(len(intervals) == 1 and intervals[0][1]-intervals[0][0] <= 2*TOLERANCE+1e-12, 'Unique bounded target amplitude')
    return intervals[0]


def analyze(physical, scored, side, index):
    key = f'world_hand_errors/pairwise_RMS_absolute_GT_error_cm/30:40/{side}Hand'
    observations = [(physical['rows'][profile]['wrist_rms_cm'][index],scored['rows'][profile]['costs'][key]) for profile in PROFILES]
    lo,hi = identify(observations)
    midpoint = (lo+hi)/2
    rows = {}
    for profile,(measured,error) in zip(PROFILES,observations):
        side_of_target = 'under' if measured < lo else 'over' if measured > hi else 'within_tolerance'
        pair.require(abs(abs(measured-midpoint)-error) <= TOLERANCE, 'Reproduce stored absolute error')
        rows[profile] = dict(raw_cm=measured,abs_error_cm=error,signed_error_interval_cm=[measured-hi,measured-lo],side=side_of_target,
            change_in_raw_cm=measured-observations[0][0],change_in_error_cm=error-observations[0][1])
    return dict(target_interval_cm=[lo,hi],profiles=rows,side_constant=len({row['side'] for row in rows.values()}) == 1)


def main():
    started = time.monotonic()
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v863')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256']
                 and not prior.owner.REAL.exists() and not prior.owner.pending.RUN.exists(), 'Live source and no active run')
    pair.read_bound(state['prior_stop'])
    physical = med.bound_json(state['source_physics'])
    scored = med.bound_json(state['source_costs'])
    pair.require(scored['cost_fields'] == 289 and scored['packets'] == physical['factorial_cells'] == 8, 'Same two full factorials')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=prior.CASES,hands=SIDES,profiles=PROFILES,frames=[30,40],tolerance_cm=TOLERANCE,limit_seconds=LIMIT,
        hypothesis='Both cases start below target on the left and above target on the right, with no target crossing in any fixed splice.',
        source_costs=state['source_costs'],source_physics=state['source_physics'],
        stop='Reject unmatched source or unresolved target. Retain STOP.',full_model_calls=0,training_steps=0,label_reads=0))
    try:
        rows = {case:{side:analyze(physical['results'][case],scored['results'][case],side,index)
                      for index,side in enumerate(SIDES)} for case in prior.CASES}
        passes = sum(row['Left']['side_constant'] and row['Right']['side_constant']
                     and row['Left']['profiles']['none']['side'] == 'under'
                     and row['Right']['profiles']['none']['side'] == 'over' for row in rows.values())
        pair.require(time.monotonic()-started <= LIMIT, 'Bounded arithmetic')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_WRIST_AMPLITUDE_TARGET_SIDE',rows=rows,
            cases_supporting=passes,target_intervals=4,absolute_error_checks=16,seconds=round(time.monotonic()-started,3),
            quality_rows=0,full_model_calls=0,training_steps=0,label_reads=0,transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__ == '__main__':
    main()
