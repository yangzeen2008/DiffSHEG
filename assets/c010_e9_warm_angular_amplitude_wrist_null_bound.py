"""Bound aggregate angular-amplitude recovery while holding wrist FK ancestors."""
from itertools import combinations
import math
import time

from assets import c010_e9_rhand_left_geometry_support as geometry
from assets import c010_e9_warm_angular_amplitude_unchanged_support as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '6a45a9e21075258fc0ba23630f2b1038a1f43b1508bf74b077ca5096a02d0f72'
OUT = ROOT/'logs/c010_fm_e9_warm_angular_amplitude_wrist_null_bound_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_ANGULAR_AMPLITUDE_WRIST_NULL_SUPPORT_BOUND'
CASES = ('03000','04000')
LIMIT = 15


def support(skeleton, names):
    pair.require(skeleton['model_joint_order']==list(names),'Frozen FK canonical order')
    ancestors = {names[index] for side in ('L','R') for index in geometry.wrist_ancestors(skeleton,names,side)}
    pair.require(ancestors.isdisjoint(('LHand','RHand')) and set(prior.prior.JOINTS) <= ancestors, 'Wrist positions only depend on strict ancestors')
    return ancestors


def main():
    started = time.monotonic()
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v871')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    previous = med.bound_json(state['result'])
    changed = med.bound_json(med.bound_json(state['source_state'])['result'])['rows']
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle

    info = pair.admission()
    skeletons = {'03000':med.bound_json(oracle.transfer.SOURCE),'04000':med.bound_json(info['proposed_contract']['source_binding'])}
    names = tuple(skeletons['04000']['model_joint_order'])
    pair.require(len(names)==47 and len(set(names))==47,'Canonical modeled joints')
    anchors = {case:support(skeletons[case],names) for case in CASES}
    pair.require(anchors['03000']==anchors['04000'],'Same frozen wrist ancestry')
    eligible = sorted(set(names)-anchors['03000'])
    stable = [name for name in eligible if name in previous['stable_joints']]
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=CASES,frames=[30,40],frozen_ancestors=sorted(anchors['03000']),stable_eligible=stable,
        hypothesis='One common wrist-position-invariant joint has enough positive squared-amplitude capacity to undo the added v869 aggregate error in both cases without overshooting its own target.',
        bounds='Each eligible joint may recover independently up to its own open target RMS. No trajectory, pose, contact or dynamic feasibility claim.',
        stop='Failed source or closure. Retain STOP.',time_limit_seconds=LIMIT,model_calls=0,training_steps=0,label_reads=0))
    try:
        summary = {}
        for case in CASES:
            rows = previous['rows'][case]
            pair.require(set(rows)==set(names),'All original joints')
            amplitude = changed[case]['angular_rms']
            base,candidate,target = (amplitude[key] for key in ('base','candidate','target'))
            pair.require(candidate<base<target,'Original and extension globally under target')
            loss = len(names)*(base**2-candidate**2)
            full = len(names)*(target**2-candidate**2)
            capacities = {name:max(0.0,rows[name]['gap_rad2']) for name in eligible}
            capacity = sum(capacities.values())
            stable_capacity = sum(capacities[name] for name in stable)
            ranked = sorted(eligible,key=lambda name:capacities[name],reverse=True)
            summary[case] = dict(capacities=capacities,capacity=capacity,stable_capacity=stable_capacity,
                added_gap=loss,full_gap=full,full_target_possible_by_capacity=capacity>=full,
                stable_full_target_possible_by_capacity=stable_capacity>=full,
                best_possible_rms=min(target,math.sqrt(candidate**2+capacity/len(names))),ranked=ranked)
        common = []
        for size in (1,2):
            for selected in combinations(stable,size):
                cover = {case:sum(summary[case]['capacities'][name] for name in selected)/summary[case]['added_gap'] for case in CASES}
                if min(cover.values())>=1:
                    common.append(dict(joints=list(selected),capacity_over_added_gap=cover))
            if common:
                break
        common.sort(key=lambda row:min(row['capacity_over_added_gap'].values()),reverse=True)
        pair.require(time.monotonic()-started<=LIMIT,'Bounded scalar analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_WRIST_NULL_AMPLITUDE_SUPPORT_BOUND',rows=summary,
            stable_eligible=stable,frozen_ancestors=sorted(anchors['03000']),minimal_common_subsets=common,
            single_joint_hypothesis_supported=bool(common) and len(common[0]['joints'])==1,
            seconds=round(time.monotonic()-started,3),quality_rows=0,full_model_calls=0,training_steps=0,label_reads=0,
            transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
