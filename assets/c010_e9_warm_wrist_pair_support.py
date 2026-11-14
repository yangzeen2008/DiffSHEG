"""Attribute wrist RMS changes to within-band motion and between-band positions."""
import os
import time

from assets import c010_e9_warm_wrist_amplitude_target_side as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '554d30cca00623b7696ccb78fcf6a61626e1ea1d6c3258f99e60685a58805287'
OUT = ROOT / 'logs/c010_fm_e9_warm_wrist_amplitude_pair_support_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_WRIST_AMPLITUDE_PAIR_SUPPORT'
LIMIT = 60
SWAPS = {'none': (), 'first': (0,), 'next_two': (1,2), 'both': (0,1,2)}


def analyze(base, own, skeleton, scales, old, metric, deps):
    np, names = deps['np'], deps['names']
    source = metric._source(skeleton,names,np)
    hands = [source['joint_nodes'][names.index(name)] for name in ('LHand','RHand')]
    i,j = np.triu_indices(10,1)
    groups = {'early_internal':j<3,'cross_band':(i<3)&(j>=3),'late_internal':i>=3}
    pair.require([int(mask.sum()) for mask in groups.values()] == [3,21,21], 'Disjoint pair support')

    def wrist(pose):
        aa = (pose.astype(np.float64)*np.maximum(scales[1],.01)+scales[0]).reshape(10,47,3)
        return deps['fk'](aa,source)[2][:,hands]*100

    baseline = wrist(base[30:40,:141])
    output = {}
    for name, indices in SWAPS.items():
        motion = base[30:40,:141].copy()
        motion[list(indices)] = own[30:40,:141][list(indices)]
        current = wrist(motion)
        pair.require(np.array_equal(current[3:],baseline[3:]), 'Held late-seven wrist positions')
        output[name] = {}
        for index,side in enumerate(prior.SIDES):
            b,z = baseline[:,index],current[:,index]
            before = np.square(b[i]-b[j]).sum(-1)
            after = np.square(z[i]-z[j]).sum(-1)
            delta = after-before
            rms_before,rms_after = (float(np.sqrt(v.mean())) for v in (before,after))
            joint.support.require_close(rms_after,old[side]['profiles'][name]['raw_cm'],'Bound v864 raw RMS')
            sums = {group:float(delta[mask].sum()) for group,mask in groups.items()}
            pair.require(sums['late_internal'] == 0, 'Unchanged late internal pairs')
            old_early,new_early,late = b[:3],z[:3],b[3:]
            c0,c1,c_late = (x.mean(0) for x in (old_early,new_early,late))
            spread = float(np.square(new_early-c1).sum()-np.square(old_early-c0).sum())
            centroid = float(np.square(c1-c_late).sum()-np.square(c0-c_late).sum())
            joint.support.require_close(3*spread,sums['early_internal'],'Within-band variance identity')
            joint.support.require_close(7*spread+21*centroid,sums['cross_band'],'Cross-band centroid and variance identity')
            scale = 45*(rms_before+rms_after)
            joint.support.require_close((10*spread+21*centroid)/scale,rms_after-rms_before,'Signed RMS closure')
            total_abs = abs(sums['early_internal'])+abs(sums['cross_band'])
            component_abs = abs(10*spread)+abs(21*centroid)
            output[name][side] = dict(rms_cm=rms_after,rms_delta_cm=rms_after-rms_before,
                pair_delta_cm2=delta.tolist(),group_sum_delta_cm2=sums,
                cross_abs_share=abs(sums['cross_band'])/total_abs if total_abs else None,
                group_mean_delta_cm2={group:sums[group]/int(mask.sum()) for group,mask in groups.items()},
                early_spread_rms_contribution_cm=10*spread/scale,centroid_gap_rms_contribution_cm=21*centroid/scale,
                centroid_abs_share=abs(21*centroid)/component_abs if component_abs else None)
    return output


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA,'Bound v864')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256']
                 and not prior.prior.owner.REAL.exists() and not prior.prior.owner.pending.RUN.exists(), 'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    old = med.bound_json(state['result'])['rows']
    states = {864:state}
    for version in range(863,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=prior.prior.CASES,swaps=SWAPS,frames=[30,40],bands=[[30,33],[33,40]],pair_count=45,
        hypothesis='In all four case-hand cells, the cross-band pairs account for at least 75 percent of absolute pair-group delta and the centroid gap accounts for at least 75 percent of the spread/centroid delta.',
        limit_seconds=LIMIT,cpu_threads=1,label_reads=0,full_model_calls=0,training_steps=0,transfer_bytes=0,
        stop='Failed source, RMS, pair closure or time check. Retain STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        audit = med.bound_json(states[845]['partial_target_free'])
        scales = [np.load(pair.read_bound(dict(path=x['path'],sha256=x['sha256'],bytes=(ROOT/x['path']).stat().st_size)),
                          allow_pickle=False).reshape(141) for x in audit['stats']]
        b30,o30,_ = oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],
                                     med.current_run.OUT,states[838]['generation'],np)
        b40,o40,_ = oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],
                                     med.current_run.factorial.OUT,states[837]['generation'],np)
        rows = {'03000':analyze(b30,o30,med.bound_json(oracle.transfer.SOURCE),scales,old['03000'],metric,deps),
                '04000':analyze(b40,o40,med.bound_json(info['proposed_contract']['source_binding']),scales,old['04000'],metric,deps)}
        cells = [item for row in rows.values() for item in row['both'].values()]
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU FK')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_WRIST_AMPLITUDE_PAIR_SUPPORT',rows=rows,
            cross_passes=sum(x['cross_abs_share']>=.75 for x in cells),centroid_passes=sum(x['centroid_abs_share']>=.75 for x in cells),
            primary_cells=4,rms_anchor_checks=16,seconds=round(time.monotonic()-started,3),quality_rows=0,label_reads=0,
            full_model_calls=0,training_steps=0,transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__ == '__main__':
    main()
