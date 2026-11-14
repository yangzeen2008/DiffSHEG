"""Test whether two left-arm history costs share the same output frames."""
import os
import time

from assets import c010_e9_real_warm_left_local_joint as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '0077c7cbe423074d1d87787058667ce5a9b2be73ea76e0d305d96e373971995e'
OUT = ROOT/'logs/c010_fm_e9_real_warm_larm_temporal_support_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_TEMPORAL_SUPPORT'
LIMIT = 60
BANDS = {'none':(), 'early':((30,33),), 'late':((33,40),), 'both':((30,40),)}


def analyze(before, after, skeleton, mean, std, metric, deps, anchor):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    joint_id = names.index('LArm')
    dims = slice(3*joint_id,3*joint_id+3)
    left_ids = list(deps['groups'](names)[0]['left_arm'])
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand','RHand')]
    i,j = np.triu_indices(10,1)
    pair_masks = {'early':j<3, 'cross':(i<3)&(j>=3), 'late':i>=3}
    norm = dict(mean_axis_angle=mean,std_axis_angle=std,face_mean=np.zeros(51),face_std=np.ones(51))
    rows, distances = {}, {}
    right_wrist = None
    for label,bands in BANDS.items():
        motion = before[27:40].copy()
        for start,end in bands:
            motion[start-27:end-27,dims] = after[start:end,dims]
        pair.require(np.array_equal(motion[:3],before[27:30]) and np.array_equal(motion[:,141:],before[27:40,141:]),'Fixed prefix and expression')
        aa = (motion[3:,:141].astype(np.float64)*np.maximum(std,.01)+mean).reshape(10,47,3)
        wrist = deps['fk'](aa,skeleton)[2][:,nodes]*100
        if right_wrist is None:
            right_wrist = wrist[:,1].copy()
        pair.require(np.array_equal(right_wrist,wrist[:,1]),'Right wrist unchanged')
        distance = np.square(wrist[i,0]-wrist[j,0]).sum(-1)
        distances[label] = distance
        rotation,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),**norm)
        angular,_ = deps['temporal'](rotation,face,metric.DT)
        energy = angular[2][0,:,left_ids].square().sum(-1).mean(-1)
        angle = float(torch.linalg.vector_norm(angular[0][0,2,left_ids],dim=-1).max()*metric.DT)
        rows[label] = dict(wrist_rms_cm=float(np.sqrt(distance.mean())), left_d3_by_endpoint=energy.tolist(),
                           cross_seam_d3=float(energy[:3].mean()), first_seam_max_angle=angle)
    for label,bit in (('none','0'),('both','2')):
        joint.support.require_close(rows[label]['wrist_rms_cm'],anchor['rows'][bit]['left_wrist_rms_cm'],'v879 LArm wrist anchor')
        joint.support.require_close(rows[label]['cross_seam_d3'],anchor['rows'][bit]['cross_seam_d3'],'v879 LArm D3 anchor')
    pair.require(rows['early']['left_d3_by_endpoint'][:3]==rows['both']['left_d3_by_endpoint'][:3]
                 and rows['late']['left_d3_by_endpoint'][:3]==rows['none']['left_d3_by_endpoint'][:3],
                 'Cross-seam stencils only see first three free frames')
    delta = {label:row['wrist_rms_cm']-rows['none']['wrist_rms_cm'] for label,row in rows.items()}
    pair.require(delta['both']<0,'Observed LArm shrinkage')
    components = {}
    for label,values in distances.items():
        diff = values-distances['none']
        denom = 45*(rows[label]['wrist_rms_cm']+rows['none']['wrist_rms_cm'])
        components[label] = {name:float(diff[mask].sum()/denom) for name,mask in pair_masks.items()}
        joint.support.require_close(sum(components[label].values()),delta[label],'All pair bands close')
    return dict(rows=rows,wrist_deltas_cm=delta,pair_band_contributions_cm=components,
                early_retained=delta['early']/delta['both'],late_retained=delta['late']/delta['both'],
                wrist_interaction_cm=delta['both']-delta['early']-delta['late'],
                exact_cross_seam_support=True,exact_right_wrist=True)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v879')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live entry and no active model run')
    pair.read_bound(state['prior_stop'])
    ref = med.bound_json(state['result'])['rows']
    states = {879:state}
    for version in range(878,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        case=pair.CASE,stages=prior.STAGES,joint='LArm',bands=BANDS,cells=8,
        hypothesis='The first three free LArm frames alone retain at least 75 percent of the full LArm wrist RMS decrease in both contrasts.',
        controls='Later-only, all ten frames and unchanged. Keep both wrist positions, D3 stencils and seam angle evidence.',
        cpu_threads=1,limit_seconds=LIMIT,label_reads=0,full_model_calls=0,training_steps=0,
        stop='Failed capture identity, metric closure or time limit. Preserve STOP.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        _,_,right,_,receipt = warm.verified_inputs(info,states,np)
        base,own,_ = warm.prior.oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],
                                                 med.current_run.factorial.OUT,states[837]['generation'],np)
        baseline = np.concatenate((own[:30],base[30:]),axis=0)
        pair.require(np.array_equal(right[:30],own[:30]) and np.array_equal(baseline[:,141:],own[:,141:])
                     and np.array_equal(right[:,141:],own[:,141:]),'Same factual prefix and expression')
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture']==receipt,'Exact open right-history audit')
        mean,std = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],bytes=(ROOT/row['path']).stat().st_size)),
                           allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']),deps['names'],np)
        rows = {stage:analyze(before,after,skeleton,mean,std,metric,deps,ref[stage])
                for stage,before,after in zip(prior.STAGES,(baseline,right),(right,own))}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU diagnostics')
        pair.save(OUT/'result.json',dict(status='COMPLETE_REAL_WARM_LARM_TEMPORAL_SUPPORT',rows=rows,cells=8,
            primary_supported=all(row['early_retained']>=.75 for row in rows.values()),
            seconds=round(time.monotonic()-started,3),quality_rows=0,label_reads=0,full_model_calls=0,training_steps=0,
            transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
