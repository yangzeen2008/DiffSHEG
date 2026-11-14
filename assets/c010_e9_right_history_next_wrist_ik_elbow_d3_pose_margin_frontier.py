"""Test pose-certification slack on the frozen v1007 trajectory with the published warm-window score."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_angular_d3_pose_budget as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_swing_budget_joint_replay_LOCAL_20261113_v2/final_state.json'
SOURCE_SHA = '45f915e16152fc0047ba97634187bdcbe9ab94a6ebe091fcb50c3defa1f6371a'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_elbow_d3_pose_margin_frontier_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_ELBOW_D3_POSE_MARGIN_FRONTIER'
CAP = .001
ALLOWANCE = 1e-12
LIMIT = 45


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np,torch = deps['np'],deps['torch']
    names = deps['names']
    arm = list(deps['groups'](names)[0]['right_arm'])
    ids = [names.index(n) for n in (*JOINTS,'RHand')]
    frames = list(FRAMES)
    mean,std = stats[0],np.maximum(stats[1],.01)
    source = anchors[1007]
    original = trajectories[RIGHT].astype(np.float64)
    motion = original.copy()
    raw = np.asarray(source['physical_axis_angle_updates_rad'])
    pair.require(raw.shape==(4,3,3) and np.isfinite(raw).all(),'Finite saved physical joint angles')
    for j,idx in enumerate(ids):
        dims = slice(3*idx,3*(idx+1))
        motion[frames,dims] = (raw[:,j]-mean[dims])/std[dims]
    def physical(value):
        return deps['physical'](torch.from_numpy(value[None].astype(np.float64)),mean_axis_angle=mean,
            std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))[0][0][:,arm]

    base,edit = physical(original),physical(motion)
    delta = deps['rotation_log'](base.transpose(-1,-2)@edit).norm(dim=-1).numpy()
    delta[torch.eq(base,edit).all(dim=-1).all(dim=-1).numpy()] = 0.
    pair.require(np.flatnonzero(np.any(delta>0,axis=1)).tolist()==frames and np.array_equal(original[:,141:],motion[:,141:]),
                 'Exact edit support and face identity')
    displacement = float(np.sqrt(np.square(delta).sum()/len(arm)))
    pair.require(abs(displacement/np.sqrt(60)-source['geodesic_full_rms_bracket_rad'][1])<1e-12,
                 'Recorded v1007 geodesic displacement parity')
    packet = published['oracle_packet']
    warm = anchors['warm']['scores']['right_history']
    pair.require(warm['target_sha256']==packet['target_sha256'],'Published common target identity')
    key = 'native173/component_mse/gesture_pose/'
    scores = {name:float(warm['costs'][key+name+'/right_arm']) for name in ('full','interior','seam')}
    total = 60*scores['full']
    prefix = 30*packet['segment_errors']['gesture_pose/first_0:30/right_arm']
    early = 10*warm['warm_pose']['right_arm']
    pair.require(torch.equal(base[:30],physical(trajectories[BASE])[:30]) and
                 abs(total-57*scores['interior']-3*scores['seam'])<1e-9,'Published prefix and full score closure')
    # The warm score includes frame 30, so we cannot add all seam cost
    # to the same lower bound. Use the larger of the overlapping masses.
    common = prefix+max(early,3*scores['seam'])
    max_local = np.sqrt(total-common+ALLOWANCE)
    # Triangle inequality on the edited slots; common squared energy cancels.
    def rms_difference_bound(local):
        return float((2*local*displacement+displacement**2)/
            (np.sqrt(60)*(np.sqrt(total+2*local*displacement+displacement**2)+np.sqrt(total))))
    new_bound = rms_difference_bound(max_local)+ALLOWANCE
    required_local = ((np.sqrt(total)+CAP*np.sqrt(60))**2-total-displacement**2)/(2*displacement)
    required_common = total-required_local**2
    final = min(source['pose_upper_rad'],new_bound)
    return dict(case='04000/1234', source_edited_sha256=source['edited_array_sha256'],
                reconstruction_sha256=pair.array_hash(motion), pose_displacement_rms_rad=displacement/np.sqrt(60),
                published_full_energy_rad2_frames=total, prefix_energy_rad2_frames=prefix,
                warm_30_39_energy_rad2_frames=early, seam_energy_rad2_frames=3*scores['seam'],
                common_energy_floor_rad2_frames=common, required_common_floor_rad2_frames=required_common,
                current_common_floor_excess_rad2_frames=common-required_common,
                previous_upper_rad=source['pose_upper_rad'],warm_score_upper_rad=new_bound,combined_upper_rad=final,
                margin_rad=CAP-final,elbow_d3_delta_vs_four_m_s3=source['elbow_d3_delta_vs_four_m_s3'],
                angular_d3_vs_four_rad2_s6=source['angular_d3_vs_four_rad2_s6'],amplitude=source['amplitude'],
                wrist_d3_vs_four_m2_s6=source['wrist_d3_vs_four_m2_s6'],wrist_position_vs_four_cm2=source['wrist_position_vs_four_cm2'],
                frontier=anchors['frontier'],exact_seams=True,face_untouched=True,hypothesis_supported=bool(final<=CAP),
                actual_pose_direction='UNKNOWN',actual_coordination='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1007 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_elbow_d3_pose_margin_frontier.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=.001, optimization_steps=0, outward_allowance=ALLOWANCE,
        hypothesis='The existing v861 warm score supplies enough common pose energy to certify v1007 at 0.001 rad.',
        controls='Freeze existing v999, v1001, v1005 and v1007; replay v1007 and use v861 full and warm scores on the exact common target. No angle or phase search.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {1007:state}
        for version in range(1006,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (999,1001,1002,1005,1007)}
        anchors['warm'] = med.bound_json(med.bound_json(state['warm_tail_public_score'])['result'])
        r = anchors
        anchors['frontier'] = [
            [999,r[1002]['combined_upper_rad'],r[1002]['elbow_d3_interior_rms_delta_m_s3']],
            [1001,r[1001]['row']['certified_full_pose_upper_rad'],r[1001]['row']['elbow_delta_vs_four_m_s3']],
            [1005,r[1005]['pose_upper_rad'],r[1005]['elbow_d3_delta_vs_four_m_s3']],
            [1007,r[1007]['pose_upper_rad'],r[1007]['elbow_d3_delta_vs_four_m_s3']],
        ]
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = versions[935]
        for _ in range(20):
            previous = med.bound_json(previous['source_state'])
        evidence = med.bound_json(previous['claim'])['evidence']
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        trajectories = {BASE:np.concatenate((own[:30], base[30:]), axis=0), OWN:own, RIGHT:right}
        saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']), allow_pickle=False)
        pair.require(np.array_equal(saved, trajectories[BASE]), 'Exact v839 baseline capture')
        audit = med.bound_json(evidence['history']['evidence'])
        plan = med.bound_json(med.bound_json(state['contract'])['result'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        warm_state = med.bound_json(state['warm_tail_public_score'])
        warm_fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
        pair.require(warm_fixture['anchor_sha256']==receipt['file_sha256'],'Exact v861 right-history anchor')
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_ELBOW_D3_POSE_MARGIN_FRONTIER', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
