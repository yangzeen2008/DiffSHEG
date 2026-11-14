"""Replay one fixed inward blend of the v998 coordinate witness."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_d3_envelope as prior
from assets import c010_e9_right_history_next_wrist_d3_ik_pose_cap_scaled_witness as ik
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular
from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as controls
from assets import c010_e9_right_history_next_wrist_ik_proximal_cost as proximal
from assets import c010_e9_right_history_next_wrist_ik_distal_hand_rigidity as distal


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_minimum_pointwise_d3_cost_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '19350b04aceb129a8b97d74dc629ffaa145f409e50a44ff1a3201d457fc2a058'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_margined_minimax_replay_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_MARGINED_MINIMAX_REPLAY'
INWARD_FRACTION = .02
LIMIT = 45
JACOBIAN_STEP = 1e-6


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps, v973):
    np,torch,rotation,fk = deps['np'],deps['torch'],deps['Rotation'],deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,std = stats[0],np.maximum(stats[1],.01)
    poses = {key:(motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
             for key,motion in trajectories.items()}
    original = poses[RIGHT]
    _,original_world,_ = fk(original,skeleton)
    positions = {key:fk(value,skeleton)[2][:,hand]*100 for key,value in poses.items()}
    baseline = positions[RIGHT]
    current = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))
    four_increments = 4*np.asarray([anchors[950]['frames'][str(f)]['local_increment_rad'] for f in frames])
    original_hand = rotation.from_rotvec(original[frames,hand_id])
    basis = fk.__globals__['C']

    def edit(increments, hand_correction=None):
        result = original.copy()
        result[np.ix_(frames,ids)] = (current*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
        if hand_correction is None:
            local,turned,_ = fk(result,skeleton)
            restore = turned[frames,hand].transpose(0,2,1)@original_world[frames,hand]
            result[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@restore@basis).as_rotvec()
        else:
            result[frames,hand_id] = (original_hand*rotation.from_rotvec(hand_correction)).as_rotvec()
        _,world,pos = fk(result,skeleton)
        pair.require(np.allclose(world[:,hand],original_world[:,hand],rtol=0,atol=1e-12),'Fixed world hand orientation')
        return result,pos[:,hand]*100

    four_angles,four = edit(four_increments)
    frozen = anchors[998]
    ref = four[frames]-baseline[frames]
    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][key].numpy() for key in ('interior','seam'))
    pose_mask = deps['support']('cold_start',0)['masks']['interior'].numpy()
    count = int(inner.sum())
    pair.require((count,int(seam.sum()),int(pose_mask.sum()),len(arm))==(48,9,57,4),'Frozen metric supports')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(count)

    def d3(value):
        return np.diff(value/100,n=3,axis=0)/metric.DT**3

    old_d3,four_d3 = map(d3,(baseline,four))
    four_motion = controls.restore_fourfold(trajectories[RIGHT], (mean,std), skeleton,deps)
    pair.require(pair.array_hash(four_motion)==anchors[989]['fourfold_array_sha256'] and
                 pair.array_hash(v973)==anchors[989]['candidate_array_sha256'],'Frozen prediction identities')
    prev_angles = (v973[:,:141]*std+mean).reshape(60,47,3)
    prev_wrist = fk(prev_angles,skeleton)[2][:,hand]*100
    inward = prev_wrist[frames]-baseline[frames]
    witness = np.asarray(frozen['witness_frame_shifts_cm'])
    pair.require(np.isfinite(witness).all() and witness.shape==(4,3),'Finite fixed coordinate witness')

    # Linearize wrist coordinates around the fourfold joint angles to initialize each local solve.
    jac = np.empty((4,3,6))
    for dim in range(6):
        step = np.zeros((4,6))
        step[:,dim] = JACOBIAN_STEP
        high = edit(four_increments+step.reshape(4,2,3))[1]
        low = edit(four_increments-step.reshape(4,2,3))[1]
        jac[:,:,dim] = (high[frames]-low[frames])/(2*JACOBIAN_STEP)

    def angle_costs(angles):
        motion = trajectories[RIGHT].astype(np.float64)
        for idx in (*ids,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (angles[frames,idx]-mean[dims])/std[dims]
        pair.require(np.array_equal(motion[:,141:],trajectories[RIGHT][:,141:]),'Fixed expression')
        return physical(motion)

    def physical(motion):
        m,f = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        vector = deps['temporal'](m,f,metric.DT)[0][2][0].numpy()[:,arm]
        return m[0][:,arm],vector

    _,angular_base = physical(trajectories[BASE])
    _,angular_own = physical(trajectories[OWN])
    four_mat,angular_four = angle_costs(four_angles)
    packet = published['oracle_packet']
    field = 'gesture_jerk/interior/right_arm'
    base = packet['native173']['component_mse/'+field]
    known = np.asarray([base,base+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    prefix = np.repeat(support['endpoints'].numpy()[inner]<30,len(arm)*3)
    n_angular = np.sqrt(count*len(arm))
    vectors = {key:value[inner].ravel()/n_angular
               for key,value in ((BASE,angular_base),(OWN,angular_own),('four',angular_four))}
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                            rtol=1e-12,atol=1e-8),'Frozen angular target anchor')

    def rms(value,start,stop):
        i,j = (x+start for x in np.triu_indices(stop-start,1))
        return float(np.sqrt(np.square(value[i]-value[j]).sum(axis=1).mean()))

    fraction = INWARD_FRACTION
    rows = {}
    shifts = witness+fraction*(inward-witness)
    target = baseline.copy()
    target[frames] += shifts
    target_d3 = d3(target)
    expected = prior.world.compare(target_d3[inner],four_d3[inner],radius,np)['bounds']
    pair.require(np.linalg.norm(shifts,axis=1).max()<.2 and expected[1]<0 and
                 rms(four,40,50)-rms(target,40,50)>=frozen['gain_gate_cm'],'Frozen 2 percent blend has coordinate margins')
    gain = rms(baseline,40,50)-rms(target,40,50)
    constraints = dict(witness_frame_shifts_cm=shifts.tolist(),recovery_bracket_cm=[gain,gain],
        witness_interior_d3_bounds_m2_s6=prior.world.compare(target_d3[inner],old_d3[inner],radius,np)['bounds'],
        witness_position_interior_mse_bounds_cm2=prior.scale_screen.position_change(positions,target,pose_mask,published,np))
    seed = four_increments+np.stack([np.linalg.lstsq(j,delta,rcond=None)[0]
                                    for j,delta in zip(jac,shifts-ref)]).reshape(4,2,3)
    anchors_for_seed = {**anchors,961:dict(anchors[961],frames={
        str(frame):dict(arm_increments_rad=(2*delta).tolist()) for frame,delta in zip(frames,seed)})}
    row = ik.solve_scaled(trajectories,stats,skeleton,anchors_for_seed,constraints,.5,published,metric,deps)
    increments = np.asarray([row['frames'][frame]['arm_increments_rad'] for frame in frames])
    solved_angles,actual = edit(increments,np.asarray(row['hand_correction_rotvec_rad']))
    d_actual = d3(actual)
    mat,ang = angle_costs(solved_angles)
    pair.require(np.array_equal(d_actual[seam],four_d3[seam]) and np.array_equal(ang[seam],angular_four[seam])
                 and torch.equal(mat[~pose_mask],four_mat[~pose_mask]),'Exact paired seam costs')
    direct = prior.world.compare(d_actual[inner],four_d3[inner],radius,np)['bounds']
    pair.require(np.allclose(direct,expected,rtol=1e-9,atol=1e-7),'Solved D3 parity against frozen target')
    amp = [rms(actual,a,b)-rms(four,a,b) for a,b in ((40,50),(0,60))]
    pos = prior.scale_screen.position_change({**positions,RIGHT:four},actual,pose_mask,published,np)
    angle = angular.extrema({**vectors,'actual':ang[inner].ravel()/n_angular},'four','actual',
                            prefix,known,energy,prefix_cost,np)['interior_bounds_rad2_s6']
    distance = deps['rotation_log'](four_mat.transpose(-1,-2)@mat).norm(dim=-1).numpy()
    distance[torch.eq(four_mat,mat).all(dim=-1).all(dim=-1).numpy()] = 0
    pose = float(np.sqrt(np.square(distance).mean()))
    edited_motion = trajectories[RIGHT].astype(np.float64)
    for idx in (*ids, hand_id):
        dims = slice(3*idx,3*(idx+1))
        edited_motion[frames,dims] = (solved_angles[frames,idx]-mean[dims])/std[dims]
    pair.require(np.array_equal(edited_motion[:,141:],four_motion[:,141:]), 'All face channels fixed')
    nodes = proximal.analyze(four_motion,edited_motion,mean,std,skeleton,deps,metric.DT)
    hand_cost = distal.analyze(four_motion,edited_motion,mean,std,skeleton,deps,metric.DT)
    coordination = controls.compare(four_motion,edited_motion,(mean,std),skeleton,deps,metric.DT)
    local = np.linalg.norm(d_actual,axis=1)-np.linalg.norm(four_d3,axis=1)
    max_gain = float(np.linalg.norm(actual-baseline,axis=1).max())
    pair.require(-amp[0]>=frozen['gain_gate_cm'] and direct[1]<=0 and max_gain<=.2, 'Direct replay preserves wrist gates')
    peaks = {}
    for lo,hi in ((40,50),(0,60)):
        i,j = (v+lo for v in np.triu_indices(hi-lo,1))
        peaks[f'{lo}:{hi}'] = float(np.linalg.norm(actual[i]-actual[j],axis=1).max() -
                                    np.linalg.norm(four[i]-four[j],axis=1).max())
    pair.require(max(abs(v) for v in peaks.values())<1e-8, 'Fixed original amplitude peaks')
    return dict(case='04000/1234', ik=row, inward_fraction=fraction, next_gain_cm=-amp[0], full_gain_cm=-amp[1],
        max_wrist_shift_cm=max_gain, wrist_peak_deltas_cm=peaks, wrist_interior_d3_bounds_m2_s6=direct,
        wrist_full_d3_bounds_m2_s6=[v*48/57 for v in direct], position_interior_bounds_cm2=pos,
        position_full_bounds_cm2=[v*57/60 for v in pos], angular_d3_interior_bounds_rad2_s6=angle,
        angular_d3_full_bounds_rad2_s6=[v*48/57 for v in angle], pose_vs_four_outer_rad=[-pose,pose],
        wrist_pointwise_d3_delta_m_s3=local[40:47].tolist(), worst_wrist_d3_delta_m_s3=float(local.max()),
        proximal=nodes, distal=hand_cost, coordination_proxy=coordination, edited_array_sha256=pair.array_hash(edited_motion),
        hypothesis_supported=bool(row['pose_cap_pass'] and local.max()<frozen['old_worst_d3_delta_m_s3']),
        exact_seams=True, face_untouched=True, actual_coordination='UNKNOWN', actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v998 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_margined_minimax_replay.py'),
        prior_stop=admission.digest(OUT.with_name(OUT.name[:-1]+'1')/'STOP.json'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=.001, max_iterations_per_frame=25, wrist_residual_cap_cm=1e-7,
        max_joint_increment_rad=.02, inward_fraction=INWARD_FRACTION, seed_jacobian_step_rad=JACOBIAN_STEP,
        hypothesis='One 2 percent blend toward v973 meets original wrist and pose gates and reduces the maximum pointwise wrist D3 increase.',
        controls='Replay only the frozen 2 percent blend, four position-constrained solves with world orientation lock. Recompute target bounds and self-motion costs.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {998:state}
        for version in range(997,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,950,958,961,989,998)}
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
        v973 = np.load(pair.read_bound(state['sidecar_artifacts']['reference_float64.npy']),allow_pickle=False)
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps, v973)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_MARGINED_MINIMAX_REPLAY', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()

