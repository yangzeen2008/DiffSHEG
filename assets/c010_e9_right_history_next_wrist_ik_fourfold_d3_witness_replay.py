"""Replay the v966 coordinate optimum and one interior point on the original skeleton."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_d3_envelope as prior
from assets import c010_e9_right_history_next_wrist_d3_ik_pose_cap_scaled_witness as ik
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '20c84e69578cb5ea1183c1e5e54b43b44a66f690994b37e4734deebcc3449bc9'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_fourfold_d3_witness_replay_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FOURFOLD_D3_WITNESS_REPLAY'
INWARD_FRACTION = .10
JACOBIAN_STEP = 1e-6


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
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
    frozen = anchors[966]
    ref = np.asarray(frozen['reference_frame_shifts_cm'])
    pair.require(np.allclose(four[frames]-baseline[frames],ref,atol=1e-12,rtol=0),'Frozen fourfold coordinate parity')
    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][key].numpy() for key in ('interior','seam'))
    pose_mask = deps['support']('cold_start',0)['masks']['interior'].numpy()
    count = int(inner.sum())
    pair.require((count,int(seam.sum()),int(pose_mask.sum()),len(arm))==(48,9,57,4),'Frozen metric supports')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(count)

    def d3(value):
        return np.diff(value/100,n=3,axis=0)/metric.DT**3

    old_d3,four_d3 = map(d3,(baseline,four))
    coordinate_basis = np.zeros((60,3,12))
    coordinate_basis[frames] = np.eye(12).reshape(4,3,12)
    L = d3(coordinate_basis)[inner].reshape(-1,12)
    direction = -np.linalg.lstsq(L,four_d3[inner].ravel(),rcond=None)[0].reshape(4,3)
    direction /= np.linalg.norm(direction,axis=1).max()
    strict_seed = ref+frozen['strict_seed_step_cm']*direction
    seed_positions = baseline.copy()
    seed_positions[frames] += strict_seed
    seed_upper = prior.world.compare(d3(seed_positions)[inner],four_d3[inner],radius,np)['bounds'][1]
    pair.require(abs(seed_upper-frozen['strict_seed_D3_upper_m2_s6'])<1e-8,'Reconstructed v966 seed')
    witness = np.asarray(frozen['witness_frame_shifts_cm'])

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

    rows = {}
    for key,fraction in (('boundary',0.),('interior',INWARD_FRACTION)):
        shifts = witness+fraction*(strict_seed-witness)
        target = baseline.copy()
        target[frames] += shifts
        target_d3 = d3(target)
        expected = prior.world.compare(target_d3[inner],four_d3[inner],radius,np)['bounds']
        if not fraction:
            pair.require(np.allclose(expected,frozen['witness_interior_d3_vs_four_m2_s6'],rtol=1e-10,atol=1e-8),
                         'Frozen boundary witness parity')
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
        rows[key] = dict(ik=row,inward_fraction=fraction,next_rms_error_change_vs_four_cm=amp[0],
            full_rms_error_change_vs_four_cm=amp[1],wrist_interior_d3_vs_four_m2_s6=direct,
            wrist_full_d3_vs_four_m2_s6=[value*48/57 for value in direct],
            wrist_interior_position_mse_vs_four_cm2=pos,wrist_full_position_mse_vs_four_cm2=[value*57/60 for value in pos],
            arm_interior_angular_d3_vs_four_rad2_s6=angle,arm_full_angular_d3_vs_four_rad2_s6=[value*48/57 for value in angle],
            arm_full_pose_rms_vs_four_outer_rad=[-pose,pose],
            jointly_passes=bool(amp[0]<0 and direct[1]<=0 and row['pose_cap_pass']))
    return dict(rows=rows,hypothesis_supported=any(row['jointly_passes'] for row in rows.values()),
                exact_seams=True,face_untouched=True,scope='One case, four frames and original fixed-root skeleton.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v966 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_fourfold_d3_witness_replay.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=.001, max_iterations_per_frame=25, wrist_residual_cap_cm=1e-7,
        max_joint_increment_rad=.02, inward_fraction=INWARD_FRACTION, seed_jacobian_step_rad=JACOBIAN_STEP,
        hypothesis='At least one v966 coordinate witness is realizable with the original orientation-locked IK and meets amplitude, fourfold D3 and original pose caps.',
        controls='Replay the frozen v966 witness and one blend toward its strict feasible seed. Use the same minimum joint increment objective and recompute all costs from actual FK.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {966:state}
        for version in range(965,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,950,958,961,966)}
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
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FOURFOLD_D3_WITNESS_REPLAY', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
