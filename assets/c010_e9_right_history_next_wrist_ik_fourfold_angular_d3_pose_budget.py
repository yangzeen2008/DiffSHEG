"""Replay one budgeted step along the frozen v968 equal-wrist direction."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_angular_d3_nullspace as prior
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'ef7aed2ad34b0f10d06fa071c5b57e510deb7b51a0baea313f2d1c41e6a9f09f'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_fourfold_angular_d3_pose_budget_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FOURFOLD_ANGULAR_D3_POSE_BUDGET'
DIFF_STEP, CORRECTIONS, WRIST_TOL = prior.DIFF_STEP, prior.CORRECTIONS, prior.WRIST_TOL
POSE_CAP = .001
BUDGET_FRACTION = .90


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps, verification):
    np,torch,rotation,fk = deps['np'],deps['torch'],deps['Rotation'],deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,std = stats[0],np.maximum(stats[1],.01)
    original_motion = trajectories[RIGHT].astype(np.float64)
    original = (original_motion[:,:141]*std+mean).reshape(60,47,3)
    _,world_original,pos_original = fk(original,skeleton)
    original_hand = rotation.from_rotvec(original[frames,hand_id])
    current = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))
    basis = fk.__globals__['C']
    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][key].numpy() for key in ('interior','seam'))
    pose_mask = deps['support']('cold_start',0)['masks']['interior'].numpy()
    pair.require((int(inner.sum()),int(seam.sum()),int(pose_mask.sum()),len(arm))==(48,9,57,4),'Frozen supports')
    prefix = np.repeat(support['endpoints'].numpy()[inner]<30,len(arm)*3)

    def evaluate(z, hand_correction=None):
        edited = original.copy()
        edited[np.ix_(frames,ids)] = (current*rotation.from_rotvec(z.reshape(-1,3))).as_rotvec().reshape(4,2,3)
        if hand_correction is None:
            local,turned,_ = fk(edited,skeleton)
            restore = turned[frames,hand].transpose(0,2,1)@world_original[frames,hand]
            edited[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@restore@basis).as_rotvec()
        else:
            edited[frames,hand_id] = (original_hand*rotation.from_rotvec(hand_correction)).as_rotvec()
        _,world,pos = fk(edited,skeleton)
        pair.require(np.allclose(world[:,hand],world_original[:,hand],rtol=0,atol=1e-12),'Original world hand orientation')
        return edited,pos

    def physical(motion):
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        d3 = deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]
        return mat[0][:,arm],d3

    def physical_edit(edited):
        motion = original_motion.copy()
        for idx in (*ids,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (edited[frames,idx]-mean[dims])/std[dims]
        pair.require(np.array_equal(motion[:,141:],original_motion[:,141:]),'Fixed face')
        return physical(motion)

    frozen = anchors[967]['rows']['interior']
    center = np.asarray([frozen['ik']['frames'][str(frame)]['arm_increments_rad'] for frame in frames]).reshape(4,6)
    center_angles,center_pos = evaluate(center,np.asarray(frozen['ik']['hand_correction_rotvec_rad']))
    four = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames]).reshape(4,6)
    four_angles,four_pos = evaluate(four)
    four_mat,four_d3 = physical_edit(four_angles)
    old_mat,old_d3 = physical(original_motion)
    center_mat,center_d3 = physical_edit(center_angles)
    packet = published['oracle_packet']
    field = 'gesture_jerk/interior/right_arm'
    base = packet['native173']['component_mse/'+field]
    known = np.asarray([base,base+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48

    def vector(value):
        return value[inner].ravel()/np.sqrt(48*len(arm))

    vectors = {key:vector(physical(trajectories[key])[1]) for key in (BASE,OWN)}
    vectors.update(four=vector(four_d3),original=vector(old_d3),center=vector(center_d3))

    def angular_bounds(d3, reference):
        return angular.extrema({**vectors,'edit':vector(d3)},reference,'edit',
                               prefix,known,energy,prefix_cost,np)['interior_bounds_rad2_s6']

    center_bounds = angular_bounds(center_d3,'four')
    pair.require(np.allclose(center_bounds,frozen['arm_interior_angular_d3_vs_four_rad2_s6'],rtol=1e-10,atol=1e-7),
                 'v967 angular bound parity')
    jac = np.empty((4,3,6))
    for dim in range(6):
        shift = np.zeros_like(center)
        shift[:,dim] = DIFF_STEP
        high = evaluate(center+shift)[1][frames,hand]
        low = evaluate(center-shift)[1][frames,hand]
        jac[:,:,dim] = 100*(high-low)/(2*DIFF_STEP)
    _,sigma,right = np.linalg.svd(jac,full_matrices=True)
    pair.require(sigma.min()>1e-3,'Full row rank wrist Jacobian at each frame')
    tangent = right[:,3:,:]
    inverse = np.linalg.pinv(jac)
    pair.require(np.abs(jac@tangent.transpose(0,2,1)).max()<1e-10,'Tangent keeps wrist to first order')

    small = anchors[968]
    small_z = np.asarray(small['joint_increments_rad']).reshape(4,6)
    small_mat,small_d3 = physical_edit(evaluate(small_z,np.asarray(small['hand_correction_rotvec_rad']))[0])
    vectors['small'] = vector(small_d3)
    small_bounds = angular_bounds(small_d3,'four')
    pair.require(np.allclose(small_bounds,small['angular_d3_vs_four_rad2_s6'],rtol=1e-10,atol=1e-7),
                 'v968 angular replay')
    # v968 retraction uses this same pseudoinverse. Project out its row-space correction.
    direction = np.einsum('ij,ikj,ikl->il',small_z-center,tangent,tangent)/prior.STEP
    pair.require(np.isclose(np.linalg.norm(direction),1.,rtol=0,atol=1e-8)
                 and np.abs(np.einsum('ijk,ik->ij',jac,direction)).max()<1e-8,'Frozen v968 tangent replay')
    center_pose = frozen['ik']['pose']['full']['rms_bounds_rad'][1]
    measured = small['full_pose_outer_vs_center_rad']
    pair.require(abs(center_pose-verification['center_pose_rms_change_upper_rad'])<1e-12 and
                 abs(measured-verification['edited_vs_center_geodesic_rms_rad'])<1e-12 and measured>0,
                 'Original pose certificate parity')
    step = prior.STEP*BUDGET_FRACTION*(POSE_CAP-center_pose)/measured
    pair.require(prior.STEP<step<.001,'One frozen bounded extrapolation')
    z = center+step*direction
    for _ in range(CORRECTIONS):
        _,pos = evaluate(z)
        residual = 100*(pos[frames,hand]-center_pos[frames,hand])
        z -= np.einsum('ijk,ik->ij',inverse,residual)
    edited,pos = evaluate(z)
    mat,d3 = physical_edit(edited)
    pair.require(torch.equal(mat[~pose_mask],center_mat[~pose_mask]) and np.array_equal(d3[seam],center_d3[seam]),
                 'Exact seam angles and angular D3')
    wrist_residual = float(100*np.linalg.norm(pos[:,hand]-center_pos[:,hand],axis=1).max())
    pair.require(wrist_residual<=WRIST_TOL,'Actual wrist retraction')
    after = angular_bounds(d3,'four')
    after_old = angular_bounds(d3,'original')
    after_center = angular_bounds(d3,'center')

    def pose_outer(reference):
        values = deps['rotation_log'](reference.transpose(-1,-2)@mat).norm(dim=-1).numpy()
        values[torch.eq(reference,mat).all(dim=-1).all(dim=-1).numpy()] = 0
        return float(np.sqrt(np.square(values).mean()))

    pose_delta = pose_outer(center_mat)
    pose = min(pose_outer(old_mat),center_pose+pose_delta)
    after_small = angular_bounds(d3,'small')
    wrist_old,wrist_four,wrist = (value[:,hand]*100 for value in (pos_original,four_pos,pos))
    d_world = [np.diff(value/100,n=3,axis=0)/metric.DT**3 for value in (wrist_old,wrist_four,wrist)]
    pair.require(np.array_equal(d_world[0][seam],d_world[2][seam]) and
                 np.array_equal(wrist_old[~pose_mask],wrist[~pose_mask]),'Exact seam wrist position and D3')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    world = prior.prior.prior.world
    wrist_bound = world.compare(d_world[2][inner],d_world[1][inner],radius,np)['bounds']
    wrist_bound_old = world.compare(d_world[2][inner],d_world[0][inner],radius,np)['bounds']
    positions = {}
    for key,motion in trajectories.items():
        aa = (motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        positions[key] = fk(aa,skeleton)[2][:,hand]*100
    position_four = prior.prior.prior.scale_screen.position_change({**positions,RIGHT:wrist_four},wrist,pose_mask,published,np)
    position_old = prior.prior.prior.scale_screen.position_change(positions,wrist,pose_mask,published,np)
    amplitude = {}
    for start,stop in ((40,50),(0,60)):
        i,j = (value+start for value in np.triu_indices(stop-start,1))
        lengths = [np.linalg.norm(value[i]-value[j],axis=1) for value in (wrist_old,wrist_four,wrist)]
        peaks = [float(value.max()) for value in lengths]
        rms = [float(np.sqrt(np.square(value).mean())) for value in lengths]
        pair.require(max(peaks)-min(peaks)<1e-9 and
                     min(rms)>anchors[935]['rows'][f'{start}:{stop}']['right']['target_interval_cm'][1],'Frozen amplitude regime')
        amplitude[f'{start}:{stop}'] = dict(vs_four_cm=rms[2]-rms[1],vs_original_cm=rms[2]-rms[0],peak_cm=peaks[2])
    correction = (original_hand.inv()*rotation.from_rotvec(edited[frames,hand_id])).as_rotvec()
    joint_max = max(np.linalg.norm(z.reshape(4,2,3),axis=2).max(),np.linalg.norm(correction,axis=1).max())
    wrist_max = float(np.linalg.norm(wrist-wrist_old,axis=1).max())
    keeps_gates = bool(joint_max<=.02 and wrist_max<=.2 and pose<=POSE_CAP and wrist_bound[1]<=0
                      and amplitude['40:50']['vs_four_cm']<0)
    return dict(center_bounds_rad2_s6=center_bounds,small_step_bounds_rad2_s6=small_bounds,
                frozen_direction=direction.tolist(), step_rad=float(step), budget_fraction=BUDGET_FRACTION,
                wrist_jacobian_min_singular_cm_rad=float(sigma.min()), joint_increments_rad=z.reshape(4,2,3).tolist(),
                hand_correction_rotvec_rad=correction.tolist(),max_joint_increment_rad=float(joint_max),
                angular_d3_vs_four_rad2_s6=after,angular_d3_vs_original_rad2_s6=after_old,
                angular_d3_vs_center_rad2_s6=after_center,angular_d3_vs_small_rad2_s6=after_small,
                upper_reduction_from_center_rad2_s6=center_bounds[1]-after[1],
                upper_reduction_from_small_rad2_s6=small_bounds[1]-after[1],
                full_pose_upper_vs_original_rad=pose, full_pose_direct_outer_vs_original_rad=pose_outer(old_mat),full_pose_outer_vs_four_rad=pose_outer(four_mat),
                full_pose_outer_vs_center_rad=pose_delta,
                wrist_residual_cm=wrist_residual,max_wrist_displacement_cm=wrist_max,
                max_node_displacement_cm=float(100*np.linalg.norm(pos-pos_original,axis=-1).max()),
                wrist_d3_vs_four_m2_s6=wrist_bound,wrist_d3_vs_original_m2_s6=wrist_bound_old,
                wrist_position_vs_four_cm2=position_four,wrist_position_vs_original_cm2=position_old,
                amplitude=amplitude,exact_seams=True,face_untouched=True,
                hypothesis_supported=keeps_gates and after[1]<small_bounds[1],keeps_gates=keeps_gates)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v968 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_fourfold_angular_d3_pose_budget.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=.001, max_joint_increment_rad=.02, wrist_residual_cap_cm=WRIST_TOL,
        differentiation_step_rad=DIFF_STEP, previous_step_rad=prior.STEP, budget_fraction=BUDGET_FRACTION,
        correction_iterations=CORRECTIONS, pose_certificate=state['pose_gate_verification'],
        hypothesis='One larger step based on the v967 pose margin reduces the worst-case angular D3 difference beyond v968 and preserves all frozen gates.',
        controls='Use the v968 tangent and 90 percent of the remaining v967 pose allowance at the v968 measured pose per radian. Retract once, verify actual pose and compare directly with v968, v967 and fourfold.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {968:state}
        for version in range(967,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,950,967,968)}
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
        verification = med.bound_json(state['pose_gate_verification'])
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps, verification)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FOURFOLD_ANGULAR_D3_POSE_BUDGET', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
