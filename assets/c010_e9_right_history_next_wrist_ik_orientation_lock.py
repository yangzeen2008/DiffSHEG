"""Restore the original hand orientation on the frozen four-frame IK edit."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_position_target_bound as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'eea7487163928c7a7a67c17ea2d3d383dc35ba97ab7f679f998653a4b7b6cacd'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_orientation_lock_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_ORIENTATION_LOCK'


def analyze(trajectories, stats, skeleton, witness, position_bound, metric, deps):
    np, torch, rotation = deps['np'], deps['torch'], deps['Rotation']
    names = deps['names']
    joints = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    motion = trajectories[RIGHT].astype(np.float64)
    original = (motion[:,:141]*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
    edited = original.copy()
    for frame in FRAMES:
        q = rotation.from_rotvec(edited[frame,joints])
        delta = np.asarray(witness['frames'][str(frame)]['local_increment_rad'])
        edited[frame,joints] = (q*rotation.from_rotvec(delta)).as_rotvec()
    fk = deps['fk']
    _, world_base, pos_base = fk(original,skeleton)
    local_ik, world_ik, pos_ik = fk(edited,skeleton)
    locked = edited.copy()
    frames = list(FRAMES)
    hand_rot = local_ik[frames,hand]
    # Undo the ancestor change in the existing model-space local coordinates.
    local_world_base = world_base[frames,hand]
    local_world_ik = world_ik[frames,hand]
    # FK returns conjugated world rotations. Retrieve its frozen basis and undo conjugation.
    basis = fk.__globals__['C']
    world_relative = local_world_ik.transpose(0,2,1)@local_world_base
    locked[frames,hand_id] = rotation.from_matrix(hand_rot@basis.T@world_relative@basis).as_rotvec()
    _, world_lock, pos_lock = fk(locked,skeleton)
    pair.require(np.array_equal(pos_ik[:,hand],pos_lock[:,hand]), 'Wrist position is exact after hand compensation')
    pair.require(np.allclose(world_lock[:,hand],world_base[:,hand],rtol=0,atol=1e-12), 'Original hand orientation restored')
    fixed = np.ones(60,dtype=bool)
    fixed[frames] = False
    pair.require(np.array_equal(locked[fixed],original[fixed]) and
                 np.array_equal(locked[:,joints],edited[:,joints]), 'Frozen frames and two upstream edits')

    fingers = deps['groups'](names)[0]['right_fingers']
    finger_nodes = [skeleton['joint_nodes'][index] for index in fingers]
    pair.require(len(finger_nodes)>0, 'Original right finger group')
    shift = pos_lock[:,hand]-pos_base[:,hand]
    translation_error = pos_lock[:,finger_nodes]-pos_base[:,finger_nodes]-shift[:,None]
    pair.require(np.linalg.norm(translation_error,axis=-1).max()<1e-12, 'Locked fingers move by the wrist translation')
    pos = {}
    for name, world, positions in (('ik',world_ik,pos_ik),('locked',world_lock,pos_lock)):
        d = np.linalg.norm(positions-pos_base,axis=-1)*100
        fingers_d = d[:,finger_nodes]
        turn = (rotation.from_matrix(world_base[:,hand]).inv()*rotation.from_matrix(world[:,hand])).magnitude()
        pos[name] = dict(max_hand_turn_deg=float(np.degrees(turn.max())),
            max_finger_shift_cm=float(fingers_d.max()),rms_finger_shift_cm=float(np.sqrt(np.square(fingers_d).mean())),
            max_skeleton_shift_cm=float(d.max()))

    def physical_d3(aa):
        proposal = motion.copy()
        for frame in FRAMES:
            for index in (*joints,hand_id):
                if np.array_equal(aa[frame,index],original[frame,index]):
                    continue
                dims = slice(3*index,3*(index+1))
                proposal[frame,dims] = (aa[frame,index]-stats[0][dims])/np.maximum(stats[1][dims],.01)
        physical, face = deps['physical'](torch.from_numpy(proposal[None]),mean_axis_angle=stats[0],
            std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        angular, _ = deps['temporal'](physical,face,metric.DT)
        return angular[2][0].numpy()

    original_d3,ik_d3,lock_d3 = map(physical_d3,(original,edited,locked))
    masks = {k:v.numpy() for k,v in deps['support']('cold_start',3)['masks'].items()}
    pair.require(np.array_equal(original_d3[masks['seam']],lock_d3[masks['seam']]) and
                 np.array_equal(ik_d3[masks['seam']],lock_d3[masks['seam']]), 'All seam angular D3 vectors exact')
    arm = deps['groups'](names)[0]['right_arm']
    angle_rows = {}
    for label, group in (('right_arm',list(arm)),('right_hand',[hand_id])):
        angle_rows[label] = {}
        for region, mask in masks.items():
            a,b,c = (d3[mask][:,group] for d3 in (original_d3,ik_d3,lock_d3))
            energy = [float(np.square(x).sum(-1).mean()) for x in (a,b,c)]
            angle_rows[label][region] = dict(ik_minus_original_rad2_s6=energy[1]-energy[0],
                lock_minus_original_rad2_s6=energy[2]-energy[0],lock_minus_ik_rad2_s6=energy[2]-energy[1],
                lock_minus_ik_vector_rms_rad_s3=float(np.sqrt(np.square(c-b).sum(-1).mean())))
    corrections = (rotation.from_rotvec(original[frames,hand_id]).inv()*
                   rotation.from_rotvec(locked[frames,hand_id])).as_rotvec()
    pair.require(np.isclose(angle_rows['right_arm']['interior']['ik_minus_original_rad2_s6'],
                 witness['angular_d3']['right_arm']['interior']['self_energy_difference_rad2_s6'],rtol=1e-11,atol=1e-8),
                 'v950 native angular delta parity')
    return dict(pose=pos,angular_d3=angle_rows,hand_correction_rotvec_rad=corrections.tolist(),
                max_local_hand_correction_deg=float(np.degrees(np.linalg.norm(corrections,axis=1).max())),
                wrist_exact=True,angular_seams_exact=True,
                wrist= witness['wrist'],wrist_target_position_bounds=position_bound['rows'],
                wrist_interior_d3_error_change_bounds_m2_s6=witness['interior_wrist_d3_difference']['bounds'],
                hypothesis_supported=pos['locked']['max_finger_shift_cm']<pos['ik']['max_finger_shift_cm'],
                scope='Exact FK replay for one original diagnostic skeleton and fixed four-frame IK target.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v953 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_orientation_lock.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), orientation_tolerance_rad=1e-10,
        hypothesis='Exact world hand orientation compensation preserves the frozen wrist trajectory and strictly reduces maximum right finger position displacement versus the uncompensated IK edit.',
        controls='Replay frozen v950 increments; change only four local hand rotations to match original world orientation, then compare FK, wrist and local angular D3.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        previous_result = med.bound_json(state['result'])
        v950 = med.bound_json(state['source_state'])
        for _ in range(2):
            v950 = med.bound_json(v950['source_state'])
        witness = med.bound_json(v950['result'])
        previous = state
        for _ in range(38):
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
        result = analyze(trajectories, stats, skeleton, witness, previous_result, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_ORIENTATION_LOCK', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
