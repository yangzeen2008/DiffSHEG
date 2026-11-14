"""Restore world hand orientation after the isolated frame-46 forearm edit."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_proximal_factorial as proximal

base = proximal.previous
prior, pair, med = base.prior, base.pair, base.med
OUT = base.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_forearm_hand_orientation_lock_LOCAL_20261113_v1'
SOURCE = proximal.OUT / 'final_state.json'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_FOREARM_HAND_ORIENTATION_LOCK'
FRAME = 46
TOL = 1e-12
LIMIT = 45


def analyze(first, second, stats, skeleton, anchors, last, metric, deps):
    from assets import c010_e9_right_history_world_wrist_seam_localization as wrist_bound

    np, torch, rotation, fk = (deps[key] for key in ('np', 'torch', 'Rotation', 'fk'))
    mean, dev, std = stats
    names = deps['names']
    arm = list(deps['groups'](names)[0]['right_arm'])
    nodes = skeleton['joint_nodes']
    shoulder, root, elbow, wrist = [nodes[j] for j in arm]
    left = nodes[names.index('LHand')]
    hand_parent = skeleton['nodes'][wrist]['parent']
    shoulder_parent = skeleton['nodes'][root]['parent']
    forearm_id, hand_id = arm[-2:]
    forearm_cols, hand_cols = (slice(3*j, 3*j+3) for j in (forearm_id, hand_id))

    def geometry(motion):
        return fk((motion[:, :141]*std+mean).reshape(60, 47, 3), skeleton)

    before = first.copy()
    before[FRAME, forearm_cols] = second[FRAME, forearm_cols]
    pair.require(pair.array_hash(first) == last['cells']['00']['hash'] and
                 pair.array_hash(before) == last['cells']['01']['hash'], 'Exact v1018 controls')
    base_local, base_world, base_pos = geometry(first)
    _, before_world, before_pos = geometry(before)
    basis = fk.__globals__['C']
    raw_hand = basis.T @ (before_world[FRAME, hand_parent].T @ base_world[FRAME, wrist]) @ basis
    locked = before.copy()
    locked[FRAME, hand_cols] = (rotation.from_matrix(raw_hand).as_rotvec()-mean[hand_cols])/std[hand_cols]
    diff_mask = locked != before
    pair.require(np.flatnonzero(diff_mask.any(axis=1)).tolist() == [FRAME] and
                 np.flatnonzero(diff_mask.any(axis=0)).tolist() == list(range(hand_cols.start, hand_cols.stop)),
                 'Only frame 46 hand local values changed')
    lock_local, lock_world, lock_pos = geometry(locked)
    orientation_residual = float(np.max(np.abs(lock_world[:, wrist]-base_world[:, wrist])))
    pair.require(orientation_residual <= TOL and np.array_equal(before_pos[:, [shoulder, root, elbow, wrist, left]],
                 lock_pos[:, [shoulder, root, elbow, wrist, left]]) and
                 np.array_equal(base_pos[:, elbow], lock_pos[:, elbow]) and
                 np.array_equal(before_world[:, shoulder_parent], lock_world[:, shoulder_parent]) and
                 np.array_equal(first[:, 141:], locked[:, 141:]), 'Locked hand orientation and fixed upstream tracks')
    descendants = {wrist}
    for idx, node in enumerate(skeleton['nodes']):
        if node['parent'] in descendants:
            descendants.add(idx)
    fingers = sorted(descendants - {wrist})
    pair.require(len(fingers) == 28, 'Exact distal nodes')
    delta = lock_pos-base_pos
    translation_residual = float(np.max(np.abs(delta[:, fingers]-delta[:, wrist:wrist+1])))
    pair.require(translation_residual <= TOL and
                 np.max(np.abs(lock_world[:, fingers]-base_world[:, fingers])) <= TOL,
                 'Locked hand descendants inherit wrist translation')
    masks = {order: {k:v.numpy() for k,v in deps['support']('cold_start',order)['masks'].items()} for order in range(4)}
    inner, seam = (masks[3][key] for key in ('interior', 'seam'))
    pair.require(inner.sum() == 48 and masks[0]['interior'].sum() == 57, 'Frozen supports')

    def diff(points, order):
        return np.diff(points, n=order, axis=0)/metric.DT**order

    pos = dict(v973=base_pos, forearm=before_pos, locked=lock_pos)
    motions = dict(v973=first, forearm=before, locked=locked)
    selected = [elbow, wrist, *fingers]
    rows = {}
    for order in (1,2,3):
        vectors = {key:diff(value[:, selected], order) for key,value in pos.items()}
        edge = masks[order]['seam']
        pair.require(all(np.array_equal(value[edge], vectors['v973'][edge]) for value in vectors.values()),
                     'Exact Cartesian seams')
        norms = {key:np.linalg.norm(v[masks[order]['interior']], axis=-1) for key,v in vectors.items()}
        rms = {key:np.sqrt(np.square(v).mean(axis=0)) for key,v in norms.items()}
        peaks = {key:v.max(axis=0) for key,v in norms.items()}
        pair.require(np.allclose(rms['forearm'], last['cells']['01']['derivatives'][str(order)]['rms'],
                     atol=1e-10, rtol=0), 'Exact v1018 Cartesian parity')
        rows[str(order)] = {}
        for key in ('forearm','locked'):
            change, peak = rms[key]-rms['v973'], peaks[key]-peaks['v973']
            rows[str(order)][key] = dict(elbow_rms_delta=float(change[0]), wrist_rms_delta=float(change[1]),
                finger_rms_delta=change[2:].tolist(), fingers_increased=int((change[2:]>1e-9).sum()),
                worst_finger_rms_delta=float(change[2:].max()), best_finger_rms_delta=float(change[2:].min()),
                elbow_peak_delta=float(peak[0]), wrist_peak_delta=float(peak[1]),
                fingers_peak_increased=int((peak[2:]>1e-9).sum()))
    pair.require(rows['3']['forearm']['fingers_increased']==26, 'Published v1018 D3 regression count')
    local, angular = {}, {}
    for key, motion in motions.items():
        mat, face = deps['physical'](torch.from_numpy(motion[None]), mean_axis_angle=mean,
            std_axis_angle=dev, face_mean=np.zeros(51), face_std=np.ones(51))
        local[key] = mat[0][:, arm]
        angular[key] = deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]
        pair.require(np.array_equal(angular[key][seam], angular['v973'][seam]), 'Exact angular seams')
    pair.require(pair.file_hash(prior.scores.SCORES)==prior.scores.SCORE_SHA, 'Exact published score source')
    score = med.bound_json(prior.joint.read(prior.scores.SCORES)['result'])['results']['04000']['oracle_packet']
    energy = score['self_motion']['gesture_jerk/interior/right_arm']['target_energy']
    bounds = {}
    for ref, key in (('v973','forearm'),('v973','locked'),('forearm','locked')):
        a,b = [angular[k][inner].ravel()/np.sqrt(48*len(arm)) for k in (ref,key)]
        center = float(b@b-a@a)
        half = float(2*np.sqrt(energy)*np.linalg.norm(b-a))
        r,c = local[ref],local[key]
        angle = deps['rotation_log'](r.transpose(-1,-2) @ c).norm(dim=-1).numpy()
        angle[torch.eq(r,c).all(dim=-1).all(dim=-1).numpy()] = 0
        pose = float(np.sqrt(np.square(angle).mean()))
        bounds[f'{ref}_to_{key}'] = dict(angular_target_mse_outer_rad2_s6=[center-half, center+half],
            pose_target_rms_outer_rad=[-pose-TOL,pose+TOL], max_local_rotation_change_rad=float(angle.max()))

    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    old_d3, new_d3 = [diff(value[:,wrist],3)[inner] for value in (base_pos,lock_pos)]
    position_delta = float(np.linalg.norm(delta[masks[0]['interior'],wrist])*100/np.sqrt(57))
    correction = float((rotation.from_matrix(base_local[FRAME,wrist]).inv() *
                        rotation.from_matrix(lock_local[FRAME,wrist])).magnitude())
    energies = {}
    for name,old,new in (
            ('world',base_pos[:,wrist],lock_pos[:,wrist]),
            ('relative',base_pos[:,wrist]-base_pos[:,root],lock_pos[:,wrist]-lock_pos[:,root]),
            ('rotating',np.einsum('ti,tij->tj',base_pos[:,wrist]-base_pos[:,root],base_world[:,shoulder_parent]),
                        np.einsum('ti,tij->tj',lock_pos[:,wrist]-lock_pos[:,root],base_world[:,shoulder_parent]))):
        a,b = [float(np.square(diff(track,3)[inner]).sum()) for track in (old,new)]
        energies[name] = dict(energy_delta=b-a, rms_delta=float(np.sqrt(b/48)-np.sqrt(a/48)))
        pair.require(abs(b-a-last['contrasts']['forearm_only']['wrist_energy_delta'][name])<1e-8,
                     'Wrist D3 benefit preserved')
    return dict(
        prediction_hashes={key:pair.array_hash(value) for key,value in motions.items()},
        orientation_residual=orientation_residual, translation_residual_m=translation_residual,
        locked_hand_local_change_rad=correction, locked_hand_normalized=locked[FRAME,hand_cols].tolist(),
        descendant_names=[skeleton['nodes'][i]['name'] for i in fingers],
        derivative_costs=rows, wrist_energies=energies,
        preserved_amplitude_error_delta_cm=last['contrasts']['forearm_only']['amplitude_error_delta_cm'],
        preserved_coordination_proxies=last['cells']['01']['coordination_proxies'],
        wrist_d3_mse_delta_m2_s6=wrist_bound.compare(new_d3,old_d3,radius,np)['bounds'],
        wrist_position_target_rms_outer_cm=[-position_delta-TOL,position_delta+TOL],
        pose_and_angular_bounds=bounds, fixed_seams=True, fixed_face=True,
        hypothesis_supported=rows['3']['locked']['fingers_increased']<rows['3']['forearm']['fingers_increased'],
        naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN', exact_transfer='UNKNOWN',
        hybrid_original_pose_gate='UNKNOWN', original_neural_final_rng_flags='UNKNOWN_PRESERVED')


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric
    state = prior.joint.read(SOURCE)
    pair.require(pair.file_hash(prior.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Current unit and no active model')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=prior.admission.digest(SOURCE),
        implementation=prior.admission.digest(Path(__file__)),case='04000/1234',frame=FRAME,
        controls=['v973','exact v1018 forearm-only','forearm-only plus v973 world hand orientation'],
        hypothesis='Restoring world hand orientation reduces the number of D3 RMS increases relative to v973 while preserving wrist and elbow tracks.',
        support='60 frames, 48 interior D3 endpoints, all 28 wrist descendants',
        quality_costs='Cartesian D1-D3 and peaks, wrist amplitude, position and D3 target bounds, pose and angular D3 target outer bounds, hand angles, face, seams, and inherited unchanged wrist/face proxies',
        orientation_matrix_tolerance=TOL, cpu_threads=1,gpu=False,limit_seconds=LIMIT,
        stop='Stop on binding, scope, parity, orientation, support, RNG or time failure.',
        recovery='Keep existing claim, result or STOP; do not duplicate a running unit.',**proximal.COUNTS))
    try:
        last = med.bound_json(state['result'])
        v1017 = med.bound_json(state['source_state'])
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        *inputs, _ = base.load_inputs(med.bound_json(v1017['source_state']),metric,deps)
        result = analyze(*inputs,last,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU with unchanged RNG')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_FOREARM_HAND_ORIENTATION_LOCK',
                  **result,seconds=round(elapsed,3),**proximal.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__ == '__main__':
    main()
