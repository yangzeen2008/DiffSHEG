"""Isolate the upper-arm and forearm rotations at frame 46."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_factorial as previous

ROOT, pair, med = previous.ROOT, previous.pair, previous.med
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_proximal_factorial_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_PROXIMAL_FACTORIAL'
SOURCE = previous.OUT / 'final_state.json'
LIMIT = 45
FRAME = 46
EDGES = dict(upper_only=('00', '10'), forearm_only=('00', '01'), both=('00', '11'),
             upper_after_forearm=('01', '11'), forearm_after_upper=('10', '11'))
COUNTS = dict(training_steps=0, full_model_calls=0, label_reads=0, quality_rows=0, transfer_bytes=0)


def analyze(first, second, stats, skeleton, anchors, last, metric, deps):
    from assets import c010_e9_right_history_world_wrist_seam_localization as wrist_bound
    from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as coordination

    np, torch, fk = deps['np'], deps['torch'], deps['fk']
    mean, dev, std = stats
    arm = deps['groups'](deps['names'])[0]['right_arm']
    nodes = skeleton['joint_nodes']
    shoulder, root, elbow, hand = [nodes[j] for j in arm]
    parent = skeleton['nodes'][root]['parent']
    left = nodes[deps['names'].index('LHand')]
    descendants = {hand}
    for i, node in enumerate(skeleton['nodes']):
        if node['parent'] in descendants:
            descendants.add(i)
    fingers = sorted(descendants - {hand})
    pair.require(len(fingers) == 28, 'Frozen hand descendant set')
    columns = [slice(3*j, 3*j+3) for j in arm]
    pair.require(np.array_equal(first[:, columns[0]], second[:, columns[0]]), 'Exact shoulder local rotation')
    motions = {'00': first}
    for key in ('01', '10', '11'):
        motion = first.copy()
        for bit, cols in zip(key, columns[1:3]):
            if bit == '1':
                motion[FRAME, cols] = second[FRAME, cols]
        motions[key] = motion
    active = np.zeros(first.shape, dtype=bool)
    active[FRAME, columns[1].start:columns[2].stop] = True
    pair.require(all(np.array_equal(m[~active], first[~active]) for m in motions.values()),
                 'Only the two declared joint rotations may change')

    def fk_motion(motion):
        return fk((motion[:, :141]*std+mean).reshape(60, 47, 3), skeleton)[1:]

    rotations, positions = zip(*(fk_motion(motion) for motion in motions.values()))
    complete = first.copy()
    complete[FRAME] = second[FRAME]
    pair.require(pair.array_hash(complete) == last['cells']['01']['hash'], 'Exact earlier frame edit')
    _, complete_pos = fk_motion(complete)
    pair.require(np.array_equal(positions[-1][:, [elbow, hand]], complete_pos[:, [elbow, hand]]),
                 'Hand local rotation leaves elbow and wrist positions unchanged')
    pair.require(np.array_equal(positions[1][:, elbow], positions[0][:, elbow]) and
                 np.array_equal(positions[2][:, elbow], positions[3][:, elbow]), 'Forearm cannot move its own node')
    supports = {n: {k: v.numpy() for k, v in deps['support']('cold_start', n)['masks'].items()} for n in range(4)}
    inner, seam = (supports[3][key] for key in ('interior', 'seam'))
    pair.require(inner.sum() == 48 and supports[0]['interior'].sum() == 57, 'Frozen supports')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    prior = previous.prior
    pair.require(pair.file_hash(prior.scores.SCORES) == prior.scores.SCORE_SHA, 'Exact public score source')
    source = prior.joint.read(prior.scores.SCORES)
    packet = med.bound_json(source['result'])['results']['04000']['oracle_packet']
    angular_target_energy = packet['self_motion']['gesture_jerk/interior/right_arm']['target_energy']

    def diff(x, order):
        return np.diff(x, n=order, axis=0) / metric.DT**order

    def rms(x):
        return np.sqrt(np.square(x).mean(axis=0))

    rows, vectors = {}, {}
    selected = [elbow, hand, *fingers]
    for (key, motion), rot, pos in zip(motions.items(), rotations, positions):
        pair.require(np.array_equal(pos[:, [shoulder, root, left]], positions[0][:, [shoulder, root, left]]) and
                     np.array_equal(rot[:, parent], rotations[0][:, parent]), 'Exact shared shoulder and left wrist')
        relative = pos[:, hand]-pos[:, root]
        tracks = dict(world=pos[:, hand], relative=relative,
                      rotating=np.einsum('ti,tij->tj', relative, rotations[0][:, parent]))
        d3 = {name: diff(track, 3) for name, track in tracks.items()}
        local, face = deps['physical'](torch.from_numpy(motion[None]), mean_axis_angle=mean,
            std_axis_angle=dev, face_mean=np.zeros(51), face_std=np.ones(51))
        angular = deps['temporal'](local, face, metric.DT)[0][2][0].numpy()[:, arm]
        vectors[key] = dict(d3=d3, angular=angular, local=local[0][:, arm], hand=pos[:, hand], hand_rot=rot[:, hand])
        if key != '00':
            reference = vectors['00']
            pair.require(all(np.array_equal(v[seam], reference['d3'][k][seam]) for k, v in d3.items()) and
                         np.array_equal(angular[seam], reference['angular'][seam]), 'Exact wrist and angular seams')
        kinematics = {}
        for order in (1, 2, 3):
            mask = supports[order]
            derivative = diff(pos[:, selected], order)
            pair.require(np.array_equal(derivative[mask['seam']],
                         diff(positions[0][:, selected], order)[mask['seam']]), 'Exact elbow and hand descendant seams')
            norms = np.linalg.norm(derivative[mask['interior']], axis=-1)
            kinematics[str(order)] = dict(rms=rms(norms).tolist(), peak=norms.max(axis=0).tolist())
        amp, proxy = {}, {}
        for lo, hi in ((40, 50), (0, 60)):
            span = f'{lo}:{hi}'
            i, j = np.triu_indices(hi-lo, 1)
            distances = np.linalg.norm(pos[j+lo, hand]-pos[i+lo, hand], axis=1)*100
            target = anchors[935]['rows'][span]['right']['target_interval_cm']
            value = float(rms(distances))
            pair.require(value > target[1], 'Common amplitude error sign regime')
            amp[span] = dict(rms_cm=value, peak_cm=float(distances.max()),
                             error_interval_cm=[value-target[1], value-target[0]])
            speed = np.linalg.norm(diff(pos[lo:hi, hand], 1), axis=1)
            partners = dict(left=pos[lo:hi, left], face=motion[lo:hi, 141:])
            proxy[span] = {name: coordination.relation(speed, np.linalg.norm(diff(x, 1), axis=1),
                                                       0, True, np)['coefficient'] for name, x in partners.items()}
        rows[key] = dict(hash=pair.array_hash(motion), amplitude=amp, coordination_proxies=proxy,
                         derivatives=kinematics,
                         energy={name: float(np.square(v[inner]).sum()) for name, v in d3.items()})
    for name in vectors['00']['d3']:
        effect = rows['11']['energy'][name]-rows['00']['energy'][name]
        pair.require(abs(effect-last['effects'][name]['on_v973']) < 1e-8, 'v1017 wrist effect parity')
    pair.require(abs(rows['11']['derivatives']['3']['rms'][0]-last['cells']['01']['derivative_metrics']['3']['rms'][0]) < 1e-10,
                 'v1017 elbow D3 parity')

    def compare(before, after):
        a, b = rows[before], rows[after]
        x, y = vectors[before], vectors[after]
        angle = deps['rotation_log'](x['local'].transpose(-1,-2) @ y['local']).norm(dim=-1).numpy()
        angle[torch.eq(x['local'], y['local']).all(dim=-1).all(dim=-1).numpy()] = 0
        pose = float(rms(angle.ravel()))
        hand_angle = float((deps['Rotation'].from_matrix(x['hand_rot'][FRAME]).inv() *
                            deps['Rotation'].from_matrix(y['hand_rot'][FRAME])).magnitude())
        xa, ya = [v['angular'][inner].ravel()/np.sqrt(48*len(arm)) for v in (x, y)]
        angular_center = float(ya@ya-xa@xa)
        angular_half = float(2*np.sqrt(angular_target_energy)*np.linalg.norm(ya-xa))
        position_dist = float(np.linalg.norm((y['hand']-x['hand'])[supports[0]['interior']])*100/np.sqrt(57))
        cartesian = {}
        for order, ref in a['derivatives'].items():
            cand = b['derivatives'][order]
            change = np.asarray(cand['rms'])-ref['rms']
            peak = np.asarray(cand['peak'])-ref['peak']
            cartesian[order] = dict(elbow_rms_delta=float(change[0]), wrist_rms_delta=float(change[1]),
                elbow_peak_delta=float(peak[0]), wrist_peak_delta=float(peak[1]),
                fingers_rms_increased=int(np.count_nonzero(change[2:]>1e-9)),
                fingers_peak_increased=int(np.count_nonzero(peak[2:]>1e-9)))
        return dict(
            wrist_energy_delta={name:value-a['energy'][name] for name,value in b['energy'].items()},
            wrist_d3_mse_delta_m2_s6=wrist_bound.compare(y['d3']['world'][inner], x['d3']['world'][inner], radius, np)['bounds'],
            angular_d3_mse_outer_rad2_s6=[angular_center-angular_half, angular_center+angular_half],
            pose_target_rms_delta_outer_rad=[-pose-1e-12, pose+1e-12],
            max_local_joint_change_rad=float(angle.max()), hand_world_rotation_change_rad=hand_angle,
            position_target_rms_delta_outer_cm=[-position_dist-1e-12, position_dist+1e-12],
            amplitude_error_delta_cm={key: value['rms_cm']-a['amplitude'][key]['rms_cm'] for key,value in b['amplitude'].items()},
            cartesian=cartesian)

    contrasts = {key:compare(*edge) for key,edge in EDGES.items()}
    interaction = {name:contrasts['forearm_after_upper']['wrist_energy_delta'][name]-
                   contrasts['forearm_only']['wrist_energy_delta'][name] for name in rows['00']['energy']}
    return dict(cells=rows, contrasts=contrasts, wrist_energy_interaction=interaction,
                elbow_forearm_exact=True, fixed_face=True, fixed_seams=True, fixed_hand_local=True,
                hypothesis_supported=all(contrasts[key]['wrist_energy_delta']['world']<0
                                         for key in ('forearm_only', 'forearm_after_upper')) and
                    abs(contrasts['forearm_only']['wrist_energy_delta']['world']) >
                    abs(contrasts['upper_only']['wrist_energy_delta']['world']) and
                    contrasts['upper_only']['cartesian']['3']['elbow_rms_delta']>0,
                actual_coordination='UNKNOWN', actual_naturalness='UNKNOWN', actual_contact='UNKNOWN',
                hybrid_pose_admission='UNKNOWN', original_neural_final_rng_flags='UNKNOWN_PRESERVED')


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    state = previous.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(previous.prior.CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Current unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=previous.prior.admission.digest(SOURCE),
        implementation=previous.prior.admission.digest(Path(__file__)), case='04000/1234', frame=FRAME,
        cells=dict(zip(previous.CELLS, ('v973', 'forearm only', 'upper arm only', 'upper arm and forearm'))),
        hypothesis='Forearm lowers world wrist D3 on both backgrounds, has greater isolated absolute effect than upper arm, and upper arm raises elbow D3.',
        controls='One frame; exact v973 shoulder and local hand; all 48 D3 endpoints; exact comparison with the earlier frame-only wrist and elbow.',
        quality_costs='Wrist amplitude error, pose and position outer bounds, angular and wrist target D3 bounds, elbow/wrist/hand-descendant D1-D3 and peaks, world hand orientation, face, seams and zero-lag coordination proxies.',
        cpu_threads=1, gpu=False, limit_seconds=LIMIT,
        stop='Stop on binding, scope, parity, support, numerical, RNG or time failure.',
        recovery='Keep the claimed result or STOP and avoid duplicate runs.', **COUNTS))
    try:
        last = med.bound_json(state['result'])
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        *inputs, hashes = previous.load_inputs(med.bound_json(state['source_state']), metric, deps)
        result = analyze(*inputs, last, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU with unchanged RNG')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_PROXIMAL_FACTORIAL',
            **result, prediction_hashes=hashes, seconds=round(elapsed, 3), **COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
