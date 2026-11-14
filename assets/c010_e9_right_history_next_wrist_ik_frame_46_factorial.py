"""Isolate the final edited frame on two fixed right-arm backgrounds."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_wrist_d3_endpoint_robustness as prior

ROOT, pair, med = prior.ROOT, prior.pair, prior.med
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_factorial_LOCAL_20261113_v1'
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_wrist_d3_edited_frame_support_LOCAL_20261113_v1/final_state.json'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_FACTORIAL'
CELLS = ('00', '01', '10', '11')
LIMIT = 45


def load_inputs(state, metric, deps):
    np = deps['np']
    versions = {1016: state}
    for version in range(1015, 934, -1):
        versions[version] = med.bound_json(versions[version + 1]['source_state'])
    anchors = {v: med.bound_json(versions[v]['result']) for v in (935, 936, 1007, 1011, 1014)}
    previous = versions[935]
    for _ in range(20):
        previous = med.bound_json(previous['source_state'])
    evidence = med.bound_json(previous['claim'])['evidence']
    history = med.bound_json(evidence['history_tradeoff']['state'])
    for _ in range(30):
        history = med.bound_json(history['source_state'])
    receipt = med.bound_json(history['right_history_receipt'])
    right = np.load(pair.read_bound(history['right_history_capture']), allow_pickle=False)
    audit = med.bound_json(evidence['history']['evidence'])
    pair.require(audit['capture'] == receipt and pair.array_hash(right) == receipt['committed_sha256'],
                 'Exact open right-history prediction')
    mean, dev = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                 bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
    std = np.maximum(dev, .01)
    info = pair.admission()
    skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
    first = np.load(pair.read_bound(state['sidecar_artifacts']['reference_float64.npy']), allow_pickle=False)
    second = right.astype(np.float64)
    updates = np.asarray(anchors[1007]['physical_axis_angle_updates_rad'])
    pair.require(updates.shape == (4, 3, 3) and np.isfinite(updates).all(), 'Exact saved update layout')
    for k, name in enumerate((*prior.JOINTS, 'RHand')):
        i = deps['names'].index(name)
        cols = slice(3*i, 3*(i+1))
        second[list(prior.FRAMES), cols] = (updates[:, k] - mean[cols]) / std[cols]
    hashes = {name: pair.array_hash(value) for name, value in (('v973', first), ('v1007', second))}
    pair.require(hashes == anchors[1014]['prediction_hashes'], 'Exact v973 and v1007 arrays')
    return first, second, (mean, dev, std), skeleton, anchors, hashes


def analyze(first, second, stats, skeleton, anchors, metric, deps):
    from assets import c010_e9_right_history_world_wrist_seam_localization as wrist_bound
    from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as coordination

    np, torch, fk = deps['np'], deps['torch'], deps['fk']
    mean, dev, std = stats
    arm = list(deps['groups'](deps['names'])[0]['right_arm'])
    nodes = skeleton['joint_nodes']
    shoulder, root, elbow, wrist = [nodes[j] for j in arm]
    parent = skeleton['nodes'][root]['parent']
    left = nodes[deps['names'].index('LHand')]
    descendants = {wrist}
    for i, node in enumerate(skeleton['nodes']):
        if node['parent'] in descendants:
            descendants.add(i)
    fingers = sorted(descendants - {wrist})
    pair.require(len(fingers) == 28, 'Exact wrist descendant set')
    active = np.zeros(first.shape, dtype=bool)
    active[np.ix_(list(prior.FRAMES), [3*j+k for j in arm for k in range(3)])] = True
    pair.require(np.array_equal(first[~active], second[~active]), 'Exact edit support')
    only = first.copy()
    only[46] = second[46]
    rest = second.copy()
    rest[46] = first[46]
    motions = dict(zip(CELLS, (first, only, rest, second)))
    support = deps['support']('cold_start', 3)
    inner, seam = (support['masks'][name].numpy() for name in ('interior', 'seam'))
    pair.require(inner.sum() == 48, 'All original 48 endpoints')
    def transform(m):
        return fk((m[:, :141]*std+mean).reshape(60, 47, 3), skeleton)[1:]
    baseline_rot, baseline_pos = transform(first)
    target_radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    pos_mask = deps['support']('cold_start', 0)['masks']['interior'].numpy()
    pair.require(pos_mask.sum() == 57, 'Original position support')
    pair.require(pair.file_hash(prior.scores.SCORES) == prior.scores.SCORE_SHA, 'Exact public score source')
    score_state = prior.joint.read(prior.scores.SCORES)
    score = med.bound_json(score_state['result'])['results']['04000']
    angular_target_energy = score['oracle_packet']['self_motion']['gesture_jerk/interior/right_arm']['target_energy']

    def derivatives(points, order):
        return np.diff(points, n=order, axis=0) / metric.DT**order

    rows, vectors = {}, {}
    for key, motion in motions.items():
        rotation, pos = transform(motion)
        pair.require(np.array_equal(rotation[:, parent], baseline_rot[:, parent]) and
                     np.array_equal(pos[:, [root, left, shoulder]], baseline_pos[:, [root, left, shoulder]]) and
                     np.array_equal(motion[:, 141:], first[:, 141:]), 'Exact shared shoulders, left wrist and face')
        rel = pos[:, wrist] - pos[:, root]
        coordinates = dict(world=pos[:, wrist], relative=rel,
                           rotating=np.einsum('ti,tij->tj', rel, baseline_rot[:, parent]))
        d3 = {name: derivatives(points, 3) for name, points in coordinates.items()}
        local, face = deps['physical'](torch.from_numpy(motion[None]), mean_axis_angle=mean,
                std_axis_angle=dev, face_mean=np.zeros(51), face_std=np.ones(51))
        angular = deps['temporal'](local, face, metric.DT)[0][2][0].numpy()[:, arm]
        vectors[key] = dict(d3=d3, pos=pos, local=local[0][:, arm], angular=angular)
        derivatives_by_order = {}
        for order in (1, 2, 3):
            masks = deps['support']('cold_start', order)['masks']
            selected = pos[:, [elbow, wrist, *fingers]]
            vector = derivatives(selected, order)
            pair.require(np.array_equal(vector[masks['seam'].numpy()],
                           derivatives(baseline_pos[:, [elbow, wrist, *fingers]], order)[masks['seam'].numpy()]),
                           'Fixed Cartesian seams')
            norms = np.linalg.norm(vector[masks['interior'].numpy()], axis=-1)
            derivatives_by_order[str(order)] = dict(rms=np.sqrt(np.square(norms).mean(axis=0)).tolist(),
                                                    peak=norms.max(axis=0).tolist())
        amplitude, proxies = {}, {}
        for start, stop in ((40, 50), (0, 60)):
            i, j = np.triu_indices(stop-start, 1)
            distances = 100*np.linalg.norm(pos[j+start, wrist]-pos[i+start, wrist], axis=1)
            span = f'{start}:{stop}'
            target = anchors[935]['rows'][span]['right']['target_interval_cm']
            rms = float(np.sqrt(np.square(distances).mean()))
            pair.require(rms > target[1], 'Wrist amplitude remains above common target interval')
            amplitude[span] = dict(rms_cm=rms, peak_cm=float(distances.max()), target_interval_cm=target,
                                   abs_error_interval_cm=[rms-target[1], rms-target[0]])
            right_speed = np.linalg.norm(derivatives(pos[start:stop, wrist], 1), axis=1)
            partner = dict(left_speed=np.linalg.norm(derivatives(pos[start:stop, left], 1), axis=1),
                           face_speed=np.linalg.norm(derivatives(motion[start:stop, 141:], 1), axis=1))
            proxies[span] = {name: coordination.relation(right_speed, signal, 0, True, np)['coefficient']
                             for name, signal in partner.items()}
        rows[key] = dict(hash=pair.array_hash(motion), amplitude=amplitude, coordination_proxies=proxies,
                         derivative_metrics=derivatives_by_order,
                         wrist_energy={name: float(np.square(vec[inner]).sum()) for name, vec in d3.items()})
    for key in CELLS[1:]:
        for name in vectors['00']['d3']:
            pair.require(np.array_equal(vectors[key]['d3'][name][seam], vectors['00']['d3'][name][seam]),
                         'Fixed coordinate wrist D3 seams')
        pair.require(np.array_equal(vectors[key]['angular'][seam], vectors['00']['angular'][seam]), 'Fixed angular seams')
    for name, expected in anchors[1014]['coordinate_results'].items():
        observed = rows['11']['wrist_energy'][name] - rows['00']['wrist_energy'][name]
        pair.require(abs(observed - expected['total_energy_delta']) < 1e-8, 'Original wrist D3 energy parity')
    for span, expected in anchors[1011]['amplitude_rms_cm'].items():
        pair.require(np.allclose([rows[k]['amplitude'][span]['rms_cm'] for k in ('00', '11')],
                                 expected, atol=1e-10, rtol=0), 'Original amplitude parity')

    def compare(before, after):
        a, b = rows[before], rows[after]
        x, y = vectors[before], vectors[after]
        angle = deps['rotation_log'](x['local'].transpose(-1,-2) @ y['local']).norm(dim=-1).numpy()
        angle[torch.eq(x['local'], y['local']).all(dim=-1).all(dim=-1).numpy()] = 0
        pose = float(np.sqrt(np.square(angle).mean()))
        xa, ya = [v['angular'][inner].ravel()/np.sqrt(48*len(arm)) for v in (x, y)]
        angular_center = float(ya@ya-xa@xa)
        angular_half = float(2*np.sqrt(angular_target_energy)*np.linalg.norm(ya-xa))
        position_dist = float(np.linalg.norm((y['pos']-x['pos'])[pos_mask, wrist])*100/np.sqrt(57))
        result = dict(
            wrist_d3_mse_delta_m2_s6=wrist_bound.compare(y['d3']['world'][inner], x['d3']['world'][inner], target_radius,np)['bounds'],
            angular_d3_mse_outer_rad2_s6=[angular_center-angular_half, angular_center+angular_half],
            pose_target_rms_delta_outer_rad=[-pose-1e-12,pose+1e-12],
            max_local_joint_delta_rad=float(angle.max()),
            position_prediction_rms_delta_cm=position_dist,
            amplitude_error_delta_cm={span:b['amplitude'][span]['rms_cm']-v['rms_cm'] for span,v in a['amplitude'].items()},
            cartesian={})
        # The distance also bounds the common-target position RMS difference.
        result['position_target_rms_delta_outer_cm'] = [-position_dist-1e-12, position_dist+1e-12]
        for order, source in a['derivative_metrics'].items():
            target = b['derivative_metrics'][order]
            delta = np.asarray(target['rms'])-source['rms']
            peak = np.asarray(target['peak'])-source['peak']
            result['cartesian'][order] = dict(elbow_rms_delta=float(delta[0]), wrist_rms_delta=float(delta[1]),
                                             elbow_peak_delta=float(peak[0]), wrist_peak_delta=float(peak[1]),
                                             fingers_rms_increased=int(np.count_nonzero(delta[2:]>1e-9)),
                                             fingers_peak_increased=int(np.count_nonzero(peak[2:]>1e-9)))
        return result

    contrasts = {'frame_on_v973':compare('00','01'), 'frame_on_other_edits':compare('10','11'),
                 'all_edits':compare('00','11')}
    effects = {}
    for name in ('world','relative','rotating'):
        a,b,c,d = (rows[key]['wrist_energy'][name] for key in CELLS)
        effects[name] = dict(on_v973=b-a, on_other_edits=d-c, other_frames_only=c-a,
                             all_edits=d-a, interaction=(d-c)-(b-a))
    return dict(cells=rows, effects=effects, contrasts=contrasts, descendant_names=[skeleton['nodes'][i]['name'] for i in fingers],
                hypothesis_supported=all(effects[k][bg]<-1e-8 for k in ('world','rotating') for bg in ('on_v973','on_other_edits')),
                fixed_face=True, fixed_left_wrist=True, fixed_seams=True,
                actual_coordination='UNKNOWN', actual_naturalness='UNKNOWN', actual_contact='UNKNOWN',
                actual_wrist_target_error='UNKNOWN', full_pose_admission_for_hybrids='UNKNOWN')


def main():
    start = time.monotonic()
    for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[var] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric
    state = prior.joint.read(SOURCE)
    pair.require(pair.file_hash(prior.CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Current unit and no active model')
    OUT.mkdir(exist_ok=False)
    counts = dict(training_steps=0, full_model_calls=0, label_reads=0, quality_rows=0, transfer_bytes=0)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=prior.admission.digest(SOURCE),
        implementation=prior.admission.digest(Path(__file__)), case='04000/1234', focal_frame=46,
        cells=dict(zip(CELLS, ('v973','v973 with frame 46 from v1007','v1007 with frame 46 from v973','v1007'))),
        hypothesis='Frame 46 reduces world and shoulder-rotating wrist D3 energy on both backgrounds.',
        support='All original 48 interior endpoints, matched pose channels, shoulders, seams and face.',
        costs='Amplitude and target interval, Cartesian D1/D2/D3 wrist elbow and descendants, angular and world wrist target bounds, position and pose target outer bounds, zero-lag coordination proxies, unknown naturalness and coordination.',
        limit_seconds=LIMIT, cpu_threads=1, gpu=False, stop='Stop on binding, scope, parity, finite-value, RNG or time failure.',
        recovery='Retain claim, existing result or STOP and do not duplicate the run.', **counts))
    try:
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        *inputs, hashes = load_inputs(state, metric, deps)
        result = analyze(*inputs, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis with unchanged RNG')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_FACTORIAL',
            **result, prediction_hashes=hashes, seconds=round(elapsed,3), **counts))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start,3), retry=False))
        raise


if __name__ == '__main__':
    main()
