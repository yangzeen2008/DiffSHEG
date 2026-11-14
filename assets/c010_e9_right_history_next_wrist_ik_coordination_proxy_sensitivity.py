"""Measure target-free wrist and face velocity relations on a frozen pair."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_target_projection_minimal_contract as prior

pair, med, admission = prior.pair, prior.med, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '5f48fb92cc7954942cbf46b6bef445f1a11b01aca52b4017ffdba101292fecf2'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_COORDINATION_PROXY_SENSITIVITY'
INCREMENTS = dict(path='logs/c010_fm_e9_right_history_next_wrist_direction_ik_LOCAL_20261113_v1/result.json',
                  sha256='2033167151729ca6402bb64ff04fc28dcc42252edf41093f59fa6f9a8329444c', bytes=3129)
STATS = dict(path='logs/c010_fm_e9_rhand_history_arm_partition_meta_LOCAL_20261112_v1/right_history_target_free.json',
             sha256='c28337a734050e8bf1ed2a77c46a274090b71b63e9395ca649d8d88f93b5b39c', bytes=4121)
WINDOWS = dict(next_window=(40, 50), full=(0, 60))
LAGS = (-2, -1, 0, 1, 2)
CORRELATION_MARGIN = 0.01
DENOMINATOR_FLOOR = 1e-12
LIMIT = 45


def restore_fourfold(original, scales, skeleton, deps):
    np, rotation, fk = deps['np'], deps['Rotation'], deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in prior.JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    frames = list(prior.FRAMES)
    original = original.astype(np.float64)
    mean, std = scales
    raw = (original[:, :141] * std + mean).reshape(60, 47, 3)
    four = raw.copy()
    rotations = rotation.from_rotvec(raw[np.ix_(frames, ids)].reshape(-1, 3))
    edits = med.bound_json(INCREMENTS)['frames']
    increments = 4 * np.asarray([edits[str(frame)]['local_increment_rad'] for frame in frames])
    four[np.ix_(frames, ids)] = (rotations * rotation.from_rotvec(increments.reshape(-1, 3))).as_rotvec().reshape(4, 2, 3)
    reference = fk(raw, skeleton)[1]
    local, world, _ = fk(four, skeleton)
    basis = fk.__globals__['C']
    correction = world[frames, hand].transpose(0, 2, 1) @ reference[frames, hand]
    four[frames, hand_id] = rotation.from_matrix(local[frames, hand] @ basis.T @ correction @ basis).as_rotvec()
    control = original.copy()
    for idx in (*ids, hand_id):
        dims = slice(3 * idx, 3 * (idx + 1))
        control[frames, dims] = (four[frames, idx] - mean[dims]) / std[dims]
    return control


def relation(a, b, lag, center, np):
    # Positive lag pairs the right wrist at t with its partner at t + lag.
    start, stop = max(0, -lag), len(a) - max(0, lag)
    a, b = a[start:stop], b[start + lag:stop + lag]
    if center:
        a, b = a - a.mean(), b - b.mean()
    energy_a, energy_b = float(np.mean(a * a) if center else np.square(a).sum(-1).mean()), float(
        np.mean(b * b) if center else np.square(b).sum(-1).mean())
    numerator = float(np.mean(a * b) if center else (a * b).sum(-1).mean())
    denominator = float(np.sqrt(energy_a * energy_b))
    return dict(pairs=len(a), first_energy=energy_a, second_energy=energy_b, signed_product=numerator,
                denominator=denominator, coefficient=numerator / denominator if denominator > DENOMINATOR_FLOOR else None)


def compare(control, candidate, scales, skeleton, deps, dt):
    np, fk = deps['np'], deps['fk']
    mean, std = scales
    hand_nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('RHand', 'LHand')]
    points = [fk((motion[:, :141] * std + mean).reshape(60, 47, 3), skeleton)[2][:, hand_nodes]
              for motion in (control, candidate)]
    pair.require(np.array_equal(control[:, 141:], candidate[:, 141:]), 'All 51 face channels fixed')
    pair.require(np.array_equal(points[0][:, 1], points[1][:, 1]), 'Left wrist track fixed')
    position_delta = points[1][:, 0] - points[0][:, 0]
    changed_frames = np.flatnonzero(np.any(position_delta != 0, axis=1)).tolist()
    pair.require(changed_frames == list(prior.FRAMES), 'Right wrist change restricted to four frames')

    face = control[:, 141:]
    windows = {}
    all_rows = []
    for name, (start, stop) in WINDOWS.items():
        face_speed = np.linalg.norm(np.diff(face[start:stop], axis=0) / dt, axis=1)
        velocities = [np.diff(track[start:stop], axis=0) / dt for track in points]
        left_velocity = velocities[0][:, 1]
        left_speed = np.linalg.norm(left_velocity, axis=1)
        right = [value[:, 0] for value in velocities]
        right_speed = [np.linalg.norm(value, axis=1) for value in right]
        series = dict(wrist_vector=(right, left_velocity, False), wrist_speed=(right_speed, left_speed, True),
                      wrist_face_speed=(right_speed, face_speed, True))
        rows = {}
        for key, (variants, partner, center) in series.items():
            rows[key] = {}
            for lag in LAGS:
                base, edit = [relation(value, partner, lag, center, np) for value in variants]
                b, c = base['coefficient'], edit['coefficient']
                delta = c - b if b is not None and c is not None else None
                row = dict(fourfold=base, v973=edit, coefficient_delta=delta, sign_reversal=None if delta is None else b * c < 0)
                rows[key][str(lag)] = row
                all_rows.append(row)
        velocity_delta = right[1] - right[0]
        expected = float(np.sum(velocity_delta * left_velocity, axis=1).mean())
        same_frame = rows['wrist_vector']['0']
        observed = same_frame['v973']['signed_product'] - same_frame['fourfold']['signed_product']
        pair.require(abs(observed - expected) <= 1e-12, 'Same-frame additive wrist cross-product closure')
        windows[name] = dict(rows=rows, frame_interval=[start, stop], derivative_pairs=stop - start - 1,
                             raw_speed_rms_m_s=[float(np.sqrt(np.square(speed).mean())) for speed in right_speed],
                             raw_left_speed_rms_m_s=float(np.sqrt(np.square(left_speed).mean())),
                             raw_face_speed_rms_normalized_s=float(np.sqrt(np.square(face_speed).mean())),
                             same_frame_dot_delta_m2_s2=observed,
                             same_frame_dot_direct_delta_m2_s2=expected)

    primary = {key: windows['next_window']['rows'][key]['0']['coefficient_delta']
               for key in ('wrist_speed', 'wrist_face_speed')}
    primary_supported = any(delta is not None and abs(delta) >= CORRELATION_MARGIN for delta in primary.values())
    return dict(case='04000/1234', windows=windows, lags=LAGS, dt_seconds=dt,
                changed_right_position_frames=changed_frames, face_bitwise_equal=True, left_wrist_track_bitwise_equal=True,
                primary=primary, hypothesis_supported=primary_supported,
                undefined_coefficients=sum(row['coefficient_delta'] is None for row in all_rows),
                sign_reversals=sum(row['sign_reversal'] is True for row in all_rows),
                comparisons=len(all_rows), actual_coordination='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v989')
    state = prior.joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE),
        implementation=admission.digest(ROOT / 'assets/c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity.py'),
        case='04000/1234', prior_projection=state['result'], support=WINDOWS, lags=LAGS,
        controls='Exact v958 fourfold and v973 array identities, shared 51-channel face and left wrist position.',
        hypothesis='At least one next-window zero-lag Pearson velocity-envelope coefficient changes by 0.01 or more.',
        endpoints='Each forward difference and both lag partners must fall within the same fixed analysis window.',
        wrist_vectors='Fixed-root diagnostic FK, vector inner product divided by product of RMS speeds.',
        face_basis='Euclidean speed across 51 normalized prediction channels, channel scales as stored.',
        threshold=CORRELATION_MARGIN, denominator_floor=DENOMINATOR_FLOOR,
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, control, support, algebra, finiteness or wall limit. Keep claim and STOP.',
        recovery='On a technical failure, diagnose against bound inputs before a new output path. No model calls or label fallback.'))
    try:
        frozen = med.bound_json(state['result'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        sources = state['sidecar_artifacts']
        original = np.load(pair.read_bound(sources['base_float32.npy']), allow_pickle=False)
        candidate = np.load(pair.read_bound(sources['reference_float64.npy']), allow_pickle=False)
        audit = med.bound_json(STATS)
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        scales = (stats[0], np.maximum(stats[1], .01))
        info = pair.admission()
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        control = restore_fourfold(original, scales, skeleton, deps)
        pair.require(candidate.shape == control.shape == (60, 192)
                     and np.isfinite(candidate).all() and np.isfinite(control).all()
                     and pair.array_hash(candidate) == frozen['candidate_array_sha256']
                     and pair.array_hash(control) == frozen['fourfold_array_sha256'], 'Both v989 prediction identities')
        result = compare(control, candidate, scales, skeleton, deps, metric.DT)
        elapsed = time.monotonic() - start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_COORDINATION_PROXY_SENSITIVITY',
            **result, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
