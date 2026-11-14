"""Audit distal hand translation and derivative costs for a frozen prediction pair."""

import os
from pathlib import Path
import time

from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as prior

pair, med, admission = prior.pair, prior.med, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_coordination_lag_leverage_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'b81c298ea9692232d23513f7c5a3cfb29b7aa3b899f405e95a70488eea458207'
PRIOR_CODE_SHA = '98bfb01e85cb0d9c4c26f1502c54d9ae6a1ac83fd71162a8db929d5bc069d5db'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_distal_hand_rigidity_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_DISTAL_HAND_RIGIDITY'
LIMIT = 45
POSE_TOL = 1e-10
DERIVATIVE_TOL = 1e-6
ENERGY_TOL = 1e-8


def analyze(control, candidate, mean, std, skeleton, deps, dt):
    np, fk = deps['np'], deps['fk']
    wrist = skeleton['joint_nodes'][deps['names'].index('RHand')]
    descendants = {wrist}
    for index, node in enumerate(skeleton['nodes']):
        if node['parent'] in descendants:
            descendants.add(index)
    fingers = sorted(descendants - {wrist})
    pair.require(bool(fingers), 'Right hand descendants exist')
    modeled = [j for j, node in enumerate(skeleton['joint_nodes']) if node in fingers]
    angles = [(motion[:, :141] * std + mean).reshape(60, 47, 3) for motion in (control, candidate)]
    pair.require(np.array_equal(angles[0][:, modeled], angles[1][:, modeled])
                 and np.array_equal(control[:, 141:], candidate[:, 141:]), 'Exact local finger and face control')
    _, base_rot, base_pos = fk(angles[0], skeleton)
    _, edit_rot, edit_pos = fk(angles[1], skeleton)
    selected = [wrist, *fingers]
    base, edit = base_pos[:, selected], edit_pos[:, selected]
    delta = edit - base
    translation = delta[:, :1]
    translation_residual = float(np.abs(delta - translation).max())
    rotation_residual = float(np.abs(edit_rot[:, selected] - base_rot[:, selected]).max())
    frame_support = np.flatnonzero(np.max(np.abs(translation), axis=(1, 2)) > POSE_TOL).tolist()
    pair.require(frame_support == list(prior.prior.FRAMES) and np.isfinite(base).all() and np.isfinite(edit).all(),
                 'Finite frozen four-frame world wrist edit')
    rigid = max(translation_residual, rotation_residual) <= POSE_TOL

    rows = {}
    worst_derivative_residual = 0.0
    for order in (1, 3):
        base_diff, edit_diff = [np.diff(track, n=order, axis=0) / dt**order for track in (base, edit)]
        wrist_diff = np.diff(translation, n=order, axis=0) / dt**order
        measured_delta = edit_diff - base_diff
        residual = float(np.abs(measured_delta - wrist_diff).max())
        worst_derivative_residual = max(worst_derivative_residual, residual)
        support = deps['support']('cold_start', order)
        endpoints = support['endpoints'].numpy()
        regions = {name: mask.numpy() for name, mask in support['masks'].items()}
        lo, hi = prior.WINDOWS['next_window']
        regions['next_window'] = (endpoints - order >= lo) & (endpoints < hi)
        rows[str(order)] = dict(derivative_vector_max_residual=residual,
            changed_endpoints=endpoints[np.max(np.abs(wrist_diff), axis=(1, 2)) > DERIVATIVE_TOL].tolist(),
            regions={})
        for region, mask in regions.items():
            b, c, d = base_diff[mask], edit_diff[mask], wrist_diff[mask]
            rms0, rms1 = [np.sqrt(np.square(v).sum(axis=2).mean(axis=0)) for v in (b, c)]
            energy_delta = np.mean((np.square(c) - np.square(b)).sum(axis=2), axis=0)
            cross_term = 2 * (b * d).sum(axis=2).mean(axis=0)
            translation_energy = float(np.square(d).sum(axis=2).mean())
            closure = float(np.abs(energy_delta - cross_term - translation_energy).max())
            if rigid:
                pair.require(closure <= ENERGY_TOL, 'Squared-derivative translation decomposition')
            node_rows = {}
            for j, index in enumerate(selected):
                name = skeleton['nodes'][index]['name']
                node_rows[name] = dict(base_rms=float(rms0[j]), edit_rms=float(rms1[j]),
                    rms_delta=float(rms1[j] - rms0[j]), squared_delta=float(energy_delta[j]),
                    translation_cross_term=float(cross_term[j]))
            rows[str(order)]['regions'][region] = dict(endpoints=endpoints[mask].tolist(),
                rms_unit='m/s' if order == 1 else 'm/s^3', translation_energy=translation_energy,
                max_energy_closure_residual=closure, wrist=node_rows.pop(skeleton['nodes'][wrist]['name']),
                descendants=node_rows)
    return dict(case='04000/1234', descendant_count=len(fingers), modeled_descendant_count=len(modeled),
        terminal_descendants=[skeleton['nodes'][i]['name'] for i in fingers
                              if not any(node['parent'] == i for node in skeleton['nodes'])],
        position_delta_frames=frame_support, local_finger_angles_equal=True, face_equal=True,
        max_relative_position_residual_m=translation_residual, max_world_rotation_matrix_residual=rotation_residual,
        worst_derivative_residual=worst_derivative_residual, derivatives=rows,
        hypothesis_supported=rigid and worst_derivative_residual <= DERIVATIVE_TOL,
        actual_finger_target_error='UNKNOWN', actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(Path(prior.__file__)) == PRIOR_CODE_SHA,
                 'Frozen v991 and FK reconstruction')
    state = prior.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE),
        implementation=admission.digest(Path(__file__)),
        prior_stop=admission.digest(OUT.with_name(OUT.name[:-1] + '1') / 'STOP.json'), case='04000/1234', frames=list(prior.prior.FRAMES),
        controls='Bound v958 fourfold vs v973, fixed root, hand world orientation and local finger angles.',
        hypothesis='All right hand descendants inherit the same wrist translation and D1/D3 vector changes.',
        supports='Cold-start interior, seam and full, plus only stencils contained in [40,50).',
        pose_tolerance=POSE_TOL, derivative_tolerance=DERIVATIVE_TOL, squared_energy_tolerance=ENERGY_TOL,
        cpu_threads=1, limit_seconds=LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Stop on source, identity, control, decomposition, finiteness or time failure. Retain claim and STOP.',
        recovery='Diagnose against the frozen prediction pair. No model or label fallback.'))
    try:
        sensitivity = med.bound_json(state['source_state'])
        frozen = med.bound_json(med.bound_json(sensitivity['source_state'])['result'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        sources = state['sidecar_artifacts']
        original = np.load(pair.read_bound(sources['base_float32.npy']), allow_pickle=False)
        candidate = np.load(pair.read_bound(sources['reference_float64.npy']), allow_pickle=False)
        stats = []
        for row in med.bound_json(prior.STATS)['stats']:
            path = ROOT / row['path']
            binding = dict(path=row['path'], sha256=row['sha256'], bytes=path.stat().st_size)
            stats.append(np.load(pair.read_bound(binding), allow_pickle=False).reshape(141))
        mean, std = stats[0], np.maximum(stats[1], .01)
        info = pair.admission()
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        control = prior.restore_fourfold(original, (mean, std), skeleton, deps)
        pair.require(pair.array_hash(candidate) == frozen['candidate_array_sha256']
                     and pair.array_hash(control) == frozen['fourfold_array_sha256'], 'Exact frozen predictions')
        result = analyze(control, candidate, mean, std, skeleton, deps, metric.DT)
        elapsed = time.monotonic() - start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU-only run')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_DISTAL_HAND_RIGIDITY',
            **result, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
