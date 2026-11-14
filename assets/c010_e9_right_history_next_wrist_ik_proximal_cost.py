"""Audit shoulder, elbow and wrist derivative costs for a frozen prediction pair."""

import os
from pathlib import Path
import time

from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as prior

pair, med, admission = prior.pair, prior.med, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_distal_hand_rigidity_LOCAL_20261113_v2/final_state.json'
SOURCE_SHA = 'b4852450232acb89b3a97b6d847a9cd1313c6eb19bb423d7618b526a13a0435f'
PRIOR_CODE_SHA = '98bfb01e85cb0d9c4c26f1502c54d9ae6a1ac83fd71162a8db929d5bc069d5db'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_proximal_cost_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_PROXIMAL_COST'
LIMIT = 45
TOL = 1e-9


def analyze(control, candidate, mean, std, skeleton, deps, dt):
    np, fk = deps['np'], deps['fk']
    joints = ('RShoulder', 'RArm', 'RArm1', 'RHand')
    indices = [skeleton['joint_nodes'][deps['names'].index(name)] for name in joints]
    pair.require(skeleton['nodes'][indices[-1]]['parent'] == indices[-2], 'Original forearm to wrist link')
    tracks = [fk((motion[:, :141] * std + mean).reshape(60, 47, 3), skeleton)[2][:, indices]
              for motion in (control, candidate)]
    pair.require(all(np.isfinite(track).all() for track in tracks)
                 and np.array_equal(control[:, 141:], candidate[:, 141:]), 'Finite matched pose and fixed face')
    changed_frames = {name: np.flatnonzero(np.max(np.abs(tracks[1][:, j] - tracks[0][:, j]), axis=1) > 1e-10).tolist()
                      for j, name in enumerate(joints)}
    pair.require(changed_frames['RHand'] == list(prior.prior.FRAMES), 'Frozen wrist edit support')

    rows = {}
    n_increase = 0
    for order in (1, 3):
        base, edit = [np.diff(track, n=order, axis=0) / dt**order for track in tracks]
        bones = [np.diff(track[:, -1] - track[:, -2], n=order, axis=0) / dt**order for track in tracks]
        support = deps['support']('cold_start', order)
        endpoints = support['endpoints'].numpy()
        regions = {name: mask.numpy() for name, mask in support['masks'].items()}
        lo, hi = prior.WINDOWS['next_window']
        regions['next_window'] = (endpoints - order >= lo) & (endpoints < hi)
        rows[str(order)] = {}
        for region, mask in regions.items():
            b, c = base[mask], edit[mask]
            norm0, norm1 = [np.linalg.norm(v, axis=-1) for v in (b, c)]
            rms0, rms1 = [np.sqrt(np.square(v).mean(axis=0)) for v in (norm0, norm1)]
            ep = endpoints[mask]
            rms_diff = rms1 - rms0
            peak_diff = norm1.max(axis=0) - norm0.max(axis=0)
            if region in ('interior', 'seam'):
                n_increase += int((rms_diff[:-1] > TOL).sum() + (peak_diff[:-1] > TOL).sum())
            nodes = {}
            for j, name in enumerate(joints):
                pointwise = norm1[:, j] - norm0[:, j]
                nodes[name] = dict(base_rms=float(rms0[j]), edit_rms=float(rms1[j]), rms_delta=float(rms_diff[j]),
                    base_peak=float(norm0[:, j].max()), edit_peak=float(norm1[:, j].max()), peak_delta=float(peak_diff[j]),
                    base_peak_endpoint=int(ep[np.argmax(norm0[:, j])]), edit_peak_endpoint=int(ep[np.argmax(norm1[:, j])]),
                    pointwise_norm_delta=pointwise.tolist(),
                    endpoints_with_increased_norm=ep[pointwise > TOL].tolist())
            e0, e1 = b[:, -2], c[:, -2]
            f0, f1 = (v[mask] for v in bones)
            w0, w1 = b[:, -1], c[:, -1]
            sq = lambda v: np.square(v).sum(axis=1)
            elbow_energy = sq(e1) - sq(e0)
            bone_energy = sq(f1) - sq(f0)
            cross = 2 * ((e1 * f1).sum(axis=1) - (e0 * f0).sum(axis=1))
            energy = sq(w1) - sq(w0)
            closure = float(np.max(np.abs(energy - elbow_energy - bone_energy - cross)))
            pair.require(closure <= 1e-7, 'Wrist squared derivative decomposition')
            rows[str(order)][region] = dict(endpoints=ep.tolist(), nodes=nodes,
                wrist_energy_decomposition=dict(wrist=float(energy.mean()), elbow=float(elbow_energy.mean()),
                    forearm_bone=float(bone_energy.mean()), cross_term=float(cross.mean()), pointwise_max_residual=closure))
    return dict(case='04000/1234', joints=joints, changed_position_frames=changed_frames,
                derivatives=rows, primary_increased_cells=n_increase, hypothesis_supported=n_increase > 0,
                actual_proximal_target_error='UNKNOWN', actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(Path(prior.__file__)) == PRIOR_CODE_SHA,
                 'Frozen v992 and FK reconstruction')
    state = prior.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE),
        implementation=admission.digest(Path(__file__)), case='04000/1234', frames=list(prior.prior.FRAMES),
        controls='Exact v958 fourfold and v973, fixed-root FK. D1/D3 absolute RMS, maximum and per-endpoint norm changes.',
        hypothesis='At least one proximal (RShoulder, RArm, RArm1) D1 or D3 RMS or maximum increases on interior or seam.',
        supports='Cold-start interior, seam and full, plus only stencils contained in [40,50).',
        increase_tolerance=TOL, energy_decomposition_tolerance=1e-7,
        cpu_threads=1, limit_seconds=LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Stop on source, identity, control, decomposition, finiteness or time failure. Retain claim and STOP.',
        recovery='Diagnose against the frozen prediction pair. No model or label fallback.'))
    try:
        lag = med.bound_json(state['source_state'])
        sensitivity = med.bound_json(lag['source_state'])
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
        pair.save(OUT / 'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_PROXIMAL_COST',
            **result, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()

