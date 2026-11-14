"""Decompose endpoint derivative regressions on a frozen prediction pair for a frozen prediction pair."""

import os
from pathlib import Path
import time

from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as prior

pair, med, admission = prior.pair, prior.med, prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_proximal_cost_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'e0076eb7c83e5a7f19c4bb07c403a8ded2596bde5c10802ca492f6308daa42fb'
PRIOR_CODE_SHA = '98bfb01e85cb0d9c4c26f1502c54d9ae6a1ac83fd71162a8db929d5bc069d5db'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_local_d3_tradeoff_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_LOCAL_D3_TRADEOFF'
LIMIT = 45


def analyze(control, candidate, mean, std, skeleton, deps, dt):
    np, fk = deps['np'], deps['fk']
    joints = ('RArm1', 'RHand')
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in joints]
    tracks = [fk((motion[:, :141] * std + mean).reshape(60, 47, 3), skeleton)[2][:, nodes]
              for motion in (control, candidate)]
    pair.require(all(np.isfinite(track).all() for track in tracks), 'Finite wrist and elbow')
    pair.require(np.array_equal(control[:, 141:], candidate[:, 141:]), 'Exact face control')
    changes = np.flatnonzero(np.any(np.abs(tracks[1] - tracks[0]) > 1e-10, axis=(1, 2))).tolist()
    pair.require(changes == [43, 44, 45, 46], 'Frozen four-frame position support')

    results = {}
    for order in (2, 3):
        base, edit = [np.diff(track, n=order, axis=0) / dt**order for track in tracks]
        update = edit - base
        support = deps['support']('cold_start', order)
        endpoints = support['endpoints'].numpy()
        masks = {key: mask.numpy() for key, mask in support['masks'].items()}
        lo, hi = prior.WINDOWS['next_window']
        masks['next_window'] = (endpoints - order >= lo) & (endpoints < hi)
        count = np.asarray([sum(frame in changes for frame in range(t-order, t+1)) for t in endpoints])
        bnorm = np.linalg.norm(base, axis=2)
        enorm = np.linalg.norm(edit, axis=2)
        local = count > 0
        pair.require(np.all(bnorm[local] > 1e-10) and np.max(np.abs(update[~local])) <= 1e-9,
                     'Defined axes and exact local support')
        signed = (base[local] * update[local]).sum(axis=2) / bnorm[local]
        axis = base[local] / bnorm[local, :, None]
        transverse = np.square(update[local] - signed[..., None] * axis).sum(axis=2)
        longitudinal = 2 * bnorm[local] * signed + signed**2
        direct = enorm[local]**2 - bnorm[local]**2
        max_closure = float(np.max(np.abs(direct - longitudinal - transverse)))
        pair.require(max_closure <= 1e-7, 'Squared norm decomposition closure')
        table = {}
        for i, t in enumerate(endpoints[local]):
            row = {}
            for j, name in enumerate(joints):
                row[name] = dict(base_norm=float(bnorm[t-order,j]), edit_norm=float(enorm[t-order,j]),
                    signed_update=float(signed[i,j]), along_squared_delta=float(longitudinal[i,j]),
                    transverse_squared_delta=float(transverse[i,j]), direct_squared_delta=float(direct[i,j]),
                    norm_delta=float(enorm[t-order,j]-bnorm[t-order,j]))
            table[str(t)] = dict(stencil=list(range(int(t)-order, int(t)+1)), edited_frames=int(count[t-order]), nodes=row)
        summaries = {}
        for key, mask in masks.items():
            b, c = bnorm[mask], enorm[mask]
            summaries[key] = dict(endpoints=int(mask.sum()), nodes={name: dict(
                base_rms=float(np.sqrt(np.square(b[:,j]).mean())), edit_rms=float(np.sqrt(np.square(c[:,j]).mean())),
                rms_delta=float(np.sqrt(np.square(c[:,j]).mean())-np.sqrt(np.square(b[:,j]).mean())),
                base_peak=float(b[:,j].max()), edit_peak=float(c[:,j].max()),
                peak_delta=float(c[:,j].max()-b[:,j].max())) for j, name in enumerate(joints)})
        results[str(order)] = dict(stencils=table, summaries=summaries, max_closure=max_closure)

    d3 = results['3']['stencils']
    costs = {name: [int(t) for t,row in d3.items() if row['nodes'][name]['norm_delta'] > 1e-9] for name in joints}
    pair.require(all(v == [43, 44, 49] for v in costs.values()), 'Reproduce v993 endpoint signs')
    cells = [d3[str(t)]['nodes'][name] for t in (43, 44, 49) for name in joints]
    same_direction = sum(v['signed_update'] > 0 and v['along_squared_delta'] > v['transverse_squared_delta'] for v in cells)
    edge_only = all(d3[str(t)]['edited_frames'] < 4 for t in (43, 44, 49))
    return dict(case='04000/1234', changed_position_frames=changes, increased_d3_endpoints=costs,
                same_direction_dominant_count=same_direction, tested_increase_cells=len(cells), edge_only=edge_only,
                hypothesis_supported=edge_only and same_direction == len(cells), derivatives=results,
                actual_proximal_target_error='UNKNOWN', actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(Path(prior.__file__)) == PRIOR_CODE_SHA,
                 'Frozen v993 and FK reconstruction')
    state = prior.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE),
        implementation=admission.digest(Path(__file__)), case='04000/1234', frames=list(prior.prior.FRAMES),
        controls='Exact v958 fourfold and v973, fixed-root FK. D2/D3 at elbow and wrist, with all affected stencils retained.',
        hypothesis='All six D3 increases are on partial edit stencils and their energy gains are dominated by positive projections on the original derivative.',
        supports='Cold-start interior, seam and full, plus only stencils contained in [40,50).',
        increase_tolerance=1e-9, energy_decomposition_tolerance=1e-7,
        cpu_threads=1, limit_seconds=LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Stop on source, identity, control, decomposition, finiteness or time failure. Retain claim and STOP.',
        recovery='Diagnose against the frozen prediction pair. No model or label fallback.'))
    try:
        distal = med.bound_json(state['source_state'])
        lag = med.bound_json(distal['source_state'])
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
        pair.save(OUT / 'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_LOCAL_D3_TRADEOFF',
            **result, seconds=round(elapsed, 3), quality_rows=0, full_model_calls=0,
            label_reads=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()


