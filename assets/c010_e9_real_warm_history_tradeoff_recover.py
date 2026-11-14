"""Attribute observable first-warm-window changes without opening the factorial scoring gate."""
import math
import os
import time

from assets import c010_e9_lhandp2_fixed_shape_other_root as prior
from assets import c010_e9_terminal_first_warm_window as warm


pair, med, joint = warm.pair, warm.med, warm.joint
ROOT, CURRENT = warm.ROOT, warm.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '0769f9243aad15978db327a0e1937de7030b5c715d85442282f302159ff87d44'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_history_tradeoff_LOCAL_20261112_v2'
UNIT = 'C010_FM_E9_REAL_WARM_HISTORY_SIDE_TRADEOFF_DECOMPOSITION'
LIMIT = 60
CELLS = ('baseline_history', 'right_history', 'own_history')


def measure(motion, skeleton, stats, metric, deps):
    np, torch, names = deps['np'], deps['torch'], deps['names']
    norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
    rotation, face = deps['physical'](torch.from_numpy(motion[None, 27:40].astype(np.float64)), **norm)
    angular, _ = deps['temporal'](rotation, face, metric.DT)
    groups = deps['groups'](names)[0]
    arms = {}
    for name in ('left_arm', 'right_arm'):
        ids = list(groups[name])
        energy = angular[2][0, :, ids].square().sum(-1).mean(-1)
        angle = torch.linalg.vector_norm(angular[0][0, 2, ids], dim=-1) * metric.DT
        arms[name] = dict(d3_by_endpoint=energy.tolist(), cross_seam_d3=float(energy[:3].mean()),
                         inside_warm_d3=float(energy[3:].mean()), first_seam_max_angle=float(angle.max()))
    aa = (motion[30:40, :141].astype(np.float64) * np.maximum(stats[1], .01) + stats[0]).reshape(10, 47, 3)
    hand_nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand', 'RHand')]
    positions = deps['fk'](aa, skeleton)[2][:, hand_nodes]
    i, j = np.triu_indices(10, 1)
    rms = np.sqrt(np.square(positions[i] - positions[j]).sum(-1).mean(0)) * 100
    return dict(arms=arms, wrist_rms_cm=dict(zip(('left', 'right'), rms.tolist())))


def decompose(baseline, right, own):
    a, b, c = right - baseline, own - right, own - baseline
    joint.support.require_close(a + b, c, 'Three-history contrast closure')
    return dict(right_given_baseline=a, other_given_right=b, total=c,
                right_share_of_absolute_changes=abs(a) / (abs(a) + abs(b)) if a or b else None)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Bound v874')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    states = {874:state}
    for version in range(873, 832, -1):
        states[version] = med.bound_json(states[version + 1]['source_state'])
    failed = OUT.with_name(OUT.name[:-2]+'v1')
    stop_sha = '30801b9e8de1edf586d76142ae60eec5348a9d11d79d250fe73ab601a6f1d32f'
    claim_sha = '6432b1ec5f7a3c7f0874689280cc689aae131895815ecb0928d958ebabebcfef'
    pair.require(pair.file_hash(failed/'STOP.json')==stop_sha and pair.file_hash(failed/'claim.json')==claim_sha
                 and not (failed/'result.json').exists(), 'Bound first numerical STOP')
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        prior_numerical_stop_sha256=stop_sha,prior_claim_sha256=claim_sha,anchor_abs_tolerance_cm=2e-9,
        case=pair.CASE, cells=CELLS, frames=[27, 40], cpu_threads=1, limit_seconds=LIMIT,
        hypothesis='Right-arm-only history accounts for at least half of the absolute change along the observed path for both left wrist RMS and left cross-seam D3 self-energy.',
        scope='Target-free. Original factorial score requires the complete complement and remains closed.',
        stop='Failed binding, geometry anchor, or time check. Preserve STOP.', label_reads=0, model_calls=0, training_steps=0, transfer_bytes=0))
    try:
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        trajectories = dict(zip(CELLS, (baseline, right, own)))
        pair.require(all(np.array_equal(value[:30], own[:30]) and np.array_equal(value[:, 141:], own[:, 141:])
                         for value in trajectories.values()), 'Common retained prefix and exact observed expression')
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture'] == receipt, 'Bound open geometry audit')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        rows = {name:measure(value, skeleton, stats, metric, deps) for name,value in trajectories.items()}
        audit_keys = ('full_baseline_history', 'right_history', 'own_history')
        anchor_deltas = []
        for name, key in zip(CELLS, audit_keys):
            for side in ('left', 'right'):
                measured = rows[name]['wrist_rms_cm'][side]
                expected = audit['raw_support'][key][side + '_second_window_pairwise_rms_cm']
                anchor_deltas.append(measured-expected)
                pair.require(math.isclose(measured,expected,abs_tol=2e-9,rel_tol=0),'Original target-free wrist RMS')
        contrasts = {}
        for side in ('left', 'right'):
            arm = side + '_arm'
            contrasts[side] = {key:decompose(*(rows[cell]['arms'][arm][key] for cell in CELLS))
                               for key in ('cross_seam_d3', 'inside_warm_d3', 'first_seam_max_angle')}
            contrasts[side]['wrist_rms_cm'] = decompose(*(rows[cell]['wrist_rms_cm'][side] for cell in CELLS))
        shares = [contrasts['left'][key]['right_share_of_absolute_changes'] for key in ('cross_seam_d3', 'wrist_rms_cm')]
        pair.require(time.monotonic() - started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU diagnostics')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_REAL_WARM_HISTORY_SIDE_TRADEOFF', rows=rows, contrasts=contrasts,
            primary_supported=all(value is not None and value >= .5 for value in shares),
            seconds=round(time.monotonic() - started, 3), wrist_anchor_checks=6,wrist_anchor_deltas_cm=anchor_deltas, original_score_gate='CLOSED_INCOMPLETE_FACTORIAL',
            quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0,
            naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
