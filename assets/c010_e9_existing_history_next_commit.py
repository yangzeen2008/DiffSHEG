"""Measure the next commit of the three already open E9 history trajectories."""
import math
import os
import time

from assets import c010_e9_larm_commit_feedback_admission as admission
from assets import c010_e9_real_warm_history_tradeoff_recover as tradeoff


pair, med, joint, warm = admission.pair, admission.med, admission.joint, admission.warm
ROOT, CURRENT = admission.ROOT, admission.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_feedback_reconciliation_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'bdab49e822c338202512550e851cccd591cc4caefdcaa00d60dc447a18325d9f'
OUT = ROOT / 'logs/c010_fm_e9_existing_history_next_commit_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_EXISTING_HISTORY_NEXT_COMMIT_PERSISTENCE'
LIMIT = 45


def analyze(trajectories, skeleton, stats, original, metric, deps):
    np, torch = deps['np'], deps['torch']
    groups, _ = deps['groups'](deps['names'])
    norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
    series = {}
    for key, values in trajectories.items():
        motion = torch.from_numpy(values[None, :50].astype(np.float64))
        rotation, face = deps['physical'](motion, **norm)
        angular, _ = deps['temporal'](rotation, face, metric.DT)
        series[key] = (rotation, angular[2], face)
    results = {}
    max_anchor_error = 0.0
    for start in (30, 40):
        block = slice(start, start+10)
        rows = {name: tradeoff.measure(values[start-30:start+10], skeleton, stats, metric, deps)
                for name, values in trajectories.items()}
        if start == 30:
            for name, row in rows.items():
                old = original['rows'][name]
                for side in ('left', 'right'):
                    max_anchor_error = max(max_anchor_error, abs(row['wrist_rms_cm'][side] - old['wrist_rms_cm'][side]))
                    pair.require(row['arms'][side+'_arm'] == old['arms'][side+'_arm'], 'Exact v875 D3 and angle anchor')
        contrasts = {}
        for label, before, after in (('right_given_baseline', 'baseline_history', 'right_history'),
                                      ('other_given_right', 'right_history', 'own_history')):
            r0, d0, f0 = series[before]
            r1, d1, f1 = series[after]
            arms = {}
            for side in ('left', 'right'):
                arm = side+'_arm'
                ids = list(groups[arm])
                a, b = (d[0, start-3:start+7, ids] for d in (d0, d1))
                delta = b-a
                squared = delta.square().sum(-1).mean(-1)
                cross = 2*(a*delta).sum(-1).mean(-1)
                change = (b.square()-a.square()).sum(-1).mean(-1)
                pair.require(torch.allclose(squared+cross, change, atol=1e-8, rtol=1e-10), 'D3 vector energy closure')
                pose = deps['rotation_log'](r0[0, block, ids].transpose(-1, -2) @ r1[0, block, ids])
                arms[side] = dict(delta_d3=delta.tolist(), pose_difference_rms_rad=float(pose.square().sum(-1).mean().sqrt()),
                    seam=dict(vector_energy=float(squared[:3].mean()), cross=float(cross[:3].mean()), delta_energy=float(change[:3].mean())),
                    interior=dict(vector_energy=float(squared[3:].mean()), cross=float(cross[3:].mean()), delta_energy=float(change[3:].mean())),
                    wrist_amplitude_delta_cm=rows[after]['wrist_rms_cm'][side]-rows[before]['wrist_rms_cm'][side])
            face_difference = (f1[:, block]-f0[:, block]).abs()
            contrasts[label] = dict(arms=arms, expression_exact=bool(torch.equal(f0[:, block], f1[:, block])),
                                    expression_max_abs=float(face_difference.max()))
        results[str(start)] = dict(endpoints=list(range(start, start+10)), cells=rows, contrasts=contrasts)
    pair.require(max_anchor_error <= 2e-9, 'v875 wrist anchor tolerance')
    signs = {}
    for label in results['30']['contrasts']:
        a, b = (results[str(start)]['contrasts'][label]['arms']['left'] for start in (30, 40))
        signs[label] = dict(seam_energy_same_sign=a['seam']['delta_energy']*b['seam']['delta_energy'] > 0,
                           wrist_amplitude_same_sign=a['wrist_amplitude_delta_cm']*b['wrist_amplitude_delta_cm'] > 0)
    return dict(windows=results, checks=signs, hypothesis_supported=all(all(row.values()) for row in signs.values()),
                wrist_anchor_max_abs_cm=max_anchor_error)


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v915')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    evidence = med.bound_json(state['claim'])['evidence']
    tradeoff_state = med.bound_json(evidence['history_tradeoff']['state'])
    original = med.bound_json(evidence['history_tradeoff']['evidence'])
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    pair.require(pair.file_hash(tradeoff.__file__) == med.bound_json(tradeoff_state['claim'])['implementation_sha256'], 'Original metric source')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_existing_history_next_commit.py'), history= evidence['history_tradeoff'],
        hypothesis='For both observed conditional contrasts, the sign of left seam D3 self-energy and wrist RMS amplitude changes persists at the next commit.',
        controls='Three open bound captures, common first 30, matching conditions and draws; first-window numerical parity.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, anchor, decomposition or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        states = {875: tradeoff_state}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        trajectories = dict(zip(tradeoff.CELLS, (baseline, right, own)))
        pair.require(all(np.array_equal(value[:30], own[:30]) for value in trajectories.values()) and
                     pair.array_hash(right[:40]) == plan['design']['common_saved_sha256'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Retained prefix and native v905 identity')
        audit = med.bound_json(evidence['history']['evidence'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'], 'Open capture and noise parity')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT/row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, skeleton, stats, original, metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not deps['torch'].cuda.is_initialized() and math.isfinite(elapsed), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_EXISTING_HISTORY_NEXT_COMMIT_PERSISTENCE', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
