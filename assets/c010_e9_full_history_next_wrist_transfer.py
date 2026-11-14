"""Compare next-window wrist changes for the two open full-history pairs."""
import math
import os
import time

from assets import c010_e9_existing_history_wrist_velocity_alignment as prior
from assets import c010_e9_rhand_suffix_channel_oracle as oracle

pair, med, joint = prior.pair, prior.med, prior.joint
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'b464c89dff40b1a1553ec4cb4dad00738a3f9499f61acfd43de3b7761560fe38'
OUT = ROOT / 'logs/c010_fm_e9_full_history_next_wrist_transfer_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_NEXT_WRIST_TRANSFER'
LIMIT = 45


def analyze(reference, own, skeleton, stats, dt, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('LArm1', 'LHand', 'RArm1', 'RHand')]
    i, j = np.triu_indices(10, 1)
    rows = {}
    for start in (30, 40):
        block = slice(start, start+10)
        positions = []
        for motion in (reference, own):
            angles = (motion[block, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(10, 47, 3)
            positions.append(deps['fk'](angles, skeleton)[2][:, nodes])
        a, b = positions
        amplitude = [100*np.sqrt(np.square(p[i]-p[j]).sum(-1).mean(0)) for p in (a,b)]
        pair.require((amplitude[0] > 0).all() and (amplitude[1] > 0).all(), 'Nonzero amplitude')
        ratio = amplitude[1]/amplitude[0]
        d3_before, d3_after = (np.diff(p, n=3, axis=0)/dt**3 for p in positions)
        energy_before = np.square(d3_before).sum(-1)
        energy_after = np.square(d3_after).sum(-1)
        native = energy_after-energy_before
        matched_points = b.mean(0)+(b-b.mean(0))/ratio[:, None]
        matched = np.square(np.diff(matched_points, n=3, axis=0)/dt**3).sum(-1)-energy_before
        pair.require(np.allclose(matched, energy_after/ratio**2-energy_before, atol=1e-8, rtol=1e-10),
                     'Equal-amplitude D3 identity')
        nodes_record = {}
        for index, name in enumerate(('left_elbow', 'left_wrist', 'right_elbow', 'right_wrist')):
            nodes_record[name] = dict(amplitude_before=float(amplitude[0][index]), amplitude_after=float(amplitude[1][index]),
                amplitude_delta=float(amplitude[1][index]-amplitude[0][index]), amplitude_scale=float(ratio[index]),
                native_d3_delta=float(native[:, index].mean()), matched_d3_delta=float(matched[:, index].mean()),
                matched_increasing_endpoints=int((matched[:, index] > 0).sum()),
                native_by_endpoint=native[:, index].tolist(), matched_by_endpoint=matched[:, index].tolist(),
                world_position_difference_rms_cm=float(100*np.sqrt(np.square(b[:, index]-a[:, index]).sum(-1).mean())))
        rows[str(start)] = dict(nodes=nodes_record, endpoints=list(range(start+3, start+10)),
                                expression_exact=bool(np.array_equal(reference[block, 141:], own[block, 141:])))
    return rows


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v922')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    v916 = state
    for _ in range(6):
        v916 = med.bound_json(v916['source_state'])
    v916_result = med.bound_json(v916['result'])
    evidence = med.bound_json(med.bound_json(v916['source_state'])['claim'])['evidence']
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_full_history_next_wrist_transfer.py'),
        hypothesis='Both recordings show left-wrist shrinkage at 40..49 and the same nonzero sign of equal-amplitude interior D3 change.',
        controls='Full own history versus bound v839 baseline-history reconstruction with fixed first 30 frames and suffix draws.',
        cases=['03000', '04000'], windows=[[30,40],[40,50]], cpu_threads=1, limit_seconds=LIMIT,
        full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, original amplitude anchor, scale identity or time failure; retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        audit = med.bound_json(states[845]['partial_target_free'])
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        rows = {}
        for name, case, base_root, base_binding, own_root, own_binding, source in (
            ('03000', oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'], med.current_run.OUT,
             states[838]['generation'], oracle.transfer.SOURCE),
            ('04000', pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'], med.current_run.factorial.OUT,
             states[837]['generation'], info['proposed_contract']['source_binding']),
        ):
            base, own, _ = oracle.load_pair(info, case, base_root, base_binding, own_root, own_binding, np)
            reference = np.concatenate((own[:30], base[30:]))
            saved = np.load(pair.read_bound(states[839]['diagnostic_capture_bindings'][name]), allow_pickle=False)
            pair.require(np.array_equal(reference, saved) and np.array_equal(reference[:30], own[:30]), 'Exact v839 diagnostic')
            skeleton = metric._source(med.bound_json(source), deps['names'], np)
            rows[name] = analyze(reference, own, skeleton, stats, metric.DT, deps)
        for start in ('30', '40'):
            for side in ('left', 'right'):
                before, after = (v916_result['windows'][start]['cells'][cell]['wrist_rms_cm'][side]
                                 for cell in ('baseline_history', 'own_history'))
                actual = rows['04000'][start]['nodes'][side+'_wrist']
                pair.require(math.isclose(actual['amplitude_before'], before, rel_tol=0, abs_tol=2e-9) and
                             math.isclose(actual['amplitude_after'], after, rel_tol=0, abs_tol=2e-9), 'v916 wrist anchor')
        a, b = (rows[name]['40']['nodes']['left_wrist'] for name in ('03000','04000'))
        checks = dict(left_wrist_shrinks_in_both=a['amplitude_delta'] < 0 and b['amplitude_delta'] < 0,
                      matched_d3_sign_agrees=a['matched_d3_delta']*b['matched_d3_delta'] > 0)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_NEXT_WRIST_TRANSFER', rows=rows, checks=checks,
            hypothesis_supported=all(checks.values()), seconds=round(elapsed, 3),
            quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
