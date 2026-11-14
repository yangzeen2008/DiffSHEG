"""Profile signed wrist amplitude errors using open motion and published costs."""
import os
import time

from assets import c010_e9_full_history_next_target_cost as prior
from assets import c010_e9_rhand_suffix_channel_oracle as oracle

pair, med, joint = prior.pair, prior.med, prior.joint
admission = prior.prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'a5df39c7e382b88a31084994e8d42405b04b50e1d9afefcac01a941e54f604a1'
OUT = ROOT / 'logs/c010_fm_e9_full_history_warm_wrist_amplitude_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_WARM_WRIST_AMPLITUDE_SIGN_PROFILE'
LIMIT = 45
TOLERANCE_CM = 2e-8


def resolve_target(before, after, before_error, after_error):
    # Each absolute error defines up to two nonnegative target values.
    choices = []
    for sign in (-1, 1):
        candidate = before+sign*before_error
        if candidate >= -TOLERANCE_CM and abs(abs(after-candidate)-after_error) <= TOLERANCE_CM:
            target = max(0., candidate)
            if not any(abs(target-other) <= TOLERANCE_CM for other in choices):
                choices.append(target)
    pair.require(bool(choices), 'Prediction and published absolute errors must share a target')

    def sign(residual):
        if abs(residual) <= TOLERANCE_CM:
            return 'matched'
        return 'over' if residual > 0 else 'under'

    return [dict(target_cm=t, residual_before_cm=before-t, residual_after_cm=after-t,
                 side_before=sign(before-t), side_after=sign(after-t)) for t in choices]


def analyze(reference, own, skeleton, stats, scores, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand', 'RHand')]
    positions = []
    for motion in (reference, own):
        angles = (motion[:, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(60, 47, 3)
        positions.append(deps['fk'](angles, skeleton)[2][:, nodes]*100)
    i, j = np.triu_indices(60, 1)
    squared = [np.square(p[i]-p[j]).sum(-1) for p in positions]
    rows = {}
    for start, stop in ((30,40), (40,50), (50,60), (0,60)):
        span = f'{start}:{stop}'
        mask = (i >= start) & (j < stop)
        count = (stop-start)*(stop-start-1)//2
        pair.require(int(mask.sum()) == count, 'Original unordered pair support')
        amplitudes = np.sqrt([p[mask].mean(0) for p in squared])
        row = {}
        for index, (side, hand) in enumerate((('left', 'LeftHand'), ('right', 'RightHand'))):
            name = f'pairwise_RMS_absolute_GT_error_cm/{span}/{hand}'
            cost_before = scores['oracle_packet']['world_hand_errors'][name]
            cost_delta = scores['costs']['history_propagation']['world_hand_errors/'+name]
            before, after = (float(x) for x in amplitudes[:, index])
            cost_after = cost_before+cost_delta
            row[side] = dict(prediction_before_cm=before, prediction_after_cm=after, absolute_error_before_cm=cost_before,
                             absolute_error_after_cm=cost_after, absolute_error_change_cm=cost_delta, pair_count=count,
                             feasible_targets=resolve_target(before, after, cost_before, cost_after))
        rows[span] = row
    block = np.digitize(np.arange(60), (30,40,50))
    delta = squared[1]-squared[0]
    sums = {}
    for left in range(4):
        for right in range(left, 4):
            mask = (block[i] == left) & (block[j] == right)
            sums[f'{left}{right}'] = delta[mask].sum(0).tolist()
    expected = [r['prediction_after_cm']**2-r['prediction_before_cm']**2 for r in rows['0:60'].values()]
    pair.require(np.allclose(np.asarray(list(sums.values())).sum(0)/1770, expected, rtol=0, atol=1e-10), 'Full pair partition closure')
    return dict(spans=rows, full_pair_group_squared_change_cm2=sums, block_edges=[0,30,40,50,60],
                face_exact=bool(np.array_equal(reference[:, 141:], own[:, 141:])))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v924')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    v923 = med.bound_json(state['source_state'])
    geometry = med.bound_json(v923['result'])
    scored_state = med.bound_json(med.bound_json(state['claim'])['scores'])
    scores = med.bound_json(scored_state['result'])
    v915 = v923
    for _ in range(8):
        v915 = med.bound_json(v915['source_state'])
    evidence = med.bound_json(v915['claim'])['evidence']
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_full_history_warm_wrist_amplitude.py'),
        hypothesis='The two recordings retain the next-window worsening of right wrist RMS target error on the full 60-frame span.',
        controls='Full own history versus bound v839 baseline-history reconstruction with fixed first 30 frames and suffix draws.',
        cases=['03000', '04000'], windows=[[30,40],[40,50],[50,60],[0,60]], cpu_threads=1, limit_seconds=LIMIT,
        full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, amplitude parity, target consistency or time failure; retain claim and STOP.'))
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
            saved = np.load(pair.read_bound(scored_state['diagnostic_capture_bindings'][name]), allow_pickle=False)
            pair.require(np.array_equal(reference, saved) and np.array_equal(reference[:30], own[:30]), 'Exact v839 diagnostic')
            skeleton = metric._source(med.bound_json(source), deps['names'], np)
            rows[name] = analyze(reference, own, skeleton, stats, scores['results'][name], deps)
            for start in ('30', '40'):
                for side in ('left', 'right'):
                    observed = rows[name]['spans'][f'{start}:{int(start)+10}'][side]
                    anchor = geometry['rows'][name][start]['nodes'][side+'_wrist']
                    pair.require(abs(observed['prediction_before_cm']-anchor['amplitude_before']) <= TOLERANCE_CM and
                                 abs(observed['prediction_after_cm']-anchor['amplitude_after']) <= TOLERANCE_CM, 'v923 amplitude parity')
        checks = {case: dict(next_error_increase=row['spans']['40:50']['right']['absolute_error_change_cm'] > 0,
                             full_error_increase=row['spans']['0:60']['right']['absolute_error_change_cm'] > 0)
                  for case, row in rows.items()}
        pair.require(all(row['next_error_increase'] for row in checks.values()), 'v924 next-window right error signs')
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_WARM_WRIST_AMPLITUDE_SIGN_PROFILE', rows=rows, checks=checks,
            hypothesis_supported=all(row['full_error_increase'] for row in checks.values()), seconds=round(elapsed, 3),
            quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
