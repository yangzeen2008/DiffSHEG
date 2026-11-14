"""Bound attainable next-window wrist amplitude with a fixed frame support."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_locked_pose_cap_reconciliation as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '231e9a70200038a885a018ddd4cd0bfe90eebe3a6f611d347115b022cfc24e0c'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_amplitude_reach_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_AMPLITUDE_REACH_BOUND'


def analyze(trajectories, stats, skeleton, anchors, metric, deps):
    np = deps['np']
    hand = skeleton['joint_nodes'][deps['names'].index('RHand')]
    start,stop = 40,50
    cap = .2
    frame_ids = np.asarray(FRAMES)-start
    i,j = np.triu_indices(stop-start,1)
    count = len(i)
    pair.require(count==45 and frame_ids.tolist()==[3,4,5,6], 'Frozen unordered frame pairs and free frames')
    positions = {}
    for key,motion in trajectories.items():
        angles = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions[key] = deps['fk'](angles,skeleton)[2][:,hand]*100

    def square_mean(p):
        return float(np.square(p[i]-p[j]).sum(axis=1).mean())

    def gradient(p):
        return 2*len(p)/count*(p-p.mean(axis=0))

    p = positions[RIGHT][start:stop]
    anchor = anchors[935]['rows']['40:50']['right']
    before,baseline = (float(np.sqrt(square_mean(positions[key][start:stop]))) for key in (RIGHT,BASE))
    pair.require(all(abs(float(np.sqrt(square_mean(pos[start:stop])))-anchor['predictions_cm'][key])<=2e-8
                     for key,pos in positions.items()), 'Exact v935 amplitude parity')
    target_hi = anchor['target_interval_cm'][1]
    g = gradient(p)[frame_ids]
    pair.require(float(np.linalg.norm(g,axis=1).min())>0, 'Nonzero support gradients')
    tangent_sq = square_mean(p)-cap*float(np.linalg.norm(g,axis=1).sum())
    trial = p.copy()
    trial[frame_ids] -= cap*g/np.linalg.norm(g,axis=1)[:,None]
    actual_cap = float(np.linalg.norm(trial-p,axis=1).max())
    pair.require(actual_cap<=cap+1e-12 and np.array_equal(trial[[0,1,2,7,8,9]],p[[0,1,2,7,8,9]]),
                 'Feasible coordinate witness')
    witness_sq = square_mean(trial)
    # A second supporting hyperplane at the feasible witness brackets the optimum.
    trial_g = gradient(trial)[frame_ids]
    witness_tangent_sq = witness_sq+float(np.sum(trial_g*(p[frame_ids]-trial[frame_ids])))-cap*float(np.linalg.norm(trial_g,axis=1).sum())
    lower_sq = max(0.,tangent_sq,witness_tangent_sq)
    lo,hi = float(np.sqrt(lower_sq)),float(np.sqrt(witness_sq))
    pair.require(target_hi<lo<=hi+1e-12 and hi<=before and
                 tangent_sq<=witness_tangent_sq+1e-10, 'Ordered feasible and supporting bounds above target')
    original_peak = float(np.linalg.norm(p[i]-p[j],axis=1).max())
    witness_peak = float(np.linalg.norm(trial[i]-trial[j],axis=1).max())
    pair.require(abs(original_peak-anchors[942]['rows']['40:50']['right']['peaks_cm'][RIGHT])<=2e-8 and
                 anchors[942]['rows']['40:50']['right']['peak_frames'][RIGHT]==[40,49], 'Frozen peak pair')
    full = positions[RIGHT].copy()
    full[start:stop] = trial
    support = deps['support']('cold_start',3)
    masks = {name:mask.numpy() for name,mask in support['masks'].items()}
    prev = np.diff(positions[RIGHT]/100,n=3,axis=0)/metric.DT**3
    changed = np.diff(full/100,n=3,axis=0)/metric.DT**3
    pair.require(np.array_equal(prev[masks['seam']],changed[masks['seam']]), 'Exact seam D3 at coordinate witness')
    inner = masks['interior']
    world_anchor = anchors[958]['rows']['4']['v957_costs']
    # The target norm is independent of the trial and comes from the original v936 receipt.
    n = int(inner.sum())
    pair.require(n==48, 'Original interior D3 support')
    inner_delta = (changed-prev)[inner]
    center = float(np.sum((changed+prev)[inner]*inner_delta)/n)
    cap_required = float((square_mean(p)-baseline**2)/np.linalg.norm(g,axis=1).sum())
    factor_four = world_anchor['wrist_amplitude_error_changes_cm']['40:50']['rms'][RIGHT][1]
    pair.require(before+factor_four>=lo-1e-10, 'Bound contains eligible v958 result')
    return dict(original_rms_cm=before,baseline_rms_cm=baseline,attainable_min_rms_bracket_cm=[lo,hi],
                recoverable_gap_bracket_cm=[before-hi,before-lo],
                residual_vs_full_baseline_bracket_cm=[lo-baseline,hi-baseline],
                first_tangent_rms_lower_cm=float(np.sqrt(max(0.,tangent_sq))),
                necessary_cap_from_first_tangent_cm=cap_required,
                factor_four_gain_cm=-factor_four, witness_max_shift_cm=actual_cap,
                witness_shifts_cm=(trial-p)[frame_ids].tolist(), witness_peak_change_cm=witness_peak-original_peak,
                witness_interior_d3_self_energy_change_m2_s6=center,
                witness_interior_d3_delta_l2_m_s3=float(np.linalg.norm(inner_delta)),
                seam_exact=True,hypothesis_supported=lo>baseline,
                scope='Relaxed right-wrist coordinates on four fixed frames; no joint feasibility or additional quality constraints.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v958 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_amplitude_reach_bound.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        hypothesis='No arbitrary world-wrist edits confined to frames 43–46 and capped at 0.20 cm per frame can recover the full next-window RMS amplitude gap.',
        controls='Use the original unordered frame-pair objective. Bound its minimum by a supporting hyperplane and verify a feasible four-frame coordinate witness.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {958:state}
        for version in range(957,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,942,958)}
        previous = state
        for _ in range(43):
            previous = med.bound_json(previous['source_state'])
        evidence = med.bound_json(previous['claim'])['evidence']
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        trajectories = {BASE:np.concatenate((own[:30], base[30:]), axis=0), OWN:own, RIGHT:right}
        saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']), allow_pickle=False)
        pair.require(np.array_equal(saved, trajectories[BASE]), 'Exact v839 baseline capture')
        audit = med.bound_json(evidence['history']['evidence'])
        plan = med.bound_json(med.bound_json(state['contract'])['result'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, anchors, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_AMPLITUDE_REACH_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
