"""Screen fixed four-frame wrist interpolations against the fourfold D3 reference."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_pareto_dominance_audit as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '66e02d673e12dabe7d1c0c7f7d614ca487c04c814f090f100d35e7211a44fbbb'
FIRST = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_fixed_blend_screen_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_fixed_blend_screen_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FIXED_BLEND_SCREEN'
FRACTIONS = (.25, .50, .75)


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np, rotation, fk = deps['np'], deps['Rotation'], deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand = skeleton['joint_nodes'][names.index('RHand')]
    frames = list(FRAMES)
    mean, std = stats[0], np.maximum(stats[1], .01)
    angles = {key:(motion[:, :141].astype(np.float64)*std+mean).reshape(60,47,3)
              for key,motion in trajectories.items()}
    positions = {key:fk(value,skeleton)[2][:,hand]*100 for key,value in angles.items()}
    original = angles[RIGHT]
    four_seed = 4*np.asarray([anchors[950]['frames'][str(f)]['local_increment_rad'] for f in frames])
    other_seed = np.asarray([anchors[963]['rows']['0.9']['frames'][str(f)]['arm_increments_rad'] for f in frames])
    current = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))

    def wrist(increments):
        edited = original.copy()
        edited[np.ix_(frames,ids)] = (current*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
        return fk(edited,skeleton)[2][:,hand]*100

    four, other = wrist(four_seed), wrist(other_seed)
    baseline = positions[RIGHT]
    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][key].numpy() for key in ('interior','seam'))
    pose_mask = deps['support']('cold_start',0)['masks']['interior'].numpy()
    pair.require((int(inner.sum()),int(seam.sum()),int(pose_mask.sum()))==(48,9,57), 'Frozen supports')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)

    def d3(value):
        return np.diff(value/100,n=3,axis=0)/metric.DT**3

    old_d3, four_d3, other_d3 = map(d3,(baseline,four,other))
    endpoint = prior.world.compare(other_d3[inner],four_d3[inner],radius,np)['bounds']
    expected = anchors[964]['rows']['0.9_minus_factor_four']['costs']['wrist_interior_d3_m2_s6']
    pair.require(np.allclose(endpoint,expected,rtol=1e-10,atol=1e-7), 'Frozen direct endpoint D3 parity')
    delta = (other_d3-four_d3)[inner]
    quadratic = float(np.square(delta).sum()/len(delta))
    linear = [value-quadratic for value in endpoint]
    pair.require(linear[0]>0 and quadratic>0, 'Positive lower directional derivative')

    def rms(value,start,stop):
        i,j = (idx+start for idx in np.triu_indices(stop-start,1))
        return float(np.sqrt(np.square(value[i]-value[j]).sum(axis=1).mean()))

    anchor_gain = anchors[958]['rows']['4']['v957_costs']['wrist_amplitude_error_changes_cm']['40:50']['rms'][RIGHT]
    pair.require(np.allclose(rms(four,40,50)-rms(baseline,40,50),anchor_gain,rtol=1e-10,atol=1e-8),
                 'Frozen fourfold amplitude parity')
    four_positions = {**positions, RIGHT:four}
    rows = {}
    for fraction in FRACTIONS:
        target = four+fraction*(other-four)
        target_d3 = d3(target)
        pair.require(np.array_equal(target_d3[seam],old_d3[seam]),'Frozen wrist seam parity')
        gain = rms(baseline,40,50)-rms(target,40,50)
        frozen = dict(witness_frame_shifts_cm=(target[frames]-baseline[frames]).tolist(),
            witness_interior_d3_bounds_m2_s6=prior.world.compare(target_d3[inner],old_d3[inner],radius,np)['bounds'],
            witness_position_interior_mse_bounds_cm2=prior.scale.position_change(positions,target,pose_mask,published,np),
            recovery_bracket_cm=[gain,gain])
        seed = (1-fraction)*four_seed+fraction*other_seed
        # The existing solver multiplies each stored increment by the scale argument.
        references = {**anchors, 961:dict(anchors[961],frames={
            str(frame):dict(arm_increments_rad=(increment/fraction).tolist())
            for frame,increment in zip(frames,seed)})}
        row = prior.prior.solve_scaled(trajectories,stats,skeleton,references,frozen,fraction,published,metric,deps)
        actual = wrist(np.asarray([row['frames'][f]['arm_increments_rad'] for f in frames]))
        actual_d3 = d3(actual)
        direct = prior.world.compare(actual_d3[inner],four_d3[inner],radius,np)['bounds']
        exact = [fraction*v+fraction**2*quadratic for v in linear]
        pair.require(np.allclose(direct,exact,rtol=1e-9,atol=1e-6) and direct[0]>0,
                     'Solved wrist certificate matches analytic blend')
        amp = [rms(actual,start,stop)-rms(four,start,stop) for start,stop in ((40,50),(0,60))]
        cost = prior.scale.position_change(four_positions,actual,pose_mask,published,np)
        rows[str(fraction)] = dict(ik=row, next_rms_error_change_vs_four_cm=amp[0],
            full_rms_error_change_vs_four_cm=amp[1], interior_wrist_d3_vs_four_m2_s6=direct,
            full_wrist_d3_vs_four_m2_s6=[value*48/57 for value in direct],
            interior_wrist_position_mse_vs_four_cm2=cost,
            full_wrist_position_mse_vs_four_cm2=[value*57/60 for value in cost],
            jointly_passes=bool(row['pose_cap_pass'] and amp[0]<0 and direct[1]<=0))
    return dict(rows=rows,hypothesis_supported=any(row['jointly_passes'] for row in rows.values()),
        fourfold_to_point9_d3_linear_bounds_m2_s6=linear, d3_quadratic_m2_s6=quadratic,
        target_radius_m_s3=float(radius), full_positive_interpolation_excluded=True,
        scope='One fixed-root skeleton, 04000/1234, four fixed frames and one frozen interpolation line.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v964 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    first_stop = FIRST / 'STOP.json'
    pair.require(pair.file_hash(first_stop) == '97c278541805de943e5a4bf3598d0b1e0afc79a21ec41099023d06bcfc71d052',
                 'Preserved first attempt: integer frame key in in-memory solver result')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_fixed_blend_screen.py'),
        first_stop=admission.digest(first_stop), contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), wrist_displacement_cap_cm=.2, full_pose_rms_cap_rad=.001, fractions=FRACTIONS, solver_iterations_per_frame=25, max_local_angle_rad=.02, wrist_residual_tol_cm=1e-7,
        hypothesis='At least one frozen blend improves next-window amplitude error while preserving the fourfold interior world-wrist D3 error for every compatible target.',
        controls='Reconstruct fourfold and 0.90. Solve only three fixed wrist interpolations with original world hand orientation. Also certify the exact interpolation line.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP. No alternate fractions or retry without identifying the failed condition.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop','ik_scaled_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {964:state}
        for version in range(963,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,950,958,961,963,964)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(49):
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
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FIXED_BLEND_SCREEN', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()

