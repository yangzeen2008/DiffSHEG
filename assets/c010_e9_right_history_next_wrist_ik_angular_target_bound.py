"""Bound angular D3 target cost changes from the frozen right-wrist IK edit."""

import os
import time

from assets import c010_e9_right_history_next_wrist_direction_ik as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'e9edbe22006fc138407f593d5600ddfc183eee7f3d59f5c2751906c47ec5bda6'
FIRST = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_angular_target_bound_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_angular_target_bound_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_ANGULAR_TARGET_BOUND'


def analyze(trajectories, stats, skeleton, witness, published, metric, deps):
    np, torch, rotation = deps['np'], deps['torch'], deps['Rotation']
    names = deps['names']
    arm = list(deps['groups'](names)[0]['right_arm'])
    joints = [names.index(name) for name in JOINTS]
    before = {name:(motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
              for name,motion in trajectories.items()}
    pair.require(all(np.array_equal(m[:30],trajectories[RIGHT][:30]) and
                     np.array_equal(m[:,141:],trajectories[RIGHT][:,141:]) for m in trajectories.values()),
                 'Fixed original prefix and face')
    after = before[RIGHT].copy()
    for frame in FRAMES:
        original = rotation.from_rotvec(after[frame,joints])
        delta = np.asarray(witness['frames'][str(frame)]['local_increment_rad'])
        after[frame,joints] = (original*rotation.from_rotvec(delta)).as_rotvec()
    masks = deps['support']('cold_start',3)['masks']
    interior, seam = (masks[name].numpy() for name in ('interior','seam'))
    pair.require(int(interior.sum())==48 and int(seam.sum())==9 and len(arm)==4, 'Original right-arm D3 support')
    normalizer = np.sqrt(int(interior.sum())*len(arm))
    arrays = {}
    edited = trajectories[RIGHT].astype(np.float64)
    for frame in FRAMES:
        for index in joints:
            dims = slice(3*index,3*(index+1))
            edited[frame,dims] = (after[frame,index]-stats[0][dims])/np.maximum(stats[1][dims],.01)
    norm = dict(mean_axis_angle=stats[0],std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
    for name, motion in {**trajectories,'edited':edited}.items():
        local, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),**norm)
        angular, _ = deps['temporal'](local,face,metric.DT)
        arrays[name] = angular[2][0].numpy()
    pair.require(np.array_equal(arrays[RIGHT][seam],arrays['edited'][seam]), 'Exact original angular seams')
    vec = {name:values[interior][:,arm].ravel()/normalizer for name,values in arrays.items()}
    energy = {name:float(v@v) for name,v in vec.items()}
    change = vec['edited']-vec[RIGHT]
    shift = energy['edited']-energy[RIGHT]
    anchor = witness['angular_d3']['right_arm']['interior']
    pair.require(np.isclose(shift,anchor['self_energy_difference_rad2_s6'],rtol=1e-11,atol=1e-8) and
                 np.isclose(np.linalg.norm(change),anchor['change_rms_rad_s3'],rtol=1e-11,atol=1e-8), 'v950 angular parity')

    field = 'gesture_jerk/interior/right_arm'
    packet = published['oracle_packet']
    base = packet['native173']['component_mse/'+field]
    own = base+published['costs']['history_propagation']['native173/component_mse/'+field]
    known = np.asarray([base,own])
    target_energy = packet['self_motion'][field]['target_energy']
    expected = packet['self_motion'][field]['prediction_energy']
    pair.require(np.isclose(energy[BASE],expected,rtol=1e-12,atol=1e-8),
                 f'v839 prediction energy parity: {energy[BASE]:.15g} vs {expected:.15g}')
    # The target norm and distances fix two linear projections of its vector.
    refs = np.stack((vec[BASE],vec[OWN]))
    gram = refs@refs.T
    pair.require(np.linalg.matrix_rank(gram)==2, 'Independent published prediction constraints')
    projections = (np.asarray([energy[BASE],energy[OWN]])+target_energy-known)/2
    particular = refs.T@np.linalg.solve(gram,projections)
    radius_sq = target_energy-float(particular@particular)
    free = change-refs.T@np.linalg.solve(gram,refs@change)
    pair.require(radius_sq>0 and np.linalg.norm(free)>0, 'Nondegenerate feasible target sphere')
    radius = np.sqrt(radius_sq)
    half_width = 2*radius*np.linalg.norm(free)
    center = shift-2*float(particular@change)
    bounds = [float(center-half_width),float(center+half_width)]
    extremes = []
    for sign in (1,-1):
        target = particular+sign*radius*free/np.linalg.norm(free)
        costs = np.square(refs-target).sum(axis=1)
        pair.require(np.allclose(costs,known,rtol=1e-12,atol=1e-8) and
                     np.isclose(target@target,target_energy,rtol=1e-12,atol=1e-8), 'Published costs and energy at extrema')
        extremes.append(float(np.square(vec['edited']-target).sum()-np.square(vec[RIGHT]-target).sum()))
    pair.require(np.allclose(bounds,extremes,rtol=1e-11,atol=1e-8), 'Analytic endpoints attained in Euclidean relaxation')
    loose_half = 2*np.sqrt(target_energy)*np.linalg.norm(change)
    return dict(interior_error_change_bounds_rad2_s6=bounds,
                full_error_change_bounds_rad2_s6=[x*48/57 for x in bounds],
                target_norm_only_bounds_rad2_s6=[float(shift-loose_half),float(shift+loose_half)],
                energy_change_rad2_s6=shift,target_energy_rad2_s6=target_energy,
                reference_costs_rad2_s6=known.tolist(),target_free_radius=float(radius),
                center=center,half_width=float(half_width),witness_cost_changes_rad2_s6=extremes,
                wrist_interior_error_change_bounds_m2_s6=witness['interior_wrist_d3_difference']['bounds'],
                wrist_next_rms_change_cm=witness['wrist']['next']['rms_change_cm'],
                seam_exact=True,hypothesis_supported=bounds[1]<0)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v950 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(joint.read(FIRST/'STOP.json')['reason'] == 'v839 prediction energy parity'
                 and not (FIRST/'result.json').exists(), 'Original parity STOP')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_angular_target_bound.py'),
        first_attempt_stop=admission.digest(FIRST/'STOP.json'), first_attempt_claim=admission.digest(FIRST/'claim.json'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=JOINTS, region='interior',
        hypothesis='The frozen v950 IK edit reduces right-arm interior angular D3 target MSE for all directions compatible with two published costs and target energy.',
        controls='Replay only published v950 local increments. Compare original and edited vectors using the same target, two reference costs and target energy.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        witness = med.bound_json(state['result'])
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(35):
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
        result = analyze(trajectories, stats, skeleton, witness, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_ANGULAR_TARGET_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
