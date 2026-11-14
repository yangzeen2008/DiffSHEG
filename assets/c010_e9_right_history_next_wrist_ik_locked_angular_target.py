"""Certify angular D3 costs of the fixed world-hand orientation compensation."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_orientation_lock as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '1625fd6b8c029502abde1a378fbb4159ccbbca13ad8c3a31b06507a4a3ee0143'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_locked_angular_target_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_ANGULAR_TARGET'


def extrema(vec, original, edited, prefix, known, target_energy, prefix_cost, np):
    change = vec[edited]-vec[original]
    shift = float((vec[edited]+vec[original])@change)
    pair.require(not change[prefix].any(), 'No intervention on prefix')
    prefix_prediction = vec[BASE][prefix]
    prefix_norm = float(np.linalg.norm(prefix_prediction))
    pair.require(prefix_norm>0 and prefix_cost>0, 'Nonzero prefix support')
    prefix_axis = prefix_prediction/prefix_norm
    refs = np.stack((vec[BASE][~prefix],vec[OWN][~prefix]))
    gram = refs@refs.T
    pair.require(np.linalg.matrix_rank(gram)==2, 'Independent suffix references')
    energy = np.asarray([vec[name]@vec[name] for name in (BASE,OWN)])
    u = refs.T@np.linalg.solve(gram,(energy+target_energy-known)/2)
    v = -prefix_norm*(refs.T@np.linalg.solve(gram,np.ones(2)))
    delta = change[~prefix]
    free = delta-refs.T@np.linalg.solve(gram,refs@delta)
    free_norm = float(np.linalg.norm(free))
    pair.require(free_norm>0, 'Nonzero free target direction')
    q0 = target_energy-prefix_cost+prefix_norm**2-float(u@u)
    q1 = -2*prefix_norm-2*float(u@v)
    q2 = float(v@v)
    pair.require(q2>0, 'Nonzero suffix projection slope')
    center_x = q1/(2*q2)
    qmax = q0+q1*center_x-q2*center_x**2
    pair.require(qmax>0, 'Nonempty suffix sphere')
    radius_x = np.sqrt(qmax/q2)
    lo = max(prefix_norm-np.sqrt(prefix_cost),center_x-radius_x)
    hi = min(prefix_norm+np.sqrt(prefix_cost),center_x+radius_x)
    pair.require(lo<hi, 'Feasible projection interval')
    linear = -2*float(v@delta)
    arbitrary = np.eye(1,len(prefix_axis),k=int(np.argmin(np.abs(prefix_axis))))[0]
    arbitrary -= (arbitrary@prefix_axis)*prefix_axis
    arbitrary /= np.linalg.norm(arbitrary)
    bounds, witnesses = [], []
    for sign in (-1,1):
        x = float(np.clip(center_x+sign*radius_x*linear/np.hypot(linear,2*free_norm*np.sqrt(q2)),lo,hi))
        r = np.sqrt(max(0.,qmax-q2*(x-center_x)**2))
        target = np.empty_like(change)
        target[prefix] = x*prefix_axis+np.sqrt(max(0.,prefix_cost-(x-prefix_norm)**2))*arbitrary
        target[~prefix] = u+x*v-sign*r*free/free_norm
        pair.require(np.allclose([np.square(vec[k]-target).sum() for k in (BASE,OWN)],known,rtol=1e-12,atol=1e-8)
                     and np.isclose(target@target,target_energy,rtol=1e-12,atol=1e-8)
                     and np.isclose(np.square(prefix_prediction-target[prefix]).sum(),prefix_cost,rtol=1e-12,atol=1e-8),
                     'Extremal target reproduces every published constraint')
        value = float(shift-2*(u@delta)+linear*x+sign*2*free_norm*r)
        observed = float(np.square(vec[edited]-target).sum()-np.square(vec[original]-target).sum())
        pair.require(np.isclose(value,observed,rtol=1e-11,atol=1e-8), 'Exact paired extrema')
        bounds.append(value)
        witnesses.append(dict(prefix_projection=x,mse_change=observed))
    return dict(interior_bounds_rad2_s6=bounds,full_bounds_rad2_s6=[x*48/57 for x in bounds],
                self_energy_change_rad2_s6=shift,delta_vector_rms_rad_s3=float(np.linalg.norm(change)),witnesses=witnesses)


def analyze(trajectories, stats, skeleton, witness, locked, published, prior_bound, metric, deps):
    np, torch, rotation = deps['np'], deps['torch'], deps['Rotation']
    names = deps['names']
    arm = list(deps['groups'](names)[0]['right_arm'])
    joints = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    mean, scale = stats[0],np.maximum(stats[1],.01)
    motion = trajectories[RIGHT].astype(np.float64)
    original = (motion[:,:141]*scale+mean).reshape(60,47,3)
    ik = original.copy()
    for frame in FRAMES:
        delta = np.asarray(witness['frames'][str(frame)]['local_increment_rad'])
        ik[frame,joints] = (rotation.from_rotvec(original[frame,joints])*rotation.from_rotvec(delta)).as_rotvec()
    frames = list(FRAMES)
    compensated = ik.copy()
    compensated[frames,hand_id] = (rotation.from_rotvec(original[frames,hand_id])*
        rotation.from_rotvec(np.asarray(locked['hand_correction_rotvec_rad']))).as_rotvec()
    _, old_world, _ = deps['fk'](original,skeleton)
    _, _, ik_pos = deps['fk'](ik,skeleton)
    _, lock_world, lock_pos = deps['fk'](compensated,skeleton)
    pair.require(np.array_equal(ik_pos[:,hand],lock_pos[:,hand]) and
                 np.allclose(old_world[:,hand],lock_world[:,hand],rtol=0,atol=1e-12), 'v954 wrist and orientation replay')

    def normalized(angles, ids):
        result = motion.copy()
        for idx in ids:
            dims = slice(3*idx,3*(idx+1))
            result[frames,dims] = (angles[frames,idx]-mean[dims])/scale[dims]
        return result

    support = deps['support']('cold_start',3)
    interior,seam = (support['masks'][name].numpy() for name in ('interior','seam'))
    pair.require(int(interior.sum())==48 and int(seam.sum())==9 and len(arm)==4, 'Original right-arm support')
    norm = dict(mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
    vec, seam_vectors = {},{}
    for name, values in {**trajectories,'ik':normalized(ik,joints),
                         'locked':normalized(compensated,(*joints,hand_id))}.items():
        local,face = deps['physical'](torch.from_numpy(values[None].astype(np.float64)),**norm)
        angular,_ = deps['temporal'](local,face,metric.DT)
        d3 = angular[2][0].numpy()[:,arm]
        vec[name] = d3[interior].ravel()/np.sqrt(48*len(arm))
        seam_vectors[name] = d3[seam]
    pair.require(all(np.array_equal(seam_vectors[RIGHT],seam_vectors[name]) for name in ('ik','locked')),
                 'All nine seam angular vectors exact')
    prefix = np.repeat(support['endpoints'].numpy()[interior]<30,len(arm)*3)
    pair.require(int(prefix.sum())==27*len(arm)*3 and np.array_equal(vec[BASE][prefix],vec[OWN][prefix]),
                 'Shared 27-endpoint prefix')
    field = 'gesture_jerk/interior/right_arm'
    packet = published['oracle_packet']
    base = packet['native173']['component_mse/'+field]
    known = np.asarray([base,base+published['costs']['history_propagation']['native173/component_mse/'+field]])
    target_energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    pair.require(np.isclose(vec[BASE]@vec[BASE],packet['self_motion'][field]['prediction_energy'],rtol=1e-12,atol=1e-8),
                 'Published prediction energy parity')
    rows = {label:extrema(vec,a,b,prefix,known,target_energy,prefix_cost,np) for label,a,b in (
        ('ik_vs_original',RIGHT,'ik'),('locked_vs_ik','ik','locked'),('locked_vs_original',RIGHT,'locked'))}
    pair.require(np.allclose(rows['ik_vs_original']['interior_bounds_rad2_s6'],
                             prior_bound['interior_error_change_bounds_rad2_s6'],rtol=1e-11,atol=1e-8),
                 'v952 uncorrected bounds replayed')
    for name, field in (('locked_vs_ik','lock_minus_ik_rad2_s6'),('locked_vs_original','lock_minus_original_rad2_s6')):
        pair.require(np.isclose(rows[name]['self_energy_change_rad2_s6'],
                     locked['angular_d3']['right_arm']['interior'][field],rtol=1e-11,atol=1e-8), 'v954 self energy parity')
    return dict(rows=rows,seam_exact=True,wrist_exact=True,
                wrist_interior_d3_error_change_bounds_m2_s6=locked['wrist_interior_d3_error_change_bounds_m2_s6'],
                wrist_next_amplitude_error_change_cm=locked['wrist']['next']['rms_change_cm'],
                hypothesis_supported=all(rows[name]['interior_bounds_rad2_s6'][1]<0
                                         for name in ('locked_vs_ik','locked_vs_original')))


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v954 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_locked_angular_target.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), region='interior',
        hypothesis='The v954 hand correction reduces right-arm interior angular D3 target MSE versus both the original and uncompensated IK under all v952 target constraints.',
        controls='Replay v950 arm and v954 hand increments; certify direct paired changes against each reference using v952 target norm, two full-history costs and common prefix error.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        locked = med.bound_json(state['result'])
        packet = state
        for _ in range(4):
            packet = med.bound_json(packet['source_state'])
            if packet['status'] == 'COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_ANGULAR_PREFIX_BOUND':
                prior_bound = med.bound_json(packet['result'])
        witness = med.bound_json(packet['result'])
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(39):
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
        result = analyze(trajectories, stats, skeleton, witness, locked, published, prior_bound, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_ANGULAR_TARGET', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
