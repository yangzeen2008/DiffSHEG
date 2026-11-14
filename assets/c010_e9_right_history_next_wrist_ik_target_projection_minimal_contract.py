"""Freeze target projections needed to identify the two remaining error signs."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_world_amplitude_dual_seeded_witness as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '255cdc23b5bddbcb6b9e4ca44d4a3f2cad37e7e2530b4cb0b476faf1c618324b'
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_target_projection_minimal_contract_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_TARGET_PROJECTION_MINIMAL_CONTRACT'
TOL = 1e-8


def verify_metric(name, reference, candidate, support, witnesses, witness_keys, expected_threshold, unit_name, factor, np):
    change = candidate-reference
    axes = tuple(range(1,change.ndim))
    active = np.any(change!=0,axis=axes)
    denom = len(support)*factor
    threshold = float((candidate+reference).ravel()@change.ravel()/(2*denom))
    centered_threshold = float(np.square(change).sum()/(2*denom))
    pair.require(abs(threshold-expected_threshold)<=TOL,'Frozen threshold: '+name)
    checks = []
    for row in witnesses:
        target = np.asarray(row[witness_keys[0]],dtype=np.float64).reshape(reference.shape)*witness_keys[2]
        dense = float(target.ravel()@change.ravel()/denom)
        sparse = float(np.sum(target[active]*change[active])/denom)
        centered = float(np.sum((target[active]-reference[active])*change[active])/denom)
        predicted = 2*(threshold-sparse)
        direct = float(np.sum((candidate-target)**2-(reference-target)**2)/denom)
        expected = row[witness_keys[1]]
        pair.require(max(abs(dense-sparse),abs(predicted-direct),abs(predicted-expected),
                         abs(predicted-2*(centered_threshold-centered)))<=TOL,'Projection and direct score parity')
        checks.append(dict(full_projection=dense,sparse_projection=sparse,centered_projection=centered,
                           direct_delta=direct,projected_delta=predicted,expected_delta=expected))
    pair.require(checks[0]['direct_delta']<0<checks[1]['direct_delta'],'Opposite witness signs')
    return dict(unit=unit_name,normalizer=denom,edit_support=support[active].tolist(),
                projection_threshold=threshold,centered_projection_threshold=centered_threshold,
                coefficient_shape=list(change[active].shape),coefficients=change[active].tolist(),
                checks=checks,decision='For a verified target projection p, paired MSE delta = 2*(threshold-p).')


def analyze(original, candidate, stats, anchors, published, metric, deps):
    np,torch,rotation,fk = deps['np'],deps['torch'],deps['Rotation'],deps['fk']
    mean,dev = stats
    std = np.maximum(dev,.01)
    skeleton = anchors['skeleton']
    names = deps['names']
    ids = [names.index(key) for key in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    frames = list(FRAMES)
    original = original.astype(np.float64)
    raw = (original[:,:141]*std+mean).reshape(60,47,3)
    four = raw.copy()
    q = rotation.from_rotvec(raw[np.ix_(frames,ids)].reshape(-1,3))
    increments = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    four[np.ix_(frames,ids)] = (q*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
    world_old = fk(raw,skeleton)[1]
    local,turned,_ = fk(four,skeleton)
    basis = fk.__globals__['C']
    restore = turned[frames,hand].transpose(0,2,1)@world_old[frames,hand]
    four[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@restore@basis).as_rotvec()
    four_motion = original.copy()
    for idx in (*ids,hand_id):
        dims = slice(3*idx,3*(idx+1))
        four_motion[frames,dims] = (four[frames,idx]-mean[dims])/std[dims]
    pair.require(candidate.shape==four_motion.shape and np.array_equal(candidate[:,141:],original[:,141:]),'Frozen candidate and face')
    arm = list(deps['groups'](names)[0]['right_arm'])
    angular_support = deps['support']('cold_start',3)
    am = angular_support['masks']['interior'].numpy()
    positions = deps['support']('cold_start',0)
    pm = positions['masks']['interior'].numpy()
    pair.require((int(am.sum()),int(pm.sum()),len(arm))==(48,57,4),'Exact frozen support sizes')

    def d3(motion):
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        return deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[am][:,arm]

    def wrist(motion):
        angles = (motion[:,:141]*std+mean).reshape(60,47,3)
        return fk(angles,skeleton)[2][pm,hand]*100

    angular = verify_metric('angular_d3',d3(four_motion),d3(candidate),
        angular_support['endpoints'].numpy()[am],anchors[982]['extrema'],
        ('interior_target_vector_normalized','paired_error_delta',np.sqrt(48*4)),
        anchors[978]['angular_identification']['four']['target_projection_nonincrease_threshold_rad2_s6'],
        'rad^2/s^6',4,np)
    wrist_rows = [dict(position_target=np.asarray(row['target_wrist_cm'])[pm],
                       signed_position_difference_cm2=row['signed_position_difference_cm2'])
                  for row in anchors[988]['witnesses']]
    position = verify_metric('world_wrist_position',wrist(four_motion),wrist(candidate),
        np.flatnonzero(pm),wrist_rows,('position_target','signed_position_difference_cm2',1.),
        anchors[983]['target_projection_threshold_cm2'],'cm^2',1,np)
    pair.require(angular['edit_support']==list(range(43,50)) and position['edit_support']==frames,'Exact sparse support')
    return dict(angular_d3=angular,wrist_position=position,case='04000/1234',
                target_sha256=published['oracle_packet']['target_sha256'],
                angular_joint_order=[names[i] for i in arm],dt_seconds=metric.DT,
                candidate_array_sha256=pair.array_hash(candidate),fourfold_array_sha256=pair.array_hash(four_motion),
                tolerance=TOL,hypothesis_supported=True,actual_target_projection='UNKNOWN',
                replay_contract=dict(cpu_threads=1,wall_seconds=LIMIT,target_records=1,model_calls=0,
                    training_steps=0,transfer_bytes=0,authorizes_target_access=False,
                    stop='Access not authorized, hash or support mismatch, nonfinite values, timeout, or failed algebra parity.',
                    required_output=['case','target_sha256','prediction hashes','support','units','two projections',
                                     'two thresholds','two signed deltas','tolerance','elapsed seconds','exit status']))


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v988 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_target_projection_minimal_contract.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES,
        hypothesis='Each error difference is recovered from a single target projection with identical units, signs and thresholds in full, sparse and centered forms.',
        controls='Reconstruct the frozen fourfold and v973 predictions. Verify sparse/direct identity on the already published mathematical witnesses, without opening labels.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {988:state}
        for version in range(987,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (950,978,982,983,988)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = versions[935]
        for _ in range(20):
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
        anchors['skeleton'] = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        candidate = np.load(pair.read_bound(state['sidecar_artifacts']['reference_float64.npy']),allow_pickle=False)
        result = analyze(right,candidate,stats,anchors,published,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_TARGET_PROJECTION_MINIMAL_CONTRACT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
