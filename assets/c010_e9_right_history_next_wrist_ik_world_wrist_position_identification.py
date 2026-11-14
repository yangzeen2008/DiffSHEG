"""Bound the frozen wrist-position contrast with all verified common-target scores."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_angular_seam_witness_completion as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '159876f7f81452dd0970ba5cecda7068a8fcdbd6ac961700b30e650ee98dd766'
WARM_STATE, WARM_SHA = prior.WARM_STATE, prior.WARM_SHA
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_world_wrist_position_identification_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_WORLD_WRIST_POSITION_IDENTIFICATION'


def analyze(trajectories, baseline, candidate, stats, anchors, published, metric, deps):
    np,rotation,fk = deps['np'],deps['Rotation'],deps['fk']
    names = deps['names']
    ids = [names.index(key) for key in JOINTS]
    hand_id = names.index('RHand')
    skeleton = anchors['skeleton']
    hand = skeleton['joint_nodes'][hand_id]
    frames = list(FRAMES)
    mean,dev = stats
    std = np.maximum(dev,.01)
    masks = {key:value.numpy() for key,value in deps['support']('cold_start',0)['masks'].items()}
    interior,seam = (masks[k] for k in ('interior','seam'))
    count = int(interior.sum())
    pair.require(count==57 and int(seam.sum())==3,'Original wrist scoring support')

    def decode(motion):
        return (motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)

    original = decode(trajectories[RIGHT])
    four = original.copy()
    q = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))
    increments = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    four[np.ix_(frames,ids)] = (q*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
    # The hand node position is independent of its own local orientation.
    ref,edit = [fk(values,skeleton)[2][:,hand]*100 for values in (four,decode(candidate))]
    pair.require(np.flatnonzero(np.any(edit!=ref,axis=1)).tolist()==frames and
                 np.array_equal(edit[seam],ref[seam]),'Only frozen four-frame wrist support')
    motions = [trajectories[BASE],trajectories[OWN],baseline,trajectories[RIGHT]]
    for motion in (baseline,trajectories[OWN]):
        probe = trajectories[RIGHT].copy()
        probe[30:40] = motion[30:40]
        motions.append(probe)
    tracks = [fk(decode(motion),skeleton)[2][:,hand]*100 for motion in motions]
    packet = published['oracle_packet']
    names = ('recovered_baseline_history','complete_own','original_complete_baseline',
             'right_history','baseline_history','own_history')
    warm_scores = anchors[861]['scores']
    history = published['costs']['history_propagation']
    fixed = published['costs']['fixed_history']
    closure = {}
    costs = []
    for i,name in enumerate(names):
        by_region = {}
        for region in ('full','interior','seam'):
            key = f'position_RMS_error_cm/{region}/RightHand'
            if i<3:
                value = packet['world_hand_errors'][key]
                if i==1:
                    value += history['world_hand_errors/'+key]
                if i==2:
                    value -= fixed['world_hand_errors/'+key]
            else:
                row = warm_scores[name]
                pair.require(row['target_sha256']==packet['target_sha256'],'Exact score target')
                value = row['costs']['world_hand_errors/'+key]
            by_region[region] = value**2
        residual = 60*by_region['full']-57*by_region['interior']-3*by_region['seam']
        pair.require(abs(residual)<1e-8,'Published position RMS support closure')
        closure[name] = float(residual)
        costs.append(by_region['interior'])
    vectors = [track[interior].ravel()/np.sqrt(count) for track in tracks]
    f,c = [track[interior].ravel()/np.sqrt(count) for track in (ref,edit)]
    change = c-f
    reference = vectors[0]

    def solve(size):
        row = np.stack(vectors[1:size])-reference
        rhs = (costs[0]+np.square(row).sum(axis=1)-np.asarray(costs[1:size]))/2
        u, singular, vt = np.linalg.svd(row,full_matrices=False)
        rank = int(np.linalg.matrix_rank(row))
        pair.require(rank==size-1,'Independent position projections')
        center = vt[:rank].T@((u[:,:rank].T@rhs)/singular[:rank])
        radius_sq = costs[0]-center@center
        free = change-vt[:rank].T@(vt[:rank]@change)
        free_norm = np.linalg.norm(free)
        pair.require(radius_sq>0 and free_norm>0,'Nonempty target sphere')
        results,witnesses = [],[]
        for sign in (1.,-1.):
            target = reference+center+sign*np.sqrt(radius_sq)*free/free_norm
            error = float(np.max(np.abs([np.square(track-target).sum()-cost
                                        for track,cost in zip(vectors[:size],costs[:size])])))
            pair.require(error<1e-8,'Both extremal witnesses reproduce every position distance')
            value = float((c+f-2*target)@change)
            pair.require(abs(value-(np.square(c-target).sum()-np.square(f-target).sum()))<1e-9,
                         'Direct MSE parity')
            results.append(value)
            witnesses.append(dict(max_error_cm2=error,position_difference_cm2=value,
                                  projection_cm2=float(target@change),
                                  target_cm=(target.reshape(-1,3)*np.sqrt(count)).tolist()))
        return results,witnesses,rank

    old,_,_ = solve(2)
    new,extrema,rank = solve(len(vectors))
    expected = anchors[982]['preserved_costs']['position_mse_cm2']
    pair.require(np.allclose(old,expected,rtol=1e-10,atol=1e-8) and
                 new[0]>=old[0]-1e-8 and new[1]<=old[1]+1e-8,'Previous position certificate and monotonicity')
    threshold = float((c+f)@change/2)
    return dict(previous_bounds_cm2=old,updated_bounds_cm2=new,
                full_bounds_cm2=[v*57/60 for v in new],independent_constraint_rank=rank,
                reference_names=list(names),score_closure_cm2_frames=closure,
                target_projection_threshold_cm2=threshold,projection_range_cm2=[w['projection_cm2'] for w in extrema[::-1]],
                extrema=extrema,support=frames,identified=bool(new[1]<=0 or new[0]>0),
                hypothesis_supported=bool(new[1]<=0 or new[0]>0),
                preserved_costs=anchors[982]['preserved_costs'],
                angular_d3_bounds_rad2_s6=anchors[982]['new_bounds_rad2_s6'])


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v982 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_world_wrist_position_identification.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='The additional v861 wrist position scores identify the sign of the fixed v973 versus fourfold interior wrist-position error difference.',
        controls='Recompute wrist positions from frozen normalized trajectories and skeleton. Reproduce the original two-distance bounds, then solve the added same-target distance equalities and reconstruct both extremal vectors.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {982:state}
        for version in range(981,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (950,982)}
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
        warm_state = joint.read(WARM_STATE)
        warm_fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
        pair.require(warm_fixture['anchor_sha256']==receipt['file_sha256'],'v861 anchor file identity')
        anchors[861] = med.bound_json(warm_state['result'])
        result = analyze(trajectories,base,candidate,stats,anchors,published,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_WORLD_WRIST_POSITION_IDENTIFICATION', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
