"""Use the original baseline prefix to bound the missing angular projection."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_release_witness_audit as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '5ab5a4bd75ee3b534ab718bed01ea844866326d8e5442a7597ce7d336576a8eb'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_angular_projection_identification_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_ANGULAR_PROJECTION_IDENTIFICATION'
def analyze(trajectories, baseline, candidate, stats, anchors, published, metric, deps):
    np,torch,rotation = deps['np'],deps['torch'],deps['Rotation']
    names = deps['names']
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,dev = stats
    std = np.maximum(dev,.01)
    original = trajectories[RIGHT].astype(np.float64)
    values = (original[:,:141]*std+mean).reshape(60,47,3)
    # The fourfold reference uses the original two rotations and restores world hand orientation.
    ids = [names.index(key) for key in JOINTS]
    hand_id = names.index('RHand')
    support = deps['support']('cold_start',3)
    mask = support['masks']['interior'].numpy()
    endpoints = support['endpoints'].numpy()[mask]
    prefix_rows = endpoints<30
    prefix = np.repeat(prefix_rows,len(arm)*3)
    count = int(mask.sum())
    pair.require((count,int(prefix_rows.sum()),len(arm))==(48,27,4),'Frozen supports')

    def d3(motion):
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        result = deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]
        return result[mask].ravel()/np.sqrt(count*len(arm))

    # The frozen packet provides the energy change and prior extrema. To recover the
    # actual comparison direction, use the bound fourfold pose replay.
    skeleton = anchors['skeleton']
    fk = deps['fk']
    hand = skeleton['joint_nodes'][hand_id]
    four = values.copy()
    q = rotation.from_rotvec(values[np.ix_(frames,ids)].reshape(-1,3))
    increments = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    four[np.ix_(frames,ids)] = (q*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
    world_old = fk(values,skeleton)[1]
    local,turned,_ = fk(four,skeleton)
    C = fk.__globals__['C']
    restore = turned[frames,hand].transpose(0,2,1)@world_old[frames,hand]
    four[frames,hand_id] = rotation.from_matrix(local[frames,hand]@C.T@restore@C).as_rotvec()
    four_motion = original.copy()
    for idx in (*ids,hand_id):
        dim = slice(3*idx,3*(idx+1))
        four_motion[frames,dim] = (four[frames,idx]-mean[dim])/std[dim]
    a,o,b,f,c = map(d3,(trajectories[BASE],trajectories[OWN],baseline,four_motion,candidate))
    pair.require(np.array_equal(a[prefix],o[prefix]) and np.array_equal(a[~prefix],b[~prefix]),
                 'Baseline differs from oracle on interior prefix only')
    change = c-f
    pair.require(not change[prefix].any() and
                 endpoints[np.any(change.reshape(48,4,3)!=0,axis=(1,2))].tolist()==list(range(43,50)),
                 'Exact target statistic support')
    packet = published['oracle_packet']
    field = 'gesture_jerk/interior/right_arm'
    first = 'gesture_jerk/first_0:30/right_arm'
    interior = packet['native173']['component_mse/'+field]
    first_cost = packet['segment_errors'][first]
    fixed = published['costs']['fixed_history']
    history = published['costs']['history_propagation']
    energy = packet['self_motion'][field]['target_energy']
    known = np.asarray([interior,interior+history['native173/component_mse/'+field]])
    known_first = first_cost*27/48
    baseline_first = (first_cost-fixed['segment_errors/'+first])*27/48
    baseline_cost = interior-fixed['native173/component_mse/'+field]
    pair.require(np.isclose(baseline_cost-interior,baseline_first-known_first,atol=1e-9,rtol=1e-12),
                 'Baseline interior difference is exactly the additional prefix constraint')

    closures = {}
    for label in ('oracle','own','baseline'):
        def score(region):
            key = 'component_mse/gesture_jerk/'+region+'/right_arm'
            value = packet['native173'][key]
            return value+history['native173/'+key] if label=='own' else value-fixed['native173/'+key] if label=='baseline' else value
        def segment(region):
            key = 'gesture_jerk/'+region+'/right_arm'
            value = packet['segment_errors'][key]
            return value+history['segment_errors/'+key] if label=='own' else value-fixed['segment_errors/'+key] if label=='baseline' else value
        closures[label] = [57*score('full')-48*score('interior')-9*score('seam'),
                           57*score('full')-27*segment('first_0:30')-30*segment('later_30:60')]
    pair.require(np.abs(np.asarray(list(closures.values()))).max()<1e-7,'Published full, interior and segment closure')

    # Parameter x is the shared oracle prefix projection onto its unit axis.
    ap,bp = a[prefix],b[prefix]
    pref_norm = np.linalg.norm(ap)
    axis = ap/pref_norm
    diff = bp-ap
    diff_parallel = float(diff@axis)
    diff_free = diff-diff_parallel*axis
    diff_norm = float(np.linalg.norm(diff_free))
    pair.require(diff_norm>1e-6,'Independent prefix baseline direction')
    constraint = float((bp@bp-ap@ap-(baseline_first-known_first))/2)

    def prefix_residual(x):
        q = (constraint-diff_parallel*x)/diff_norm
        return known_first-(x-pref_norm)**2-q*q

    # Quadratic residual for the additional baseline prefix plane.
    coef = [-(1+(diff_parallel/diff_norm)**2),
            2*(pref_norm+constraint*diff_parallel/diff_norm**2),
            known_first-pref_norm**2-(constraint/diff_norm)**2]
    roots = np.roots(coef)
    pair.require(np.isreal(roots).all(),'Real baseline prefix support')
    p_lo,p_hi = sorted(float(x) for x in roots)
    refs = np.stack((a[~prefix],o[~prefix]))
    gram = refs@refs.T
    u = refs.T@np.linalg.solve(gram,(np.asarray([a@a,o@o])+energy-known)/2)
    v = -pref_norm*(refs.T@np.linalg.solve(gram,np.ones(2)))
    delta = change[~prefix]
    free = delta-refs.T@np.linalg.solve(gram,refs@delta)
    free_norm = np.linalg.norm(free)
    q0 = energy-known_first+pref_norm**2-float(u@u)
    q1 = -2*pref_norm-2*float(u@v)
    q2 = float(v@v)
    center = q1/(2*q2)
    peak = q0+q1*center-q2*center**2
    rad = np.sqrt(peak/q2)
    old_lo = max(pref_norm-np.sqrt(known_first),center-rad)
    old_hi = min(pref_norm+np.sqrt(known_first),center+rad)
    lo,hi = max(old_lo,p_lo),min(old_hi,p_hi)
    pair.require(lo<hi and free_norm>0,'Nonempty enlarged-score system')
    delta_prefix_free = diff_free/diff_norm
    extra_axis = np.eye(1,len(axis),k=int(np.argmin(axis*axis+delta_prefix_free*delta_prefix_free)))[0]
    extra_axis -= (extra_axis@axis)*axis+(extra_axis@delta_prefix_free)*delta_prefix_free
    extra_axis /= np.linalg.norm(extra_axis)
    shift = float((c+f)@change)
    linear = -2*float(v@delta)
    bounds,witnesses = [],[]
    for sign in (-1,1):
        x = float(np.clip(center+sign*rad*linear/np.hypot(linear,2*free_norm*np.sqrt(q2)),lo,hi))
        residual = float(prefix_residual(x))
        pair.require(residual>=-1e-8,'Feasible additional prefix')
        y = np.empty_like(a)
        y[prefix] = x*axis+(constraint-diff_parallel*x)/diff_norm*delta_prefix_free+np.sqrt(max(0.,residual))*extra_axis
        y[~prefix] = u+x*v-sign*np.sqrt(max(0.,peak-q2*(x-center)**2))*free/free_norm
        pair.require(np.allclose([np.square(z-y).sum() for z in (a,o,b)],[*known,baseline_cost],
                                 atol=1e-8,rtol=1e-12) and np.isclose(y@y,energy,atol=1e-8,rtol=1e-12)
                     and np.allclose([np.square(z[prefix]-y[prefix]).sum() for z in (a,b)],
                                     [known_first,baseline_first],atol=1e-8,rtol=1e-12),
                     'Reconstructed extrema satisfy all five costs and target energy')
        cost = float(shift-2*y@change)
        bounds.append(cost)
        witnesses.append(dict(prefix_projection=x,target_projection=float(y@change),paired_error_delta=cost))
    frozen = anchors[978]['angular_identification']['four']
    old = prior.angular_bounds.extrema({BASE:a,OWN:o,'four':f,'candidate':c},'four','candidate',
                                        prefix,known,energy,known_first,np)['interior_bounds_rad2_s6']
    pair.require(np.allclose(old,frozen['bounds_rad2_s6'],atol=1e-7,rtol=1e-10) and
                 bounds[0]>=old[0]-1e-7 and bounds[1]<=old[1]+1e-7,'Exact v978 parity and nonexpanding bound')
    projections = [(shift-bounds[1])/2,(shift-bounds[0])/2]
    return dict(old_bounds_rad2_s6=old,new_bounds_rad2_s6=bounds,
                old_prefix_projection=[float(old_lo),float(old_hi)],new_prefix_projection=[float(lo),float(hi)],
                additional_baseline_prefix_cost_rad2_s6=float(baseline_first),
                oracle_prefix_cost_rad2_s6=float(known_first),projection_range_rad2_s6=projections,
                projection_threshold_rad2_s6=shift/2,extrema=witnesses,score_closure=closures,
                identified=bool(bounds[1]<=0 or bounds[0]>0),
                hypothesis_supported=bool(bounds[1]<=0 or bounds[0]>0),
                support=list(range(43,50)),preserved_costs=anchors[978]['comparable']['v973'])


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v978 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_angular_projection_identification.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_reference='original complete baseline',
        hypothesis='Adding the independently scored original baseline prefix identifies the sign of the v978 angular D3 contrast.',
        controls='Use the exact same target and original score normalization. Verify redundancy of later and full totals; replay extremal Euclidean witnesses against the two original references and the additional baseline.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {978:state}
        for version in range(977,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (950,978)}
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
        result = analyze(trajectories,base,candidate,stats,anchors,published,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_ANGULAR_PROJECTION_IDENTIFICATION', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
