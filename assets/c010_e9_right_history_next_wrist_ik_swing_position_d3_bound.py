"""Bound v1007 wrist position error using published position and D3 scores."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_world_wrist_position_identification as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_swing_angular_public_score_bound_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '0bd4abd4ce7132ce7cb3f440f403f0eb9e2156ca70da2c979017b3906ac86777'
LIMIT = 45
WARM_STATE, WARM_SHA = prior.WARM_STATE, prior.WARM_SHA
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_swing_position_d3_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_SWING_POSITION_D3_BOUND'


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
    seam_costs = []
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
        seam_costs.append(by_region['seam']*3/57)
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

    old,extrema,_ = solve(len(vectors))
    prior_scores = anchors[1009]
    original_bound = prior_scores['preserved_costs']['wrist_position_vs_four_cm2']
    two_reference,_,_ = solve(2)
    pair.require(np.allclose(two_reference,original_bound,rtol=1e-10,atol=1e-8),'v1007 original position bound parity')
    # D3 stencils use boundary frames as well as interior position samples.
    # Keep both blocks and use their own position score equalities.
    def subspace(mask,distances):
        block = np.stack([track[mask].ravel()/np.sqrt(count) for track in tracks])
        diffs = block[1:]-block[0]
        rhs = (distances[0]+np.square(diffs).sum(axis=1)-np.asarray(distances[1:]))/2
        u,sigma,vt = np.linalg.svd(diffs,full_matrices=True)
        rank = np.linalg.matrix_rank(diffs)
        shift = vt[:rank].T@((u[:,:rank].T@rhs)/sigma[:rank])
        pair.require(np.allclose(diffs@shift,rhs,rtol=1e-10,atol=1e-9),'Consistent block position projections')
        radius2 = float(distances[0]-shift@shift)
        pair.require(radius2>0,'Positive block sphere')
        return block[0]+shift,vt[rank:].T,radius2,int(rank)

    yi,Ni,ri2,rank_i = subspace(interior,costs)
    ys,Ns,rs2,rank_s = subspace(seam,seam_costs)
    center = np.zeros((60,3))
    center[interior] = yi.reshape(-1,3)
    center[seam] = ys.reshape(-1,3)
    dim_i,dim_s = Ni.shape[1],Ns.shape[1]
    N = np.zeros((60,3,dim_i+dim_s))
    N[interior,:,:dim_i] = Ni.reshape(57,3,-1)
    N[seam,:,dim_i:] = Ns.reshape(3,3,-1)
    d3mask = deps['support']('cold_start',3)['masks']['interior'].numpy()
    nd3 = int(d3mask.sum())
    pair.require(nd3==48,'Original D3 support')
    scale = np.sqrt(57/48)/100/metric.DT**3

    def D(value):
        return (np.diff(value,n=3,axis=0)[d3mask]*scale).reshape(144,*value.shape[2:])

    A, offset = D(N),D(center)
    lo_d3,hi_d3 = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0]
    # Report a lower bound for each old witness's minimum D3 over arbitrary seam positions.
    seam_stencil = np.zeros((60,3,9))
    seam_stencil[seam] = np.eye(9).reshape(3,3,9)
    G = D(seam_stencil)
    checks = []
    for old_witness in extrema:
        target = np.zeros((60,3))
        target[interior] = np.asarray(old_witness['target_cm'])/np.sqrt(count)
        residual = D(target)
        smallest = np.linalg.norm(residual-G@np.linalg.lstsq(G,residual,rcond=None)[0])
        checks.append(float(smallest))

    # For any nonnegative multipliers, the intersection lies inside the sum of
    # the weighted quadratic constraints. Compute its linear support exactly.
    from scipy.linalg import cho_factor,cho_solve
    from scipy.optimize import minimize

    b = A.T@offset
    gram = A.T@A
    constant = float(offset@offset)
    g = np.r_[Ni.T@change,np.zeros(dim_s)]
    objective_center = float((c+f-2*yi)@change)
    unit = np.r_[np.ones(dim_i),np.zeros(dim_s)]
    outcomes = []
    for sign in (1.,-1.):
        def dual(log_weights):
            seam_weight,d3_weight = np.exp(log_weights)
            Q = np.diag(unit+seam_weight*(1-unit))+d3_weight*gram
            chol = cho_factor(Q,check_finite=False)
            center_q = -d3_weight*cho_solve(chol,b,check_finite=False)
            allowance = ri2+seam_weight*rs2+d3_weight*(hi_d3**2-constant)-d3_weight*(b@center_q)
            if allowance<0:
                return 1e6+float(-allowance),None
            invg = cho_solve(chol,sign*g,check_finite=False)
            norm = float(sign*g@invg)
            support = float(sign*g@center_q+np.sqrt(allowance*norm))
            return support,center_q+np.sqrt(allowance/norm)*invg
        fit = minimize(lambda z:dual(z)[0],np.array([0.,-4.]),method='L-BFGS-B',
                       bounds=[(-15,12),(-22,10)],options={'maxiter':60,'maxfun':200,'ftol':1e-13})
        upper,coord = dual(fit.x)
        pair.require(coord is not None and np.isfinite(upper),'Finite dual certificate')
        track = center+N@coord
        # Diagnostic support points need not satisfy the individual spheres.
        norm_d3 = float(np.linalg.norm(D(track)))
        outcomes.append(dict(support=upper+1e-8,weights=np.exp(fit.x).tolist(),solver_evaluations=int(fit.nfev),
            position_block_norm2=[float(coord[:dim_i]@coord[:dim_i]),float(coord[dim_i:]@coord[dim_i:])],
            position_block_caps=[ri2,rs2],d3_rms_m_s3=norm_d3))

    updated = [max(old[0],objective_center-2*outcomes[0]['support']),
               min(old[1],objective_center+2*outcomes[1]['support'])]
    pair.require(updated[0]<=updated[1],'Ordered outward bounds')
    return dict(case='04000/1234', initial_bounds_cm2=original_bound,previous_bounds_cm2=old,coupled_bounds_cm2=updated,
                projection_threshold_cm2=float((c+f)@change/2), projection_bounds_cm2=[float(((c+f)@change-updated[1])/2),float(((c+f)@change-updated[0])/2)],
                candidate_sha256=pair.array_hash(candidate), score_closure=closure,
                full_bounds_cm2=[v*57/60 for v in updated],block_ranks=[rank_i,rank_s],
                target_d3_interval_m_s3=[lo_d3,hi_d3],previous_extrema_minimum_d3_m_s3=checks,
                dual=outcomes,identified=bool(updated[1]<=0 or updated[0]>0),
                hypothesis_supported=bool(updated[1]<=0 or updated[0]>0),
                preserved_costs=prior_scores['preserved_costs'],
                angular_d3_bounds_rad2_s6=prior_scores['new_bounds_rad2_s6'])


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1009 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_swing_position_d3_bound.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='A shared target D3 norm excludes both old position-only extrema and identifies the sign of the v1007 versus fourfold position difference.',
        controls='Reproduce the v1007 position-only bound; constrain the same full wrist track with six distances per block and a published interior D3 norm cap. Compute supporting ellipsoids with two bounded dual searches.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {1009:state}
        for version in range(1008,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (936,950,1007,1009)}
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
        candidate = right.astype(np.float64)
        raw = np.asarray(anchors[1007]['physical_axis_angle_updates_rad'])
        pair.require(raw.shape==(4,3,3) and np.isfinite(raw).all(),'Frozen saved joint updates')
        mean,std = stats[0],np.maximum(stats[1],.01)
        for k,name in enumerate((*JOINTS,'RHand')):
            idx = deps['names'].index(name)
            dims = slice(3*idx,3*(idx+1))
            candidate[list(FRAMES),dims] = (raw[:,k]-mean[dims])/std[dims]
        pair.require(pair.array_hash(candidate)==anchors[1007]['edited_array_sha256'],'Exact v1007 replay')
        warm_state = joint.read(WARM_STATE)
        warm_fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
        pair.require(warm_fixture['anchor_sha256']==receipt['file_sha256'],'v861 anchor file identity')
        anchors[861] = med.bound_json(warm_state['result'])
        result = analyze(trajectories,base,candidate,stats,anchors,published,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_SWING_POSITION_D3_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()

