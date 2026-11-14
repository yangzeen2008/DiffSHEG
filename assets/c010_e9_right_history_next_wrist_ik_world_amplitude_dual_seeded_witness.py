"""Verify opposite signs starting from the v987 amplitude-constrained dual supports."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_world_amplitude_dual_bound as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '782c6ec3cdba03ed88f2ae049d41ad3859ea4808767dfc0116f6746f55d79059'
WARM_STATE, WARM_SHA = prior.WARM_STATE, prior.WARM_SHA
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_world_amplitude_dual_seeded_witness_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_WORLD_AMPLITUDE_DUAL_SEEDED_WITNESS'


ITERATIONS = 70
SIGN_MARGIN_CM2 = .001


def analyze(trajectories, baseline, candidate, stats, anchors, published, metric, deps, deadline):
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

    old,_,_ = solve(len(vectors))
    previous = anchors[983]
    pair.require(np.allclose(old,previous['updated_bounds_cm2'],rtol=1e-10,atol=1e-8),'v983 position parity')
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
    from scipy.optimize import minimize

    coupled = anchors[987]
    target_d3 = (lo_d3+hi_d3)/2
    b = A.T@offset
    gram = A.T@A
    g = np.r_[Ni.T@change,np.zeros(dim_s)]
    unit = np.r_[np.ones(dim_i),np.zeros(dim_s)]
    contrast_offset = float((c+f-2*yi)@change)
    amplitude_supports = ((40,50),(0,60))
    amplitude_ranges = [anchors[935]['rows'][f'{a}:{b}']['right']['target_interval_cm']
                        for a,b in amplitude_supports]
    terms = []
    for (start,stop),band in zip(amplitude_supports,amplitude_ranges):
        i,j = np.triu_indices(stop-start,1)
        pair.require(len(i)==anchors[935]['rows'][f'{start}:{stop}']['right']['pair_count'],'Exact pair convention')
        # Sum over all unique pairs equals n times the centered sum of squares.
        n = stop-start
        values = center[start:stop]
        maps = N[start:stop]
        scale_amp = np.sqrt(count*n/len(i))/((band[0]+band[1])/2)
        terms.append(((values-values.mean(axis=0)).ravel()*scale_amp,
                      (maps-maps.mean(axis=0)).reshape(3*n,-1)*scale_amp))

    def constraints(q):
        if time.monotonic()>deadline:
            raise ValueError('Frozen amplitude witness wall limit')
        d3 = A@q+offset
        amplitudes = [off+mat@q for off,mat in terms]
        return np.asarray([q[:dim_i]@q[:dim_i]/ri2-1,
                           q[dim_i:]@q[dim_i:]/rs2-1,
                           d3@d3/target_d3**2-1,
                           *(v@v-1 for v in amplitudes)])

    def jac(q):
        return 2*np.stack((q*unit/ri2,q*(1-unit)/rs2,(gram@q+b)/target_d3**2,
                           *((off+mat@q)@mat for off,mat in terms)))

    def amplitudes_for(target):
        result = []
        for start,stop in amplitude_supports:
            i,j = np.triu_indices(stop-start,1)
            result.append(float(np.sqrt(np.square(target[start+i]-target[start+j]).sum()/len(i))))
        return result

    from scipy.linalg import cho_factor,cho_solve

    diag = np.diag(unit/ri2)
    quadratics = [(np.diag((1-unit)/rs2),np.zeros_like(g),0.)]
    dual_terms = [(offset/hi_d3,A/hi_d3)]
    for (off,mat),band in zip(terms,amplitude_ranges):
        ratio = ((band[0]+band[1])/2)/band[1]
        dual_terms.append((off*ratio,mat*ratio))
    for off,mat in dual_terms:
        quadratics.append((mat.T@mat,mat.T@off,float(off@off)))
    matrices,linear,constants = map(np.asarray,zip(*quadratics))
    witnesses = []
    for sign,row in zip((-1.,1.),coupled['dual']):
        weights = np.asarray(row['weights'])
        Q = diag+np.tensordot(weights,matrices,axes=1)
        beta = weights@linear
        chol = cho_factor(Q,check_finite=False)
        q0 = -cho_solve(chol,beta,check_finite=False)
        allowance = 1+weights@(1-constants)-beta@q0
        h = -sign*g
        v = cho_solve(chol,h,check_finite=False)
        seed = q0+np.sqrt(allowance/(h@v))*v
        pair.require(abs(float(h@seed)-row['support'])<1e-9,'v987 supporting point replay')
        original_amplitude = amplitudes_for((center+N@seed)*np.sqrt(count))
        initial_residuals = constraints(seed).tolist()
        def signed_gate(q):
            return sign*(contrast_offset-2*g@q)-SIGN_MARGIN_CM2
        fit = minimize(lambda q:.5*float((q-seed)@(q-seed)),seed,jac=lambda q:q-seed,
            constraints=({'type':'eq','fun':constraints,'jac':jac},
                         {'type':'ineq','fun':signed_gate,'jac':lambda q:-2*sign*g}),
            method='SLSQP',options={'maxiter':ITERATIONS,'ftol':1e-13})
        target = (center+N@fit.x)*np.sqrt(count)
        interior_errors = [float(np.square((p-target)[interior]).sum()/57) for p in tracks]
        seam_errors = [float(np.square((p-target)[seam]).sum()/57) for p in tracks]
        max_residual = float(max(np.max(np.abs(np.asarray(interior_errors)-costs)),
                                 np.max(np.abs(np.asarray(seam_errors)-seam_costs))))
        measured_d3 = float(np.sqrt(np.square(np.diff(target/100,n=3,axis=0)[d3mask]/metric.DT**3).sum()/48))
        diff = float((np.square((edit-target)[interior]).sum()-np.square((ref-target)[interior]).sum())/57)
        measured_amplitude = amplitudes_for(target)
        verified = bool(max_residual<=1e-8 and lo_d3<=measured_d3<=hi_d3 and
                        all(lo<=value<=hi for value,(lo,hi) in zip(measured_amplitude,amplitude_ranges)) and
                        coupled['updated_bounds_cm2'][0]<=diff<=coupled['updated_bounds_cm2'][1] and sign*diff>=.00099999)
        witnesses.append(dict(verified=verified,solver_success=bool(fit.success),message=str(fit.message),iterations=int(fit.nit),
            max_position_distance_residual_cm2=max_residual,interior_d3_rms_m_s3=measured_d3,
            signed_position_difference_cm2=diff,full_signed_position_difference_cm2=diff*57/60,
            dual_seed_amplitudes_cm=original_amplitude,amplitudes_cm=measured_amplitude,
            initial_constraint_residuals=initial_residuals,
            final_constraint_residuals=constraints(fit.x).tolist(),target_wrist_cm=target.tolist()))
    return dict(coupled_outer_bounds_cm2=coupled['updated_bounds_cm2'],target_d3_interval_m_s3=[lo_d3,hi_d3],
                amplitude_ranges_cm=amplitude_ranges,block_ranks=[rank_i,rank_s],witnesses=witnesses,
                hypothesis_supported=all(w['verified'] for w in witnesses),identified=False,
                preserved_costs=previous['preserved_costs'],
                angular_d3_bounds_rad2_s6=previous['angular_d3_bounds_rad2_s6'])


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v987 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_world_amplitude_dual_seeded_witness.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='Opposite position-error signs are both feasible after equality correction from the two v987 dual support points.',
        controls='Rebuild each verified v987 support point. Correct once per sign with the two position spheres, D3 and two amplitude equalities, fixed sign margin and direct score replay.',
        correction_max_iterations=ITERATIONS, sign_margin_cm2=SIGN_MARGIN_CM2, amplitude_windows=((40,50),(0,60)), limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {987:state}
        for version in range(986,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,950,983,987)}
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
        result = analyze(trajectories,base,candidate,stats,anchors,published,metric,deps,start+LIMIT)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_WORLD_AMPLITUDE_DUAL_SEEDED_WITNESS', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
