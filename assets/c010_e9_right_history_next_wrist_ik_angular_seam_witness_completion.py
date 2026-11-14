"""Complete v980 interior extremal witnesses with common seam target vectors."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_angular_warm_tail_bound as seam_prior

from assets import c010_e9_right_history_next_wrist_ik_angular_projection_identification as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = seam_prior.OUT.parent/'c010_fm_e9_right_history_next_wrist_ik_angular_seam_energy_certificate_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'fd2fe3bf699d9a682c714a355ae0c7ad10b767e675c49d0adfd0f4dff47e1e2c'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_angular_seam_witness_completion_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_ANGULAR_SEAM_WITNESS_COMPLETION'
WARM_STATE = ROOT/'logs/c010_fm_e9_terminal_warm_window_cost_boundary_LOCAL_20261112_v1/final_state.json'
WARM_SHA = '36de21e7d4a3db27cae36bb0a56b5fe8b49f9ea58c35c45cfa7fa10996152a4d'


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

    def d3(motion,selected=mask):
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        result = deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]
        return result[selected].ravel()/np.sqrt(count*len(arm))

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
    warm_scores = anchors[861]['scores']
    warm_names = ('right_history','baseline_history','own_history')
    new_motions = [trajectories[RIGHT]]
    for motion in (baseline,trajectories[OWN]):
        probe = trajectories[RIGHT].copy()
        probe[30:40] = motion[30:40]
        new_motions.append(probe)
    new_refs = [d3(motion) for motion in new_motions]
    new_costs = []
    for key,pred in zip(warm_names,new_refs):
        row = warm_scores[key]
        series = row['derivative']['gesture_3']['right_arm']
        pair.require(row['target_sha256']==packet['target_sha256'] and np.array_equal(pred[prefix],a[prefix])
                     and np.isclose(pred@pred,row['self_motion'][field]['prediction_energy'],rtol=1e-12,atol=1e-7)
                     and np.isclose(energy,row['self_motion'][field]['target_energy'],rtol=1e-12,atol=1e-8)
                     and np.isclose(first_cost,row['costs']['segment_errors/'+first],rtol=1e-12,atol=1e-8)
                     and np.isclose(30*series['original_later_mean'],10*series['warm_mean']+
                                    series['artificial_seam_sum']+series['unaffected_tail_sum'],rtol=1e-12,atol=1e-7),
                     'Warm-score provenance and exact regional closure')
        new_costs.append(row['costs']['native173/component_mse/'+field])
    pair.require(all(np.array_equal(vec[np.repeat(endpoints>=43,12)],new_refs[0][np.repeat(endpoints>=43,12)])
                     for vec in new_refs),'Identical v861 interior tail predictions')
    all_refs = [a,o,*new_refs]
    all_costs = np.asarray([*known,*new_costs])
    refs = np.stack([vec[~prefix] for vec in all_refs])
    gram = refs@refs.T
    pair.require(np.linalg.matrix_rank(refs)==len(all_refs),'Independent published suffix references')
    u = refs.T@np.linalg.solve(gram,(np.asarray([vec@vec for vec in all_refs])+energy-all_costs)/2)
    v = -pref_norm*(refs.T@np.linalg.solve(gram,np.ones(len(all_refs))))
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
    bounds,witnesses,interior_targets = [],[],[]
    for sign in (-1,1):
        x = float(np.clip(center+sign*rad*linear/np.hypot(linear,2*free_norm*np.sqrt(q2)),lo,hi))
        residual = float(prefix_residual(x))
        pair.require(residual>=-1e-8,'Feasible additional prefix')
        y = np.empty_like(a)
        y[prefix] = x*axis+(constraint-diff_parallel*x)/diff_norm*delta_prefix_free+np.sqrt(max(0.,residual))*extra_axis
        y[~prefix] = u+x*v-sign*np.sqrt(max(0.,peak-q2*(x-center)**2))*free/free_norm
        pair.require(np.allclose([np.square(z-y).sum() for z in (*all_refs,b)],[*all_costs,baseline_cost],
                                 atol=1e-8,rtol=1e-12) and np.isclose(y@y,energy,atol=1e-8,rtol=1e-12)
                     and np.allclose([np.square(z[prefix]-y[prefix]).sum() for z in (a,b)],
                                     [known_first,baseline_first],atol=1e-8,rtol=1e-12),
                     'Reconstructed extrema satisfy all five costs and target energy')
        cost = float(shift-2*y@change)
        bounds.append(cost)
        interior_targets.append(y)
        tail_mask = np.repeat(endpoints>=43,12)
        tail_cost = float(48*np.square((y-new_refs[0])[tail_mask]).sum())
        tail_total = warm_scores['right_history']['derivative']['gesture_3']['right_arm']['unaffected_tail_sum']
        seam_required = tail_total-tail_cost
        witnesses.append(dict(prefix_projection=x,target_projection=float(y@change),paired_error_delta=cost,
            tail_interior_error_sum_rad2_s6=tail_cost,required_final_seam_error_sum_rad2_s6=seam_required))
    old = anchors[981]['new_bounds_rad2_s6']
    pair.require(bounds[0]>=old[0]-1e-6 and bounds[1]<=old[1]+1e-6,'Nonexpanding bound')
    tail = warm_scores['right_history']['derivative']['gesture_3']['right_arm']['unaffected_tail_sum']
    seam_total = 9*warm_scores['right_history']['costs']['native173/component_mse/gesture_jerk/seam/right_arm']
    seam_mask = support['masks']['seam'].numpy()
    seam_end = support['endpoints'].numpy()[seam_mask]
    first_seam = np.repeat(seam_end<33,12)
    middle_seam = np.repeat(seam_end==40,12) | np.repeat(seam_end==41,12) | np.repeat(seam_end==42,12)
    final_seam = np.repeat(seam_end>=50,12)
    pair.require(seam_end.tolist()==[30,31,32,40,41,42,50,51,52],'Frozen seam support')
    seam_field = 'gesture_jerk/seam/right_arm'
    key = 'component_mse/'+seam_field
    seam_energy = packet['self_motion'][seam_field]['target_energy']*9/48
    right_seam_ref = d3(new_motions[0],seam_mask)
    seam_rows = list(map(lambda m:d3(m,seam_mask),(trajectories[BASE],trajectories[OWN],baseline,*new_motions)))
    seam_costs = np.asarray([packet['native173'][key],packet['native173'][key]+history['native173/'+key],
        packet['native173'][key]-fixed['native173/'+key],*(warm_scores[k]['costs']['native173/'+key] for k in warm_names)])*9/48
    pairs = []
    rhs = []
    def projection(row, value):
        pairs.append(row)
        rhs.append(value)
    for prediction,cost in zip(seam_rows,seam_costs):
        projection(prediction,float((prediction@prediction+seam_energy-cost)/2))
    seam_delta = published['left_and_other_gesture_d3']['right_arm']
    for i,j,label in ((1,0,'history_propagation'),(0,2,'fixed_history')):
        x,z = seam_rows[i]*first_seam,seam_rows[j]*first_seam
        projection(x-z,float((x@x-z@z-30/48*seam_delta[label]['first_cross_seam'])/2))
    mid_costs = [warm_scores[k]['derivative']['gesture_3']['right_arm']['artificial_seam_sum']/48 for k in warm_names]
    for index in (1,2):
        x,z = seam_rows[3+index]*middle_seam,right_seam_ref*middle_seam
        projection(x-z,float((x@x-z@z-mid_costs[index]+mid_costs[0])/2))
    from scipy.optimize import minimize

    blocks = (first_seam,middle_seam,final_seam)
    first_interior = np.repeat((endpoints>=33)&(endpoints<=39),12)
    tail_interior = np.repeat(endpoints>=43,12)
    all_seam_ref = np.stack(seam_rows)
    completed = []
    for y,witness in zip(interior_targets,witnesses):
        trial_pairs,trial_rhs = list(pairs),list(rhs)
        warm_first = []
        for key,pred in zip(warm_names,new_refs):
            observed = 10*warm_scores[key]['derivative']['gesture_3']['right_arm']['warm_mean']/48
            warm_first.append(float(observed-np.square((pred-y)[first_interior]).sum()))
        for index in (1,2):
            x,z = seam_rows[3+index]*first_seam,right_seam_ref*first_seam
            trial_pairs.append(x-z)
            trial_rhs.append(float((x@x-z@z-warm_first[index]+warm_first[0])/2))
        matrix = np.stack(trial_pairs)
        rhs_array = np.asarray(trial_rhs)
        origin,_,rank,_ = np.linalg.lstsq(matrix,rhs_array,rcond=None)
        linear_error = float(np.max(np.abs(matrix@origin-rhs_array)))
        pair.require(linear_error<1e-8,'Consistent augmented seam projections')
        budgets = np.asarray([warm_first[0],mid_costs[0],witness['required_final_seam_error_sum_rad2_s6']/48])
        pair.require(np.isclose(budgets.sum(),seam_costs[3],rtol=1e-12,atol=1e-8),'Disjoint right seam closure')
        # Restrict search to the span of the rows on each block. The orthogonal
        # complement on every block can add squared error without changing any projection.
        local_axes = []
        for mask_block in blocks:
            local = matrix[:,mask_block]
            _,_,axes = np.linalg.svd(local,full_matrices=True)
            k = np.linalg.matrix_rank(local)
            local_axes.append(axes[:k])
        search_basis = np.zeros((len(origin),sum(len(axes) for axes in local_axes)))
        column = 0
        for mask_block,axes in zip(blocks,local_axes):
            search_basis[mask_block,column:column+len(axes)] = axes.T
            column += len(axes)
        coupled = matrix@search_basis
        _,_,vt = np.linalg.svd(coupled,full_matrices=True)
        null = search_basis@vt[rank:].T
        pair.require(np.max(np.abs(matrix@null),initial=0.)<1e-8,'Coupled null space')
        ref_delta = origin-right_seam_ref

        def block_residual(q):
            diff = ref_delta+null@q
            return (budgets-np.asarray([np.square(diff[m]).sum() for m in blocks]))/10000

        def block_jacobian(q):
            diff = ref_delta+null@q
            return np.stack([-2*diff[m]@null[m]/10000 for m in blocks])

        q = np.zeros(null.shape[1])
        solver_iterations = 0
        solver_status = 'minimum norm witness'
        if block_residual(q).min()<0 and len(q):
            fit = minimize(lambda x:.5*float(x@x),q,jac=lambda x:x,
                constraints=({'type':'ineq','fun':block_residual,'jac':block_jacobian},),
                method='SLSQP',options={'maxiter':80,'ftol':1e-12})
            q = fit.x
            solver_iterations = int(fit.nit)
            solver_status = str(fit.message)
        slack = block_residual(q)*10000
        witness.update(solver_iterations=solver_iterations,solver_status=solver_status,
                       block_slack_rad2_s6=(48*slack).tolist(),augmented_rank=int(rank))
        if slack.min()<-1e-7:
            completed.append(False)
            witness['seam_completion_verified'] = False
            continue
        y_seam = origin+null@q
        for mask_block,axes,residual_energy in zip(blocks,local_axes,slack):
            residual = np.eye(int(mask_block.sum()))-axes.T@axes
            direction = residual[:,int(np.argmax(np.diag(residual)))]
            direction /= np.linalg.norm(direction)
            y_seam[mask_block] += np.sqrt(max(0.,residual_energy))*direction
        actual_total = np.square(all_seam_ref-y_seam).sum(axis=1)
        actual_norm = y_seam@y_seam
        error = float(max(np.max(np.abs(actual_total-seam_costs)),abs(actual_norm-seam_energy),
                          np.max(np.abs(matrix@y_seam-rhs_array))))
        for k,pred,seam_pred,first_cost_v,mid_cost_v in zip(warm_names,new_refs,seam_rows[3:],warm_first,mid_costs):
            se = np.square(seam_pred-y_seam)
            original_series = warm_scores[k]['derivative']['gesture_3']['right_arm']
            actual = np.asarray([se[first_seam].sum()+np.square((pred-y)[first_interior]).sum(),
                                 se[middle_seam].sum(),
                                 se[final_seam].sum()+np.square((pred-y)[tail_interior]).sum()])
            expected = np.asarray([10*original_series['warm_mean'],original_series['artificial_seam_sum'],
                                   original_series['unaffected_tail_sum']])/48
            error = max(error,float(np.max(np.abs(actual-expected))),float(abs(se[first_seam].sum()-first_cost_v)),
                        float(abs(se[middle_seam].sum()-mid_cost_v)))
        pair.require(error<1e-7,'Completed common seam witness satisfies every score constraint')
        witness.update(seam_completion_verified=True,max_constraint_residual=float(error),
            right_history_seam_error_sums_rad2_s6=[float(48*np.square((right_seam_ref-y_seam)[m]).sum()) for m in blocks],
            seam_target_vector_normalized=y_seam.tolist(),interior_target_vector_normalized=y.tolist())
        completed.append(True)
    seam_certificate = dict(verified_witnesses=sum(completed),both_extrema_verified=all(completed),
                            independent_constraint_ranks=[w['augmented_rank'] for w in witnesses],
                            target_energy_rad2_s6=float(48*seam_energy))
    projections = [(shift-bounds[1])/2,(shift-bounds[0])/2]
    return dict(old_bounds_rad2_s6=old,new_bounds_rad2_s6=bounds,
                old_prefix_projection=anchors[981]['new_prefix_projection'],new_prefix_projection=[float(lo),float(hi)],
                additional_baseline_prefix_cost_rad2_s6=float(baseline_first),
                oracle_prefix_cost_rad2_s6=float(known_first),projection_range_rad2_s6=projections,
                projection_threshold_rad2_s6=shift/2,extrema=witnesses,score_closure=closures,
                identified=bool(bounds[1]<=0 or bounds[0]>0),
                hypothesis_supported=all(completed),
                support=list(range(43,50)),preserved_costs=anchors[981]['preserved_costs'],seam_certificate=seam_certificate,
                independent_suffix_reference_count=len(all_refs),tail_error_sum_rad2_s6=tail,
                all_seams_error_sum_rad2_s6=seam_total)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v981 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_angular_seam_witness_completion.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='Both v980 interior extrema admit a common seam target satisfying all selected published seam and band costs.',
        controls='Use two fixed extrema and solve three convex block-ball constraints on the coupled linear null space with at most 80 iterations per extremum; fill residual energies analytically and verify exact published costs.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {981:state}
        for version in range(980,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (950,981)}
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_ANGULAR_SEAM_WITNESS_COMPLETION', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
