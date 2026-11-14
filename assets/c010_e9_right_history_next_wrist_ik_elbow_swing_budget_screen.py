"""Minimize required bone swing at fixed wrist and elbow D3 threshold."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_angular_d3_pose_budget as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_fixed_elbow_twist_pose_bound_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'ab06e940c66a7cdca3b4fa5f28da71aaef67b241d18367175ed160c2c1ca445b'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_elbow_swing_budget_screen_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_ELBOW_SWING_BUDGET_SCREEN'
LIMIT = 45
PHASE_CAP = .05
ELBOW_MARGIN = .02
MAXITER = 60
MAX_EVALUATIONS = 400


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    from scipy.optimize import minimize

    np, rotation, fk = deps['np'], deps['Rotation'], deps['fk']
    names = deps['names']
    frames = list(FRAMES)
    arm_ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    root, elbow, wrist = [skeleton['joint_nodes'][names.index(name)] for name in ('RArm','RArm1','RHand')]
    pair.require(skeleton['nodes'][elbow]['parent']==root and skeleton['nodes'][wrist]['parent']==elbow,
                 'Direct two-link arm geometry')
    mean,std = stats[0],np.maximum(stats[1],.01)
    motion = trajectories[RIGHT].astype(np.float64)
    raw = (motion[:,:141]*std+mean).reshape(60,47,3)
    reference_world = fk(raw,skeleton)[1]
    basis = fk.__globals__['C']
    ik = anchors[999]['ik']
    current = rotation.from_rotvec(raw[np.ix_(frames,arm_ids)].reshape(-1,3))

    def replay(increments, correction=None):
        aa = raw.copy()
        aa[np.ix_(frames,arm_ids)] = (current*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
        if correction is None:
            local,world,_ = fk(aa,skeleton)
            restore = world[frames,wrist].transpose(0,2,1)@reference_world[frames,wrist]
            aa[frames,hand_id] = rotation.from_matrix(local[frames,wrist]@basis.T@restore@basis).as_rotvec()
        else:
            aa[frames,hand_id] = (rotation.from_rotvec(raw[frames,hand_id])*rotation.from_rotvec(correction)).as_rotvec()
        norm = motion.copy()
        for idx in (*arm_ids,hand_id):
            cols = slice(3*idx,3*(idx+1))
            norm[frames,cols] = (aa[frames,idx]-mean[cols])/std[cols]
        _,world,points = fk(aa,skeleton)
        pair.require(np.max(np.abs(world[:,wrist]-reference_world[:,wrist]))<1e-12,'World hand orientation replay')
        return pair.array_hash(norm),points

    four_sha,four = replay(4*np.asarray([anchors[950]['frames'][str(t)]['local_increment_rad'] for t in frames]))
    edited_sha,pts = replay(np.asarray([ik['frames'][str(t)]['arm_increments_rad'] for t in frames]),
                            np.asarray(ik['hand_correction_rotvec_rad']))
    pair.require(four_sha==anchors[989]['fourfold_array_sha256'] and edited_sha==anchors[999]['edited_array_sha256'],
                 'Frozen normalized array identities')
    pair.require(np.array_equal(four[:,root],pts[:,root]),'Identical upper arm root')
    roots,wrists = pts[frames,root],pts[frames,wrist]
    elbows = pts[:,elbow]
    lengths = np.asarray([np.linalg.norm(skeleton['nodes'][i]['offset'])/100 for i in (elbow,wrist)])
    axis = wrists-roots
    span = np.linalg.norm(axis,axis=1)
    axis /= span[:,None]
    axial = (lengths[0]**2-lengths[1]**2+span**2)/(2*span)
    radii = np.sqrt(lengths[0]**2-axial**2)
    centers = roots+axial[:,None]*axis
    u = (elbows[frames]-centers)/radii[:,None]
    v = np.cross(axis,u)
    pair.require(np.isfinite(radii).all() and radii.min()>0 and
                 np.max(np.abs(np.linalg.norm(u,axis=1)-1))<1e-12 and
                 np.max(np.abs((axis*u).sum(axis=1)))<1e-12,'Feasible nondegenerate elbow circles')

    support = deps['support']('cold_start',3)
    interior,seam = (support['masks'][k].numpy() for k in ('interior','seam'))
    endpoints = support['endpoints'].numpy()
    def d3(x):
        return np.diff(x,n=3,axis=0)/metric.DT**3

    mapping = np.zeros((60,3,8))
    for j,frame in enumerate(frames):
        mapping[frame,:,2*j:2*j+2] = radii[j]*np.column_stack((u[j],v[j]))
    fixed = elbows.copy()
    fixed[frames] = centers
    a = d3(fixed)[interior].ravel()/np.sqrt(int(interior.sum()))
    A = d3(mapping)[interior].reshape(-1,8)/np.sqrt(int(interior.sum()))
    pair.require(not d3(mapping)[seam].any(),'All nine seam derivatives fixed')

    def quadratic(x):
        values = a+A@x
        return float(values@values),2*values@A

    def circle(theta):
        return np.column_stack((np.cos(theta),np.sin(theta))).ravel()

    def gradient(theta):
        _,g = quadratic(circle(theta))
        deriv = np.column_stack((-np.sin(theta),np.cos(theta)))
        return (g.reshape(4,2)*deriv).sum(axis=1)

    def direct(track):
        return float(np.sqrt(np.square(d3(track)[interior]).sum(axis=1).mean()))

    fourfold,original = direct(four[:,elbow]),direct(elbows)
    pair.require(abs(original-fourfold-anchors[1002]['elbow_d3_interior_rms_delta_m_s3'])<1e-8 and
                 abs(np.sqrt(quadratic(circle(np.zeros(4)))[0])-original)<1e-8,'Published elbow D3 parity')
    original_positions = fk(raw,skeleton)[2]
    upper_original = original_positions[frames,elbow]-original_positions[frames,root]
    fore_original = original_positions[frames,wrist]-original_positions[frames,elbow]
    upper_ref = upper_original/lengths[0]
    fore_ref = fore_original/lengths[1]
    evaluations = 0

    def swing(theta):
        nonlocal evaluations
        evaluations += 1
        pair.require(evaluations<=MAX_EVALUATIONS,'Swing evaluation cap')
        track = (fixed+mapping@circle(theta))[frames]
        bones = np.stack(((track-roots)/lengths[0],(wrists-track)/lengths[1]),axis=1)
        reference = np.stack((upper_ref,fore_ref),axis=1)
        angles = np.arctan2(np.linalg.norm(np.cross(bones,reference),axis=2),(bones*reference).sum(axis=2))
        return float(np.square(angles).sum()),angles

    seed = np.asarray(anchors[1004]['phases_rad'])
    goal = fourfold-ELBOW_MARGIN
    seed_cost,_ = swing(seed)
    pair.require(abs(np.sqrt(seed_cost/240)-anchors[1005]['geodesic_full_rms_bracket_rad'][0])<1e-11 and
                 abs(np.sqrt(quadratic(circle(seed))[0])-anchors[1004]['elbow_d3_rms_m_s3'])<1e-8,
                 'Frozen prior swing and elbow parity')
    pair.require(np.max(np.abs(seed))<PHASE_CAP and quadratic(circle(seed))[0]<goal**2,'Feasible seed')
    fit = minimize(lambda theta:1e4*swing(theta)[0],seed,method='SLSQP',
                   bounds=[(-PHASE_CAP,PHASE_CAP)]*4,
                   constraints=({'type':'ineq','fun':lambda theta:goal**2-quadratic(circle(theta))[0],
                                 'jac':lambda theta:-gradient(theta)},),
                   options={'maxiter':MAXITER,'ftol':1e-12})
    pair.require(np.isfinite(fit.x).all(),'Finite bounded circle result')
    theta = seed.copy()
    for fraction in (1.,.999999,.9999,.99,.9,.5):
        proposal = seed+fraction*(fit.x-seed)
        if direct(fixed+mapping@circle(proposal))<=goal and np.max(np.abs(proposal))<=PHASE_CAP:
            theta = proposal
            break
    new_cost,angles = swing(theta)
    coords = circle(theta)
    witness = fixed+mapping@coords
    rms = direct(witness)
    bone_residual = max(np.abs(np.linalg.norm(witness[frames]-roots,axis=1)-lengths[0]).max(),
                        np.abs(np.linalg.norm(witness[frames]-wrists,axis=1)-lengths[1]).max())
    pair.require(bone_residual<1e-12 and np.array_equal(d3(witness)[seam],d3(elbows)[seam]) and
                 abs(rms-np.sqrt(quadratic(coords)[0]))<1e-8,'Direct length, seam and energy parity')
    norms = [np.linalg.norm(d3(p)[interior],axis=1) for p in (four[:,elbow],elbows,witness)]
    local = norms[2]-norms[0]
    other = {}
    for order in (1,2):
        mask = deps['support']('cold_start',order)['masks']['interior'].numpy()
        values = [np.linalg.norm((np.diff(p,n=order,axis=0)/metric.DT**order)[mask],axis=1)
                  for p in (four[:,elbow],elbows,witness)]
        other[str(order)] = dict(rms=[float(np.sqrt(np.square(v).mean())) for v in values],
                                 peak=[float(v.max()) for v in values])
    return dict(case='04000/1234', witness_position_m=witness[frames].tolist(), frames=frames,
        circle_phase_rad=theta.tolist(), required_swing_rad=angles.tolist(),
        swing_geodesic_proxy_rms_rad=float(np.sqrt(new_cost/240)), prior_swing_geodesic_proxy_rms_rad=float(np.sqrt(seed_cost/240)),
        swing_energy_change_rad2=new_cost-seed_cost, actual_swing_evaluations=evaluations, circle_radius_m=radii.tolist(), bone_lengths_m=lengths.tolist(),
        max_bone_residual_m=float(bone_residual), elbow_displacement_vs_v999_cm=(100*np.linalg.norm(witness[frames]-elbows[frames],axis=1)).tolist(),
        fourfold_elbow_d3_rms_m_s3=fourfold,
        v999_elbow_d3_rms_m_s3=original, witness_elbow_d3_rms_m_s3=rms,
        witness_d3_rms_delta_vs_four_m_s3=rms-fourfold, worst_local_d3_increase_vs_four_m_s3=float(local.max()),
        local_d3_increase_endpoints=endpoints[interior][local>1e-9].tolist(),
        d3_peaks_m_s3=[float(v.max()) for v in norms], other_derivatives=other,
        solver_success=bool(fit.success),iterations=int(fit.nit),function_calls=int(fit.nfev),
        next_gain_cm=anchors[999]['next_gain_cm'],full_gain_cm=anchors[999]['full_gain_cm'],
        wrist_d3_target_bounds_m2_s6=anchors[999]['wrist_interior_d3_bounds_m2_s6'],
        v999_pose_upper_rad=anchors[1002]['combined_upper_rad'], exact_seams=True,
        hypothesis_supported=bool(rms<=goal and new_cost<seed_cost-1e-9), physical_joint_replay='UNKNOWN',actual_coordination='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1005 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_elbow_swing_budget_screen.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=.001, phase_cap_rad=PHASE_CAP, optimizer_maxiter=MAXITER, swing_eval_cap=MAX_EVALUATIONS, elbow_margin_m_s3=ELBOW_MARGIN,
        hypothesis='An alternate four-frame elbow-circle point reduces necessary swing energy while holding elbow D3 RMS at least 0.02 below fourfold.',
        controls='Start at the published v1004 phase, minimize summed squared bone swings once and replay both lengths and all affected derivative costs. Fixed interpolation for numerical boundary repair.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {1005:state}
        for version in range(1004,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (950,989,999,1002,1004,1005)}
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
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_ELBOW_SWING_BUDGET_SCREEN', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
