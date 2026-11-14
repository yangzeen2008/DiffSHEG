"""Replay the frozen low-swing elbow witness with bounded axial twist."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_angular_d3_pose_budget as prior
from assets import c010_e9_right_history_world_wrist_seam_localization as world
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular_bounds
from assets import c010_e9_right_history_next_wrist_ik_proximal_cost as proximal
from assets import c010_e9_right_history_next_wrist_ik_distal_hand_rigidity as distal
from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as coordination


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_elbow_swing_budget_screen_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '14a4c623d63d460e592a9076710a61431ab3e3bf7ace752015d6bc99207466b2'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_swing_budget_joint_replay_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_SWING_BUDGET_JOINT_REPLAY'
CAP = .001
TWIST_LIMIT = .04
MAX_CALLS = 90
LIMIT = 45


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np,torch,rotation,fk = deps['np'],deps['torch'],deps['Rotation'],deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,std = stats[0],np.maximum(stats[1],.01)
    original_motion = trajectories[RIGHT].astype(np.float64)
    original = (original_motion[:,:141]*std+mean).reshape(60,47,3)
    _,world_original,pos_original = fk(original,skeleton)
    original_hand = rotation.from_rotvec(original[frames,hand_id])
    current = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))
    basis = fk.__globals__['C']

    def physical(motion):
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        d3 = deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]
        return mat[0][:,arm],d3

    def replay(increments, correction=None):
        edited = original.copy()
        edited[np.ix_(frames,ids)] = (current*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
        if correction is None:
            local,turned,_ = fk(edited,skeleton)
            restore = turned[frames,hand].transpose(0,2,1)@world_original[frames,hand]
            edited[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@restore@basis).as_rotvec()
        else:
            edited[frames,hand_id] = (original_hand*rotation.from_rotvec(correction)).as_rotvec()
        _,world_out,pos = fk(edited,skeleton)
        pair.require(np.allclose(world_out[:,hand],world_original[:,hand],rtol=0,atol=1e-12),
                     'Original world hand orientation')
        motion = original_motion.copy()
        for idx in (*ids,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (edited[frames,idx]-mean[dims])/std[dims]
        pair.require(np.array_equal(motion[:,141:],original_motion[:,141:]),'Fixed face')
        return (*physical(motion),pos[:,hand],pair.array_hash(motion),edited,motion)

    def distance(a,b):
        delta = deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
        delta[torch.eq(a,b).all(dim=-1).all(dim=-1).numpy()] = 0.
        return delta

    def rms(values):
        return float(np.sqrt(np.square(values).mean()))

    source = anchors[999]
    ik = source['ik']
    increments = np.asarray([ik['frames'][str(frame)]['arm_increments_rad'] for frame in frames])
    four_z = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    ref = {key:physical(trajectories[key])[0] for key in (BASE,OWN,RIGHT)}
    old_d3 = physical(original_motion)[1]
    four_mat,four_d3,four_wrist,four_sha,four_aa,four_motion = replay(four_z)
    mat,angular,wrist,edited_sha,start_aa,_ = replay(increments,np.asarray(ik['hand_correction_rotvec_rad']))
    pair.require(edited_sha==source['edited_array_sha256'] and
                 four_sha==anchors[989]['fourfold_array_sha256'],'Exact saved normalized array identities')
    masks = {key:value.numpy() for key,value in deps['support']('cold_start',0)['masks'].items()}
    masks['suffix'] = masks['interior'] & (np.arange(60)>=30)
    pair.require([int(masks[k].sum()) for k in ('full','interior','seam','suffix')]==[60,57,3,27]
                 and len(arm)==4 and torch.equal(ref[BASE][:30],ref[OWN][:30]),'Original pose support')
    packet = published['oracle_packet']
    prefix = packet['segment_errors']['gesture_pose/first_0:30/right_arm']
    costs = {}
    for region in ('full','interior','seam'):
        field = f'component_mse/gesture_pose/{region}/right_arm'
        base = packet['native173'][field]
        costs[region] = {BASE:base,OWN:base+published['costs']['history_propagation']['native173/'+field]}
    for key in (BASE,OWN):
        pair.require(np.isclose(60*costs['full'][key],57*costs['interior'][key]+3*costs['seam'][key],
                                rtol=1e-12,atol=1e-10),'Published regional pose closure')
    costs['suffix'] = {key:(57*value-30*prefix)/27 for key,value in costs['interior'].items()}

    def target_bands(candidate):
        result = {}
        for region in ('full','interior','seam','suffix'):
            bands = []
            for key,value in costs[region].items():
                separation = rms(distance(candidate,ref[key])[masks[region]])
                target = np.sqrt(value)
                bands.append((abs(target-separation),target+separation))
            lo,hi = max(x[0] for x in bands),min(x[1] for x in bands)
            pair.require(0<=lo<=hi,'Nonempty target pose band')
            result[region] = [lo,hi]
        prefix_band = np.sqrt((27*np.square(result['suffix'])+30*prefix)/57)
        lo,hi = result['interior']
        result['interior'] = [max(lo,prefix_band[0]),min(hi,prefix_band[1])]
        return result

    def compare_pose(candidate, reference):
        delta = distance(candidate,reference)
        pair.require(not delta[~masks['suffix']].any(),'Exactly common prefix and seams')
        a,b = target_bands(reference),target_bands(candidate)
        step = rms(delta[masks['suffix']])
        cap = step*(a['suffix'][1]+b['suffix'][1])
        lower = max(b['suffix'][0]**2-a['suffix'][1]**2,-cap)
        upper = min(b['suffix'][1]**2-a['suffix'][0]**2,cap)
        pair.require(lower<=upper,'Ordered suffix MSE bounds')
        rows = {}
        for region,n in (('interior',57),('full',60)):
            mse = [lower*27/n,upper*27/n]
            den = [a[region][idx]+b[region][idx] for idx in (0,1)]
            pair.require(den[0]>0,'Positive pose RMS denominator')
            direct = step*np.sqrt(27/n)
            basic = [max(-direct,min(mse[0]/den[0],mse[0]/den[1])),
                     min(direct,max(mse[1]/den[0],mse[1]/den[1]))]
            # Both errors share the same unchanged prefix and, for full, seam energy.
            common = 30*prefix
            if region=='full':
                common += 3*max(a['seam'][0],b['seam'][0])**2
            def fraction(value):
                scaled = np.sqrt(27)*value
                return scaled/np.hypot(scaled,np.sqrt(common))
            # The RMS change on the full support is a contraction of the suffix RMS change.
            # Its scale is the secant slope of the corresponding square-root map.
            scale = np.sqrt(27/n)*max(fraction(a['suffix'][1]),fraction(b['suffix'][1]))
            tightened = [max(basic[0],-step*scale),min(basic[1],step*scale)]
            pair.require(tightened[0]<=tightened[1],'Ordered intersection')
            rows[region] = dict(mse_bounds_rad2=mse,original_method_rms_bounds_rad=basic,
                                rms_bounds_rad=tightened,shared_cost_lower_rad2_frames=common,
                                shared_cost_derivative_upper=scale)
        return rows

    old_pose = compare_pose(mat,ref[RIGHT])
    four_pose = compare_pose(mat,four_mat)
    direct_outer = rms(distance(mat,ref[RIGHT]))
    pair.require(np.allclose(old_pose['full']['original_method_rms_bounds_rad'],ik['pose']['full']['rms_bounds_rad'],
                            rtol=1e-10,atol=1e-11),'v999 original pose bound parity')
    d3_support = deps['support']('cold_start',3)['masks']
    inner,seam = (d3_support[key].numpy() for key in ('interior','seam'))
    w_old,w_four,w_new = (np.diff(value,n=3,axis=0)/metric.DT**3
                          for value in (pos_original[:,hand],four_wrist,wrist))
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    wrist_bound = world.compare(w_new[inner],w_four[inner],radius,np)['bounds']
    pair.require(np.array_equal(w_new[seam],w_old[seam]) and np.array_equal(angular[seam],old_d3[seam])
                 and np.allclose(wrist_bound,source['wrist_interior_d3_bounds_m2_s6'],rtol=1e-10,atol=1e-8),
                 'Frozen wrist D3 and angular seams')
    from scipy.optimize import least_squares

    root, elbow = [skeleton['joint_nodes'][names.index(name)] for name in ('RArm','RArm1')]
    parent = skeleton['nodes'][root]['parent']
    pair.require(skeleton['nodes'][elbow]['parent']==root and skeleton['nodes'][hand]['parent']==elbow,
                 'Direct two-link chain')
    fixed = anchors[1006]
    _,world_v999,points_v999 = fk(start_aa,skeleton)
    target_elbow = points_v999[:,elbow].copy()
    target_elbow[frames] = np.asarray(fixed['witness_position_m'])
    axis = wrist[frames]-points_v999[frames,root]
    axis /= np.linalg.norm(axis,axis=1)[:,None]
    swivel = rotation.from_rotvec(np.asarray(fixed['circle_phase_rad'])[:,None]*axis).as_matrix()
    parent_world = world_v999[frames,parent]
    upper_world = swivel@world_v999[frames,root]
    fore_world = swivel@world_v999[frames,elbow]
    geometric = start_aa.copy()
    upper_local = parent_world.transpose(0,2,1)@upper_world
    hand_local = fore_world.transpose(0,2,1)@world_original[frames,hand]
    geometric[frames,ids[0]] = rotation.from_matrix(basis.T@upper_local@basis).as_rotvec()
    geometric[frames,hand_id] = rotation.from_matrix(basis.T@hand_local@basis).as_rotvec()
    _,world_fixed,fixed_points = fk(geometric,skeleton)
    pair.require(np.max(np.abs(fixed_points[:,elbow]-target_elbow))<1e-12 and
                 np.max(np.abs(fixed_points[:,hand]-wrist))<1e-12,'Frozen v1006 geometry parity')
    start_aa = geometric
    old_motion = original_motion.copy()
    for idx in (*ids,hand_id):
        dims = slice(3*idx,3*(idx+1))
        old_motion[frames,dims] = (start_aa[frames,idx]-mean[dims])/std[dims]
    old_mat,fixed_angular = physical(old_motion)
    old_pose = float(compare_pose(old_mat,ref[RIGHT])['full']['rms_bounds_rad'][1])+1e-12
    original_points = pos_original
    world_four = fk(four_aa,skeleton)[2]
    upper = fixed_points[frames,elbow]-fixed_points[frames,root]
    fore = fixed_points[frames,hand]-fixed_points[frames,elbow]
    old_upper = original_points[frames,elbow]-original_points[frames,root]
    old_fore = original_points[frames,hand]-original_points[frames,elbow]
    def unit(x):
        return x/np.linalg.norm(x,axis=1)[:,None]
    axes = np.stack((unit(upper),unit(fore)),axis=1)
    old_axes = np.stack((unit(old_upper),unit(old_fore)),axis=1)
    swings = np.arctan2(np.linalg.norm(np.cross(axes,old_axes),axis=2),(axes*old_axes).sum(axis=2))
    # Upper local rotation and wrist local rotation are each at least the
    # required world swing of the respective bone, with parent and hand fixed.
    lower_sq = float(np.square(swings).sum())
    pair.require(abs(np.sqrt(lower_sq/240)-fixed['swing_geodesic_proxy_rms_rad'])<1e-11,
                 'Frozen v1006 swing bound parity')
    original_local = rotation.from_rotvec(original[np.ix_(frames,(*ids,hand_id))].reshape(-1,3))

    def local_angles(z):
        turns = rotation.from_rotvec((axes*z.reshape(4,2,1)).reshape(-1,3)).as_matrix().reshape(4,2,3,3)
        upper_world = turns[:,0]@world_fixed[frames,root]
        fore_world = turns[:,1]@world_fixed[frames,elbow]
        local = np.stack((world_fixed[frames,parent].transpose(0,2,1)@upper_world,
                          upper_world.transpose(0,2,1)@fore_world,
                          fore_world.transpose(0,2,1)@world_original[frames,hand]),axis=1)
        return rotation.from_matrix((basis.T@local@basis).reshape(-1,3,3))

    evaluations = 0
    def residual(z):
        nonlocal evaluations
        evaluations += 1
        pair.require(evaluations<=900,'Residual evaluation budget')
        return (original_local.inv()*local_angles(z)).as_rotvec().ravel()

    fit = least_squares(residual,np.zeros(8),bounds=(-TWIST_LIMIT,TWIST_LIMIT),
                        max_nfev=MAX_CALLS,ftol=1e-12,xtol=1e-12,gtol=1e-12)
    pair.require(np.isfinite(fit.x).all() and np.linalg.norm(fit.fun)<=np.linalg.norm(residual(np.zeros(8)))+1e-12,
                 'Finite nonincreasing geodesic fit')
    pair.require(lower_sq<=float(fit.fun@fit.fun)+1e-12,'Swing lower bound parity')
    edit = start_aa.copy()
    edit[np.ix_(frames,(*ids,hand_id))] = local_angles(fit.x).as_rotvec().reshape(4,3,3)
    planned = fixed_points[:,elbow]
    wrist = fixed_points[:,hand]

    def elbow_rms(track):
        d = np.diff(track,n=3,axis=0)[inner]/metric.DT**3
        return float(np.sqrt(np.square(d).sum(axis=1).mean()))

    four_elbow = elbow_rms(world_four[:,elbow])
    pair.require(abs(elbow_rms(fixed_points[:,elbow])-fixed['witness_elbow_d3_rms_m_s3'])<1e-9,'Frozen v1006 elbow cost parity')
    desired = four_elbow-.02
    new_motion = original_motion.copy()
    for idx in (*ids,hand_id):
        dims = slice(3*idx,3*(idx+1))
        new_motion[frames,dims] = (edit[frames,idx]-mean[dims])/std[dims]
    normalized_aa = (new_motion[:,:141]*std+mean).reshape(60,47,3)
    _,new_world,new_pos = fk(normalized_aa,skeleton)
    new_mat,new_angular = physical(new_motion)
    e_error = float(np.linalg.norm(new_pos[:,elbow]-planned,axis=1).max())
    w_error = float(np.linalg.norm(new_pos[:,hand]-wrist,axis=1).max())
    rot_error = float(np.abs(new_world[:,hand]-world_original[:,hand]).max())
    pair.require(max(e_error,w_error,rot_error)<1e-12 and np.array_equal(new_motion[:,141:],four_motion[:,141:]),
                 'Actual normalized replay locks elbow, wrist, hand orientation and face')
    d_new = np.diff(new_pos[:,hand],n=3,axis=0)/metric.DT**3
    pair.require(np.array_equal(d_new[seam],w_four[seam]) and np.array_equal(new_angular[seam],four_d3[seam]),
                 'Exact wrist and angular seam costs')
    actual_wrist_bound = world.compare(d_new[inner],w_four[inner],radius,np)['bounds']
    pair.require(np.allclose(actual_wrist_bound,wrist_bound,atol=1e-8,rtol=0),'Preserved wrist bounds')
    pose = compare_pose(new_mat,ref[RIGHT])
    pose_four = compare_pose(new_mat,four_mat)
    pose_upper = float(pose['full']['rms_bounds_rad'][1])+1e-12
    field = 'gesture_jerk/interior/right_arm'
    cost = packet['native173']['component_mse/'+field]
    known = np.asarray([cost,cost+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    prefix_mask = np.repeat(deps['support']('cold_start',3)['endpoints'].numpy()[inner]<30,len(arm)*3)
    angular_tracks = {BASE:physical(trajectories[BASE])[1],OWN:physical(trajectories[OWN])[1],
                      'four':four_d3,'v999':angular,'unoptimized':fixed_angular,'new':new_angular}
    vectors = {key:value[inner].ravel()/np.sqrt(48*len(arm)) for key,value in angular_tracks.items()}
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                            rtol=1e-12,atol=1e-8),'Exact angular reference energy')
    def angle(key):
        return angular_bounds.extrema(vectors,key,'new',prefix_mask,known,energy,prefix_cost,np)['interior_bounds_rad2_s6']

    near = proximal.analyze(four_motion,new_motion,mean,std,skeleton,deps,metric.DT)
    far = distal.analyze(four_motion,new_motion,mean,std,skeleton,deps,metric.DT)
    relations = coordination.compare(four_motion,new_motion,(mean,std),skeleton,deps,metric.DT)
    wrist_now = new_pos[:,hand]*100
    actual_shift = float(np.linalg.norm(wrist_now-pos_original[:,hand]*100,axis=1).max())
    local_edit = (rotation.from_rotvec(original[np.ix_(frames,(*ids,hand_id))].reshape(-1,3)).inv()*
                  rotation.from_rotvec(normalized_aa[np.ix_(frames,(*ids,hand_id))].reshape(-1,3))).magnitude()
    max_joint = float(local_edit.max())
    amp = {}
    for start,stop in ((40,50),(0,60)):
        i,j = (idx+start for idx in np.triu_indices(stop-start,1))
        a,b = (np.linalg.norm(track[j]-track[i],axis=1)*100 for track in (four_wrist,new_pos[:,hand]))
        amp[f'{start}:{stop}'] = dict(gain_cm=rms(a)-rms(b),peak_delta_cm=float(b.max()-a.max()))
    pair.require(abs(amp['40:50']['gain_cm']-source['next_gain_cm'])<1e-9 and
                 abs(amp['0:60']['gain_cm']-source['full_gain_cm'])<1e-9,'Direct wrist amplitude parity')
    elbow_after = elbow_rms(new_pos[:,elbow])
    gate = bool(elbow_after<=desired and pose_upper<=CAP and max_joint<=.02 and
                actual_shift<=.2 and actual_wrist_bound[1]<=0 and amp['40:50']['gain_cm']>=.016839)
    return dict(case='04000/1234', twist_rad=fit.x.reshape(4,2).tolist(), solver_evaluations=int(fit.nfev),
        solver_success=bool(fit.success), swing_angles_rad=swings.tolist(),
        geodesic_full_rms_bracket_rad=[float(np.sqrt(max(0.,lower_sq-1e-12)/240)),float(np.linalg.norm(fit.fun)/np.sqrt(240))],
        prior_geodesic_full_rms_rad=float(np.linalg.norm(residual(np.zeros(8)))/np.sqrt(240)), unoptimized_pose_upper_rad=old_pose,actual_residual_evaluations=evaluations,
        wrist_residual_m=w_error, elbow_residual_m=e_error, world_hand_matrix_residual=rot_error,
        max_joint_increment_rad=max_joint, max_wrist_shift_cm=actual_shift,
        pose=pose, pose_four=pose_four, pose_upper_rad=pose_upper,
        angular_d3_vs_four_rad2_s6=angle('four'),angular_d3_vs_v999_rad2_s6=angle('v999'),angular_d3_vs_unoptimized_rad2_s6=angle('unoptimized'),
        wrist_d3_vs_four_m2_s6=actual_wrist_bound, wrist_position_vs_four_cm2=source['position_interior_bounds_cm2'],
        worst_wrist_d3_delta_m_s3=float((np.linalg.norm(d_new,axis=1)-np.linalg.norm(w_four,axis=1)).max()),
        elbow_d3_rms_m_s3=elbow_after, elbow_d3_delta_vs_four_m_s3=elbow_after-four_elbow,
        elbow_d3_delta_vs_v999_m_s3=elbow_after-elbow_rms(points_v999[:,elbow]),
        elbow_target_margin_m_s3=desired-elbow_after, amplitude=amp,
        proximal=near,distal=far,coordination_proxy=relations,
        physical_axis_angle_updates_rad=normalized_aa[np.ix_(frames,(*ids,hand_id))].tolist(),
        edited_array_sha256=pair.array_hash(new_motion),
        hypothesis_supported=gate, exact_seams=True, face_untouched=True,
        actual_pose_direction='UNKNOWN',actual_coordination='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1006 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_swing_budget_joint_replay.py'),
        prior_stop=admission.digest(OUT.with_name(OUT.name[:-1]+'1')/'STOP.json'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=.001, twist_limit_rad=TWIST_LIMIT, optimizer_max_nfev=MAX_CALLS, residual_evaluation_cap=900, full_joint_replays=1, max_joint_increment_rad=.02,
        hypothesis='The frozen v1006 elbow positions yield a joint witness within the 0.001 rad pose cap, preserving both wrist gates and the 0.02 m/s^3 elbow margin.',
        controls='Construct the v1006 swivel analytically. Fit eight fixed-geometry twist variables once and directly replay the original gates without scanning phases.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {1006:state}
        for version in range(1005,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (936,950,989,999,1006)}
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_SWING_BUDGET_JOINT_REPLAY', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
