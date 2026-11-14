"""Check frozen displacement scales against the unchanged pose and wrist criteria."""

import os
import time

from assets import c010_e9_right_history_next_wrist_d3_ik_locked_min_pose as prior
from assets import c010_e9_right_history_next_wrist_direction_ik as original_ik
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular
from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as scale_screen
from assets import c010_e9_right_history_world_wrist_seam_localization as world_d3


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '24ebda987b08b7ce409d187335b9c0f2bbb67e2dd65821f40260e380b6ef6d15'
FIRST = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_d3_ik_pose_cap_scaled_witness_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_d3_ik_pose_cap_scaled_witness_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_D3_IK_POSE_CAP_SCALED_WITNESS'
FACTORS = (.85,.90,.95,1.)


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np = deps['np']
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    positions = {}
    for key,motion in trajectories.items():
        aa = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions[key] = deps['fk'](aa,skeleton)[2][:,node]*100
    original = positions[RIGHT]
    frames = list(FRAMES)
    shifts = np.asarray(anchors[960]['witness_frame_shifts_cm'])
    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][k].numpy() for k in ('interior','seam'))
    pose_inner = deps['support']('cold_start',0)['masks']['interior'].numpy()
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    old_d3 = np.diff(original/100,n=3,axis=0)/metric.DT**3
    factor_four = -anchors[958]['rows']['4']['v957_costs']['wrist_amplitude_error_changes_cm']['40:50']['rms'][RIGHT][1]
    rows = {}
    for scale in FACTORS:
        witness = original.copy()
        witness[frames] += scale*shifts
        new_d3 = np.diff(witness/100,n=3,axis=0)/metric.DT**3
        pair.require(np.array_equal(old_d3[seam],new_d3[seam]), 'Exact coordinate witness seams')
        d3 = prior.world_d3.compare(new_d3[inner],old_d3[inner],radius,np)['bounds']
        position = prior.scale_screen.position_change(positions,witness,pose_inner,published,np)
        i,j = (v+40 for v in np.triu_indices(10,1))
        dist = [np.linalg.norm(p[j]-p[i],axis=1) for p in (original,witness)]
        gain = float(np.sqrt(np.square(dist[0]).mean())-np.sqrt(np.square(dist[1]).mean()))
        pair.require(gain>0 and abs(dist[1].max()-dist[0].max())<1e-9,'Frozen witness amplitude and peak')
        frozen = dict(anchors[960],witness_frame_shifts_cm=(scale*shifts).tolist(),
                      witness_interior_d3_bounds_m2_s6=d3,witness_position_interior_mse_bounds_cm2=position,
                      recovery_bracket_cm=[gain,gain])
        row = solve_scaled(trajectories,stats,skeleton,anchors,frozen,scale,published,metric,deps)
        row['amplitude_recovery_cm'] = gain
        row['additional_recovery_vs_v958_cm'] = gain-factor_four
        row['remaining_error_vs_full_baseline_cm'] = (anchors[935]['rows']['40:50']['right']['predictions_cm'][RIGHT]
                                                     -anchors[935]['rows']['40:50']['right']['predictions_cm'][BASE]-gain)
        rows[str(scale)] = row
    one = rows['1.0']
    prior_row = anchors[962]
    pair.require(np.allclose(one['pose']['full']['rms_bounds_rad'],prior_row['pose']['full']['rms_bounds_rad'],
                             rtol=1e-8,atol=1e-10) and
                 np.allclose(one['angular_d3']['interior_bounds_rad2_s6'],prior_row['angular_d3']['interior_bounds_rad2_s6'],
                             rtol=1e-7,atol=1e-5), 'Unit-scale v962 parity')
    passing = [key for key,row in rows.items() if row['pose_cap_pass'] and row['max_wrist_shift_cm']<=.2
               and row['wrist_interior_d3_bounds_m2_s6'][1]<0 and row['additional_recovery_vs_v958_cm']>0]
    return dict(rows=rows,passing_factors=passing,factor_four_recovery_cm=factor_four,
                hypothesis_supported=bool(passing),exact_seams=True,face_untouched=True,
                scope='One case, fixed four-frame direction and original fixed-root diagnostic skeleton.')


def solve_scaled(trajectories, stats, skeleton, anchors, frozen, factor, published, metric, deps):
    from scipy.optimize import minimize

    np,torch,rotation = deps['np'],deps['torch'],deps['Rotation']
    fk = deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,scale = stats[0],np.maximum(stats[1],.01)
    motion = trajectories[RIGHT].astype(np.float64)
    original = (motion[:,:141]*scale+mean).reshape(60,47,3)
    _, world, pos = fk(original,skeleton)
    basis = fk.__globals__['C']
    support = deps['support']('cold_start',0)
    masks = {name:mask.numpy() for name,mask in support['masks'].items()}
    masks['suffix'] = masks['interior'] & (support['endpoints'].numpy()>=30)
    pair.require([int(masks[k].sum()) for k in ('full','interior','seam','suffix')]==[60,57,3,27] and len(arm)==4,
                 'Original pose support')

    def physical(m):
        mats,_ = deps['physical'](torch.from_numpy(m[None].astype(np.float64)),mean_axis_angle=mean,
            std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        return mats[0][:,arm]

    def separation(a,b):
        distance = deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
        distance[torch.eq(a,b).all(dim=-1).all(dim=-1).numpy()] = 0.
        return distance

    matrices = {k:physical(m) for k,m in trajectories.items()}
    pair.require(torch.equal(matrices[BASE][:30],matrices[OWN][:30]), 'Shared original prefix')
    packet = published['oracle_packet']
    prefix = packet['segment_errors']['gesture_pose/first_0:30/right_arm']
    costs = {}
    for region in ('full','interior','seam'):
        key = f'component_mse/gesture_pose/{region}/right_arm'
        base = packet['native173'][key]
        own = base+published['costs']['history_propagation']['native173/'+key]
        costs[region] = {BASE:base,OWN:own}
    for name in (BASE,OWN):
        pair.require(np.isclose(costs['full'][name],(57*costs['interior'][name]+3*costs['seam'][name])/60,
                               rtol=1e-12,atol=1e-10), 'Published regional pose closure')
    costs['suffix'] = {k:(57*v-30*prefix)/27 for k,v in costs['interior'].items()}
    pair.require(min(costs['suffix'].values())>0, 'Positive suffix target costs')

    def cost_bounds(candidate):
        result = {}
        for region in ('full','interior','suffix'):
            bands = []
            for name,target in costs[region].items():
                rms = float(np.sqrt(np.square(separation(candidate,matrices[name])[masks[region]]).mean()))
                bands.append((abs(np.sqrt(target)-rms),np.sqrt(target)+rms))
            lo,hi = max(a for a,_ in bands),min(b for _,b in bands)
            pair.require(0<lo<=hi, 'Positive feasible target RMS interval')
            result[region] = [lo,hi]
        lo,hi = result['suffix']
        prefix_bound = np.sqrt((27*np.square([lo,hi])+30*prefix)/57)
        result['interior'] = [max(result['interior'][0],prefix_bound[0]),min(result['interior'][1],prefix_bound[1])]
        return result

    desired = np.asarray(frozen['witness_frame_shifts_cm'])
    pair.require(desired.shape==(4,3) and np.linalg.norm(desired,axis=1).max()<.2, 'Frozen four-frame witness')
    edited = original.copy()
    fit_rows = {}
    for frame,shift in zip(frames,desired):
        q = rotation.from_rotvec(original[frame,ids])
        original_hand = rotation.from_rotvec(original[frame,hand_id])
        target = pos[frame,hand]*100+shift
        ref = anchors[961]['frames'][str(frame)]
        seed = factor*np.asarray(ref['arm_increments_rad']).ravel()

        def evaluate(delta):
            angles = original[frame:frame+1].copy()
            angles[0,ids] = (q*rotation.from_rotvec(delta.reshape(2,3))).as_rotvec()
            local,turned,points = fk(angles,skeleton)
            restore = turned[0,hand].T@world[frame,hand]
            hand_angle = rotation.from_matrix(local[0,hand]@basis.T@restore@basis)
            angles[0,hand_id] = hand_angle.as_rotvec()
            correction = (original_hand.inv()*hand_angle).as_rotvec()
            return angles,points[0,hand]*100-target,correction

        def objective(delta):
            _,_,correction = evaluate(delta)
            return .5*float(delta@delta+correction@correction)

        _,initial_error,initial_hand = evaluate(seed)
        pair.require(np.linalg.norm(initial_error)<=.01, 'Scaled seed remains local')
        fit = minimize(objective,seed,method='SLSQP',
                       constraints={'type':'eq','fun':lambda z:evaluate(z)[1]},
                       options={'maxiter':original_ik.MAXITER,'ftol':1e-13 if factor==1. else 1e-11})
        angles,error,correction = evaluate(fit.x)
        residual = float(np.linalg.norm(error))
        angle = float(np.linalg.norm(fit.x.reshape(2,3),axis=1).max())
        hand_angle = float(np.linalg.norm(correction))
        initial_cost = float(seed@seed+initial_hand@initial_hand)
        cost = float(fit.x@fit.x+correction@correction)
        pair.require(fit.success and residual<=original_ik.POSITION_TOL and
                     max(angle,hand_angle)<=original_ik.ANGLE_CAP,
                     f'Feasible bounded local three-joint solution: {factor}, frame {frame}, {fit.message}, residual {residual:.3g} cm')
        edited[frame] = angles[0]
        fit_rows[frame] = dict(iterations=int(fit.nit),wrist_error_cm=residual,arm_increments_rad=fit.x.reshape(2,3).tolist(),
            largest_arm_increment_rad=angle,scaled_seed_squared_angle_sum_rad2=initial_cost,squared_angle_sum_rad2=cost)
    _,world_edit,pos_edit = fk(edited,skeleton)
    pair.require(np.allclose(world_edit[:,hand],world[:,hand],rtol=0,atol=1e-12), 'Original world hand orientation')
    fixed = np.ones(60,dtype=bool)
    fixed[frames] = False
    pair.require(np.array_equal(pos[fixed],pos_edit[fixed]) and np.array_equal(world[fixed],world_edit[fixed]),
                 'Unchanged outside edit support')
    shifts = np.linalg.norm(pos_edit-pos,axis=-1)*100
    max_shift = float(shifts[:,hand].max())
    pair.require(max_shift<=.2 and np.max(np.linalg.norm((pos_edit[frames,hand]-pos[frames,hand])*100-desired,axis=1))
                 <=original_ik.POSITION_TOL, 'Replayed coordinate cap and witness parity')
    proposal = motion.copy()
    for idx in (*ids,hand_id):
        dims = slice(3*idx,3*(idx+1))
        proposal[frames,dims] = (edited[frames,idx]-mean[dims])/scale[dims]
    mat = physical(proposal)
    delta = separation(matrices[RIGHT],mat)
    pair.require(not delta[~masks['suffix']].any(), 'Fixed seam poses and prefix')
    orig_cost,candidate_cost = cost_bounds(matrices[RIGHT]),cost_bounds(mat)
    step = float(np.sqrt(np.square(delta[masks['suffix']]).mean()))
    cap = step*(orig_cost['suffix'][1]+candidate_cost['suffix'][1])
    a,b = orig_cost['suffix'],candidate_cost['suffix']
    lower,upper = max(b[0]**2-a[1]**2,-cap),min(b[1]**2-a[0]**2,cap)
    pose = {}
    for region,n in (('full',60),('interior',57)):
        mse = [lower*27/n,upper*27/n]
        den = [orig_cost[region][i]+candidate_cost[region][i] for i in (0,1)]
        direct = step*np.sqrt(27/n)
        rms = [max(-direct,min(mse[0]/den[0],mse[0]/den[1])),
               min(direct,max(mse[1]/den[0],mse[1]/den[1]))]
        pair.require(mse[0]<=mse[1] and rms[0]<=rms[1], 'Ordered pose bounds')
        pose[region] = dict(mse_bounds_rad2=[float(x) for x in mse],rms_bounds_rad=[float(x) for x in rms])
    pose['seam'] = dict(mse_bounds_rad2=[0.,0.],rms_bounds_rad=[0.,0.])
    support_d3 = deps['support']('cold_start',3)
    inner,seam = (support_d3['masks'][k].numpy() for k in ('interior','seam'))
    pair.require(int(inner.sum())==48 and int(seam.sum())==9, 'Original D3 support')
    d3 = {}
    for name,values in {**trajectories,'edited':proposal}.items():
        r,f = deps['physical'](torch.from_numpy(values[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        a,_ = deps['temporal'](r,f,metric.DT)
        d3[name] = a[2][0].numpy()[:,arm]
    pair.require(np.array_equal(d3[RIGHT][seam],d3['edited'][seam]), 'Exact angular D3 seams')
    vectors = {k:v[inner].ravel()/np.sqrt(48*len(arm)) for k,v in d3.items()}
    prefix_mask = np.repeat(support_d3['endpoints'].numpy()[inner]<30,len(arm)*3)
    field = 'gesture_jerk/interior/right_arm'
    base = packet['native173']['component_mse/'+field]
    known = np.asarray([base,base+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                             rtol=1e-12,atol=1e-8), 'Published angular energy parity')
    angular_bounds = angular.extrema(vectors,RIGHT,'edited',prefix_mask,known,energy,prefix_cost,np)
    old_wrist,new_wrist = pos[:,hand],pos_edit[:,hand]
    old_world_d3,new_world_d3 = (np.diff(p,n=3,axis=0)/metric.DT**3 for p in (old_wrist,new_wrist))
    pair.require(np.array_equal(old_world_d3[seam],new_world_d3[seam]), 'Exact wrist D3 seams')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    world_bounds = world_d3.compare(new_world_d3[inner],old_world_d3[inner],radius,np)['bounds']
    pair.require(np.allclose(world_bounds,frozen['witness_interior_d3_bounds_m2_s6'],rtol=1e-10,atol=1e-7),
                 'Frozen world D3 certificate parity')
    positions = {}
    for name,m in trajectories.items():
        aa = (m[:,:141].astype(np.float64)*scale+mean).reshape(60,47,3)
        positions[name] = fk(aa,skeleton)[2][:,hand]*100
    position = scale_screen.position_change(positions,new_wrist*100,masks['interior'],published,np)
    pair.require(np.allclose(position,frozen['witness_position_interior_mse_bounds_cm2'],rtol=1e-10,atol=1e-8),
                 'Frozen wrist position bounds parity')
    amplitude = {}
    for start,stop in ((40,50),(0,60)):
        i,j = (v+start for v in np.triu_indices(stop-start,1))
        distances = [np.linalg.norm(p[i]-p[j],axis=1)*100 for p in (old_wrist,new_wrist)]
        r0,r1 = (float(np.sqrt(np.square(d).mean())) for d in distances)
        peak_diff = float(distances[1].max()-distances[0].max())
        span = f'{start}:{stop}'
        target_hi = anchors[935]['rows'][span]['right']['target_interval_cm'][1]
        pair.require(min(r0,r1)>target_hi and abs(peak_diff)<1e-8, 'Amplitude residual and peak parity')
        amplitude[span] = dict(rms_error_change_cm=r1-r0,peak_error_change_cm=peak_diff)
    gain = -amplitude['40:50']['rms_error_change_cm']
    pair.require(frozen['recovery_bracket_cm'][0]-1e-8<=gain<=frozen['recovery_bracket_cm'][1]+1e-8,
                 'Frozen recovered amplitude parity')
    hand_correction = (rotation.from_rotvec(original[frames,hand_id]).inv()*
                       rotation.from_rotvec(edited[frames,hand_id])).as_rotvec()
    return dict(frames=fit_rows,hand_correction_rotvec_rad=hand_correction.tolist(),
                max_hand_correction_deg=float(np.degrees(np.linalg.norm(hand_correction,axis=1).max())),
                max_wrist_shift_cm=max_shift,max_node_shift_cm=float(shifts.max()),
                max_local_pose_change_rad=float(delta.max()),pose=pose,angular_d3=angular_bounds,
                wrist_position_interior_mse_bounds_cm2=position,wrist_position_full_mse_bounds_cm2=[x*57/60 for x in position],
                wrist_interior_d3_bounds_m2_s6=world_bounds,wrist_full_d3_bounds_m2_s6=[x*48/57 for x in world_bounds],
                amplitude=amplitude,pose_cap_pass=pose['full']['rms_bounds_rad'][1]<.001,
                factor_four=anchors[958]['rows']['4'],prior_pose=anchors[961]['pose'],
                prior_angular_d3=anchors[961]['angular_d3'],exact_seams=True,face_untouched=True,
                hypothesis_supported=pose['full']['rms_bounds_rad'][1]<.001 and world_bounds[1]<0 and gain>0,
                scope='One diagnostic skeleton and four frozen frames; no anatomical, transfer or human-quality validation.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v962 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_d3_ik_pose_cap_scaled_witness.py'),
        first_attempt_stop=admission.digest(FIRST/'STOP.json'), first_attempt_claim=admission.digest(FIRST/'claim.json'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), wrist_displacement_cap_cm=.2, full_pose_rms_cap_rad=.001, max_ik_iterations=25, max_local_ik_angle_rad=.02, factors=FACTORS,
        hypothesis='A frozen partial scale improves next-window amplitude more than v958 factor four and satisfies the original pose and displacement caps, with robust world wrist D3 improvement.',
        controls='Use the v962 three-joint objective and v961 arm increments scaled as initial guesses. Recompute frozen wrist certificates and require unit-scale parity.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {962:state}
        for version in range(961,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,942,958,960,961,962)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(47):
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_D3_IK_POSE_CAP_SCALED_WITNESS', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
