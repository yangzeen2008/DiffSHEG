"""Test common pose and elbow-D3 descent at fixed wrist positions."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_angular_d3_line_screen as prior
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular_bounds
from assets import c010_e9_right_history_world_wrist_seam_localization as world
from assets import c010_e9_right_history_next_wrist_ik_proximal_cost as proximal
from assets import c010_e9_right_history_next_wrist_ik_distal_hand_rigidity as distal
from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as coordination


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_minimax_pose_certificate_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '6a219d2be32bb5b9fa2e58fcbd6378d40c8b7eb77375fa1f6b9c9af9b3af2fbc'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_equal_wrist_elbow_pose_tangent_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_EQUAL_WRIST_ELBOW_POSE_TANGENT'
CAP = .001
MAX_STEP = .0015
MARGIN_FACTOR = 2.
LIMIT = 45
DIFF_STEP,CORRECTIONS,WRIST_TOL = prior.DIFF_STEP,prior.CORRECTIONS,prior.WRIST_TOL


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

    def evaluate(increments, correction=None):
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
        return edited,pos

    def replay(increments, correction=None):
        edited,pos = evaluate(increments, correction)
        motion = original_motion.copy()
        for idx in (*ids,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (edited[frames,idx]-mean[dims])/std[dims]
        pair.require(np.array_equal(motion[:,141:],original_motion[:,141:]),'Fixed face')
        return (*physical(motion),pos[:,hand],motion,pos)

    def distance(a,b):
        delta = deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
        delta[torch.eq(a,b).all(dim=-1).all(dim=-1).numpy()] = 0.
        return delta

    def rms(values):
        return float(np.sqrt(np.square(values).mean()))

    source = anchors[999]
    ik = source['ik']
    four_z = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    ref = {key:physical(trajectories[key])[0] for key in (BASE,OWN,RIGHT)}
    old_d3 = physical(original_motion)[1]
    start_z = np.asarray([ik['frames'][str(frame)]['arm_increments_rad'] for frame in frames]).reshape(4,6)
    replayed = {'four':replay(four_z), 'previous':replay(start_z,np.asarray(ik['hand_correction_rotvec_rad']))}
    pair.require(pair.array_hash(replayed['previous'][3]) == source['edited_array_sha256'] and
                 pair.array_hash(replayed['four'][3]) == anchors[989]['fourfold_array_sha256'], 'Exact v999 and fourfold arrays')
    center_wrist = replayed['previous'][2]
    elbow = skeleton['joint_nodes'][names.index('RArm1')]
    jac = np.empty((4,3,6))
    for dim in range(6):
        shift = np.zeros_like(start_z)
        shift[:,dim] = DIFF_STEP
        plus = evaluate(start_z+shift)[1][frames,hand]
        minus = evaluate(start_z-shift)[1][frames,hand]
        jac[:,:,dim] = 100*(plus-minus)/(2*DIFF_STEP)
    _,singular,vt = np.linalg.svd(jac,full_matrices=True)
    pair.require(singular.min()>1e-3,'Full row rank wrist Jacobians')
    tangent = vt[:,3:]
    pair.require(np.abs(jac@tangent.transpose(0,2,1)).max()<1e-10,'Equal-wrist tangent')
    inverse = np.linalg.pinv(jac)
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

    previous_mat,previous_d3 = replayed['previous'][:2]
    previous_pose = compare_pose(previous_mat,ref[RIGHT])['full']['rms_bounds_rad'][1]+1e-12
    pair.require(abs(previous_pose-anchors[1000]['combined_upper_rad'])<1e-11,'v1000 direct pose parity')
    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][key].numpy() for key in ('interior','seam'))
    prefix_mask = np.repeat(support['endpoints'].numpy()[inner]<30,len(arm)*3)
    pair.require((int(inner.sum()),int(seam.sum()),int(prefix_mask.sum()))==(48,9,324),'Frozen D3 supports')
    field = 'gesture_jerk/interior/right_arm'
    base = packet['native173']['component_mse/'+field]
    known = np.asarray([base,base+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    vectors = {key:value[inner].ravel()/np.sqrt(48*len(arm)) for key,value in (
        (BASE,physical(trajectories[BASE])[1]),(OWN,physical(trajectories[OWN])[1]),
        ('four',replayed['four'][1]),('original',old_d3),('previous',previous_d3))}
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                            rtol=1e-12,atol=1e-8),'Frozen angular reference energy')
    def angle(reference,value):
        edit = value[inner].ravel()/np.sqrt(48*len(arm))
        return angular_bounds.extrema({**vectors,'candidate':edit},reference,'candidate',prefix_mask,known,energy,prefix_cost,np)['interior_bounds_rad2_s6']
    before = angle('four',previous_d3)
    pair.require(np.allclose(before,source['angular_d3_interior_bounds_rad2_s6'],rtol=1e-10,atol=1e-7),'v999 angular parity')

    def elbow_rms(pos):
        jerk = np.diff(pos[:,elbow],n=3,axis=0)/metric.DT**3
        return float(np.sqrt(np.square(jerk[inner]).sum(axis=1).mean()))

    previous_elbow = elbow_rms(replayed['previous'][4])
    four_elbow = elbow_rms(replayed['four'][4])
    pair.require(abs(previous_elbow-four_elbow-anchors[1000]['elbow_d3_interior_rms_delta_m_s3'])<1e-8,
                 'v999 elbow D3 parity')

    def objectives(z):
        mat,_,_,_,pos = replay(z)
        return np.asarray([compare_pose(mat,ref[RIGHT])['full']['rms_bounds_rad'][1]+1e-12,elbow_rms(pos)])

    gradients = np.empty((2,4,3))
    for index in range(12):
        frame,axis = divmod(index,3)
        shift = np.zeros_like(start_z)
        shift[frame] = DIFF_STEP*tangent[frame,axis]
        gradients[:,frame,axis] = (objectives(start_z+shift)-objectives(start_z-shift))/(2*DIFF_STEP)
    flat = gradients.reshape(2,12)
    norms = np.linalg.norm(flat,axis=1)
    pair.require(np.all(norms>1e-8),'Both projected gradients nonzero')
    normals = flat/norms[:,None]
    direction_weights = -normals.sum(axis=0)
    length = np.linalg.norm(direction_weights)
    diagnosis = dict(pose_gradient_norm=float(norms[0]),elbow_gradient_norm=float(norms[1]),
                     gradient_cosine=float(normals[0]@normals[1]), minimum_wrist_singular=float(singular.min()),
                     previous_pose_upper_rad=float(previous_pose),previous_elbow_d3_rms_m_s3=previous_elbow,
                     fourfold_elbow_d3_rms_m_s3=four_elbow)
    if length<=1e-8:
        return dict(**diagnosis,hypothesis_supported=False,status_detail='Opposing tangent gradients at the frozen point')
    direction = np.einsum('ij,ijk->ik',(direction_weights/length).reshape(4,3),tangent)
    slopes = np.stack([(objectives(start_z+h*direction)-objectives(start_z-h*direction))/(2*h)
                       for h in (DIFF_STEP,DIFF_STEP/2)])
    diagnosis.update(directional_derivatives=slopes.tolist(),frozen_direction=direction.tolist())
    if np.any(slopes>=0):
        return dict(**diagnosis,hypothesis_supported=False,status_detail='Both scales must show joint descent')
    step = min(MAX_STEP,MARGIN_FACTOR*max(previous_pose-CAP,1e-9)/float(-slopes[:,0].max()))

    def candidate(step):
        z = start_z+step*direction
        for _ in range(CORRECTIONS):
            error = 100*(evaluate(z)[1][frames,hand]-center_wrist[frames])
            z -= np.einsum('ijk,ik->ij',inverse,error)
        edited,_ = evaluate(z)
        correction = (original_hand.inv()*rotation.from_rotvec(edited[frames,hand_id])).as_rotvec()
        mat,d3,wrist,motion,positions_out = replay(z,correction)
        old_pose = compare_pose(mat,ref[RIGHT])
        four_pose = compare_pose(mat,replayed['four'][0])
        candidate_pose = float(old_pose['full']['rms_bounds_rad'][1])+1e-12
        chained_pose = float(previous_pose+rms(distance(mat,previous_mat)))
        certified_pose = min(candidate_pose,chained_pose)
        wrist_old,wrist_four,wrist_new = (p*100 for p in (pos_original[:,hand],replayed['four'][2],wrist))
        w_old,w_four,w_new = (np.diff(p/100,n=3,axis=0)/metric.DT**3 for p in (wrist_old,wrist_four,wrist_new))
        radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
        wrist_bound = world.compare(w_new[inner],w_four[inner],radius,np)['bounds']
        wrist_original_bound = world.compare(w_new[inner],w_old[inner],radius,np)['bounds']
        wrist_residual = float(100*np.linalg.norm(wrist-center_wrist,axis=1).max())
        pair.require(np.array_equal(w_new[seam],w_old[seam]) and np.array_equal(d3[seam],old_d3[seam])
                     and np.array_equal(wrist_old[masks['seam']],wrist_new[masks['seam']])
                     and wrist_residual<=WRIST_TOL,'Fixed wrist and angular seams')
        after = angle('four',d3)
        direct = angle('previous',d3)
        amplitude = {}
        for start,stop in ((40,50),(0,60)):
            i,j = (value+start for value in np.triu_indices(stop-start,1))
            lengths = [np.linalg.norm(p[i]-p[j],axis=1) for p in (wrist_old,wrist_four,wrist_new)]
            peaks = [float(p.max()) for p in lengths]
            rms_values = [rms(p) for p in lengths]
            span = f'{start}:{stop}'
            pair.require(max(peaks)-min(peaks)<1e-9 and min(rms_values)>anchors[935]['rows'][span]['right']['target_interval_cm'][1],
                         'Frozen amplitude regime')
            amplitude[span] = dict(vs_four_cm=rms_values[2]-rms_values[1],vs_original_cm=rms_values[2]-rms_values[0],peak_cm=peaks[2])
        wrist_cap = float(np.linalg.norm(wrist_new-wrist_old,axis=1).max())
        joint_cap = float(max(np.linalg.norm(z.reshape(4,2,3),axis=2).max(),np.linalg.norm(correction,axis=1).max()))
        from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as scale_screen
        positions = {key:fk((motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)[2][:,hand]*100
                     for key,motion in trajectories.items()}
        pos_four = scale_screen.position_change({**positions,RIGHT:wrist_four},wrist_new,masks['interior'],published,np)
        pos_old = scale_screen.position_change(positions,wrist_new,masks['interior'],published,np)
        near = proximal.analyze(replayed['four'][3],motion,mean,std,skeleton,deps,metric.DT)
        far = distal.analyze(replayed['four'][3],motion,mean,std,skeleton,deps,metric.DT)
        relations = coordination.compare(replayed['four'][3],motion,(mean,std),skeleton,deps,metric.DT)
        actual_elbow = elbow_rms(positions_out)
        max_wrist_d3 = float((np.linalg.norm(w_new,axis=1)-np.linalg.norm(w_four,axis=1)).max())
        gates = bool(certified_pose<=CAP and wrist_cap<=.2 and joint_cap<=.02 and wrist_bound[1]<=0
                     and amplitude['40:50']['vs_four_cm']<=-.016839)
        return dict(step_rad=step,
                    joint_increments_rad=z.reshape(4,2,3).tolist(),hand_correction_rotvec_rad=correction.tolist(),
                    max_joint_increment_rad=joint_cap,max_wrist_displacement_cm=wrist_cap,wrist_residual_cm=wrist_residual,
                    pose_original=old_pose,pose_four=four_pose,previous_pose_upper_rad=float(previous_pose),
                    certified_full_pose_upper_rad=certified_pose,chained_pose_upper_rad=chained_pose,
                    previous_angular_d3_vs_four_rad2_s6=before,angular_d3_vs_four_rad2_s6=after,
                    angular_d3_vs_previous_rad2_s6=direct,angular_d3_vs_original_rad2_s6=angle('original',d3),
                    wrist_d3_vs_four_m2_s6=wrist_bound,wrist_d3_vs_original_m2_s6=wrist_original_bound,
                    wrist_position_vs_four_cm2=pos_four,wrist_position_vs_original_cm2=pos_old,
                    amplitude=amplitude,exact_seams=True,face_untouched=True,keeps_gates=gates,
                    elbow_d3_rms_m_s3=actual_elbow,elbow_delta_vs_previous_m_s3=actual_elbow-previous_elbow,
                    elbow_delta_vs_four_m_s3=actual_elbow-four_elbow,worst_wrist_d3_delta_m_s3=max_wrist_d3,
                    proximal=near,distal=far,coordination_proxy=relations,edited_array_sha256=pair.array_hash(motion),
                    angular_nonincrease=bool(gates and after[1]<=0))

    row = candidate(step)
    return dict(**diagnosis,row=row,hypothesis_supported=bool(row['keeps_gates'] and row['elbow_delta_vs_previous_m_s3']<0),
                actual_coordination='UNKNOWN',actual_pose_direction='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1000 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_equal_wrist_elbow_pose_tangent.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=CAP, max_joint_increment_rad=.02, wrist_residual_cap_cm=WRIST_TOL,
        finite_step_max_rad=MAX_STEP, margin_factor=MARGIN_FACTOR,
        derivative_steps_rad=(DIFF_STEP,DIFF_STEP/2), correction_iterations=CORRECTIONS,
        hypothesis='At v999 there is a common tangent descent direction for the pose bound and elbow D3. One retracted step certifies the pose cap and reduces elbow D3.',
        controls='Normalize both projected gradients and use their negative bisector. Verify both slopes at two scales. Freeze one step using twice the pose gap divided by the weaker verified slope, capped at 0.0015 rad. Retract once.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {1000:state}
        for version in range(999,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,950,989,999,1000)}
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_EQUAL_WRIST_ELBOW_POSE_TANGENT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
