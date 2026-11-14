"""Check sparse high-precision storage for the frozen v973 wrist edit."""

import hashlib
import io
import os
import statistics
import struct
import time

from assets import c010_e9_right_history_next_wrist_ik_native_ulp_feasibility as prior
from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as scale_screen
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular_bounds
from assets import c010_e9_right_history_world_wrist_seam_localization as world


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '61c710afa7a792995a3b1aa388c4117f9e8bbc234e2bf3c30d6eb0c0c89e9f7a'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_float64_sidecar_replay_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FLOAT64_SIDECAR_REPLAY'
CAP = .001
WRIST_TOL = prior.WRIST_TOL
WORLD_ATOL = prior.WORLD_ATOL
HEADER = struct.Struct('<8s4B3B32s32s')
MAGIC = b'C010ED01'
TIMING_TRIALS = 16


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np,torch,rotation,fk = deps['np'],deps['torch'],deps['Rotation'],deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,std = stats[0],np.maximum(stats[1],.01)
    native = trajectories[RIGHT]
    pair.require(native.dtype==np.dtype('float32') and native.shape==(60,192),'Floating capture storage')
    original_motion = native.astype(np.float64)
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

    def encode(increments, correction=None, storage_dtype=np.float64):
        edited,_ = evaluate(increments, correction)
        motion = native.astype(storage_dtype,copy=True)
        for idx in (*ids,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (edited[frames,idx]-mean[dims])/std[dims]
        pair.require(np.array_equal(motion[:,141:],original_motion[:,141:]),'Fixed face')
        return motion

    def distance(a,b):
        delta = deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
        delta[torch.eq(a,b).all(dim=-1).all(dim=-1).numpy()] = 0.
        return delta

    def rms(values):
        return float(np.sqrt(np.square(values).mean()))

    four_z = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    four_motion = encode(four_z)
    ref = {key:physical(trajectories[key])[0] for key in (BASE,OWN,RIGHT)}
    old_d3 = physical(original_motion)[1]
    four_mat,four_d3 = physical(four_motion)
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

    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][key].numpy() for key in ('interior','seam'))
    prefix_mask = np.repeat(support['endpoints'].numpy()[inner]<30,len(arm)*3)
    pair.require((int(inner.sum()),int(seam.sum()),int(prefix_mask.sum()))==(48,9,324),'Frozen D3 supports')
    field = 'gesture_jerk/interior/right_arm'
    base = packet['native173']['component_mse/'+field]
    known = np.asarray([base,base+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    normalize = np.sqrt(48*len(arm))
    vectors = {key:value[inner].ravel()/normalize for key,value in (
        (BASE,physical(trajectories[BASE])[1]),(OWN,physical(trajectories[OWN])[1]),
        ('four',four_d3),('original',old_d3))}
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                            rtol=1e-12,atol=1e-8),'Frozen angular reference energy')

    def decode(motion):
        values = (motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        _,orientation,position = fk(values,skeleton)
        return orientation[:,hand],position[:,hand]*100,values

    positions = {key:decode(motion)[1] for key,motion in trajectories.items()}
    wrist_old = positions[RIGHT]
    wrist_four = decode(four_motion)[1]

    def wrist_d3(wrist):
        return np.diff(wrist/100,n=3,axis=0)/metric.DT**3

    d_old,d_four = wrist_d3(wrist_old),wrist_d3(wrist_four)
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    active = np.zeros_like(native,dtype=bool)
    for idx in (*ids,hand_id):
        active[frames,3*idx:3*(idx+1)] = True
    refined = anchors[973]['row']
    increments = np.asarray(refined['joint_increments_rad'])
    hand_edit = np.asarray(refined['hand_correction_rotvec_rad'])
    expected_angle = refined['angular_d3_vs_four_rad2_s6']
    expected_world = refined['wrist_d3_vs_four_m2_s6']
    wide = encode(increments,hand_edit)
    narrow = encode(increments,hand_edit,native.dtype)
    wide_orientation,wide_wrist,_ = decode(wide)
    del wide_orientation
    dims = [3*idx+offset for idx in (*ids,hand_id) for offset in range(3)]
    index = np.ix_(frames,dims)
    frame_joints = (*frames,*ids,hand_id)
    stat_sha = hashlib.sha256(np.asarray([mean,std],dtype='<f8').tobytes()).digest()

    def as_npy(motion):
        file = io.BytesIO()
        np.save(file,motion,allow_pickle=False)
        return file.getvalue()

    base_bytes = as_npy(native)
    base_sha = hashlib.sha256(base_bytes).digest()
    sparse = HEADER.pack(MAGIC,*frame_joints,base_sha,stat_sha)+wide[index].astype('<f8').tobytes()

    def load_npy(data):
        return np.load(io.BytesIO(data),allow_pickle=False)

    def apply_patch(base_data,edit_data,stats_digest=stat_sha):
        pair.require(len(edit_data)==HEADER.size+36*8,'Fixed edit record length')
        magic,*binding = HEADER.unpack_from(edit_data)
        pair.require(magic==MAGIC and tuple(binding[:7])==frame_joints and
                     binding[7]==hashlib.sha256(base_data).digest() and binding[8]==stats_digest,
                     'Exact base, stats and coordinate binding')
        base = load_npy(base_data)
        pair.require(base.shape==(60,192) and base.dtype==np.dtype('float32'),'Exact native shape and dtype')
        replacement = np.frombuffer(edit_data,dtype='<f8',offset=HEADER.size).reshape(4,9)
        pair.require(np.isfinite(replacement).all(),'Finite patch coordinates')
        decoded = (base[:,:141].astype(np.float64)*std+mean)
        decoded[index] = replacement*std[dims]+mean[dims]
        # The angular scorer consumes normalized values, so it uses the matching view.
        normalized = base.astype(np.float64)
        normalized[index] = replacement
        return normalized,decoded.reshape(60,47,3)

    payloads = {'base_float32.npy':base_bytes,'reference_float64.npy':as_npy(wide),
                'nearest_float32.npy':as_npy(narrow),'local_edit.bin':sparse}
    receipts = {}
    for filename,data in payloads.items():
        path = OUT/filename
        start = time.perf_counter_ns()
        with path.open('xb') as stream:
            stream.write(data)
        written = time.perf_counter_ns()-start
        start = time.perf_counter_ns()
        readback = path.read_bytes()
        reading = time.perf_counter_ns()-start
        pair.require(readback==data,'Payload byte replay')
        receipts[filename] = dict(bytes=path.stat().st_size,sha256=hashlib.sha256(readback).hexdigest(),
                                  write_ms=written/1e6,read_ms=reading/1e6)
        payloads[filename] = readback
    base_data = payloads['base_float32.npy']
    edit_data = payloads['local_edit.bin']
    patched,patched_angles = apply_patch(base_data,edit_data)
    ref_wide = load_npy(payloads['reference_float64.npy'])
    ref_narrow = load_npy(payloads['nearest_float32.npy'])
    pair.require(np.array_equal(patched,ref_wide) and np.array_equal(patched_angles,decode(ref_wide)[2]) and
                 np.array_equal(ref_narrow,narrow) and np.array_equal(patched[~active],native[~active]),
                 'Exact sparse parity with the full float64 decoded reference')
    wrong_base = bytearray(base_data)
    wrong_base[-1] ^= 1
    wrong_header = bytearray(edit_data)
    wrong_header[8] ^= 1
    rejected = {}
    for label,bad_base,bad_edit,bad_stats in (
        ('base',bytes(wrong_base),edit_data,stat_sha),
        ('stats',base_data,edit_data,bytes(32)),
        ('frame',base_data,bytes(wrong_header),stat_sha),
        ('truncation',base_data,edit_data[:-1],stat_sha)):
        try:
            apply_patch(bad_base,bad_edit,bad_stats)
        except ValueError:
            rejected[label] = True
        else:
            raise ValueError('Invalid patch accepted: '+label)

    def load_dense(key):
        motion = load_npy(payloads[key])
        return motion,(motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)

    loaders = {
        'float64':lambda:load_dense('reference_float64.npy'),
        'native':lambda:load_dense('nearest_float32.npy'),
        'sidecar':lambda:apply_patch(base_data,edit_data),
    }
    samples = {mode:[] for mode in loaders}
    for repeat in range(TIMING_TRIALS+1):
        for mode,loader in loaders.items():
            start = time.perf_counter_ns()
            loader()
            if repeat:
                samples[mode].append((time.perf_counter_ns()-start)/1e6)
    timing = {key:statistics.median(times) for key,times in samples.items()}

    # Use the decoded pose view for FK and the matching normalized view for angle metrics.
    variants = [('float64',ref_wide,decode(ref_wide)[2]),
                ('native',ref_narrow,decode(ref_narrow)[2]),
                ('sidecar',patched,patched_angles)]
    versions = {}
    for mode,motion,values in variants:
        _,world_out,position = fk(values,skeleton)
        orientation,wrist = world_out[:,hand],position[:,hand]*100
        mat,d3 = physical(motion)
        dw = wrist_d3(wrist)
        pair.require(np.array_equal(dw[seam],d_old[seam]) and np.array_equal(d3[seam],old_d3[seam])
                     and np.array_equal(wrist[masks['seam']],wrist_old[masks['seam']])
                     and torch.equal(mat[masks['seam']],ref[RIGHT][masks['seam']]),'Exact fixed seams')
        orientation_delta = world_original[:,hand].transpose(0,2,1)@orientation
        orientation_max = float(rotation.from_matrix(orientation_delta).magnitude().max())
        orient_matrix_error = float(np.max(np.abs(orientation-world_original[:,hand])))
        wrist_residual = float(np.linalg.norm(wrist-wide_wrist,axis=1).max())
        d3_compare = {key:world.compare(dw[inner],value[inner],radius,np)['bounds']
                      for key,value in (('four',d_four),('original',d_old))}
        vector = {**vectors,'current':d3[inner].ravel()/normalize}
        angle_compare = {key:angular_bounds.extrema(vector,key,'current',prefix_mask,known,energy,prefix_cost,np)
                                  ['interior_bounds_rad2_s6'] for key in ('four','original')}
        amplitude = {}
        for start,stop in ((40,50),(0,60)):
            i,j = (value+start for value in np.triu_indices(stop-start,1))
            lengths = [np.linalg.norm(value[i]-value[j],axis=1) for value in (wrist_old,wrist_four,wrist)]
            peaks = [float(value.max()) for value in lengths]
            rms_values = [rms(value) for value in lengths]
            span = f'{start}:{stop}'
            pair.require(max(peaks)-min(peaks)<1e-9 and
                         min(rms_values)>anchors[935]['rows'][span]['right']['target_interval_cm'][1],
                         'Unchanged peaks and frozen target amplitude regime')
            amplitude[span] = dict(vs_four_cm=rms_values[2]-rms_values[1],vs_original_cm=rms_values[2]-rms_values[0])
        pose_old = compare_pose(mat,ref[RIGHT])['full']['rms_bounds_rad']
        pose_four = compare_pose(mat,four_mat)['full']['rms_bounds_rad']
        pos_bounds = {
            'four':scale_screen.position_change({**positions,RIGHT:wrist_four},wrist,masks['interior'],published,np),
            'original':scale_screen.position_change(positions,wrist,masks['interior'],published,np),
        }
        old_rot = rotation.from_rotvec(original[np.ix_(frames,[*ids,hand_id])].reshape(-1,3))
        new_rot = rotation.from_rotvec(values[np.ix_(frames,[*ids,hand_id])].reshape(-1,3))
        joint_max = float((old_rot.inv()*new_rot).magnitude().max())
        max_shift = float(np.linalg.norm(wrist-wrist_old,axis=1).max())
        main_gates = bool(pose_old[1]<=CAP and d3_compare['four'][1]<=0 and max_shift<=.2 and
                          joint_max<=.02 and amplitude['40:50']['vs_four_cm']<0)
        versions[mode] = dict(wrist_residual_cm=wrist_residual,world_hand_error_rad=orientation_max,
            world_hand_matrix_max_error=orient_matrix_error,wrist_precision_pass=wrist_residual<=WRIST_TOL,
            orientation_precision_pass=orient_matrix_error<=WORLD_ATOL,
            pose_vs_original_rad=pose_old,pose_vs_four_rad=pose_four,
            wrist_d3_m2_s6=d3_compare,angular_d3_rad2_s6=angle_compare,position_mse_cm2=pos_bounds,
            amplitude=amplitude,exact_seams=True,unchanged_outside_edit=True,
            max_wrist_displacement_cm=max_shift,max_joint_increment_rad=joint_max,main_gates=main_gates)
    saved = versions['float64']
    pair.require(np.allclose(saved['angular_d3_rad2_s6']['four'],expected_angle,rtol=1e-10,atol=1e-7)
                 and np.allclose(saved['wrist_d3_m2_s6']['four'],expected_world,rtol=1e-10,atol=1e-7)
                 and saved['main_gates'] and saved['orientation_precision_pass'],'Frozen float64 control parity')
    pair.require(versions['sidecar']==versions['float64'],'Exact metric parity')
    side = versions['sidecar']
    return dict(rows=versions,native_dtype=str(native.dtype),receipt=receipts,rejected_invalid=rejected,
                timing_trials=TIMING_TRIALS,decode_apply_median_ms=timing,
                sparse_incremental_bytes=len(sparse),sparse_total_bytes=len(base_data)+len(sparse),
                dense_float64_bytes=len(payloads['reference_float64.npy']),
                dense_float32_bytes=len(payloads['nearest_float32.npy']),
                hypothesis_supported=bool(side['main_gates'] and side['wrist_precision_pass']
                                           and side['orientation_precision_pass']))


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v976 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_float64_sidecar_replay.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=CAP, max_joint_increment_rad=.02, wrist_residual_cap_cm=WRIST_TOL,
        reference_variant=973, world_hand_matrix_tolerance=WORLD_ATOL, optimization_steps=0,
        timing_trials=TIMING_TRIALS, maximum_files=4, edited_scalar_count=36, format_magic=MAGIC.decode('ascii'),
        hypothesis='A bound sparse float64 record reconstructs all frozen metrics exactly after float32 base decoding at lower storage cost than a dense float64 replacement.',
        controls='Write and reread dense float64, nearest float32, base float32 and the sparse record. Recompute the same metrics and verify invalid bindings are rejected.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {976:state}
        for version in range(975,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,950,973)}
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FLOAT64_SIDECAR_REPLAY', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
