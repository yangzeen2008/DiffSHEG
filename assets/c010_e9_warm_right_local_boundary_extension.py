"""Test one fixed-boundary, target-independent extension of the v867 correction."""
import os
import time

from assets import c010_e9_warm_right_local_interior_support_recover as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '228c2f3319c4fce3ee75636da90c8bace7cdff26ce89ea158c813d40aa328604'
OUT = ROOT / 'logs/c010_fm_e9_warm_right_local_boundary_extension_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_WARM_RIGHT_LOCAL_FIXED_BOUNDARY_EXTENSION_SCREEN'
LIMIT = 60


def extension(base, own, names, np):
    dims = [3*names.index(name)+axis for name in prior.prior.JOINTS for axis in range(3)]
    control = np.concatenate((own[:30],base[30:]),axis=0)
    hard = control.copy()
    hard[30:33,dims] = own[30:33,dims]
    delta = hard[30:40,dims].astype(np.float64)-control[30:40,dims]
    operator = np.diff(np.eye(10),n=3,axis=0)
    response = operator[:,3:7]
    free,_,rank,singular = np.linalg.lstsq(response,-operator@delta,rcond=None)
    pair.require(rank==4 and np.max(np.abs(response.T@(response@free+operator@delta)))<1e-9,'Unique least-squares solution')
    output = hard.copy()
    output[33:37,dims] = control[33:37,dims]+free
    actual = output[30:40,dims].astype(np.float64)-control[30:40,dims]
    energies = [float(np.square(operator@value).sum()) for value in (delta,actual)]
    pair.require(energies[1]<energies[0] and np.array_equal(output[:33],hard[:33]) and np.array_equal(output[37:],hard[37:])
                 and np.array_equal(output[:,141:],control[:,141:]),'Frozen boundaries and reduced correction D3')
    return output,dict(normalized_correction_d3_squared_hard=energies[0],normalized_correction_d3_squared_extension=energies[1],
                       least_squares_rank=int(rank),condition_number=float(singular[0]/singular[-1]))


def evaluate(case, candidate, receipt, skeleton, labels, original, score, metric):
    output,solver = candidate
    target,stats = med.C._target(labels,case)
    packet = score.score_motion(output,target=target,statistics=stats,skeleton=skeleton,receipt=receipt,
                                target_sha256=original['scores']['none']['target_sha256'],metric=metric)
    by_control = {key:score.comparison(packet,original['scores'][key]) for key in ('none','right_local')}
    against_base = by_control['none']
    hard_delta = original['versus_none']
    arm_key = 'native173/component_mse/gesture_jerk/interior/right_arm'
    wrist_key = 'world_hand_errors/jerk_RMS_absolute_GT_error_m_s3/interior/RightHand'
    pose = against_base['warm_pose']['right_arm']
    retained_amp = against_base['warm_wrist_amplitude_error']['Right']/hard_delta['warm_wrist_amplitude_error']['Right']
    fractions = {name:against_base['cost_deltas'][key]/hard_delta['cost_deltas'][key]
                 for name,key in (('right_arm',arm_key),('right_wrist',wrist_key))}
    pair.require(against_base['seam_max_angles']['30']==hard_delta['seam_max_angles']['30']
                 and against_base['warm_wrist_amplitude_error']['Left']==0
                 and all(value==0 for key,value in against_base['cost_deltas'].items()
                         if 'face_' in key or 'mouth_jaw' in key or 'other_face' in key), 'Hard endpoint, left amplitude and expression invariants')
    changes = against_base['cost_deltas'].values()
    return dict(case=case,solver=solver,packet=packet,versus_none=against_base,versus_hard=by_control['right_local'],
                amplitude_benefit_retained_fraction=retained_amp,interior_regression_remaining_fraction=fractions,
                endpoint32_gt_error_delta_unchanged=original['endpoint_delta']['right_arm'][2],
                screen_pass=retained_amp>=.75 and max(fractions.values())<=.5 and pose<=0,
                counts_vs_none=[sum(v<0 for v in changes),sum(v>0 for v in changes),sum(v==0 for v in changes)])


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE)==SOURCE_SHA,'Bound v868')
    state = joint.read(SOURCE)
    from assets import c010_e9_terminal_warm_window_owner as owner
    from assets import c010_e9_terminal_warm_window_cost_boundary as score

    pair.require(state['next_single_unit']==UNIT and pair.file_hash(CURRENT)==state['current_sha256']
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Live unit and no active run')
    pair.read_bound(state['prior_stop'])
    pair.read_bound(state['first_attempt_stop'])
    states = {868:state}
    for version in range(867,832,-1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    old = med.bound_json(states[867]['result'])['rows']
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json',dict(unit=UNIT,source_sha256=SOURCE_SHA,implementation_sha256=pair.file_hash(__file__),
        cases=['03000','04000'],fixed_modified_frames=[30,33],free_frames=[33,37],fixed_zero_frames=[37,40],
        joints=prior.prior.JOINTS,objective='Squared third differences of normalized correction, no target read until both corrections frozen.',
        gate='Both samples retain at least 75 percent of right wrist amplitude gain, remove at least half of each interior jerk regression and preserve scoped right pose versus the no-replacement control.',
        controls=['none','original hard cutoff'],cost_fields=289,limit_seconds=LIMIT,cpu_threads=1,opened_label_packs=1,
        full_model_calls=0,training_steps=0,transfer_bytes=0,stop='Failed source, closure or time cap. Retain STOP.'))
    try:
        from assets import c010_e9_rhand_suffix_channel_oracle as oracle
        from utils import c010_arm_screen_metrics as metric

        deps = metric._dependencies()
        np = deps['np']
        a = oracle.load_pair(info,oracle.transfer.CASE,oracle.transfer.OUT,states[835]['generation'],med.current_run.OUT,states[838]['generation'],np)
        b = oracle.load_pair(info,pair.CASE,joint.support.SOURCE,states[833]['new_capture_barrier'],med.current_run.factorial.OUT,states[837]['generation'],np)
        candidate_a = extension(*a[:2],deps['names'],np)
        candidate_b = extension(*b[:2],deps['names'],np)
        pair.save(OUT/'candidates.json',dict(sha256={'03000':pair.array_hash(candidate_a[0]),'04000':pair.array_hash(candidate_b[0])},label_reads=0))
        with np.load(pair.read_bound(info['source_inputs']['loss_labels']),allow_pickle=False) as package:
            labels = {key:package[key] for key in package.files}
        rows = {'03000':evaluate(oracle.transfer.CASE,candidate_a,a[2],med.bound_json(oracle.transfer.SOURCE),labels,old['03000'],score,metric),
                '04000':evaluate(pair.CASE,candidate_b,b[2],med.bound_json(info['proposed_contract']['source_binding']),labels,old['04000'],score,metric)}
        pair.require(time.monotonic()-started<=LIMIT and not deps['torch'].cuda.is_initialized(),'Bounded CPU scoring')
        pair.save(OUT/'result.json',dict(status='COMPLETE_WARM_RIGHT_LOCAL_FIXED_BOUNDARY_EXTENSION_SCREEN',rows=rows,
            cases_passing=sum(row['screen_pass'] for row in rows.values()),cost_fields=289,new_paired_cost_rows=578,
            seconds=round(time.monotonic()-started,3),label_pack_loads=1,full_model_calls=0,training_steps=0,
            transfer_bytes=0,naturalness='UNKNOWN',coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-started,3),retry=False))
        raise


if __name__=='__main__':
    main()
