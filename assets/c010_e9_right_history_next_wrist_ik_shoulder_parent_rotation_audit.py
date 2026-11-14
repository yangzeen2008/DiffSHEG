"""Compare fixed-axis and parent-rotating wrist coordinates on frozen predictions."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_world_wrist_position_identification as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_shoulder_relative_wrist_audit_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '2497fe0b0e6e91eaa065409dfde51e88666b4cff76dbb269d025a3915c4a3ab7'
LIMIT = 45
WARM_STATE, WARM_SHA = prior.WARM_STATE, prior.WARM_SHA
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_shoulder_parent_rotation_audit_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_SHOULDER_PARENT_ROTATION_AUDIT'


def analyze(trajectories, candidate, stats, anchors, metric, deps):
    from itertools import combinations
    from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as replay

    np,fk = deps['np'],deps['fk']
    mean,std = stats[0],np.maximum(stats[1],.01)
    skeleton = anchors['skeleton']
    root,wrist = [skeleton['joint_nodes'][deps['names'].index(n)] for n in ('RArm','RHand')]
    parent = skeleton['nodes'][root]['parent']
    original = trajectories[RIGHT]
    first = np.load(pair.read_bound(anchors['v973_binding']),allow_pickle=False)
    four = replay.restore_fourfold(original,(mean,std),skeleton,deps)
    motions = dict(right_history=original,fourfold=four,v973=first,v1007=candidate)
    hashes = {name:pair.array_hash(value) for name,value in motions.items()}
    pair.require(hashes==anchors[1012]['prediction_hashes'],'Exact v1012 prediction identities')
    tracks = {}
    common_basis = None
    common_root = None
    for name,motion in motions.items():
        aa = (motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        _,basis,points = fk(aa,skeleton)
        if common_basis is None:
            common_basis,common_root = basis[:,parent],points[:,root]
        pair.require(np.array_equal(common_basis,basis[:,parent]) and np.array_equal(common_root,points[:,root])
                     and np.array_equal(motion[:,141:],original[:,141:]),'Common parent, root and face')
        tracks[name] = points[:,wrist]-common_root
    pair.require(np.max(np.abs(common_basis@common_basis.transpose(0,2,1)-np.eye(3)))<1e-12,
                 'Orthonormal parent rotations')
    fixed = {key:value@common_basis[40] for key,value in tracks.items()}
    moving = {key:np.einsum('ti,tij->tj',value,common_basis) for key,value in tracks.items()}

    def measure(fixed_rows,moving_rows,original_rows,prior,units):
        rows = {}
        for name in motions:
            f,m,g = fixed_rows[name],moving_rows[name],original_rows[name]
            f2,m2,g2 = [float(np.square(v).sum(axis=1).mean()) for v in (f,m,g)]
            pair.require(abs(f2-g2)<1e-8 and abs(np.sqrt(f2)-prior['rows'][name]['relative_rms'])<1e-10,
                         'Fixed frame isometry and v1012 parity')
            rows[name] = dict(fixed_rms=float(np.sqrt(f2)),moving_rms=float(np.sqrt(m2)),
                              fixed_energy=f2,moving_energy=m2)
        paired = []
        for base,edit in combinations(motions,2):
            f,m = [rows[edit][key]-rows[base][key] for key in ('fixed_rms','moving_rms')]
            paired.append(dict(base=base,edit=edit,fixed_delta=f,moving_delta=m,
                reversal=bool(f*m<0 and min(abs(f),abs(m))>1e-9)))
        return dict(rows=rows,pairs=paired,units=units,count=len(next(iter(fixed_rows.values()))),
                    fixed_order=sorted(rows,key=lambda k:rows[k]['fixed_rms']),
                    moving_order=sorted(rows,key=lambda k:rows[k]['moving_rms']))

    result = {}
    for lo,hi in ((40,50),(0,60)):
        i,j = (v+lo for v in np.triu_indices(hi-lo,1))
        key = f'{lo}:{hi}'
        matrices = [{name:100*(v[j]-v[i]) for name,v in space.items()} for space in (fixed,moving,tracks)]
        result[key] = measure(*matrices,anchors[1012]['amplitude'][key],'cm')
    for order in (1,2,3):
        for region in ('interior','seam'):
            key = f'D{order}_{region}'
            mask = deps['support']('cold_start',order)['masks'][region].numpy()
            matrices = [{name:(np.diff(v,n=order,axis=0)/metric.DT**order)[mask] for name,v in space.items()}
                        for space in (fixed,moving,tracks)]
            result[key] = measure(*matrices,anchors[1012]['derivatives'][key],f'm/s^{order}')
    rot = deps['Rotation'].from_matrix(common_basis[40].T@common_basis).magnitude()
    primary = [dict(metric=k,**row) for k in ('40:50','0:60','D3_interior') for row in result[k]['pairs'] if row['reversal']]
    return dict(case='04000/1234', parent_name=skeleton['nodes'][parent]['name'], reference_frame=40,
                parent_rotation_from_reference_max_rad=float(rot.max()),next_rotation_max_rad=float(rot[40:50].max()),
                prediction_hashes=hashes,metrics=result,primary_reversals=primary,hypothesis_supported=bool(primary),
                parent_relative_target_error='UNKNOWN',actual_coordination='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1012 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_shoulder_parent_rotation_audit.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='Following the common RArm parent rotation reverses at least one pairwise prediction ordering for next-window or full amplitude or interior D3 RMS.',
        controls='Compare the four frozen relative wrist tracks in the parent axes frozen at frame 40 and the actual time-varying parent axes. Reproduce v1012 fixed-axis values.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {1012:state}
        for version in range(1011,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (1007,1012)}
        anchors['v973_binding'] = state['sidecar_artifacts']['reference_float64.npy']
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
        result = analyze(trajectories,candidate,stats,anchors,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_SHOULDER_PARENT_ROTATION_AUDIT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
