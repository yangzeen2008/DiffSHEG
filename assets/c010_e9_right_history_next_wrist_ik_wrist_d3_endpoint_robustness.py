"""Audit paired wrist D3 endpoint leverage in three coordinate frames."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_world_wrist_position_identification as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_shoulder_parent_rotation_audit_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'c11f5c8528e23b28620c31ca88873dfd340c5127f6a7489e5c50786200cc740d'
LIMIT = 45
WARM_STATE, WARM_SHA = prior.WARM_STATE, prior.WARM_SHA
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_wrist_d3_endpoint_robustness_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_WRIST_D3_ENDPOINT_ROBUSTNESS'


def analyze(trajectories, candidate, stats, anchors, metric, deps):
    np,fk = deps['np'],deps['fk']
    mean,std = stats[0],np.maximum(stats[1],.01)
    skeleton = anchors['skeleton']
    root,wrist = [skeleton['joint_nodes'][deps['names'].index(n)] for n in ('RArm','RHand')]
    parent = skeleton['nodes'][root]['parent']
    first = np.load(pair.read_bound(anchors['v973_binding']),allow_pickle=False)
    motions = dict(v973=first,v1007=candidate)
    hashes = {key:pair.array_hash(value) for key,value in motions.items()}
    pair.require(all(value==anchors[1013]['prediction_hashes'][key] for key,value in hashes.items()),
                 'Exact frozen predictions')
    basis,tracks = {},{}
    for key,motion in motions.items():
        aa = (motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        _,R,p = fk(aa,skeleton)
        basis[key],tracks[key] = R[:,parent],p[:,[root,wrist]]
    pair.require(np.array_equal(basis['v973'],basis['v1007']) and
                 np.array_equal(tracks['v973'][:,0],tracks['v1007'][:,0]) and
                 np.array_equal(first[:,141:],candidate[:,141:]),'Exact common shoulder and face')
    R = basis['v973']
    world = {key:value[:,1] for key,value in tracks.items()}
    relative = {key:value[:,1]-value[:,0] for key,value in tracks.items()}
    moving = {key:np.einsum('ti,tij->tj',value,R) for key,value in relative.items()}
    support = deps['support']('cold_start',3)
    inner = support['masks']['interior'].numpy()
    endpoints = support['endpoints'].numpy()[inner]
    changed = np.isin(endpoints,np.arange(43,50))
    pair.require(len(endpoints)==48 and int(changed.sum())==7,'Frozen stencil supports')
    frames = {}
    previous = {'world':anchors[1012]['derivatives']['D3_interior']['rows'],
                'relative':anchors[1012]['derivatives']['D3_interior']['rows'],
                'rotating':anchors[1013]['metrics']['D3_interior']['rows']}
    field = {'world':'world_rms','relative':'relative_rms','rotating':'moving_rms'}
    for name,space in (('world',world),('relative',relative),('rotating',moving)):
        energy = {}
        for key,value in space.items():
            d = np.diff(value,n=3,axis=0)[inner]/metric.DT**3
            energy[key] = np.square(d).sum(axis=1)
            pair.require(abs(np.sqrt(energy[key].mean())-previous[name][key][field[name]])<1e-9,
                         'Exact prior RMS parity')
        b,c = (energy[key] for key in motions)
        difference = c-b
        pair.require(np.max(np.abs(difference[~changed]))<1e-9,'Only seven affected endpoints')
        total = float(difference.sum())
        pair.require(abs(total-difference[changed].sum())<1e-8,'Paired additive closure')
        rows = []
        for i in np.flatnonzero(changed):
            keep = np.arange(len(b))!=i
            remain = float((c[keep]-b[keep]).sum())
            pair.require(abs(remain-(total-difference[i]))<1e-8,'Leave-one-out energy closure')
            rms_delta = float(np.sqrt(c[keep].mean())-np.sqrt(b[keep].mean()))
            rows.append(dict(endpoint=int(endpoints[i]),energy_delta=float(difference[i]),remaining_energy_delta=remain,
                             remaining_rms_delta=rms_delta,reverses=bool(rms_delta>1e-9)))
        frames[name] = dict(full_interior_rms_delta=float(np.sqrt(c.mean())-np.sqrt(b.mean())),
                            total_energy_delta=total, leave_one_out=rows,
                            remaining_count=47, affected_count=7,
                            negative_endpoint_count=int(np.count_nonzero(difference[changed]<-1e-9)),
                            positive_endpoint_count=int(np.count_nonzero(difference[changed]>1e-9)))
    reversals = [dict(coordinates=name,**row) for name,summary in frames.items()
                 for row in summary['leave_one_out'] if row['reverses']]
    return dict(case='04000/1234',prediction_hashes=hashes,coordinate_results=frames,reversals=reversals,
                hypothesis_supported=not reversals,actual_coordination='UNKNOWN',actual_contact='UNKNOWN',
                actual_wrist_target_error='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1013 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_wrist_d3_endpoint_robustness.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='The negative paired interior wrist D3 RMS delta survives dropping any one affected endpoint in all three coordinates.',
        controls='Use the two exact frozen predictions and the same original interior support. Remove each of the seven affected endpoints once, and close all energy sums.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {1013:state}
        for version in range(1012,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (1007,1012,1013)}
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_WRIST_D3_ENDPOINT_ROBUSTNESS', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
