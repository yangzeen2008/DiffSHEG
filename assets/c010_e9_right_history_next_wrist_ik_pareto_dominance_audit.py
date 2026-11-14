"""Audit direct shared-target tradeoffs between the three frozen IK candidates."""

import itertools
import os
import time

from assets import c010_e9_right_history_next_wrist_d3_ik_pose_cap_scaled_witness as prior
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular
from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as scale
from assets import c010_e9_right_history_world_wrist_seam_localization as world
from assets import c010_e9_right_history_wrist_amplitude as amplitude


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '52d1b235bfd2c049204bb0eb7f74d8ad3989f1e10006e05f7eccc726613b9161'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_pareto_dominance_audit_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_PARETO_DOMINANCE_AUDIT'
VARIANTS = ('factor_four','0.85','0.9')
TOL = 1e-8


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np,torch,rotation = deps['np'],deps['torch'],deps['Rotation']
    fk = deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,dev = stats
    std = np.maximum(dev,.01)
    original_motion = trajectories[RIGHT].astype(np.float64)
    original = (original_motion[:,:141]*std+mean).reshape(60,47,3)
    _,world_original,pos_original = fk(original,skeleton)
    positions = {k:fk((m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)[2][:,hand]*100
                 for k,m in trajectories.items()}
    motions = dict(trajectories)
    for key in VARIANTS:
        aa = original.copy()
        if key=='factor_four':
            increments = 4*np.asarray([anchors[950]['frames'][str(f)]['local_increment_rad'] for f in frames])
        else:
            increments = np.asarray([anchors[963]['rows'][key]['frames'][str(f)]['arm_increments_rad'] for f in frames])
        current = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))
        aa[np.ix_(frames,ids)] = (current*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
        local,turned,_ = fk(aa,skeleton)
        basis = fk.__globals__['C']
        relative = turned[frames,hand].transpose(0,2,1)@world_original[frames,hand]
        aa[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@relative@basis).as_rotvec()
        _,locked,pos = fk(aa,skeleton)
        pair.require(np.allclose(locked[:,hand],world_original[:,hand],rtol=0,atol=1e-12), 'Original hand orientation')
        positions[key] = pos[:,hand]*100
        motions[key] = original_motion.copy()
        for joint_id in (*ids,hand_id):
            dims = slice(joint_id*3,(joint_id+1)*3)
            motions[key][frames,dims] = (aa[frames,joint_id]-mean[dims])/std[dims]

    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][k].numpy() for k in ('interior','seam'))
    pose_mask = deps['support']('cold_start',0)['masks']['interior'].numpy()
    pair.require(int(inner.sum())==48 and int(seam.sum())==9 and int(pose_mask.sum())==57 and len(arm)==4,'Original supports')
    vectors, matrices = {},{}
    derivatives = {k:np.diff(p/100,n=3,axis=0)/metric.DT**3 for k,p in positions.items()}
    for key,motion in motions.items():
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        matrices[key] = mat[0][:,arm]
        d3,_ = deps['temporal'](mat,face,metric.DT)
        vector = d3[2][0].numpy()[:,arm]
        if key==RIGHT:
            original_angular = vector
        if key in VARIANTS:
            pair.require(np.array_equal(vector[seam],original_angular[seam]) and
                         np.array_equal(derivatives[key][seam],derivatives[RIGHT][seam]) and
                         np.array_equal(positions[key][~pose_mask],positions[RIGHT][~pose_mask]) and
                         torch.equal(matrices[key][~pose_mask],matrices[RIGHT][~pose_mask]) and
                         np.array_equal(motion[:,141:],original_motion[:,141:]), 'Fixed seams and expression')
        vectors[key] = vector[inner].ravel()/np.sqrt(48*len(arm))

    field = 'gesture_jerk/interior/right_arm'
    packet = published['oracle_packet']
    a = packet['native173']['component_mse/'+field]
    known = np.asarray([a,a+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    prefix = np.repeat(support['endpoints'].numpy()[inner]<30,len(arm)*3)
    pair.require(int(prefix.sum())==27*len(arm)*3 and np.array_equal(vectors[BASE][prefix],vectors[OWN][prefix])
                 and np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                                rtol=1e-12,atol=1e-8), 'Frozen angular anchors')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)

    def comparison(candidate, reference):
        result = {}
        for start,stop in ((40,50),(0,60)):
            i,j = (x+start for x in np.triu_indices(stop-start,1))
            dist = [np.linalg.norm(positions[name][i]-positions[name][j],axis=1) for name in (candidate,reference)]
            span = f'{start}:{stop}'
            for label,version,reduction in (('rms',935,lambda x:np.sqrt(np.square(x).mean())),('peak',942,np.max)):
                values = [float(reduction(x)) for x in dist]
                row = anchors[version]['rows'][span]['right']
                bands = [row['target_interval_cm']] if label=='rms' else row['target_intervals_cm']
                bounds = [amplitude.error_difference_bounds(*values,t) for t in bands]
                result[f'{span}_{label}_error_cm'] = [min(lo for lo,_ in bounds),max(hi for _,hi in bounds)]
        w = world.compare(derivatives[candidate][inner],derivatives[reference][inner],radius,np)['bounds']
        p = scale.position_change({BASE:positions[BASE],OWN:positions[OWN],RIGHT:positions[reference]},
                                  positions[candidate],pose_mask,published,np)
        a = angular.extrema(vectors,reference,candidate,prefix,known,energy,prefix_cost,np)['interior_bounds_rad2_s6']
        result.update(wrist_interior_d3_m2_s6=w,wrist_full_d3_m2_s6=[v*48/57 for v in w],
                      wrist_interior_position_mse_cm2=p,wrist_full_position_mse_cm2=[v*57/60 for v in p],
                      arm_interior_angular_d3_rad2_s6=a,arm_full_angular_d3_rad2_s6=[v*48/57 for v in a])
        ref,edit = matrices[reference],matrices[candidate]
        dist = deps['rotation_log'](ref.transpose(-1,-2)@edit).norm(dim=-1).numpy()
        dist[torch.eq(ref,edit).all(dim=-1).all(dim=-1).numpy()] = 0
        for region,mask in (('full',np.ones(60,dtype=bool)),('interior',pose_mask)):
            outer = float(np.sqrt(np.square(dist[mask]).mean()))
            result[f'arm_{region}_pose_rms_outer_rad'] = [-outer,outer]
        return result

    for name in VARIANTS:
        if name=='factor_four':
            row = anchors[958]['rows']['4']['v957_costs']
            anchor = (row['wrist_amplitude_error_changes_cm']['40:50']['rms'][RIGHT],row['wrist_interior_d3_target_bounds_m2_s6'],
                      row['wrist_position_interior_mse_bounds_cm2'],row['angular_interior_target_bounds_rad2_s6'])
        else:
            row = anchors[963]['rows'][name]
            amp = row['amplitude']['40:50']['rms_error_change_cm']
            anchor = ([amp,amp],row['wrist_interior_d3_bounds_m2_s6'],row['wrist_position_interior_mse_bounds_cm2'],
                      row['angular_d3']['interior_bounds_rad2_s6'])
        replay = comparison(name,RIGHT)
        for key,expected in zip(('40:50_rms_error_cm','wrist_interior_d3_m2_s6','wrist_interior_position_mse_cm2',
                                 'arm_interior_angular_d3_rad2_s6'),anchor):
            pair.require(np.allclose(replay[key],expected,rtol=1e-9,atol=1e-7),f'Frozen {name} {key} replay')

    rows = {}
    for reference,candidate in itertools.combinations(VARIANTS,2):
        costs = comparison(candidate,reference)
        signs = {k:'higher' if lo>TOL else 'lower' if hi<-TOL else
                 'equal' if max(abs(lo),abs(hi))<=TOL else 'unresolved' for k,(lo,hi) in costs.items()}
        rows[f'{candidate}_minus_{reference}'] = dict(costs=costs,signs=signs,
            tradeoff_certified='higher' in signs.values() and 'lower' in signs.values())
    hypothesis = all(rows[f'{name}_minus_factor_four']['signs']['40:50_rms_error_cm']=='lower' and
                     rows[f'{name}_minus_factor_four']['signs']['wrist_interior_d3_m2_s6']=='higher'
                     for name in VARIANTS[1:])
    return dict(rows=rows,hypothesis_supported=hypothesis,exact_seams=True,face_untouched=True,
                scope='Direct shared-target comparisons on a single fixed-root diagnostic skeleton and case.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v963 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_pareto_dominance_audit.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), wrist_displacement_cap_cm=.2, full_pose_rms_cap_rad=.001, variants=VARIANTS, paired_tolerance=1e-8,
        hypothesis='Each partial displacement has lower next-window amplitude error but greater interior world-wrist D3 target error than v958 factor four for every compatible target.',
        controls='Replay the three frozen IK edits. Bound each signed difference against the same target with the original position, D3 and amplitude constraints. No new IK solve.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop','ik_scaled_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {963:state}
        for version in range(962,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,942,950,958,963)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(48):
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_PARETO_DOMINANCE_AUDIT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
