"""Reconcile the fixed-scale screen with published shared-prefix pose costs."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '2247ed3dd317cef4e502738a3dd8be6ec64ce84e210c4f7a17655636a777460c'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_locked_pose_cap_reconciliation_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_POSE_CAP_RECONCILIATION'


def analyze(trajectories, stats, skeleton, anchors, published, deps):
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
    increments = np.asarray([anchors[950]['frames'][str(f)]['local_increment_rad'] for f in frames])
    original_joints = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))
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

    original_cost = cost_bounds(matrices[RIGHT])
    rows = {}
    for factor in (1,2,4):
        edited = original.copy()
        edited[np.ix_(frames,ids)] = (original_joints*
            rotation.from_rotvec((factor*increments).reshape(-1,3))).as_rotvec().reshape(4,2,3)
        local,turned,_ = fk(edited,skeleton)
        restore = turned[frames,hand].transpose(0,2,1)@world[frames,hand]
        edited[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@restore@basis).as_rotvec()
        _,world_edit,pos_edit = fk(edited,skeleton)
        row = anchors[957]['rows'][str(factor)]
        wrist_shift = float(np.linalg.norm(pos_edit[:,hand]-pos[:,hand],axis=1).max()*100)
        pair.require(abs(wrist_shift-row['wrist_shift_cm'])<1e-9 and wrist_shift<=.2+1e-10 and
                     np.allclose(world_edit[:,hand],world[:,hand],rtol=0,atol=1e-12),
                     'Frozen wrist shift and orientation parity')
        normalized = motion.copy()
        for index in (*ids,hand_id):
            dims = slice(3*index,3*(index+1))
            normalized[frames,dims] = (edited[frames,index]-mean[dims])/scale[dims]
        mat = physical(normalized)
        delta = separation(matrices[RIGHT],mat)
        pair.require(not delta[~masks['suffix']].any(), 'Unchanged prefix and seam pose')
        step = float(np.sqrt(np.square(delta[masks['suffix']]).mean()))
        candidate_cost = cost_bounds(mat)
        a,b = original_cost['suffix'],candidate_cost['suffix']
        cap = step*(a[1]+b[1])
        lower = max(b[0]**2-a[1]**2,-cap)
        upper = min(b[1]**2-a[0]**2,cap)
        regions = {}
        for region,n in (('interior',57),('full',60)):
            mse = [lower*27/n,upper*27/n]
            denom = [original_cost[region][i]+candidate_cost[region][i] for i in (0,1)]
            direct = step*np.sqrt(27/n)
            rms = [max(-direct,min(mse[0]/denom[0],mse[0]/denom[1])),
                   min(direct,max(mse[1]/denom[0],mse[1]/denom[1]))]
            pair.require(mse[0]<=mse[1] and rms[0]<=rms[1], 'Ordered pose bounds')
            regions[region] = dict(mse_bounds_rad2=[float(x) for x in mse],rms_bounds_rad=[float(x) for x in rms])
        regions['seam'] = dict(mse_bounds_rad2=[0.,0.],rms_bounds_rad=[0.,0.])
        direct = row['right_arm_pose_full_rms_outer_rad'][1]
        pair.require(np.isclose(direct,np.sqrt(np.square(delta).mean()),rtol=1e-10,atol=1e-12),
                     'v957 direct pose parity')
        upper = regions['full']['rms_bounds_rad'][1]
        rows[str(factor)] = dict(regions=regions, prior_full_rms_upper_rad=direct,
            pose_cap_pass=upper<.001, wrist_shift_cm=wrist_shift, v957_costs=row)
    anchor = anchors[956]['rows']['locked_vs_original']['regions']['full']['rms_change_bounds_rad']
    pair.require(np.allclose(rows['1']['regions']['full']['rms_bounds_rad'],anchor,rtol=1e-10,atol=1e-12),
                 'Factor one reproduces v956 shared-prefix bound')
    return dict(rows=rows,hypothesis_supported=rows['4']['pose_cap_pass'],seams_exact=True,
                scope='Frozen wrist-IK scales on one diagnostic skeleton; pose bounds are conservative.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v957 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_locked_pose_cap_reconciliation.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), factors=(1,2,4), wrist_displacement_cap_cm=.2, full_pose_rms_cap_rad=.001,
        hypothesis='The v956 shared-prefix pose bound certifies factor four under the same 0.001 rad pose cap.',
        controls='Use original v957 multipliers; replay 1 for certificate parity and reconcile 2 and 4 using published shared-prefix and full-history target costs.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {957:state}
        for version in range(956,949,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (950,956,957)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(42):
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
        result = analyze(trajectories, stats, skeleton, anchors, published, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_POSE_CAP_RECONCILIATION', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
