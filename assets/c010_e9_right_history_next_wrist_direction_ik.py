"""Lift the frozen four-frame right-wrist displacement into local rotations."""

import os
import time

from assets import c010_e9_right_history_next_wrist_direction_relaxation as prior
from assets import c010_e9_right_history_world_wrist_seam_localization as seam


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT = prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'a61566631faeb887701aa12e34dd2e3b6b9b30b405cbc8296764420fc45c4063'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_direction_ik_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_DIRECTION_IK'
FRAMES = (43,44,45,46)
JOINTS = ('RArm','RArm1')
POSITION_TOL = 1e-7
ANGLE_CAP = 0.02
MAXITER = 25


def analyze(trajectories, stats, skeleton, witness, target, metric, deps):
    from scipy.optimize import minimize

    np, torch, rotation = deps['np'], deps['torch'], deps['Rotation']
    fk = deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand = skeleton['joint_nodes'][names.index('RHand')]
    aa = {name:(motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
          for name,motion in trajectories.items()}
    before = aa[RIGHT]
    after = before.copy()
    local, world, positions = fk(before,skeleton)
    desired = np.asarray(witness['frame_shifts_cm'])
    pair.require(desired.shape == (4,3) and float(np.linalg.norm(desired,axis=1).max()) <= 0.0500000001,
                 'Frozen four-frame displacement cap')
    frames = {}
    for frame, displacement in zip(FRAMES,desired):
        original = rotation.from_rotvec(before[frame,ids])
        goal = positions[frame,hand]*100+displacement

        def pose(delta):
            changed = before[frame:frame+1].copy()
            changed[0,ids] = (original*rotation.from_rotvec(delta.reshape(2,3))).as_rotvec()
            return changed

        def wrist_residual(delta):
            return fk(pose(delta),skeleton)[2][0,hand]*100-goal

        fit = minimize(lambda x:0.5*float(x@x), np.zeros(6), jac=lambda x:x, method='SLSQP',
                       constraints={'type':'eq','fun':wrist_residual},
                       options={'maxiter':MAXITER,'ftol':1e-13})
        values = fit.x.reshape(2,3)
        residual = float(np.linalg.norm(wrist_residual(fit.x)))
        max_angle = float(np.linalg.norm(values,axis=1).max())
        pair.require(fit.success and residual<=POSITION_TOL and max_angle<=ANGLE_CAP, 'Bounded local IK convergence')
        after[frame] = pose(fit.x)[0]
        frames[frame] = dict(residual_cm=residual, local_increment_rad=values.tolist(),
                             maximum_joint_angle_rad=max_angle, iterations=int(fit.nit))

    edited_mask = np.zeros((60,47),dtype=bool)
    edited_mask[np.ix_(FRAMES,ids)] = True
    pair.require(np.array_equal(before[~edited_mask],after[~edited_mask]), 'Exact untouched local rotations')
    after_local, after_world, after_position = fk(after,skeleton)
    actual = (after_position[list(FRAMES),hand]-positions[list(FRAMES),hand])*100
    pair.require(np.max(np.linalg.norm(actual-desired,axis=1)) <= POSITION_TOL, 'Original FK wrist target parity')
    region = deps['support']('cold_start',3)['masks']
    seam_mask = region['seam'].numpy()
    fixed = np.ones(60,dtype=bool)
    fixed[list(FRAMES)] = False
    pair.require(np.array_equal(positions[fixed],after_position[fixed]) and
                 np.array_equal(world[fixed],after_world[fixed]), 'Exact untouched frames in FK')

    def d3_angles(matrices):
        model_mats = matrices[:,skeleton['joint_nodes']]
        face = torch.zeros((1,60,51),dtype=torch.float64)
        derivatives, _ = deps['temporal'](torch.from_numpy(model_mats[None]),face,metric.DT)
        return derivatives[2][0].numpy()

    angular = d3_angles(local)
    changed = d3_angles(after_local)
    pair.require(np.array_equal(angular[seam_mask],changed[seam_mask]), 'All angular seam vectors identical')
    angle_rows = {}
    arm = list(deps['groups'](names)[0]['right_arm'])
    for name, group in [(n,[i]) for n,i in zip(JOINTS,ids)]+[('right_arm',arm)]:
        angle_rows[name] = {}
        for label, raw_mask in region.items():
            mask = raw_mask.numpy()
            a,b = angular[mask][:,group],changed[mask][:,group]
            energy = float(np.square(b).sum(-1).mean()-np.square(a).sum(-1).mean())
            angle_rows[name][label] = dict(self_energy_difference_rad2_s6=energy,
                change_rms_rad_s3=float(np.sqrt(np.square(b-a).sum(-1).mean())))

    right = positions[:,hand]
    lifted = after_position[:,hand]
    wrist = {}
    for label, (a,b) in (('next',(40,50)),('full',(0,60))):
        i,j = np.triu_indices(b-a,1)
        old = np.linalg.norm(right[a+j]-right[a+i],axis=1)*100
        new = np.linalg.norm(lifted[a+j]-lifted[a+i],axis=1)*100
        wrist[label] = dict(rms_change_cm=float(np.sqrt(np.square(new).mean())-np.sqrt(np.square(old).mean())),
                            peak_change_cm=float(new.max()-old.max()))
    before_d3 = np.diff(right,n=3,axis=0)/metric.DT**3
    after_d3 = np.diff(lifted,n=3,axis=0)/metric.DT**3
    interior = region['interior'].numpy()
    pair.require(np.array_equal(before_d3[seam_mask],after_d3[seam_mask]), 'Exact world wrist seam D3')
    d3_cost = seam.compare(after_d3[interior],before_d3[interior],target[1]*np.sqrt(int(interior.sum())),np)
    pair.require(d3_cost['bounds'][1]<0 and wrist['next']['rms_change_cm']<0 and
                 abs(wrist['next']['rms_change_cm']-witness['next_rms_error_change_cm'])<=2*POSITION_TOL,
                 'Lift retains certified wrist geometry')
    turns = (rotation.from_matrix(world[:,hand]).inv()*rotation.from_matrix(after_world[:,hand])).magnitude()
    shifts = np.linalg.norm(after_position-positions,axis=-1)*100
    return dict(frames=frames,wrist=wrist,interior_wrist_d3_difference=d3_cost,angular_d3=angle_rows,
                max_hand_orientation_change_deg=float(np.degrees(turns.max())),
                hand_orientation_changes_deg=np.degrees(turns[list(FRAMES)]).tolist(),
                max_skeleton_joint_position_change_cm=float(shifts.max()), seam_exact=True,
                unchanged_local_channels=True, hypothesis_supported=True,
                scope='Local numeric IK of the original diagnostic skeleton. No anatomical constraints or target-angle labels.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v949 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_direction_ik.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=JOINTS, wrist_tolerance_cm=POSITION_TOL, max_joint_angle_rad=ANGLE_CAP, max_solver_iterations=MAXITER,
        hypothesis='The four frozen v949 wrist targets can be reproduced by small right upper-arm and forearm rotations with exact original seam templates.',
        controls='Zero-start per-frame equality-constrained minimum squared local rotation search, with all other channels held fixed. Report FK, orientation and angular D3 costs.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        witness = med.bound_json(state['result'])['finite_witness']
        v936 = state
        for _ in range(13):
            v936 = med.bound_json(v936['source_state'])
        target = med.bound_json(v936['result'])['rows']['right']['interior']['target_intervals_m_s3'][0]
        previous = state
        for _ in range(34):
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
        result = analyze(trajectories, stats, skeleton, witness, target, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_DIRECTION_IK', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
