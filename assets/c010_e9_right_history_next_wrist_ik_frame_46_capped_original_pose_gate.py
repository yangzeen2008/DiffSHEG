"""Apply the v1008 pose certificate to the frozen v1023 wrist candidate."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_distal_d2_half_angle_cap as half
from assets import c010_e9_right_history_next_wrist_ik_elbow_d3_pose_margin_frontier as frontier

prior, pair, med = half.prior, half.pair, half.med
SOURCE = half.OUT / 'final_state.json'
OUT = half.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_original_pose_gate_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_ORIGINAL_POSE_GATE'
CAP = frontier.CAP
EPS = frontier.ALLOWANCE


def evaluate(state, deps, metric):
    np, torch = deps['np'], deps['torch']
    witness = med.bound_json(state['result'])['replay']
    versions = {1023: state}
    for version in range(1022, 934, -1):
        versions[version] = med.bound_json(versions[version+1]['source_state'])
    first, second, (mean, dev, _), _, _, _ = half.lock.base.load_inputs(versions[1016], metric, deps)
    step = versions[935]
    for _ in range(20):
        step = med.bound_json(step['source_state'])
    evidence = med.bound_json(step['claim'])['evidence']
    history = med.bound_json(evidence['history_tradeoff']['state'])
    for _ in range(30):
        history = med.bound_json(history['source_state'])
    receipt = med.bound_json(history['right_history_receipt'])
    original = np.load(pair.read_bound(history['right_history_capture']), allow_pickle=False)
    pair.require(pair.array_hash(original)==receipt['committed_sha256'] and
                 med.bound_json(evidence['history']['evidence'])['capture']==receipt,'Exact original open history')

    candidate = first.copy()
    arm = deps['groups'](deps['names'])[0]['right_arm']
    frame = half.lock.FRAME
    forearm, hand = (slice(3*j,3*j+3) for j in arm[-2:])
    candidate[frame,forearm] = second[frame,forearm]
    candidate[frame,hand] = witness['hand_normalized']
    pair.require(pair.array_hash(candidate)==witness['prediction_sha256'],'Exact frozen v1023 reconstruction')

    pair.require(pair.file_hash(frontier.scores.SCORES)==frontier.scores.SCORE_SHA and
                 pair.file_hash(frontier.OUT/'result.json')==versions[1008]['result']['sha256'],
                 'Exact published score and v1008 certificate')
    score_state = frontier.joint.read(frontier.scores.SCORES)
    public = med.bound_json(score_state['result'])['results']['04000']['oracle_packet']
    saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']),allow_pickle=False)
    pair.require(np.array_equal(saved[:30],original[:30]),'Exact published prefix')
    warm_state = med.bound_json(state['warm_tail_public_score'])
    fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
    warm = med.bound_json(warm_state['result'])['scores']['right_history']
    pair.require(fixture['anchor_sha256']==receipt['file_sha256'] and warm['target_sha256']==public['target_sha256'],
                 'Exact warm prediction and common target')
    key = 'native173/component_mse/gesture_pose/'
    energies = {name:float(warm['costs'][key+name+'/right_arm']) for name in ('full','interior','seam')}
    total = 60*energies['full']
    prefix = 30*public['segment_errors']['gesture_pose/first_0:30/right_arm']
    warm_mass = 10*warm['warm_pose']['right_arm']
    seam = 3*energies['seam']
    pair.require(abs(total-57*energies['interior']-seam)<1e-9 and 0<=prefix<total,'Full and regional score closure')
    common = prefix+max(warm_mass,seam)
    pair.require(0<=common<=total,'Valid common target energy')

    def physical(motion):
        return deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),mean_axis_angle=mean,
                                std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))[0][0][:,arm]

    base = physical(original)
    def compare(motion):
        mat = physical(motion)
        delta = deps['rotation_log'](base.transpose(-1,-2)@mat).norm(dim=-1).numpy()
        delta[torch.eq(base,mat).all(dim=-1).all(dim=-1).numpy()] = 0.
        support = np.flatnonzero(np.any(delta>0,axis=1)).tolist()
        pair.require(support==list(range(43,47)) and np.array_equal(original[:,141:],motion[:,141:]),
                     'Identical four-frame edited support and unchanged face')
        displacement = float(np.sqrt(np.square(delta).sum()/len(arm)))
        max_local = np.sqrt(total-common+EPS)
        # For unknown baseline local error L in [0,max_local], the edit can
        # decrease the local norm by at most min(L,displacement).
        decrease_mass = max_local**2-max(0.,max_local-displacement)**2
        up_mass = 2*max_local*displacement+displacement**2
        def rms_change(mass):
            return float(mass/(np.sqrt(60)*(np.sqrt(total+mass)+np.sqrt(total))))
        return dict(displacement_rms_rad=displacement/np.sqrt(60), support=support,
                    max_local_rotation_change_rad=float(delta.max()),
                    target_rms_delta_outer_rad=[rms_change(-decrease_mass)-EPS,rms_change(up_mass)+EPS])
    control = compare(second)
    published = med.bound_json(versions[1008]['result'])
    pair.require(pair.array_hash(second)==published['reconstruction_sha256'] and
                 abs(control['target_rms_delta_outer_rad'][1]-published['warm_score_upper_rad'])<1e-12 and
                 abs(common-published['common_energy_floor_rad2_frames'])<1e-12,'v1008 certificate parity')
    result = compare(candidate)
    lo,hi = result['target_rms_delta_outer_rad']
    outcome = 'PASS' if hi<=CAP else 'CERTIFIED_EXCEEDS' if lo>CAP else 'UNKNOWN'
    return dict(outcome=outcome,pose_cap_rad=CAP,margin_rad=CAP-hi,case='04000/1234',
                candidate_sha256=witness['prediction_sha256'],candidate=result,control_v1007=control,
                common_energy=dict(full=total,prefix=prefix,warm_30_39=warm_mass,seam=seam,floor=common),
                actual_pose_direction='UNKNOWN' if lo<=0<=hi else 'BOUNDED',
                naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN',exact_transfer='UNKNOWN',
                original_neural_final_rng_flags='UNKNOWN_PRESERVED')


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric
    state = prior.joint.read(SOURCE)
    pair.require(pair.file_hash(prior.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),
                 'Exact live unit and no active model')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=prior.admission.digest(SOURCE),
        implementation=prior.admission.digest(Path(__file__)),case='04000/1234',pose_cap_rad=CAP,
        hypothesis='The frozen v1023 candidate passes the original pose cap under the v1008 published-score certificate.',
        controls='Same unedited right history, same target, v1007 parity, all 60 frames and same disjoint prefix plus max of warm or seam energy.',
        quality_costs='Original pose increment with all v1023 effects inherited, no new candidate search.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=45,optimization_steps=0),
        stop='Keep claim and STOP on hash, parity, support, finite, RNG or time failure.',
        recovery='Continue from the existing claim, result or STOP.',**half.COUNTS))
    try:
        deps = metric._dependencies()
        torch = deps['torch']
        rng = torch.get_rng_state()
        result = evaluate(state,deps,metric)
        elapsed = time.monotonic()-start
        pair.require(elapsed<=45 and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded local CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_ORIGINAL_POSE_GATE',
            seconds=round(elapsed,3),**result,**half.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
