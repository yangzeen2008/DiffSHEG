"""Replay the verified SO(3) witness through the original skeleton."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_distal_d2_rotation_bound as trial

lock, pair, med, prior = trial.lock, trial.pair, trial.med, trial.prior
OUT = trial.OUT


def replay(first, second, stats, skeleton, deps, metric, previous, result, equation):
    np, torch, rotation, fk = (deps[k] for k in ('np','torch','Rotation','fk'))
    mean, dev, std = stats
    arm = list(deps['groups'](deps['names'])[0]['right_arm'])
    nodes = skeleton['joint_nodes']
    frame = lock.FRAME
    _, _, elbow, hand = (nodes[j] for j in arm)
    left = nodes[deps['names'].index('LHand')]
    parent = skeleton['nodes'][hand]['parent']
    fingers = {hand}
    for i, node in enumerate(skeleton['nodes']):
        if node['parent'] in fingers:
            fingers.add(i)
    fingers = sorted(fingers-{hand})
    pair.require([skeleton['nodes'][i]['name'] for i in fingers]==equation['descendant_names'], 'Exact descendants')
    forearm, wrist = (slice(3*j,3*j+3) for j in arm[-2:])

    def geometry(m):
        return fk((m[:,:141]*std+mean).reshape(60,47,3),skeleton)

    pre = first.copy()
    pre[frame,forearm] = second[frame,forearm]
    pair.require(pair.array_hash(pre)==previous['prediction_hashes']['forearm'], 'Exact forearm prediction')
    q = np.asarray(result['best']['matrix'])
    _, world, points = geometry(first)
    _, pre_world, pre_points = geometry(pre)
    basis = fk.__globals__['C']
    raw = basis.T @ pre_world[frame,parent].T @ q @ world[frame,hand] @ basis
    edit = pre.copy()
    edit[frame,wrist] = (rotation.from_matrix(raw).as_rotvec()-mean[wrist])/std[wrist]
    local, edit_world, edit_points = geometry(edit)
    residual = float(np.max(np.abs(edit_world[frame,hand]-q@world[frame,hand])))
    pair.require(residual<1e-12 and np.array_equal(edit_points[:,[elbow,hand,left]],pre_points[:,[elbow,hand,left]]) and
                 np.array_equal(edit[:,141:],first[:,141:]), 'Exact world orientation and unchanged wrist, elbow, left hand and face')
    selectors = [elbow,hand,*fingers]
    rows = {}
    for order in (1,2,3):
        support = deps['support']('cold_start',order)['masks']
        interior, seam = (support[k].numpy() for k in ('interior','seam'))
        a,b = (np.diff(x[:,selectors],n=order,axis=0)/metric.DT**order for x in (points,edit_points))
        pair.require(np.array_equal(a[seam],b[seam]), 'Original Cartesian seam support')
        a,b = (np.linalg.norm(x[interior],axis=-1) for x in (a,b))
        energy = np.square(b).mean(axis=0)-np.square(a).mean(axis=0)
        rms = np.sqrt(np.square(b).mean(axis=0))-np.sqrt(np.square(a).mean(axis=0))
        peak = b.max(axis=0)-a.max(axis=0)
        if order==2:
            pair.require(np.allclose(energy[2:],result['best']['node_energy_delta'],rtol=0,atol=1e-9) and
                         max(energy[2:])<0,'Independent FK validates all D2 inequalities')
        rows[str(order)] = dict(rms_delta=rms.tolist(),peak_delta=peak.tolist(),energy_delta=energy.tolist(),
            descendant_rms_increased=int((rms[2:]>1e-9).sum()),descendant_peaks_increased=int((peak[2:]>1e-9).sum()))
    arm_rot, angular = {}, {}
    for key,m in (('v973',first),('witness',edit)):
        mat,face = deps['physical'](torch.from_numpy(m[None]),mean_axis_angle=mean,std_axis_angle=dev,
            face_mean=np.zeros(51),face_std=np.ones(51))
        arm_rot[key] = mat[0][:,arm]
        angular[key] = deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]
    pair.require(np.array_equal(angular['v973'][seam],angular['witness'][seam]),'Original angular D3 seams')
    a,b = (angular[k][interior].ravel()/np.sqrt(48*len(arm)) for k in angular)
    pair.require(pair.file_hash(prior.scores.SCORES)==prior.scores.SCORE_SHA,'Exact public score source')
    packet = med.bound_json(prior.joint.read(prior.scores.SCORES)['result'])['results']['04000']['oracle_packet']
    target = packet['self_motion']['gesture_jerk/interior/right_arm']['target_energy']
    center, half = float(b@b-a@a), float(2*np.sqrt(target)*np.linalg.norm(b-a))
    a,b = arm_rot.values()
    angle = deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
    angle[torch.eq(a,b).all(dim=-1).all(dim=-1).numpy()] = 0
    pose = float(np.sqrt(np.square(angle).mean()))
    hand_angle = float(angle[frame,-1])
    return dict(rotation_angle_rad=float(rotation.from_matrix(q).magnitude()), hand_local_delta_rad=hand_angle,
        pose_prediction_rms_delta_rad=pose, pose_target_rms_delta_outer_rad=[-pose-1e-12,pose+1e-12],
        angular_target_mse_delta_outer_rad2_s6=[center-half,center+half], angular_prediction_mse_delta_rad2_s6=center,
        orientation_residual=residual, derivative_costs=rows, prediction_sha256=pair.array_hash(edit),
        hand_normalized=edit[frame,wrist].tolist(), fixed_face=True,fixed_seams=True,
        same_wrist_and_elbow_as_forearm=True,
        wrist_amplitude_error_delta_cm=previous['preserved_amplitude_error_delta_cm'],
        wrist_energies=previous['wrist_energies'],wrist_target_d3_mse_delta_m2_s6=previous['wrist_d3_mse_delta_m2_s6'],
        wrist_position_target_rms_outer_cm=previous['wrist_position_target_rms_outer_cm'],
        coordination_proxies=previous['preserved_coordination_proxies'],
        original_pose_gate='UNKNOWN',actual_naturalness='UNKNOWN',actual_coordination='UNKNOWN',
        actual_contact='UNKNOWN',original_neural_final_rng_flags='UNKNOWN_PRESERVED')


def main():
    started=time.monotonic()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    state=prior.joint.read(trial.SOURCE)
    claim=prior.joint.read(OUT/'claim.json')
    pair.require(pair.file_hash(prior.CURRENT)==state['current_sha256'] and claim['unit']==state['next_single_unit']
                 and not state['active_run'],'Current claimed unit')
    rotation_result=prior.joint.read(OUT/'result.json')
    pair.require(rotation_result['outcome']=='FEASIBLE_WITNESS','Use verified proper rotation')
    pair.save(OUT/'replay_claim.json',dict(parent_claim=prior.admission.digest(OUT/'claim.json'),
        witness=prior.admission.digest(OUT/'result.json'),implementation=prior.admission.digest(Path(__file__)),
        controls='One witness rotation on existing forearm-only motion, exact v973 and published forearm baselines.',
        limit_seconds=trial.LIMIT,cpu_threads=1,gpu=False,**lock.proximal.COUNTS))
    try:
        v1019=med.bound_json(state['source_state'])
        v1018=med.bound_json(v1019['source_state'])
        v1017=med.bound_json(v1018['source_state'])
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        first,second,stats,skeleton,_,_=lock.base.load_inputs(med.bound_json(v1017['source_state']),metric,deps)
        output=replay(first,second,stats,skeleton,deps,metric,med.bound_json(v1019['result']),
                      rotation_result,med.bound_json(state['result']))
        elapsed=time.monotonic()-started
        pair.require(elapsed<=trial.LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded local CPU replay')
        pair.save(OUT/'replay_result.json',dict(seconds=round(elapsed,3),**output,**lock.proximal.COUNTS))
    except Exception as exc:
        pair.save(OUT/'replay_STOP.json',dict(reason=str(exc),retry=False))
        raise


if __name__=='__main__':
    main()
