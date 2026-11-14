"""Offline target continuity experiment. No training, cache edits or inference defaults."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from probe_v5_generated_history import ROOT, BASE, OUT as SCREEN
from datasets.beat import BeatDataset
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS

OUT = BASE / 'offline_repair_audit'


def continue_relative_rotation(truth, history, prefix=20):
    """Transport GT future increments to the supplied last known orientation.

    This is an offline target hypothesis, not a deployable postprocessing filter.
    It preserves positions on SO(3) at the seam, NOT velocity/acceleration matching.
    """
    if truth.shape != history.shape or truth.ndim != 5 or truth.shape[-2:] != (3,3):
        raise ValueError('Expected matched [batch,time,joint,3,3] matrices')
    if not 1 <= prefix < truth.shape[1] or not np.isfinite(truth).all() or not np.isfinite(history).all():
        raise ValueError('Invalid prefix or nonfinite matrices')
    result = truth.copy()
    result[:,:prefix] = history[:,:prefix]
    offset = history[:,prefix-1] @ truth[:,prefix-1].swapaxes(-1,-2)
    result[:,prefix:] = offset[:,None] @ truth[:,prefix:]
    return result


def velocities(rot):
    relative = rot[:,:-1].swapaxes(-1,-2) @ rot[:,1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec()).reshape(*relative.shape[:-2],3)


def measure(rot):
    names = list(CANONICAL_SPINE_NECK_141_JOINTS)
    arms = [names.index(n) for n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    v = velocities(rot); a = np.diff(v,axis=1); j = np.diff(a,axis=1)
    seam = np.linalg.norm(v[:,19,arms],axis=-1)
    rms = lambda x: float(np.sqrt(np.mean(x*x)))
    return {'entry_step_mean_deg':float(seam.mean()),'entry_step_p95_deg':float(np.percentile(seam,95)),
            'entry_step_max_deg':float(seam.max()),'entry_step_over60_fraction':float((seam>60).mean()),
            'entry_acceleration_arm_rms':rms(a[:,18,arms]),
            'cross_boundary_jerk_arm_rms':rms(j[:,17:20,arms]),
            'strict_interior_jerk_arm_rms':rms(j[:,20:27,arms])}


def main():
    OUT.mkdir(exist_ok=True)
    destination = OUT/'target_transport.json'
    assert not destination.exists()
    history = torch.load(SCREEN/'frozen_train_history.pt',map_location='cpu')
    assert history['split']=='train'
    cfg = json.loads((BASE/'exact_replay_v2/runtime_config.json').read_text())
    opt = SimpleNamespace(**cfg); opt.device=torch.device('cpu')
    opt.new_cache=opt.rebuild_motion_cache=False
    dataset=BeatDataset(opt,'train',build_cache=False)
    rows=[dataset[c['start']+k] for k in range(1,9) for c in history['provenance']]
    target=torch.stack([torch.cat((r['pose_axis_angle'],r['facial']),-1) for r in rows]).numpy()
    supplied=target.copy(); supplied[:,:20,:141]=history['previous_raw'].numpy()[:,10:30,:141]
    mean,std=dataset.mean_pose_axis_angle,np.maximum(dataset.std_pose_axis_angle,.01)
    def matrices(raw):
        aa=(raw[...,:141]*std+mean).reshape(len(raw),34,47,3)
        return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(len(raw),34,47,3,3)
    gt,naive=matrices(target),matrices(supplied)
    transported=continue_relative_rotation(gt,naive)
    assert np.array_equal(transported[:,:20],naive[:,:20])
    vgt,vt=velocities(gt),velocities(transported)
    increment_error=float(np.abs(vgt[:,19:]-vt[:,19:]).max())
    assert increment_error<1e-8,increment_error
    shifted=Rotation.from_matrix((gt[:,20:30].swapaxes(-1,-2)@transported[:,20:30]).reshape(-1,3,3)).magnitude()
    report={'status':'OFFLINE_HYPOTHESIS_ONLY_NOT_ADMITTED_FOR_TRAINING',
        'scope':'Same 64 train targets, no perturbation/masking; gestures only, no model/optimizer/cache writes.',
        'source_checkpoint_sha256':history['checkpoint_sha256'],
        'variants':{name:measure(rot) for name,rot in [('gt',gt),('naive_generated_prefix',naive),('transported_future',transported)]},
        'future_relative_rotation_vector_max_difference_deg':increment_error,
        'known_prefix_exactly_preserved':True,
        'transported_future_absolute_gt_error_rms_deg':float(np.rad2deg(np.sqrt(np.mean(shifted**2)))),
        'transported_future_absolute_gt_error_max_deg':float(np.rad2deg(shifted).max()),
        'limitations':['Constant SO(3) transport preserves GT future increments but changes absolute poses.',
          'It cannot match an already jittery prefix velocity/acceleration at the seam.',
          'Anatomical joint limits and semantic fidelity are not verified; do not create training labels or change inference defaults from this audit.']}
    with destination.open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
