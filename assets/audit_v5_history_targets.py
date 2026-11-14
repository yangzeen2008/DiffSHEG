"""Read-only audit of base target compatibility; no noise, optimizer or GPU."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from probe_v5_generated_history import OUT, BASE, ROOT
from datasets.beat import BeatDataset
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS


def target_seam_stats(raw, mean, std):
    names = list(CANONICAL_SPINE_NECK_141_JOINTS)
    arms = [names.index(n) for n in ('RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand')]
    aa = (raw[..., :141] * std + mean).reshape(len(raw),34,47,3)
    rot = Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(len(raw),34,47,3,3)
    relative = rot[:,:-1].swapaxes(-1,-2) @ rot[:,1:]
    vel = np.rad2deg(Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec()).reshape(len(raw),33,47,3)
    jerk = np.diff(vel,n=2,axis=1)
    seam = np.linalg.norm(vel[:,19,arms],axis=-1)
    return {'arm_entry_step_mean_deg':float(seam.mean()),'arm_entry_step_p95_deg':float(np.percentile(seam,95)),
            'arm_entry_step_max_deg':float(seam.max()),'arm_entry_over60_fraction':float((seam>60).mean()),
            'arm_cross_boundary_jerk_rms':float(np.sqrt(np.mean(jerk[:,17:20,arms]**2))),
            'arm_strict_interior_jerk_rms':float(np.sqrt(np.mean(jerk[:,20:27,arms]**2)))}


def main():
    path = OUT / 'target_compatibility.json'
    assert not path.exists()
    record = torch.load(OUT/'frozen_train_history.pt',map_location='cpu')
    assert record['split']=='train'
    cfg = json.loads((BASE/'exact_replay_v2/runtime_config.json').read_text())
    opt = SimpleNamespace(**cfg)
    opt.device = torch.device('cpu')
    opt.new_cache = opt.rebuild_motion_cache = False
    dataset = BeatDataset(opt,'train',build_cache=False)
    rows = [dataset[c['start']+offset] for offset in range(1,9) for c in record['provenance']]
    target = torch.stack([torch.cat((r['pose_axis_angle'],r['facial']),dim=-1) for r in rows])
    alternative = target.clone()
    alternative[:,:20,:141] = record['previous_raw'][:,10:30,:141]
    assert torch.equal(alternative[:,20:],target[:,20:])
    assert torch.equal(alternative[...,141:],target[...,141:])
    mean,std = dataset.mean_pose_axis_angle,np.maximum(dataset.std_pose_axis_angle,.01)
    result = {'scope':'Base endpoints before the paired 0.02 perturbation and unconditional masking; all 64 training targets, not sampled training losses or validation results.',
              'gt_history_target':target_seam_stats(target.numpy(),mean,std),
              'generated_gesture_history_target':target_seam_stats(alternative.numpy(),mean,std),
              'unknown_future_and_expression_unchanged':True,
              'interpretation':'Replacing known history while keeping GT future can introduce a large supervised boundary step. This is a compatibility risk of the intervention, not evidence of an indexing bug.'}
    with path.open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
