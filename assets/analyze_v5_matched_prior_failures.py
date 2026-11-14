"""Offline joint-level localization of the rejected E-038 matched-prior screen."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

import local_v5_pilot as pilot
from analyze_full_validation_transitions import CANONICAL_SPINE_NECK_141_JOINTS
from probe_v5_generated_history import BASE, ROOT
from trace_v5_gesture_only_ode import rotations


SCREEN = BASE / 'gesture_only_matched_prior_screen'
PINK = BASE / 'gesture_only_low_lr_screen'
OUT = SCREEN / 'joint_failure_analysis.json'
SEEDS = (1234, 5678)


def errors(values, target, mean, std):
    predicted = rotations(values[1:, :, 20:30], mean, std)
    truth = rotations(target[1:, :, 20:30], mean, std)
    delta = np.swapaxes(truth, -1, -2) @ predicted
    angles = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()
    return angles.reshape(5, 4, 10, 47) ** 2


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing analysis: {OUT}')
    report = json.loads((SCREEN / 'report.json').read_text())
    assert report['status'] == 'BOUNDED_MATCHED_PRIOR_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
    assert not report['gate_passed']
    root = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train'
    mean = np.load(root / 'axis_angle_mean.npy')
    std = np.maximum(np.load(root / 'axis_angle_std.npy'), .01)
    with np.load(SCREEN / 'outputs.npz', allow_pickle=False) as saved:
        target = saved['target'].copy()
        candidate = {seed: saved[f'matched_ar1__{seed}'].copy() for seed in SEEDS}
    with np.load(PINK / 'outputs.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(target, saved['target'])
        pink = {seed: saved[f'gesture_only_low_lr__{seed}'].copy() for seed in SEEDS}
    candidate_errors = np.stack([errors(candidate[seed], target, mean, std) for seed in SEEDS])
    pink_errors = np.stack([errors(pink[seed], target, mean, std) for seed in SEEDS])
    assert candidate_errors.shape == pink_errors.shape == (2, 5, 4, 10, 47)
    joint_candidate = candidate_errors.mean(axis=(0, 1, 2, 3))
    joint_pink = pink_errors.mean(axis=(0, 1, 2, 3))
    names = tuple(CANONICAL_SPINE_NECK_141_JOINTS)
    per_joint = [{'joint': name, 'candidate_mse_rad2': float(joint_candidate[index]),
                  'pink_mse_rad2': float(joint_pink[index]),
                  'change_rad2': float(joint_candidate[index] - joint_pink[index]),
                  'change_pct': float(100 * (joint_candidate[index] /
                                            max(joint_pink[index], 1e-12) - 1))}
                 for index, name in enumerate(names)]
    ranking = sorted(per_joint, key=lambda item: item['change_rad2'], reverse=True)
    arm_names = ('RShoulder', 'RArm', 'RArm1', 'RHand',
                 'LShoulder', 'LArm', 'LArm1', 'LHand')
    arms = [names.index(name) for name in arm_names]
    other = [i for i in range(47) if i not in arms]
    def group(indices):
        a = float(np.mean(candidate_errors[..., indices]))
        b = float(np.mean(pink_errors[..., indices]))
        return {'candidate_mse_rad2': a, 'pink_mse_rad2': b,
                'change_pct': 100 * (a / b - 1), 'change_rad2': a - b}
    chain = []
    for seed_index, seed in enumerate(SEEDS):
        for chain_index in range(4):
            a = float(np.mean(candidate_errors[seed_index, :, chain_index]))
            b = float(np.mean(pink_errors[seed_index, :, chain_index]))
            chain.append({'seed': seed, 'chain': chain_index + 1,
                          'candidate_mse_rad2': a, 'pink_mse_rad2': b,
                          'change_pct': 100 * (a / b - 1)})
    result = {'status': 'REJECTED_E038_JOINT_LEVEL_OFFLINE_DIAGNOSIS',
        'scope': 'Same 40 post-first committed windows, two seeds, 47 canonical physical SO(3) joints',
        'all_joints': group(list(range(47))), 'arm8': group(arms), 'other39': group(other),
        'candidate_worse_chain_seed_count': sum(row['candidate_mse_rad2'] >
                                                row['pink_mse_rad2'] for row in chain),
        'top_worsened_joints': ranking[:12], 'top_improved_joints': ranking[-12:],
        'per_joint': per_joint, 'chain_seed': chain,
        'limitations': [
            'Joint-localized GT error is diagnostic; GT is not the only plausible gesture.',
            'This does not rescue a screen that failed preregistered rotation, arm speed and diversity gates.',
        ]}
    assert abs(result['all_joints']['candidate_mse_rad2'] -
               report['candidate']['rotation_geodesic_mse_rad2']) < 1e-5
    assert abs(result['all_joints']['pink_mse_rad2'] -
               report['pink_control']['rotation_geodesic_mse_rad2']) < 1e-5
    OUT.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({name: result[name] for name in
                      ('all_joints', 'arm8', 'other39', 'candidate_worse_chain_seed_count',
                       'top_worsened_joints')}, indent=2))


if __name__ == '__main__':
    main()
