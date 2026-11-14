"""Offline SO(3) audit of the 40 exact-replayed free ODE state trajectories."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

import local_v5_pilot as pilot
from analyze_full_validation_transitions import CANONICAL_SPINE_NECK_141_JOINTS
from probe_v5_generated_history import BASE, ROOT


OUT = BASE / 'gesture_only_ode_fulltrace_so3_full40'
SEEDS = (1234, 5678)
NAMES = tuple(CANONICAL_SPINE_NECK_141_JOINTS)
GROUPS = {
    'upper_arm': tuple(NAMES.index(n) for n in ('RArm', 'LArm')),
    'forearm': tuple(NAMES.index(n) for n in ('RArm1', 'LArm1')),
    'wrist_hand': tuple(NAMES.index(n) for n in ('RHand', 'LHand')),
    'arm8': tuple(NAMES.index(n) for n in ('RShoulder', 'RArm', 'RArm1', 'RHand',
                                           'LShoulder', 'LArm', 'LArm1', 'LHand')),
}


def rms(values):
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def rotation_matrices(raw, mean, std):
    rotvec = (raw[20:30] * std + mean).reshape(10, 47, 3)
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(10, 47, 3, 3)


def rotation_vector(matrix):
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*matrix.shape[:-2], 3)


def physical_jerk(matrix):
    relative = np.swapaxes(matrix[:-1], -1, -2) @ matrix[1:]
    velocity = np.rad2deg(rotation_vector(relative))
    return np.diff(velocity, n=2, axis=0)


def shortest_rotation_interpolation(final, initial, t):
    relative = np.swapaxes(final, -1, -2) @ initial
    correction = Rotation.from_rotvec((t * rotation_vector(relative)).reshape(-1, 3))
    correction = correction.as_matrix().reshape(10, 47, 3, 3)
    return final @ correction


def group_rms(values):
    return {name: rms(values[:, indices]) for name, indices in GROUPS.items()}


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing evidence: {OUT}')
    stats = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train'
    mean = np.load(stats / 'axis_angle_mean.npy')
    std = np.maximum(np.load(stats / 'axis_angle_std.npy'), .01)
    assert mean.shape == std.shape == (141,)
    cases = []
    for offset in range(1, 6):
        source = BASE / ('gesture_only_ode_fulltrace' if offset == 1 else
                         f'gesture_only_ode_fulltrace_o{offset}')
        report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
        assert report['status'] == 'EIGHT_WINDOW_EXACT_REPLAY_FULL_FREE_STATE_TRACE'
        assert all(item['model_calls'] == 200 and
                   item['max_abs_replay_difference'] == 0 for item in report['replays'])
        archived = {(row['seed'], row['chain']): row for row in report['cases']}
        with np.load(source / 'selected_states.npz', allow_pickle=False) as saved:
            selected_steps = saved['selected_steps'].copy()
            times = saved['times'].copy()
            assert selected_steps.tolist() == [0, 15, 25, 35, 39, 45, 49]
            assert np.allclose(times, [1, .7, .5, .3, .22, .1, .02], atol=1e-6)
            target = saved['target'].copy()
            for seed in SEEDS:
                states = saved[f'state__{seed}'].copy()
                corrections = saved[f'correction__{seed}'].copy()
                final = saved[f'final__{seed}'].copy()
                assert states.shape == corrections.shape == (7, 4, 34, 141)
                assert final.shape == (4, 34, 141)
                for chain in range(4):
                    identity = offset, seed, chain + 1
                    prior = archived[seed, chain + 1]
                    initial_rot = rotation_matrices(states[0, chain], mean, std)
                    final_rot = rotation_matrices(final[chain], mean, std)
                    gt_rot = rotation_matrices(target[chain, :, :141], mean, std)
                    initial_j3 = np.diff(states[0, chain, 20:30].reshape(10, 47, 3),
                                         n=3, axis=0)
                    final_j3 = np.diff(final[chain, 20:30].reshape(10, 47, 3),
                                       n=3, axis=0)
                    arm_indices = GROUPS['arm8']
                    a = initial_j3[:, arm_indices].reshape(-1)
                    b = final_j3[:, arm_indices].reshape(-1)
                    cosine = float(np.dot(a, b) /
                                   max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
                    stages = []
                    for position, time in enumerate(times):
                        state_rot = rotation_matrices(states[position, chain], mean, std)
                        line_rot = shortest_rotation_interpolation(
                            final_rot, initial_rot, float(time))
                        delta = np.swapaxes(line_rot, -1, -2) @ state_rot
                        angles = np.rad2deg(np.linalg.norm(rotation_vector(delta), axis=-1))
                        correction = corrections[position, chain, 20:30].reshape(10, 47, 3)
                        field = correction / float(time)
                        stages.append({'t': float(time),
                            'state_jerk': group_rms(physical_jerk(state_rot)),
                            'shortest_endpoint_line_jerk': group_rms(physical_jerk(line_rot)),
                            'state_to_line_pose_mean_deg': {
                                name: float(np.mean(angles[:, indices]))
                                for name, indices in GROUPS.items()},
                            'field_linear_j3_normalized': group_rms(
                                np.diff(field, n=3, axis=0))})
                        original = prior['stages'][int(selected_steps[position])]
                        assert abs(original['t'] - time) < 1e-6
                        assert abs(original['state']['arm_jerk_rms_deg_per_frame3'] -
                                   stages[-1]['state_jerk']['arm8']) < 1e-5
                    final_physical = group_rms(physical_jerk(final_rot))
                    gt_physical = group_rms(physical_jerk(gt_rot))
                    assert abs(final_physical['arm8'] -
                               prior['final']['arm_jerk_rms_deg_per_frame3']) < 1e-5
                    assert abs(gt_physical['arm8'] -
                               prior['gt']['arm_jerk_rms_deg_per_frame3']) < 1e-5
                    cases.append({'offset': offset, 'seed': seed, 'chain': chain + 1,
                        'stages': stages, 'final_jerk': final_physical,
                        'gt_jerk': gt_physical,
                        'initial_final_linear_j3_arm_cosine': cosine})
    assert len(cases) == 40
    stage_means = []
    for position in range(7):
        at = [case['stages'][position] for case in cases]
        stage_means.append({'t': at[0]['t'],
            'state_jerk': {group: float(np.mean([r['state_jerk'][group] for r in at]))
                           for group in GROUPS},
            'shortest_endpoint_line_jerk': {group: float(np.mean([
                r['shortest_endpoint_line_jerk'][group] for r in at]))
                for group in GROUPS},
            'state_to_line_pose_mean_deg': {group: float(np.mean([
                r['state_to_line_pose_mean_deg'][group] for r in at]))
                for group in GROUPS},
            'field_linear_j3_normalized': {group: float(np.mean([
                r['field_linear_j3_normalized'][group] for r in at]))
                for group in GROUPS}})
    decrease = []
    for first, last in ((0, 2), (2, 4), (4, 5), (5, 6)):
        decrease.append({'from_t': stage_means[first]['t'],
            'to_t': stage_means[last]['t'],
            'arm8_decrease_count': sum(case['stages'][last]['state_jerk']['arm8'] <
                                       case['stages'][first]['state_jerk']['arm8']
                                       for case in cases),
            'forearm_decrease_count': sum(case['stages'][last]['state_jerk']['forearm'] <
                                          case['stages'][first]['state_jerk']['forearm']
                                          for case in cases)})
    result = {'status': 'OFFLINE_SO3_FULL40_FREE_ODE_STATE_ANALYSIS',
        'scope': '40 exact-replayed candidate windows, original generated history and RNG, RK4/50, committed [20,30)',
        'stage_means': stage_means, 'state_jerk_decrease_counts': decrease,
        'final_arm_jerk_above_gt_count': sum(case['final_jerk']['arm8'] >
                                              case['gt_jerk']['arm8'] for case in cases),
        'initial_final_linear_j3_arm_cosine_mean': float(np.mean([
            case['initial_final_linear_j3_arm_cosine'] for case in cases])),
        'cases': cases,
        'limitations': [
            'Shortest SO(3) interpolation between noise and final output is an offline reference, not the correct learned marginal FM path or a deployable sampler.',
            'A generated endpoint can have more or less jerk than the one GT realization; neither proves perceptual quality.',
            'Field linear third differences in normalized axis-angle channels are algebraic, not physical SO(3) jerk.',
            'Initial/final high-frequency cosine is descriptive; noise can influence output nonlinearly.',
            'Four related validation chains and two seeds do not establish broad generalization or causality.',
        ]}
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'stage_means': stage_means, 'decrease': decrease,
                      'final_above_gt': result['final_arm_jerk_above_gt_count'],
                      'noise_final_cosine_mean': result['initial_final_linear_j3_arm_cosine_mean']},
                     indent=2))


if __name__ == '__main__':
    main()
