"""Paired-seed high-frequency fingerprint audit on archived free ODE endpoints."""
import json

import numpy as np

import local_v5_pilot as pilot
from analyze_v5_free_state_fulltrace import (
    GROUPS, OUT as TRACE_OUT, physical_jerk, rotation_matrices,
)
from probe_v5_generated_history import BASE, ROOT


OUT = BASE / 'gesture_only_ode_noise_fingerprint_full40'
SEEDS = (1234, 5678)


def compare(first, second):
    a = first.reshape(-1).astype(np.float64)
    b = second.reshape(-1).astype(np.float64)
    aa, bb = float(np.dot(a, a)), float(np.dot(b, b))
    dot = float(np.dot(a, b))
    return {'cosine': dot / max(np.sqrt(aa * bb), 1e-12),
            'projection_coefficient_on_first': dot / max(aa, 1e-12),
            'second_energy_linearly_explained_fraction': dot * dot / max(aa * bb, 1e-12),
            'first_rms': float(np.sqrt(np.mean(a * a))),
            'second_rms': float(np.sqrt(np.mean(b * b)))}


def derivatives(raw, mean, std):
    normalized = np.diff(raw[20:30].reshape(10, 47, 3), n=3, axis=0)
    physical = physical_jerk(rotation_matrices(raw, mean, std))
    return normalized, physical


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing evidence: {OUT}')
    parent = json.loads((TRACE_OUT / 'report.json').read_text(encoding='utf-8'))
    assert parent['status'] == 'OFFLINE_SO3_FULL40_FREE_ODE_STATE_ANALYSIS'
    stats = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train'
    mean = np.load(stats / 'axis_angle_mean.npy')
    std = np.maximum(np.load(stats / 'axis_angle_std.npy'), .01)
    cases = []
    for offset in range(1, 6):
        source = BASE / ('gesture_only_ode_fulltrace' if offset == 1 else
                         f'gesture_only_ode_fulltrace_o{offset}')
        with np.load(source / 'selected_states.npz', allow_pickle=False) as saved:
            target = saved['target'].copy()
            states = {seed: saved[f'state__{seed}'].copy() for seed in SEEDS}
            finals = {seed: saved[f'final__{seed}'].copy() for seed in SEEDS}
        for chain in range(4):
            truth = derivatives(target[chain, :, :141], mean, std)
            for seed in SEEDS:
                other = SEEDS[1] if seed == SEEDS[0] else SEEDS[0]
                initial = derivatives(states[seed][0, chain], mean, std)
                crossed_initial = derivatives(states[other][0, chain], mean, std)
                final = derivatives(finals[seed][chain], mean, std)
                groups = {}
                for name, indices in GROUPS.items():
                    groups[name] = {}
                    for coordinate, position in (('normalized_j3', 0), ('so3_jerk', 1)):
                        a = initial[position][:, indices]
                        crossed = crossed_initial[position][:, indices]
                        b = final[position][:, indices]
                        gt = truth[position][:, indices]
                        groups[name][coordinate] = {
                            'own_noise_to_final': compare(a, b),
                            'other_seed_noise_to_final': compare(crossed, b),
                            'own_noise_to_gt': compare(a, gt),
                            'final_to_gt': compare(b, gt),
                        }
                cases.append({'offset': offset, 'chain': chain + 1,
                              'seed': seed, 'other_seed': other, 'groups': groups})
    assert len(cases) == 40
    aggregate = []
    for name in GROUPS:
        for coordinate in ('normalized_j3', 'so3_jerk'):
            rows = [row['groups'][name][coordinate] for row in cases]
            def values(key, statistic='cosine'):
                return np.asarray([row[key][statistic] for row in rows], dtype=np.float64)
            own = values('own_noise_to_final')
            cross = values('other_seed_noise_to_final')
            noise_gt = values('own_noise_to_gt')
            final_gt = values('final_to_gt')
            aggregate.append({'group': name, 'coordinate': coordinate,
                'own_noise_to_final_cosine_mean': float(np.mean(own)),
                'own_noise_to_final_cosine_median': float(np.median(own)),
                'other_seed_noise_to_final_cosine_mean': float(np.mean(cross)),
                'own_noise_to_gt_cosine_mean': float(np.mean(noise_gt)),
                'final_to_gt_cosine_mean': float(np.mean(final_gt)),
                'own_greater_than_cross_count': int(np.count_nonzero(own > cross)),
                'own_noise_to_final_projection_coefficient_mean': float(np.mean(
                    values('own_noise_to_final', 'projection_coefficient_on_first'))),
                'own_noise_to_final_linearly_explained_fraction_mean': float(np.mean(
                    values('own_noise_to_final', 'second_energy_linearly_explained_fraction'))),
                'initial_noise_rms_mean': float(np.mean(values('own_noise_to_final', 'first_rms'))),
                'final_rms_mean': float(np.mean(values('own_noise_to_final', 'second_rms'))),
                'gt_rms_mean': float(np.mean(values('own_noise_to_gt', 'second_rms'))),
            })
    result = {'status': 'PAIRED_SEED_FULL40_HIGH_FREQUENCY_NOISE_FINGERPRINT',
        'scope': 'Same 40 exact-replayed candidate validation windows, committed [20,30), paired vs crossed seed',
        'aggregate': aggregate, 'cases': cases,
        'limitations': [
            'Normalized third differences amplify high frequency but are not physical SO(3) jerk; SO(3) jerk is reported separately.',
            'Own-noise alignment is expected to some degree in a generative flow; it does not alone prove spurious jitter or a causal repair.',
            'Crossed seed is a within-audio control, not an independent dataset or perceptual judgment.',
            'The linear projection coefficient describes only a same-coordinate component, not literal unremoved Gaussian noise mass.',
            'Four related chains and two seeds cannot establish broad population estimates.',
        ]}
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'aggregate': aggregate}, indent=2))


if __name__ == '__main__':
    main()
