"""Exact scalar coupling counterexamples; no project payloads or model imports."""
import collections
import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_conditional_coupling_screen_CPU_20261108_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve(z, y, c, hard=False, weight=0):
    candidates = []
    for p in itertools.permutations(range(len(z))):
        crossings = sum(c[i] != c[p[i]] for i in range(len(z)))
        if hard and crossings:
            continue
        motion_cost = sum((z[i] - y[p[i]]) ** 2 for i in range(len(z)))
        candidates.append((motion_cost + weight * crossings, p, motion_cost, crossings))
    best = min(row[0] for row in candidates)
    winners = [row for row in candidates if row[0] == best]
    cost, p, motion, crossings = winners[0]
    conditional = {
        name: sorted(z[i] for i in range(len(z)) if c[p[i]] == name)
        for name in sorted(set(c))
    }
    return dict(cost=cost, motion_cost=motion, crossings=crossings,
                permutation_source_to_target=list(p), minimizer_count=len(winners),
                feasible_count=len(candidates), conditional_source_samples=conditional,
                all_minimizers_cross_conditions=all(row[3] > 0 for row in winners),
                global_source_multiset_unchanged=True)


def main():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=False)
    z = [-1, 1, -1, 1]
    y = [-2, -1, 1, 2]
    c = ['a', 'a', 'b', 'b']
    identity_cost = sum((a - b) ** 2 for a, b in zip(z, y))
    global_ot = solve(z, y, c)
    hard_ot = solve(z, y, c, hard=True)
    soft_ot = solve(z, y, c, weight=1)
    assert identity_cost == 10 and global_ot['motion_cost'] == 2
    assert global_ot['conditional_source_samples'] == {'a': [-1, -1], 'b': [1, 1]}
    assert hard_ot['cost'] == 10
    assert hard_ot['conditional_source_samples'] == {'a': [-1, 1], 'b': [-1, 1]}
    assert soft_ot['cost'] == 4 and soft_ot['all_minimizers_cross_conditions']
    # Orthogonal unit condition features have cosine distance 0 within / 1 across.
    repeated = solve(z, [1, -1, 1, -1], c, hard=True)
    singleton = solve(z, [1, -1, 1, -1], ['a0', 'a1', 'b0', 'b1'], hard=True)
    assert repeated['cost'] == 0 and repeated['permutation_source_to_target'] != list(range(4))
    assert singleton['feasible_count'] == 1 and singleton['cost'] == 16
    finite_penalties = []
    for weight in (0, 1, 4, 100):
        scale = weight + 1
        scaled_y = [scale * v for v in y]
        result = solve(z, scaled_y, c, weight=weight)
        identity = sum((a - b) ** 2 for a, b in zip(z, scaled_y))
        assert result['all_minimizers_cross_conditions'] and result['cost'] < identity
        assert identity - result['cost'] == 8 * scale - 2 * weight
        finite_penalties.append(dict(weight=weight, target_scale=scale,
                                     identity_cost=identity, optimum=result))
    gaussian_mean = math.sqrt(2 / math.pi)
    result = {
        'status': 'COMPLETE_SCALAR_MATHEMATICAL_SCREEN_NOT_QUALITY_EVIDENCE',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source': {'path': str(Path(__file__).relative_to(ROOT)), 'sha256': sha(Path(__file__))},
        'roles': 'local_stdlib_scalar_analysis_only_no_remote_role',
        'payload_reads': 0, 'model_calls': 0, 'array_reads': 0, 'updates': 0, 'quality_scores': 0,
        'finite_empirical_counterexample': {
            'noise': z, 'target': y, 'full_condition': c,
            'baseline_source_per_condition': {'a': [-1, 1], 'b': [-1, 1]},
            'identity_motion_cost': identity_cost, 'global_ot': global_ot, 'hard_condition_ot': hard_ot,
            'soft_cosine_penalty_weight_1': soft_ot,
            'speaker_only_constraint': 'All four rows may share speaker; this imposes no audio-condition restriction.',
            'scope': 'An exact finite multiset example, not an iid Gaussian dataset observation.'
        },
        'hard_condition_freedom': {
            'repeated_condition_example': repeated, 'singleton_full_conditions': singleton,
            'theorem': 'If q_D(Y|C=c)=delta_y(c) and pi(Z|C=c)=q_Z, the joint is uniquely q_Z times delta_y(c).',
            'limit': 'Project full-condition uniqueness was not measured. Population conditional motion need not be deterministic.'
        },
        'finite_soft_penalty_examples': finite_penalties,
        'finite_penalty_general_argument': 'For any finite w>=0 take L=w+1: cross assignment gains 8L in motion cost at penalty 2w.',
        'adaptive_penalty_limit': 'These fixed-penalty examples do not simulate or refute the adaptive C2OT search; its candidate ratio is not an exact conditional-marginal certificate.',
        'gaussian_population_construction': {
            'definition': 'Z~N(0,1), C=sign(Z), Y=C; compare with independent C of equal probabilities.',
            'global_noise_law': 'N(0,1) in both constructions',
            'data_condition_law': 'P(C=+1)=P(C=-1)=1/2 and Y=C in both constructions',
            'conditional_source_mean_positive': gaussian_mean,
            'conditional_source_mean_negative': -gaussian_mean,
            'independent_squared_bridge_cost': 2,
            'coupled_squared_bridge_cost': 2 - 2 * gaussian_mean,
            'proof': 'The mixture of the two half-normal laws is N(0,1), while each conditional law is truncated; E|Z|=sqrt(2/pi).',
            'scope': 'Analytic construction evaluated with math constants, not sampled or fitted project data.'
        },
        'literature': [
            {'title': 'Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport',
             'authors': 'Tong et al.', 'venue': 'TMLR 2024', 'version': '2302.00482v4, 2024-03-11',
             'url': 'https://arxiv.org/html/2302.00482v4', 'sections': ['3.2.2', '3.2.3']},
            {'title': 'The Curse of Conditions: Analyzing and Improving Optimal Transport for Conditional Flow-Based Generation',
             'authors': 'Ho Kei Cheng and Alexander Schwing', 'venue': 'ICCV 2025',
             'version': '2503.10636v3, 2025-08-05', 'url': 'https://arxiv.org/html/2503.10636v3',
             'sections': ['3.1', '3.2', '3.3.1', '3.3.2', '3.3.3', '3.3.4']}
        ],
        'conclusion': 'Global OT and speaker-only matching do not certify the existing full conditional Gaussian prior. Hard full-condition coupling is valid but can have no nontrivial empirical freedom. Continuous C2OT is a relaxation, not an admitted project remedy.',
        'quality_and_causality_limit': 'No observation of jitter/amplitude quality, no root-cause identification, and no inference that all conditional coupling is impossible.',
    }
    result['elapsed_seconds'] = time.perf_counter() - started
    with (OUT / 'result.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'result': str(OUT / 'result.json'),
                      'global_cost': global_ot['cost'], 'hard_cost': hard_ot['cost'],
                      'soft_cost': soft_ot['cost'], 'elapsed_seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    main()
