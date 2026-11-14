"""Scalar identities for endpoint-preserving bridges; no neural or array work."""
import ast
import datetime
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_interpolant_equivalence_CPU_20261108_v1'
K = math.pi / 2


def bridge(t):
    a, b = math.cos(K * t), math.sin(K * t)
    ap, bp = -K * b, K * a
    s, sp = a + b, ap + bp
    determinant = a * bp - ap * b
    tau = b / s
    tau_prime = determinant / s ** 2
    return a, b, ap, bp, s, sp, determinant, tau, tau_prime


def simpson(f, n=1024):
    assert n % 2 == 0
    return (f(0) + f(1) + sum((4 if i % 2 else 2) * f(i / n)
                               for i in range(1, n))) / (3 * n)


def main():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=False)
    maxima = {key: 0.0 for key in ('state', 'target_velocity', 'oracle_clean',
                                   'arbitrary_field_clean', 'error_map', 'density_main')}
    rows = []
    for t in (0, .125, .25, .5, .75, .875, 1):
        a, b, ap, bp, s, sp, d, tau, tp = bridge(t)
        assert abs(d - K) < 1e-14 and tp > 0
        for y, z in ((0, 1), (.4, -.7), (1, 1)):
            x = a * y + b * z
            linear_x = (1 - tau) * y + tau * z
            target = ap * y + bp * z
            target_linear = z - y
            # An arbitrary pointwise field, with no claim about the real model.
            field_linear = linear_x ** 2 + tau - .3
            field = sp / s * x + s * tp * field_linear
            reconstructed = (bp * x - b * field) / d
            reconstructed_linear = linear_x - tau * field_linear
            oracle_clean = (bp * x - b * target) / d
            checks = {
                'state': abs(x - s * linear_x),
                'target_velocity': abs(target - (sp / s * x + s * tp * target_linear)),
                'oracle_clean': abs(oracle_clean - y),
                'arbitrary_field_clean': abs(reconstructed - reconstructed_linear),
                'error_map': abs((field - target) - (d / s) * (field_linear - target_linear)),
                'density_main': abs((d / s) ** 2 / tp - d),
            }
            for key, value in checks.items():
                maxima[key] = max(maxima[key], value)
                assert value < 2e-14, (key, t, y, z, value)
        rows.append(dict(t=t, a=a, b=b, s=s, determinant=d, tau=tau, tau_prime=tp,
                         raw_clean_error_coefficient=b / d,
                         main_density_in_tau=d, auxiliary_density_in_tau=1 / tp,
                         auxiliary_relative_to_main=(1 / tp) / d,
                         objective_preserving_main_weight=1 / d,
                         objective_preserving_auxiliary_weight=tp))
    def main_integrand(t):
        a, b, ap, bp, s, sp, d, tau, tp = bridge(t)
        return (d / s) ** 2 * (1 + tau) ** 2
    def auxiliary_integrand(t):
        return bridge(t)[7] ** 2
    def auxiliary_in_tau(tau):
        return tau ** 2 / (K * ((1 - tau) ** 2 + tau ** 2))
    integrals = dict(
        linear_main=7 / 3, trig_main_numeric=simpson(main_integrand),
        trig_main_analytic=K * 7 / 3,
        linear_auxiliary_example=1 / 3,
        trig_auxiliary_numeric=simpson(auxiliary_integrand),
        transformed_auxiliary_numeric=simpson(auxiliary_in_tau),
        trig_auxiliary_analytic=1 / math.pi,
    )
    assert abs(integrals['trig_main_numeric'] - integrals['trig_main_analytic']) < 1e-10
    assert abs(integrals['trig_auxiliary_numeric'] - 1 / math.pi) < 1e-10
    assert abs(integrals['transformed_auxiliary_numeric'] - 1 / math.pi) < 1e-10
    a, b, ap, bp, *_ = bridge(.5)
    naive = b - .5 * bp  # Oracle target Y=0, Z=1, using the WRONG x-t*v formula.
    assert abs(naive) > .15
    tree = ast.parse((ROOT / 'assets/c010_antithetic_observer_v1.py').read_text(encoding='utf-8'))
    terms = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == 'TERMS' for target in node.targets))
    assert len(terms) == 9 and terms[0] == 'loss_model_pred'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result = {
        'status': 'COMPLETE_INTERPOLANT_IDENTITIES_NOT_MODEL_OR_QUALITY_EVIDENCE',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scalar_identity_cells': 21, 'maximum_absolute_identity_errors': maxima,
        'quadrature': {'method': 'Simpson, 1024 fixed scalar intervals; not project time probes', **integrals},
        'coefficient_table': rows,
        'wrong_original_clean_formula_oracle_counterexample': {
            't': .5, 'Y': 0, 'Z': 1, 'correct_clean': 0,
            'incorrect_x_minus_t_times_target': naive,
            'scope': 'Constructed scalar endpoint pair, not an observed model error.'},
        'conditional_covariance': {
            'formula': 'Cov(X_t|C)=a(t)^2 Sigma_Y_given_C + b(t)^2 I for independent Z and Y|C.',
            'midpoint_scalar_examples': [dict(conditional_Y_variance=v,
                 linear_variance=(v + 1) / 4, trig_variance=(v + 1) / 2)
                 for v in (.25, 1, 4)],
            'limit': 'Global feature normalization does not certify conditional identity covariance.'},
        'nine_term_mapping': {term: ('D(t) in d_tau' if term == 'loss_model_pred'
                                   else 's(t)^2/D(t) in d_tau, if only clean reconstruction and fixed conditions enter')
                              for term in terms},
        'theory_assumptions': ['a+b>0, D=a*b_prime-a_prime*b>0',
            'fixed exogenous C, original independent endpoint law',
            'pointwise field correspondence, not batch-dependent train-mode equivalence',
            'same clean reconstruction and time-independent auxiliary functionals/masks',
            'continuous expectation and exact ODE, not finite optimizer or RK4 identity'],
        'current_implementation_limits': ['Original clean formula occurs in FlowMatching.training_losses and UniDiffuser expression-to-gesture conditioning.',
            'Known-prefix masks/clamps require their actual coordinate-specific map; do not divide fixed known context by s.',
            'Training BatchNorm, dropout, minibatch sampling, clip and Adam do not inherit an equality certificate.',
            'No wrapper, training objective or inference default was changed.'],
        'payload_reads': 0, 'array_reads': 0, 'model_calls': 0, 'updates': 0,
        'quality_measurements_added': 0, 'remote_roles': 0,
        'sources': {str(p.relative_to(ROOT)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in [
            Path(__file__), ROOT/'models/flow_matching.py', ROOT/'models/transformer.py',
            ROOT/'trainers/ddpm_beat_trainer.py', ROOT/'assets/c010_antithetic_observer_v1.py']},
        'literature': [{'url': 'https://arxiv.org/html/2209.15571v3',
            'title': 'Building Normalizing Flows with Stochastic Interpolants',
            'authors': 'Michael S. Albergo and Eric Vanden-Eijnden',
            'venue': 'ICLR 2023', 'version': '2023-03-09 v3', 'sections': ['1 equations 4-6', '2']},
            {'url': 'https://arxiv.org/html/2302.00482v4', 'sections': ['3.2.2']}],
        'result_scope': 'New scalar derivation/checks only; no measured motion benefit or dominant-cause identification.',
        'admission': 'No new neural experiment admitted; no old budget reused.'
    }
    result['elapsed_seconds'] = time.perf_counter() - started
    with (OUT / 'result.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'max_error': max(maxima.values()),
                      'naive_oracle_bias': naive, 'elapsed_seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    main()
