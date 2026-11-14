"""Exact rational Gaussian bridge analysis, not a model or data experiment."""
from fractions import Fraction as F
import datetime
import hashlib
import json
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_triangular_gaussian_screen_CPU_20261108_v1'
QUESTION = ROOT / 'logs/c010_existing_field_alignment_JSON_20261108_v1/next_triangular_compatibility_question.json'


def add(a, b):
    return [[a[i][j] + b[i][j] for j in range(2)] for i in range(2)]


def sub(a, b):
    return [[a[i][j] - b[i][j] for j in range(2)] for i in range(2)]


def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


def trans(a):
    return [[a[j][i] for j in range(2)] for i in range(2)]


def inverse(a):
    d = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    assert d > 0
    return [[a[1][1] / d, -a[0][1] / d], [-a[1][0] / d, a[0][0] / d]]


def zero(a):
    return all(x == 0 for row in a for x in row)


def covariance_residual(v, c, derivative):
    return sub(add(mul(v, c), mul(c, trans(v))), derivative)


def excess_risk(v, bayes, c):
    d = sub(v, bayes)
    q = mul(mul(d, c), trans(d))
    return q[0][0] + q[1][1]


def encode(value):
    if isinstance(value, F):
        return {'exact': str(value), 'float': float(value)}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def main():
    started = time.perf_counter()
    question_bytes = QUESTION.read_bytes()
    previous = json.loads((QUESTION.parent/'final_state.json').read_text(encoding='utf-8'))
    expected = next(b for b in previous['files'] if b['path'].replace('\\', '/').endswith('/next_triangular_compatibility_question.json'))
    assert len(question_bytes) == expected['bytes']
    assert hashlib.sha256(question_bytes).hexdigest() == expected['sha256']
    question = json.loads(question_bytes)
    assert question['frozen_toy']['conditional_clean_covariance'] == [[1, .5], [.5, 1]]
    assert question['frozen_toy']['fixed_interior_times'] == [.25, .5, .75]
    rows = []
    for rho in (F(1, 2), F(0)):
        for t in (F(1, 4), F(1, 2), F(3, 4)):
            s = (1 - t) ** 2 + t ** 2
            c = rho * (1 - t) ** 2
            sp, cp = 4 * t - 2, -2 * rho * (1 - t)
            covariance = [[s, c], [c, s]]
            derivative = [[sp, cp], [cp, sp]]
            cross_ux = [[2 * t - 1, -rho * (1 - t)], [-rho * (1 - t), 2 * t - 1]]
            bayes = mul(cross_ux, inverse(covariance))
            marginal_e = (2 * t - 1) / s
            projected = [[marginal_e, F(0)], bayes[1][:]]
            # Lower Cholesky transport, written without square-root arithmetic.
            m = c / s
            mp = cp / s - c * sp / s ** 2
            conditional_variance = s - c * c / s
            vp = sp - 2 * c * cp / s + c * c * sp / s ** 2
            transport_g = vp / (2 * conditional_variance)
            transport_ge = mp + m * marginal_e - transport_g * m
            triangular_transport = [[marginal_e, F(0)], [transport_ge, transport_g]]
            bayes_residual = covariance_residual(bayes, covariance, derivative)
            projected_residual = covariance_residual(projected, covariance, derivative)
            transport_residual = covariance_residual(triangular_transport, covariance, derivative)
            delta = rho * t * (1 - t) / s
            assert zero(bayes_residual) and zero(transport_residual)
            assert projected_residual == [[0, delta], [delta, 0]]
            assert bayes[0][1] == -rho * t * (1 - t) / (s * s - c * c)
            assert projected[0][0] == bayes[0][0] + bayes[0][1] * c / s
            assert excess_risk(projected, bayes, covariance) == bayes[0][1] ** 2 * conditional_variance
            assert excess_risk(triangular_transport, projected, covariance) >= 0
            # The correct transport and Bayes field differ by a density-preserving gauge.
            diff = sub(triangular_transport, bayes)
            assert zero(add(mul(diff, covariance), mul(covariance, trans(diff))))
            clean_expression_feature_coefficient = 1 - t * marginal_e
            assert clean_expression_feature_coefficient == (1 - t) / s > 0
            if rho == 0:
                assert bayes == projected == triangular_transport
            else:
                assert delta > 0 and not zero(projected_residual)
                assert excess_risk(triangular_transport, bayes, covariance) > excess_risk(projected, bayes, covariance) > 0
            rows.append(dict(rho=rho, t=t, coordinate_order=['expression', 'gesture'],
                covariance=covariance, covariance_derivative=derivative,
                bayes_velocity_matrix=bayes, triangular_risk_minimizer=projected,
                compatible_triangular_transport=triangular_transport,
                bayes_continuity_residual=bayes_residual,
                risk_minimizer_continuity_residual=projected_residual,
                compatible_triangular_continuity_residual=transport_residual,
                risk_minimizer_excess_FM_coordinate_sum=excess_risk(projected, bayes, covariance),
                compatible_triangular_excess_FM_coordinate_sum=excess_risk(triangular_transport, bayes, covariance),
                clean_expression_feature_coefficient=clean_expression_feature_coefficient))
    middle = next(r for r in rows if r['rho'] == F(1, 2) and r['t'] == F(1, 2))
    assert middle['bayes_velocity_matrix'] == [[F(2, 15), F(-8, 15)], [F(-8, 15), F(2, 15)]]
    assert middle['triangular_risk_minimizer'] == [[0, 0], [F(-8, 15), F(2, 15)]]
    assert middle['compatible_triangular_transport'] == [[0, 0], [F(-16, 15), F(4, 15)]]
    source = ROOT / 'models/transformer.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == '71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df'
    result = dict(status='COMPLETE_EXACT_TRIANGULAR_GAUSSIAN_INCOMPATIBILITY_NOT_PROJECT_CAUSE',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cases=rows, exact_correlated_continuity_defects=[F(3, 20), F(1, 4), F(3, 20)],
        correlated_projected_field_compatible=False, independent_control_compatible=True,
        exact_compatible_triangular_field_exists=True,
        endpoint_sign_argument={
            'definitions': 'For projected B, h=actual EG covariance-c(t), k=actual G variance-s(t). E variance equals s(t).',
            'equations': "h'=(B_EE+B_GG)h+delta; k'=2*B_GG*k+2*B_GE*h; h(1)=k(1)=0.",
            'signs': 'rho=1/2: delta>0 and B_GE<0 for 0<t<1. Terminal-value integrating factors give h(t)<0 and then k(t)<0 for 0<=t<1.',
            'consequence': 'In this toy the projected field from the identity source ends with covariance(E,G)<1/2 and Var(G)<1, while Var(E)=1.',
            'limit': 'A written continuous sign proof, not a numerical endpoint simulation or project amplitude/jerk measurement.'},
        source_binding=dict(path=str(source.relative_to(ROOT)),sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        question_sha256=hashlib.sha256(QUESTION.read_bytes()).hexdigest(),
        model_calls=0,array_reads=0,random_draws=0,updates=0,quality_measurements_added=0,remote_roles=0,
        limits=['FM-only population regression under an idealized function class; actual full-nine optimizer not solved.',
            'The real generated expression feature may lose information; the toy coefficient is invertible at the tested interior times.',
            'Nonzero curl is not a failure criterion; the exhibited nonsymmetric triangular field satisfies covariance continuity.',
            'No project-specific conditional covariance, dominant cause, naturalness or coordination certificate.'],
        primary_reference={'url':'https://arxiv.org/html/2302.00482v4','sections':['3.1 Theorems 3.1-3.2','3.2.2'],
            'use':'Primary CFM regression/transport definitions, not a source claim about this project or the toy result.'},
        elapsed_seconds=time.perf_counter()-started)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(encode(result),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'defects':['3/20','1/4','3/20'],
        'correlated_compatible':False,'independent_compatible':True,'compatible_triangular_field_exists':True,
        'middle':encode(middle),'elapsed_seconds':result['elapsed_seconds']},ensure_ascii=False))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    try:
        main()
    except BaseException as exc:
        with (OUT/'STOP.json').open('x',encoding='utf-8') as f:
            json.dump(dict(error=repr(exc),traceback=traceback.format_exc(),model_calls=0,updates=0),f,indent=2)
        raise
