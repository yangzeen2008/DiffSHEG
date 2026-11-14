"""Fixed scalar Gaussian reference; no tensors, data payloads, or ODE sampling."""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_expression_circulation_reference_CPU_20261108_v1'


def trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def add(p, q):
    return trim([(p[i] if i < len(p) else F(0)) +
                 (q[i] if i < len(q) else F(0)) for i in range(max(len(p), len(q)))])


def scale(p, a):
    return trim([a * x for x in p])


def mul(p, q):
    out = [F(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] += a * b
    return trim(out)


def derivative(p):
    return [i * p[i] for i in range(1, len(p))] or [F(0)]


def at(p, t):
    return sum((v * t ** i for i, v in enumerate(p)), F(0))


def covariance_residual(B, C, Cp):
    return [[sum((B[i][k] * C[k][j] + C[i][k] * B[j][k]
                  for k in range(3)), F(0)) - Cp[i][j]
             for j in range(3)] for i in range(3)]


def text_numbers(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, list):
        return [text_numbers(x) for x in value]
    if isinstance(value, dict):
        return {k: text_numbers(x) for k, x in value.items()}
    return value


def main():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=False)
    try:
        # Scope is frozen by this source before its one execution: rho=1/2,
        # omega=1/4, the whole original marginal path, and one midpoint control.
        reference = ROOT / 'paper-workbench/records/2026-11-08-c010-learned-readout-geometry-result.md'
        prior = ROOT / 'logs/c010_learned_readout_geometry_CPU_20261108_v1/final_state.json'
        prior_state = json.loads(prior.read_text())
        measurement = ROOT / 'logs/c010_learned_readout_geometry_CPU_20261108_v1/measurements.json'
        binding = next(x for x in prior_state['bindings'] if x['path'].replace('\\', '/').endswith('/measurements.json'))
        assert hashlib.sha256(measurement.read_bytes()).hexdigest() == binding['sha256']
        assert prior_state['status'] == 'COMPLETE_E9_READOUT_GEOMETRY_NOT_QUALITY'
        assert all(x['verdict'] == 'NUMERICALLY_RESOLVED_NECESSARY_GEOMETRY_VIOLATION'
                   for x in json.loads(measurement.read_text())['fields'])

        rho, omega = F(1, 2), F(1, 4)
        s = [F(1), F(-2), F(2)]
        r = [rho, -2 * rho, rho]
        sp, rp = derivative(s), derivative(r)
        s2, r2 = mul(s, s), mul(r, r)
        d = add(s2, scale(r2, -1))
        # q=h'/2h=Q/(2*s*d), h=(s*s-r*r)/s.
        Q = add(mul(sp, add(s2, r2)), scale(mul(mul(s, r), rp), -2))
        # beta1=P/(2*s*s*d); beta2=-omega*r/s.
        P = add(add(scale(mul(mul(s, d), rp), 2), scale(mul(Q, r), -1)),
                scale(mul(mul(sp, d), r), -1))
        # Independently differentiate h=d/s, then cross-multiply q definitions.
        q_from_h_numerator = add(mul(derivative(d), s), scale(mul(d, sp), -1))
        assert trim(add(Q, scale(q_from_h_numerator, -1))) == [0]
        # Full nontrivial blocks of B*C+C*B^T=C', cleared positive denominators.
        cross = add(add(mul(mul(sp, d), r), mul(Q, r)), P)
        cross = add(cross, scale(mul(mul(s, d), rp), -2))
        variance = add(add(mul(Q, s2), mul(r, P)), scale(mul(mul(sp, s2), d), -1))
        assert cross == [0] and variance == [0]
        # The E2/G block cancels omega*r + s*(-omega*r/s) identically.
        e2g = add(scale(mul(s, r), omega), scale(mul(s, r), -omega))
        assert e2g == [0]
        # Algebraic lower-bound identities, all t in [0,1].
        # s-r = (3/2)*(t-1/3)^2+1/3; s<=1, so det M>= (1-t)^2+t^2/16>=1/17.
        support_bound = add(scale(mul([F(-1, 3), F(1)], [F(-1, 3), F(1)]), F(3, 2)), [F(1, 3)])
        assert add(add(s, scale(r, -1)), scale(support_bound, -1)) == [0]
        inverse_bound = add(scale(mul([F(-16, 17), F(1)], [F(-16, 17), F(1)]), F(17, 16)), [F(1, 17)])
        simple_det_bound = add(mul([F(1), F(-1)], [F(1), F(-1)]), [F(0), F(0), omega ** 2])
        assert add(simple_det_bound, scale(inverse_bound, -1)) == [0]

        t = F(1, 2)
        sv, rv, sd, rd, dv = at(s, t), at(r, t), at(sp, t), at(rp, t), at(d, t)
        alpha, q = sd / (2 * sv), at(Q, t) / (2 * sv * dv)
        beta1, beta2 = at(P, t) / (2 * sv ** 2 * dv), -omega * rv / sv
        B = [[alpha, -omega, F(0)], [omega, alpha, F(0)], [beta1, beta2, q]]
        C = [[sv, F(0), rv], [F(0), sv, F(0)], [rv, F(0), sv]]
        Cp = [[sd, F(0), rd], [F(0), sd, F(0)], [rd, F(0), sd]]
        good = covariance_residual(B, C, Cp)
        assert good == [[0] * 3 for _ in range(3)]
        omitted = [row[:] for row in B]
        omitted[2][1] = F(0)
        omitted_residual = covariance_residual(omitted, C, Cp)
        assert omitted_residual[1][2] == F(1, 32)
        removed = [row[:] for row in B]
        removed[0][1] = removed[1][0] = F(0)
        removed_residual = covariance_residual(removed, C, Cp)
        assert removed_residual[1][2] == F(-1, 32)
        M = [[1 - t * alpha, t * omega], [-t * omega, 1 - t * alpha]]
        determinant = M[0][0] * M[1][1] - M[0][1] * M[1][0]
        assert determinant == F(65, 64) and M[0][1] - M[1][0] == F(1, 4)
        endpoints = []
        for te in (F(0), F(1)):
            se, re = at(s, te), at(r, te)
            endpoints.append(dict(t=te,expression_variance=se,EG1_covariance=re,
                                  conditional_G_variance=se-re**2/se))
        elapsed = time.perf_counter() - started
        assert elapsed < 5
        bindings = []
        for path in (reference, prior, measurement, Path(__file__).resolve()):
            raw = path.read_bytes()
            bindings.append(dict(path=str(path.relative_to(ROOT)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        result = text_numbers(dict(status='COMPLETE_EXACT_GAUSSIAN_COUNTEREXAMPLE_NOT_PROJECT_QUALITY',
            rho=rho,omega=omega,time_orientation='0 clean, 1 independent source',coordinate_order=['E1','E2','G'],
            cleared_all_time_polynomial_residuals=dict(q_from_independent_h_derivative=0,EG1=cross,GG=variance,EG2=e2g),
            midpoint=dict(t=t,B=B,C=C,Cprime=Cp,full_residual=good,clean_readout=M,
                readout_antisymmetry=F(1,4),readout_determinant=determinant,
                omit_compensation_residual=omitted_residual,remove_circulation_keep_G_field_residual=removed_residual,
                E_only_FM_risk_increase_over_marginal_Bayes=2*sv*omega**2),
            all_time_bounds=dict(minimum_covariance_eigenvalue=F(1,3),minimum_readout_determinant=F(1,17),
                                 inverse_operator_norm_upper_bound='sqrt(17)'),
            endpoints=endpoints,elapsed_seconds=elapsed,input_bindings=bindings,
            project_model_calls=0,project_array_reads=0,random_samples=0,VJP=0,updates=0,quality_measurements=0,
            proof_scope='Full Gaussian density path via explicit smooth linear F_t; not original endpoint coupling, numerical sampler or real conditional law',
            original_formal_neural_RNG_flags='UNKNOWN_PRESERVED'))
        raw = json.dumps(result,indent=2,allow_nan=False)
        assert len(raw.encode()) < 65536
        with (OUT/'result.json').open('x',encoding='utf-8') as f:
            f.write(raw)
        print(json.dumps(dict(status=result['status'],elapsed_seconds=elapsed,model_calls=0)),flush=True)
    except BaseException as error:
        with (OUT/'STOP.json').open('x',encoding='utf-8') as f:
            json.dump(dict(status='STOP_NO_AUTOMATIC_RETRY',error=repr(error),elapsed_seconds=time.perf_counter()-started),f,indent=2)
        raise


if __name__ == '__main__':
    main()
