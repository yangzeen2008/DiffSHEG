"""Two primary-method admission notes and an exact piecewise-path boundary check."""
from fractions import Fraction as F
import datetime
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_triangular_target_screen_CPU_20261108_v1'
PREVIOUS = ROOT / 'logs/c010_triangular_gaussian_screen_CPU_20261108_v1'


def add(a, b):
    return [[a[i][j] + b[i][j] for j in range(2)] for i in range(2)]


def mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]


def transpose(a):
    return [[a[j][i] for j in range(2)] for i in range(2)]


def inverse(a):
    d = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    assert d > 0
    return [[a[1][1] / d, -a[0][1] / d], [-a[1][0] / d, a[0][0] / d]]


def encode(v):
    if isinstance(v, F):
        return dict(exact=str(v), approximate=float(v))
    if isinstance(v, dict):
        return {k: encode(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [encode(x) for x in v]
    return v


def main():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=False)
    question_path = PREVIOUS / 'next_compatible_target_screen.json'
    raw = question_path.read_bytes()
    terminal = json.loads((PREVIOUS / 'final_state.json').read_text(encoding='utf-8'))
    b = next(b for b in terminal['files'] if b['path'].replace('\\', '/').endswith('/next_compatible_target_screen.json'))
    assert len(raw) == b['bytes'] and hashlib.sha256(raw).hexdigest() == b['sha256']
    rho = F(1, 2)
    rows = []
    # New piecewise bridge, not a rerun of the prior synchronous A/B/T comparison.
    for phase in ('expression_first', 'gesture_given_fixed_expression'):
        for r in (F(1, 4), F(1, 2), F(3, 4)):
            s, z = (1-r)**2+r*r, F(0)
            beta = 2*r-1
            if phase == 'expression_first':
                t = (r+1)/2
                covariance = [[s,z],[z,F(1)]]
                cross_ux = [[2*beta,z],[z,z]]
                derivative = [[4*beta,z],[z,z]]
            else:
                t = r/2
                covariance = [[F(1),(1-r)*rho],[(1-r)*rho,s]]
                cross_ux = [[z,z],[-2*rho,2*beta]]
                derivative = [[z,-2*rho],[-2*rho,4*beta]]
            velocity = mul(cross_ux,inverse(covariance))
            assert velocity[0][1] == 0
            actual = add(mul(velocity,covariance),mul(covariance,transpose(velocity)))
            assert actual == derivative
            rows.append(dict(phase=phase,global_t=t,local_noise_time=r,
                covariance=covariance,velocity=velocity,
                required_covariance_derivative=derivative,actual_covariance_derivative=actual))
    # Both phases meet at independent clean E and noise G; final target remains correlated.
    source = [[F(1),F(0)],[F(0),F(1)]]
    interface = source
    target = [[F(1),rho],[rho,F(1)]]
    assert target != interface
    methods = [
        dict(method='COT-FM',authors='Kerrigan, Migliorini, Smyth',venue='NeurIPS 2024',
            version='arXiv 2404.04240v2, 2024-05-31',
            url='https://arxiv.org/html/2404.04240v2',sections=['3.1','5 Lemma 1','6'],
            conditioning_role='Fixed Y block, velocity (0,v_U), matching source and target Y marginals.',
            map_C_only='Taking Y=external C leaves U=(E,G) unrestricted internally; no E-to-G-only guarantee.',
            map_C_and_E='Taking Y=(C,E) requires E already sampled or observed with the target marginal.',
            result='Not a direct correction target for simultaneously evolving E/G under the current Gaussian joint source.'),
        dict(method='Dynamic block-triangular posterior FM',authors='Zhai, Jeong, Rockova',venue='AISTATS 2026',
            version='arXiv 2510.09534v3, 2026-04-01; v2 initially inspected but not used as current algorithm authority.',
            url='https://arxiv.org/html/2510.09534v3',publication='https://proceedings.mlr.press/v300/zhai26a.html',
            sections=['2.1 equations 2-5','2.2 equation 7 and Algorithm 1','3.1 Theorem 1'],
            algorithm='Independent source/target joint interpolation, endpoint-difference regression and a block-triangular field.',
            result='No explicit correction to resolve the prior restricted-regression example; small true-FM-error premise needs separate evidence.',
            limitation='No claim that the unbounded Gaussian example refutes all compact-domain consistency theorems or reported experiments.')]
    result = dict(status='COMPLETE_TWO_PRIMARY_TRIANGULAR_TARGET_SCREEN_NO_DIRECT_ADMISSION',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),methods=methods,
        exact_new_piecewise_checks=rows,source_covariance=source,interface_covariance=interface,target_covariance=target,
        piecewise_population_construction='First sample E from p(E|C), then sample G from p(G|E,C); conditional FM can use paired training endpoints and independent source noise.',
        current_contract_changes=['Whole-trajectory phases, not the current per-RK-stage E-first evaluation.',
            'r_E=2t-1 for t in [1/2,1]; r_G=2t for t in [0,1/2]; active global target is twice the local endpoint difference.',
            'Active clean inverse is X-(r/2)*v_global; inactive first-phase G has a=0,b=1,D=0, so the original clean inverse cannot reconstruct its endpoint.',
            'Gesture derivative/tail and joint x0 auxiliaries cannot remain the same first-phase objectives without new prediction or phase masks.',
            'Interface-aware solver and prefix semantics are not implemented or certified.'],
        nfe_accounting={'original_full_joint_RK4_50_roots_per_window':200,
            'two_full_joint_phases_each_RK4_50_roots_per_window':400,
            'same_50_total_steps_split': '200 roots but only 25 RK4 steps per conditional phase; different numerical problem.',
            'timing':'No neural timing or resource certification inferred from scalar runtime.'},
        general_compensation_requirement={
            'conditional_continuity':'For q=m(E)*r(G|E), require dt r+f(E) dot grad_E r+div_G(r h)=0.',
            'difference_from_joint_bayes':'div_G[q(h-v_G*)]=-div_E[q(f-v_E*)].',
            'availability':'The expression requires unknown density/flux; it alone is not a sample-level label or an impossibility theorem.'},
        model_calls=0,array_reads=0,random_draws=0,updates=0,quality_measurements_added=0,remote_roles=0,
        question_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        admission='No training/architecture/clock change authorized by this mathematical screen; no old budget reused.',
        next_question='Can weak continuity moment conditions admit the compatible triangular field without pointwise Bayes-field regression or a density oracle?',
        elapsed_seconds=time.perf_counter()-started)
    with (OUT/'result.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(encode(result),f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],primary_methods=2,new_exact_piecewise_cells=len(rows),
        elapsed_seconds=result['elapsed_seconds'],new_model_calls=0)))


if __name__ == '__main__':
    main()
