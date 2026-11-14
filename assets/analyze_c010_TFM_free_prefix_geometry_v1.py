"""Symbolic free-row-only continuation of the fixed two-frame example.

No rho selection/grid, model, data payload, numerical ODE, AD or training.
Rational functions in rho are compared by polynomial identities. All paths
below are restricted to the fixed common rotation axis; no global SO(3)
existence/nonexistence or actual animation quality claim is made.
"""
import hashlib
import json
from fractions import Fraction as F
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'logs/c010_TFM_prefix_geometry_CPU_20261027'
OUT = ROOT / 'logs/c010_TFM_free_prefix_geometry_CPU_20261027'


def poly(values):
    values = [F(v) for v in values]
    while len(values) > 1 and values[-1] == 0:
        values.pop()
    return tuple(values)


def plus(a, b):
    return poly([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)
                 for i in range(max(len(a), len(b)))])


def times(a, b):
    c = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i+j] += x*y
    return poly(c)


class R:
    def __init__(self, numerator=0, denominator=1):
        self.n = poly(numerator if isinstance(numerator, (tuple, list)) else [numerator])
        self.d = poly(denominator if isinstance(denominator, (tuple, list)) else [denominator])
        assert self.d != (F(0),)

    def __add__(self, other):
        other = coerce(other)
        return R(plus(times(self.n, other.d), times(other.n, self.d)), times(self.d, other.d))

    __radd__ = __add__

    def __neg__(self):
        return R(tuple(-v for v in self.n), self.d)

    def __sub__(self, other):
        return self + -coerce(other)

    def __rsub__(self, other):
        return coerce(other) + -self

    def __mul__(self, other):
        other = coerce(other)
        return R(times(self.n, other.n), times(self.d, other.d))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = coerce(other)
        return R(times(self.n, other.d), times(self.d, other.n))


def coerce(x):
    return x if isinstance(x, R) else R(x)


def shift_one(a):
    # Coefficients after rho=1+s; nonnegative coefficients certify positivity
    # for s>0. This is an algebraic certificate, not a sampled rho range.
    return poly([sum(a[j]*comb(j, i) for j in range(i, len(a))) for i in range(len(a))])


def binding(path):
    path = Path(path).resolve(); data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    if OUT.exists():
        raise RuntimeError('Exclusive mathematical result directory already exists')
    old = json.loads((OLD/'plan_v1.json').read_text(encoding='utf8'))
    assert old['data_angles'] == ['0', '1/5'] and old['noise_angles'] == ['2/5', '-3/10']
    assert old['known_frame'] == 0
    inputs = [binding(__file__), binding(OLD/'plan_v1.json'), binding(OLD/'result_v1.json'),
              binding(ROOT/'models/flow_matching.py')]
    OUT.mkdir()
    plan = dict(status='FREE_ROW_ONLY_FIXED_SAME_AXIS_SYMBOLIC_CONTINUATION',
                input_bindings=inputs, removed_constraint='known frame potential row only',
                retained='original known-frame bridge, original endpoints, original unsquared angle metric',
                p='2*t/5', target_data='1/5', target_noise='-3/10',
                equation='abs(q-2*t/5)+rho*abs(q-1/5)=1/5+(rho+1)*t/2',
                rho='all positive real, analytic regimes; no selected value or scan',
                t='entire [0,1], analytic piecewise solution; no time grid or ODE integration',
                scope='one-axis physical rotations, angle span below pi',
                no_new_models_or_data=True, no_new_quality_scores=True, queued_actions=[])
    (OUT/'plan_v1.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    rho = R([0, 1]); fifth = F(1, 5); p_slope = F(2, 5)
    g0 = R(fifth); g1 = (rho+1)/2
    tc = 2*(rho-1)/(9*rho+5)
    a0 = R(fifth); a1 = -(5*rho+9)/(10*(rho-1))
    b0 = (rho-1)/(5*(rho+1)); b1 = -(5*rho+1)/(10*(rho+1))
    c0 = R(fifth); c1 = (5*rho+9)/(10*(rho+1))
    jump = (9*rho+5)/(5*(rho*rho-1))
    max_delta = R(14)/(5*(9*rho+5))
    identities = []

    def equal(name, a, b):
        diff = coerce(a)-coerce(b)
        assert diff.n == (F(0),), name
        identities.append(dict(name=name, exact_zero=True))

    equal('start endpoint q_A(0)', a0, fifth)
    equal('terminal endpoint q_B(1)', b0+b1, F(-3, 10))
    equal('A potential constant', (1-rho)*a0+rho*fifth, g0)
    equal('A potential t coefficient', (1-rho)*a1-p_slope, g1)
    equal('B potential constant', -(rho+1)*b0+rho*fifth, g0)
    equal('B potential t coefficient', p_slope-(rho+1)*b1, g1)
    equal('right root potential constant', (rho+1)*c0-rho*fifth, g0)
    equal('right root potential t coefficient', (rho+1)*c1-p_slope, g1)
    equal('A meets known path at tc', a0+a1*tc, p_slope*tc)
    equal('B meets known path at tc', b0+b1*tc, p_slope*tc)
    equal('derivative jump', b1-a1, jump)
    equal('left root start gap to data', fifth-b0, R(2)/(5*(rho+1)))
    equal('two exterior roots separation constant', c0-b0, R(2)/(5*(rho+1)))
    equal('two exterior roots separation t coefficient', c1-b1, 1)
    equal('A velocity correction to old bridge', a1+F(1,2), -R(7)/(5*(rho-1)))
    equal('B velocity correction to old bridge', b1+F(1,2), R(2)/(5*(rho+1)))
    equal('B position correction constant', b0-fifth, -R(2)/(5*(rho+1)))
    equal('maximum A position deviation', -(a1+F(1,2))*tc, max_delta)
    equal('maximum B position deviation', R(2)*(1-tc)/(5*(rho+1)), max_delta)
    equal('old middle-time radius', fifth-(b0+b1*F(1,2)), (5*rho+9)/(20*(rho+1)))
    positives = []

    def positive(name, value, shift):
        value = coerce(value)
        n, d = (shift_one(value.n), shift_one(value.d)) if shift else (value.n, value.d)
        assert all(x >= 0 for x in n+d) and any(x > 0 for x in n) and any(x > 0 for x in d), name
        positives.append(dict(name=name, domain='rho>1' if shift else 'rho>0',
                              numerator_coefficients=[str(x) for x in n],
                              denominator_coefficients=[str(x) for x in d],
                              variable='rho-1' if shift else 'rho'))

    positive('switch time positive', tc, True)
    positive('switch before midpoint', F(1,2)-tc, True)
    positive('A strictly decreasing', -a1, True)
    positive('B strictly decreasing', -b1, True)
    positive('strict velocity jump for every finite rho>1', jump, True)
    positive('nonzero target distance at switch', fifth-p_slope*tc, True)
    positive('finite path deviation for rho>1', max_delta, True)
    positive('distinct exterior root limits', R(2)/(5*(rho+1)), False)
    positive('right root moves above data', c1, False)
    # rho<=1: for t>0 the target g>1/5 while the potential between the two
    # centers is <= max(1,rho)*abs(p-data) <= 1/5. Thus ONLY exterior roots
    # B and C remain. Their separation is t+2/[5(rho+1)]>0; the B root tends
    # to b0!=data at t->0, so a continuous same-axis path starting at data
    # must stay on C, which cannot end at the prescribed negative noise.
    result = dict(
        status='FREE_ONLY_SAME_AXIS_CONNECTION_EXISTS_FOR_RHO_GT1_BUT_NOT_C1',
        domain='Fixed two-frame same-axis branch only; does not rule out steering outside this axis',
        rho_gt1=dict(q_A='1/5-(5*rho+9)*t/(10*(rho-1))',
                     q_B='(rho-1)/(5*(rho+1))-(5*rho+1)*t/(10*(rho+1))',
                     switch='2*(rho-1)/(9*rho+5)',
                     derivative_jump='(9*rho+5)/(5*(rho*rho-1)) > 0',
                     maximum_deviation_from_original_bridge='14/(5*(9*rho+5))',
                     continuous=True, monotone=True, correct_endpoints=True, C1=False,
                     angle_domain='q in [-3/10,1/5], p in [0,2/5]; all angle differences <=7/10<pi'),
        rho_0_to1=dict(continuous_same_axis_connection=False,
                       right_root='1/5+(5*rho+9)*t/(10*(rho+1))',
                       left_root='same q_B expression',
                       root_separation='t+2/(5*(rho+1)) > 0',
                       reason='For t>0 no roots between centers; the noise branch has a different t->0 limit from the data endpoint.'),
        limiting_tradeoffs=dict(rho_down_to1='q_A slope diverges; switch time tends to zero; no uniform velocity bound',
                                rho_to_infinity='uniform deviation and velocity jump tend to zero; path returns to original linear bridge'),
        exact_identities=identities, positivity_certificates=positives,
        flow_time_jump_NOT_animation_frame_jitter=True,
        not_global_SO3_nonexistence=True, no_new_metric_or_epsilon=True,
        new_models=0, new_fields=0, new_AD=0, new_updates=0,
        label_payloads=0, actual_motion_samples=0, quality='NOT_EVALUATED',
        input_bindings_unchanged=all(binding(b['path'])==b for b in inputs), queued_actions=[])
    assert result['input_bindings_unchanged']
    (OUT/'result_v1.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(dict(status=result['status'], exact_identities=len(identities),
                         positivity_certificates=len(positives), rho_search=False,
                         models=0, updates=0, quality='NOT_EVALUATED'), ensure_ascii=False))


if __name__ == '__main__':
    main()
