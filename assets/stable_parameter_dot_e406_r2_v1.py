"""Exact source copy of the E406 real-data validated kernel; no work on import."""
import math,itertools,sys
from fractions import Fraction as F
from assets import probe_e250_cold_sampling_cost_v2 as c
def pack(v):
    return dict(numerator=str(v.numerator), denominator=str(v.denominator))

def create_expanded_dot(np, sample_checks):

    def sum_expansion(values):
        ordinary = values.tolist()
        high = math.fsum(ordinary)
        residual = math.fsum(itertools.chain(ordinary, (-high,)))
        return (high, residual, 2 * math.ulp(residual))

    def dot_expansion(a, b, validate=False):
        p = a * b
        ca = 134217729.0 * a
        ah = ca - (ca - a)
        al = a - ah
        cb = 134217729.0 * b
        bh = cb - (cb - b)
        bl = b - bh
        e1 = p - ah * bh
        e2 = e1 - al * bh
        e3 = e2 - ah * bl
        lo = al * bl - e3
        bound = len(a) * 64 * sys.float_info.min * max(1.0, float(np.max(np.abs(a), initial=0.0)), float(np.max(np.abs(b), initial=0.0)))
        if validate:
            for k in range(0, len(a), max(1, len(a) // 256)):
                exact = F(float(a[k])) * F(float(b[k]))
                expanded = F(float(p[k])) + F(float(lo[k]))
                error = abs(exact - expanded)
                c.require(error <= F(bound), 'Actual sampled Dekker high+low matches exact binary64 product with stated underflow allowance')
                sample_checks.append(dict(coordinate=int(k), exact_product=pack(exact), expanded_product=pack(expanded), difference=pack(error)))
            c.require(all((F(float(x)) == F(y) for (x, y) in zip(a[:256], a[:256].tolist()))), 'tolist preserves all sampled original binary64 bits')
        (h, hr, hb) = sum_expansion(p)
        (l, lr, lb) = sum_expansion(lo)
        return ((h, hr, l, lr), math.nextafter(math.fsum((bound, hb, lb)), math.inf), float(np.abs(p).sum()))
    return dot_expansion
