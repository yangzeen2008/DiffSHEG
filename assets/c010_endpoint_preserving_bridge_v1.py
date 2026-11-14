"""Synthetic-only temporal bridge algebra; never connected to production FM.

Scalar sequences represent one arbitrary normalized feature coordinate. Apply
separately to gesture coordinates in any future design; expression is unchanged.
The fixed alpha is a construction choice, not selected from motion outcomes.
"""
import math

ALPHA = 0.5


def _check(values, free):
    if not values or len(values) != len(free):
        raise ValueError("Nonempty sequence and equally sized free-frame mask required")
    if any(type(v) is not bool for v in free) or not all(math.isfinite(v) for v in values):
        raise ValueError("Boolean mask and finite values required")


def _time(t):
    if not math.isfinite(t) or not 0 <= t <= 1:
        raise ValueError("Flow time must be in [0,1]")


def laplacian(values, free):
    """Free/free adjacent edges only; graph Laplacian / 4 has spectrum [0,1]."""
    _check(values, free)
    result = [0.0] * len(values)
    for i in range(len(values) - 1):
        if free[i] and free[i + 1]:
            delta = (values[i] - values[i + 1]) / 4
            result[i] += delta
            result[i + 1] -= delta
    return result


def bridge(clean, noise, t, free):
    """Return x_t and its exact derivative at fixed clean/noise endpoints."""
    _check(clean, free)
    _check(noise, free)
    _time(t)
    correction = laplacian(noise, free)
    state = [(1 - t) * x + t * z - ALPHA * t * (1 - t) * l
             for x, z, l in zip(clean, noise, correction)]
    field = [z - x - ALPHA * (1 - 2 * t) * l
             for x, z, l in zip(clean, noise, correction)]
    return state, field


def recover_clean(state, predicted_field, t, free):
    """Solve M*xhat0=C*x_t-B*vhat, not the original x_t-t*vhat formula.

    M=I-alpha*(1-t)^2*L; C=I-alpha*(1-2t)*L;
    B=t*(I-alpha*(1-t)*L). M is symmetric positive definite.
    """
    _check(state, free)
    _check(predicted_field, free)
    _time(t)
    ls, lv = laplacian(state, free), laplacian(predicted_field, free)
    rhs = [x - ALPHA * (1 - 2 * t) * lx - t * v + ALPHA * t * (1 - t) * lvv
           for x, lx, v, lvv in zip(state, ls, predicted_field, lv)]
    # Thomas solve of a tridiagonal M. Known-frame rows are identity.
    edge = [bool(free[i] and free[i + 1]) for i in range(len(free) - 1)]
    factor = ALPHA * (1 - t) ** 2 / 4
    diagonal = [1 - factor * (int(edge[i - 1]) if i else 0)
                - factor * (int(edge[i]) if i < len(edge) else 0)
                for i in range(len(free))]
    off = [factor * int(v) for v in edge]
    work = list(rhs)
    for i in range(1, len(work)):
        multiplier = off[i - 1] / diagonal[i - 1]
        diagonal[i] -= multiplier * off[i - 1]
        work[i] -= multiplier * work[i - 1]
    result = [0.0] * len(work)
    for i in range(len(work) - 1, -1, -1):
        tail = off[i] * result[i + 1] if i < len(off) else 0
        result[i] = (work[i] - tail) / diagonal[i]
    return result
