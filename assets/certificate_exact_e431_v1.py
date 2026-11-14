# coding: utf-8
"""Exact original rational certificate algorithm for23 variables/24 equations; no support search."""
from fractions import Fraction as F
from decimal import Decimal

def pack(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator))

def unpack(value):
    return F(int(value['numerator']), int(value['denominator']))

def reconstruct(C, rhs, support, check):
    """Solve C_support.T*y=0, sum(y)=1 by exact rational elimination."""
    if C.shape[1] != 23 or C.shape[0] != len(rhs):
        raise ValueError('Expected actual23-column matrix and complete RHS')
    k = len(support)
    if not 1 <= k <= 24:
        return dict(status='UNRECONSTRUCTED_SUPPORT_SIZE', support_size=k)
    a = [[F(float(C[i, j])) for i in support] + [F(0)] for j in range(23)]
    a.append([F(1)] * k + [F(1)])
    pivot_rows = []
    row = 0
    for col in range(k):
        check()
        pivot = next((r for r in range(row, 24) if a[r][col]), None)
        if pivot is None:
            continue
        (a[row], a[pivot]) = (a[pivot], a[row])
        scale = a[row][col]
        a[row] = [v / scale for v in a[row]]
        for r in range(24):
            if r != row and a[r][col]:
                factor = a[r][col]
                a[r] = [x - factor * y for (x, y) in zip(a[r], a[row])]
        pivot_rows.append((row, col))
        row += 1
    if any((all((v == 0 for v in r[:k])) and r[k] for r in a)):
        return dict(status='UNRECONSTRUCTED_INCONSISTENT_EXACT_SUPPORT', support_size=k)
    if len(pivot_rows) != k:
        return dict(status='UNRECONSTRUCTED_NONUNIQUE_SUPPORT', support_size=k)
    y = [F(0)] * k
    for (r, col) in pivot_rows:
        y[col] = a[r][k]
    if any((v < 0 for v in y)):
        return dict(status='UNRECONSTRUCTED_NEGATIVE_MULTIPLIER', support_size=k)
    result = dict(status='EXACT_RECONSTRUCTION_NOT_YET_VERIFIED', support=support, multipliers=[pack(v) for v in y])
    result.update(verify_certificate(C, rhs, result, check))
    return result

def verify_certificate(C, rhs, certificate, check):
    if C.shape[1] != 23 or C.shape[0] != len(rhs):
        raise ValueError('Expected actual23-column matrix and complete RHS')
    indices = certificate['support']
    y = [unpack(v) for v in certificate['multipliers']]
    if len(indices) != len(y) or len(set(indices)) != len(indices) or (not all((0 <= i < len(rhs) for i in indices))):
        raise ValueError('Malformed support')
    nonnegative = all((v >= 0 for v in y))
    normalization = sum(y) == 1
    zero = True
    for j in range(23):
        check()
        zero = zero and sum((v * F(float(C[i, j])) for (i, v) in zip(indices, y))) == 0
    d = sum((v * F(Decimal(rhs[i])) for (i, v) in zip(indices, y)))
    valid = nonnegative and normalization and zero and (d < 0)
    return dict(status='EXACT_FARKAS_CERTIFICATE_VERIFIED' if valid else 'EXACT_CERTIFICATE_NOT_VALID', nonnegative=nonnegative, normalization_exact=normalization, all23_weighted_normals_exactly_zero=zero, weighted_original_RHS_exact=pack(d), weighted_original_RHS_float=float(d), strictly_negative_original_RHS=d < 0, certificate_scope='Only original serialized binary64 primitive slopes and exact original RHS of this affine surrogate')
