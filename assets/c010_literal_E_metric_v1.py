"""Exact original E quadratic operator; scalar/Fraction construction only."""
from fractions import Fraction as F
from math import comb


def operator(prefix):
    if prefix not in (0, 20):
        raise ValueError('Only the two frozen masks')
    size = 34 - prefix
    T = [[F(0) for _ in range(size)] for _ in range(size)]
    counts = []
    for order, weight in enumerate((1000, 500, 100), 1):
        rows = []
        for start in range(34 - order):
            if start + order < prefix:
                continue
            row = [F(0)] * size
            for k in range(order + 1):
                frame = start + k
                if frame >= prefix:
                    row[frame - prefix] = F((-1) ** (order-k) * comb(order,k))
            rows.append(row)
        counts.append(len(rows))
        factor = F(weight, 51 * len(rows))
        for row in rows:
            nonzero = [(j,x) for j,x in enumerate(row) if x]
            for i,a in nonzero:
                for j,b in nonzero:
                    T[i][j] += factor*a*b
    alpha = F(1000, 192 * size) * 4  # fixed t=.5, no time grid
    return dict(prefix=prefix, free_count=size, derivative_counts=counts,
                alpha=alpha, T=T)
