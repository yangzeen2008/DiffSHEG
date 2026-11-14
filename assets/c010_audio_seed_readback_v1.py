"""Finite 2x2 algebra in original output coordinates; no project/model imports."""


def decompose(np, values):
    if values.shape != (2, 2, 60, 192) or values.dtype != np.float32:
        raise ValueError('Exact four original FP32 captures required')
    y = values.astype(np.float64)
    mu = y.mean(axis=(0, 1))
    source = y.mean(axis=1) - mu
    seed = y.mean(axis=0) - mu
    interaction = y - mu - source[:, None] - seed[None, :]
    rows = []
    for name, (lo, hi) in {'full192': (0, 192), 'G141': (0, 141), 'E51': (141, 192)}.items():
        norm = lambda a: np.sum(a[..., lo:hi] ** 2, axis=(-2, -1))
        total = float(norm(y - mu).mean())
        parts = [float(norm(source).mean()), float(norm(seed).mean()), float(norm(interaction).mean())]
        error = abs(total - sum(parts))
        if not all(np.isfinite(x) and x >= 0 for x in [total] + parts) or error > 1e-10 * max(1, total):
            raise ValueError('Finite nonnegative orthogonal decomposition closure')
        pairs = []
        for s in range(2):
            diff = y[0, s, :, lo:hi] - y[1, s, :, lo:hi]
            pairs.append(dict(seed_index=s, exact_stored_output_equal=bool(np.array_equal(values[0, s, :, lo:hi], values[1, s, :, lo:hi])),
                              max_abs_difference=float(np.max(np.abs(diff))), sum_squared_difference=float(np.sum(diff ** 2))))
        rows.append(dict(group=name, dimensions=hi-lo, frames=60, total=total, source=parts[0], seed=parts[1], interaction=parts[2],
                         ratios=None if total == 0 else [x/total for x in parts], closure_error=error, source_pairs=pairs))
    return rows
