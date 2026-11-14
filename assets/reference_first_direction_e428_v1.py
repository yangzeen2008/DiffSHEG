"""Stable reference-first streaming. No array, model, or I/O on import."""
from pathlib import Path
from fractions import Fraction as F
import hashlib, math, os, sys
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))

def rounded_direction(value, normalizer):
    return -value / normalizer

def stream_reference(np, rows, layout, normalizer, budget, require, identity, plain, *, prefix_only=False, chunk=262144, progress=lambda coords: None):
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    require(len(rows) == 23 and len({r['binding']['path'] for r in rows}) == (22 if prefix_only else 23), 'Twenty-three streams; prefix explicitly reuses historical acquired gradient')
    require(normalizer > 0, 'Fixed positive normalizer')
    samples = []
    expanded = create_expanded_dot(np, samples)
    files = []
    hashes = [hashlib.sha256() for r in rows]
    named = [hashlib.sha256() for r in rows]
    direction_digest = hashlib.sha256()
    parts = [[] for i in range(24)]
    bounds = [[] for i in range(24)]
    coords = 0
    chunks = 0
    try:
        for row in rows:
            path = ROOT / row['binding']['path']
            require(identity(plain(path)) == row['identity'], 'Original raw parameter identity before open')
            f = path.open('rb', buffering=0)
            files.append(f)
            require(identity(os.fstat(f.fileno())) == row['identity'], 'Original opened handle identity')
        for item in layout:
            require(item['offset'] == coords and item['count'] == math.prod(item['shape']), 'Full original named-coordinate order')
            header = item['name'].encode() + str(tuple(item['shape'])).encode()
            for h in named:
                h.update(header)
            direction_digest.update(header)
            for start in range(0, item['count'], chunk):
                budget()
                n = min(chunk, item['count'] - start)
                values = []
                for (f, h, nh) in zip(files, hashes, named):
                    v = np.fromfile(f, dtype='<f8', count=n)
                    require(v.size == n and np.isfinite(v).all() and (float(np.max(np.abs(v), initial=0.0)) < 1e+100), 'Complete finite raw binary64 chunk')
                    raw = memoryview(v).cast('B')
                    h.update(raw)
                    nh.update(raw)
                    values.append(v)
                d = rounded_direction(values[0], normalizer)
                require(np.isfinite(d).all() and float(np.max(np.abs(d), initial=0.0)) < 1e+100, 'Actual rounded direction finite/safe')
                direction_digest.update(memoryview(d).cast('B'))
                for j in range(24):
                    right = values[j + 1] if j < 22 else values[0] if j == 22 else d
                    result = expanded(d, right, validate=chunks == 0)
                    if prefix_only:
                        require(result == expanded(d, right, validate=False), 'Complete validation helper path leaves arithmetic unchanged')
                    (e, b, unused) = result
                    parts[j].extend(e)
                    bounds[j].append(b)
                coords += n
                chunks += 1
                progress(coords)
                if prefix_only:
                    break
            if prefix_only:
                break
        require(prefix_only or (coords == 156042224 and len(layout) == 552 and all((not f.read(1) for f in files))), 'Every coordinate,552 names and23 EOFs')
        for (row, f, h, nh) in zip(rows, files, hashes, named):
            budget()
            require(identity(os.fstat(f.fileno())) == row['identity'] and identity(plain(ROOT / row['binding']['path'])) == row['identity'], 'Original paths/handles unchanged')
            if not prefix_only:
                require(h.hexdigest() == row['binding']['sha256'] and nh.hexdigest() == row['named_digest'], 'All23 complete raw SHA and named digests')
    finally:
        for f in files:
            f.close()
    products = [math.fsum(v) for v in parts]
    allowances = [math.nextafter(math.fsum(v) + 2 * math.ulp(x), math.inf) for (v, x) in zip(bounds, products)]
    return dict(products=products, arithmetic_allowances=allowances, rounded_direction_named_digest=direction_digest.hexdigest(), coordinates=coords, bytes_read=coords * 23 * 8, all23_full_SHA_and_named_verified=not prefix_only, all_handles_closed=all((f.closed for f in files)), prefix_only=prefix_only, stream_prefix_or_full_bindings=[dict(path=row['binding']['path'], bytes=coords * 8, sha256=h.hexdigest()) for (row, h) in zip(rows, hashes)], exact_samples=samples)

def native_reference(spec, raw20, allowances):

    def require(ok):
        if not ok:
            raise RuntimeError('Original28-by20 recovery dimensions')
    require(len(raw20) == len(allowances) == 20 and len(spec['metric_order']) == 28)
    native = []
    for (i, key) in enumerate(spec['metric_order']):
        row = spec['recovery28_from_current20'][i]
        require(len(row) == 20)
        coefficients = [F(spec['native_chain_factors'][i]) * F(w) for w in row]
        exact = sum((a * F(b) for (a, b) in zip(coefficients, raw20)), F(0))
        value = float(exact)
        allowance = math.fsum((float(abs(a)) * b for (a, b) in zip(coefficients, allowances))) + 2 * math.ulp(value)
        native.append(dict(metric=key, stable_expected_native_adjoint=value, exact_recovery=dict(numerator=str(exact.numerator), denominator=str(exact.denominator)), arithmetic_allowance=allowance, zero_filled=False))
    return native

class Materializer:

    def __init__(self, *, np, torch, device, protocol, require):
        require(protocol['direction_sign'] == -1 and protocol['direction_raw_norm'] > 0, 'Frozen negative sign/positive norm')
        (self.np, self.torch, self.device, self.protocol, self.require) = (np, torch, device, protocol, require)
        self.direction = {}
        self.digest = hashlib.sha256()
        self.dots = []
        self.squared = []
        self.coordinates = 0

    def consume(self, item, value):
        need = self.require
        np = self.np
        need(value.dtype == np.float64 and list(value.shape) == item['shape'] and (item['offset'] == self.coordinates), 'Original named tensor before materialization')
        actual = rounded_direction(value, self.protocol['direction_raw_norm'])
        need(actual.dtype == np.float64 and np.isfinite(actual).all(), 'Finite actual rounded binary64 direction')
        self.digest.update(item['name'].encode() + str(tuple(item['shape'])).encode())
        self.digest.update(memoryview(actual).cast('B'))
        self.dots.append(float(np.sum(value * actual)))
        self.squared.append(float(np.sum(actual * actual)))
        self.direction[item['name']] = self.torch.from_numpy(actual).to(self.device)
        self.coordinates += item['count']

    def receipt(self):
        need = self.require
        dot = math.fsum(self.dots)
        norm2 = math.fsum(self.squared)
        need(self.coordinates == 156042224 and len(self.direction) == 552 and (abs(norm2 - 1) <= 1e-10), 'Complete actual direction and original unit-norm agreement')
        need(abs(dot + self.protocol['direction_raw_norm']) <= 1e-12 + 1e-10 * self.protocol['direction_raw_norm'], 'Self product agreement, not a near-zero raw20 reference')
        return dict(direction_sign=-1, positive_raw_normalizer=self.protocol['direction_raw_norm'], rounded_direction_named_digest=self.digest.hexdigest(), actual_g_dot_constructed_d=dot, actual_direction_squared_norm=norm2, source_gradient_binding=self.protocol['signed_gradient_binding'], coordinates=self.coordinates, named_tensors=len(self.direction), no_direction_file_exported=True, no_parameter_point_created=True)
