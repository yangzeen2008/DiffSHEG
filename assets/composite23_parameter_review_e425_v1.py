"""Stable actual-direction pairings; CPU only, no work on import."""
from pathlib import Path
from fractions import Fraction as F
import hashlib, math, os, sys, time
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
KERNEL = 'assets/stable_parameter_dot_e406_r2_v1.py'

def materialize(np, value, rule):
    return value / rule['positive_raw_normalizer'] if rule['direction_index'] < 20 else -value / rule['positive_raw_normalizer']

def stream23(np, rows, layout, rules, chunk, budget, require, identity, plain, *, prefix_only=False):
    from assets.stable_parameter_dot_e406_r2_v1 import create_expanded_dot
    require(len(rows) == 23 and len(rules) == 22, 'New gradient plus exactly22 acquired raw covectors')
    require(len({r['binding']['path'] for r in rows}) == (22 if prefix_only else 23), 'Full run23 distinct maps; prefix smoke explicitly reuses old acquired g as probe')
    samples = []
    expanded = create_expanded_dot(np, samples)
    files = []
    shas = [hashlib.sha256() for r in rows]
    named = [hashlib.sha256() for r in rows]
    parts = [[] for i in range(23)]
    bounds = [[] for i in range(23)]
    absolute = [[] for i in range(23)]
    branches = {}
    coords = 0
    chunks = 0
    try:
        for row in rows:
            require(identity(plain(ROOT / row['binding']['path'])) == row['identity'], 'Original input path identity')
            f = (ROOT / row['binding']['path']).open('rb', buffering=0)
            files.append(f)
            require(identity(os.fstat(f.fileno())) == row['identity'], 'Original input handle identity')
        for item in layout:
            require(item['offset'] == coords and item['count'] == math.prod(item['shape']), 'Complete original named tensor layout')
            for h in named:
                h.update(item['name'].encode() + str(tuple(item['shape'])).encode())
            for start in range(0, item['count'], chunk):
                budget()
                n = min(chunk, item['count'] - start)
                values = []
                for (f, h, nh) in zip(files, shas, named):
                    v = np.fromfile(f, dtype='<f8', count=n)
                    require(v.size == n and np.isfinite(v).all() and (float(np.max(np.abs(v), initial=0.0)) < 1e+100), 'Complete finite binary64 safe product range')
                    raw = memoryview(v).cast('B')
                    h.update(raw)
                    nh.update(raw)
                    values.append(v)
                g = values[0]
                for j in range(23):
                    v = g if j == 22 else materialize(np, values[j + 1], rules[j])
                    require(np.isfinite(v).all() and float(np.max(np.abs(v), initial=0.0)) < 1e+100, 'Actual rounded direction safe range')
                    result = expanded(g, v, validate=chunks == 0)
                    if prefix_only:
                        require(result == expanded(g, v, validate=False), 'Validation dependency path leaves actual arithmetic unchanged')
                    (e, b, a) = result
                    parts[j].extend(e)
                    bounds[j].append(b)
                    absolute[j].append(a)
                    if j == 22:
                        branches.setdefault(item['name'].split('.')[0], []).extend(e)
                coords += n
                chunks += 1
                if prefix_only:
                    break
            if prefix_only:
                break
        if not prefix_only:
            require(coords == 156042224 and len(layout) == 552 and all((not f.read(1) for f in files)), 'Every coordinate and23 exact EOFs')
            for (row, f, h, nh) in zip(rows, files, shas, named):
                budget()
                require(h.hexdigest() == row['binding']['sha256'] and nh.hexdigest() == row['named_digest'], 'Every complete file SHA and named digest')
                require(identity(os.fstat(f.fileno())) == row['identity'] and identity(plain(ROOT / row['binding']['path'])) == row['identity'], 'Stable original path and handle identities')
        else:
            for (row, f) in zip(rows, files):
                require(identity(os.fstat(f.fileno())) == row['identity'] and identity(plain(ROOT / row['binding']['path'])) == row['identity'], 'Bounded prefix original identities unchanged')
    finally:
        for f in files:
            f.close()
    values = [math.fsum(p) for p in parts]
    allowances = [math.nextafter(math.fsum(b) + 2 * math.ulp(v), math.inf) for (b, v) in zip(bounds, values)]
    return dict(products=values, arithmetic_allowances=allowances, absolute_product_sums=[math.fsum(v) for v in absolute], branch_squared_norms={k: math.fsum(v) for (k, v) in branches.items()}, coordinates=coords, bytes_read=23 * coords * 8, exact_coordinate_checks=samples, all_original_handles_closed=all((f.closed for f in files)), full_SHAs_verified=not prefix_only, prefix_only=prefix_only)

def check_dependencies(require):
    import builtins, importlib, symtable
    missing = []
    for (name, path) in [('assets.stable_parameter_dot_e406_r2_v1', KERNEL), ('assets.composite23_parameter_review_e425_v1', 'assets/composite23_parameter_review_e425_v1.py')]:
        module = importlib.import_module(name)

        def visit(table):
            for s in table.get_symbols():
                if s.is_global() and s.is_referenced() and (s.get_name() not in module.__dict__) and (not hasattr(builtins, s.get_name())):
                    missing.append(name + ':' + s.get_name())
            for child in table.get_children():
                visit(child)
        visit(symtable.symtable((ROOT / path).read_text('utf8'), path, 'exec'))
    require(not missing, 'All stable streaming and helper global dependencies resolved: ' + str(missing))
    return missing
