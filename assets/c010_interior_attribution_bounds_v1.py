"""Four necessary regional bounds from retained scalar energies, not motion."""
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
import math
from pathlib import Path

COUNTS = dict(full=57, seam=9, interior=48)


def require(value, message):
    if not value:
        raise ValueError(message)


def finite(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, 'Finite nonnegative scalar energy')
    return float(value)


def rounded(op, upward):
    with localcontext() as c:
        c.prec = 64
        c.rounding = ROUND_CEILING if upward else ROUND_FLOOR
        return op()


def sqrt_edge(x, upward):
    with localcontext() as c:
        c.prec = 64
        # Decimal.sqrt is correctly rounded to nearest; enclose by one decimal ULP.
        value = x.sqrt()
        return value.next_plus() if upward else max(Decimal(0), value.next_minus())


def float_edge(value, upward):
    x = float(value)
    if Decimal.from_float(x) == value:
        return x
    return math.nextafter(x, math.inf if upward else -math.inf)


def envelope(x, error):
    value = Decimal.from_float(finite(x))
    return (max(Decimal(0), rounded(lambda: value-error, False)), rounded(lambda: value+error, True))


def triangle(interval1, interval2):
    a, b = interval1, interval2
    al, ah = sqrt_edge(a[0], False), sqrt_edge(a[1], True)
    bl, bh = sqrt_edge(b[0], False), sqrt_edge(b[1], True)
    gap = max(Decimal(0), rounded(lambda: al-bh, False), rounded(lambda: bl-ah, False))
    total = rounded(lambda: ah+bh, True)
    return rounded(lambda: gap*gap, False), rounded(lambda: total*total, True)


def calculate(regional, full_D):
    """regional[region] contains the two seeds' P/T/E energy dictionaries."""
    all_values = [finite(full_D)]
    for region in COUNTS:
        require(len(regional[region]) == 2, 'Two seed rows per region')
        for r in regional[region]:
            all_values.extend(finite(r[k]) for k in ('P', 'T', 'E'))
        require(regional[region][0]['T'] == regional[region][1]['T'], 'Same per-region target energy')
    scale = max(1., *all_values)
    # Fixed declared scalar consistency tolerance, propagated as an input envelope.
    error = rounded(lambda: Decimal.from_float(1e-10)*Decimal.from_float(scale), True)
    closures = []
    for seed in range(2):
        for k in ('P', 'T', 'E'):
            f = COUNTS['full']*regional['full'][seed][k]
            parts = COUNTS['interior']*regional['interior'][seed][k]+COUNTS['seam']*regional['seam'][seed][k]
            residual = abs(f-parts)
            tolerance = 1e-10*max(1., abs(f), abs(parts))
            require(residual <= tolerance, 'Original full/seam/interior partition mismatch')
            closures.append(dict(seed_index=seed, quantity=k, residual=residual, tolerance=tolerance))
    for region in COUNTS:
        for r in regional[region]:
            cross = (r['P']+r['T']-r['E'])/2
            require(abs(cross) <= math.sqrt(r['P']*r['T'])+1e-10*max(1.,r['P'],r['T'],r['E']), 'Original Cauchy mismatch')
    bounds = {}
    raw_bounds = {}
    for region in ('seam', 'interior'):
        first, second = regional[region]
        e = triangle(envelope(first['E'], error), envelope(second['E'], error))
        p = triangle(envelope(first['P'], error), envelope(second['P'], error))
        lower, upper = max(e[0],p[0]), min(e[1],p[1])
        require(lower <= upper, 'Inconsistent regional necessary bounds')
        bounds[region] = lower, upper
        raw_bounds[region] = dict(error_triangle=[float_edge(e[0],False),float_edge(e[1],True)],
                                 prediction_triangle=[float_edge(p[0],False),float_edge(p[1],True)],
                                 intersection=[float_edge(lower,False),float_edge(upper,True)])
    df = envelope(full_D, error)
    lo = max(Decimal(0), bounds['interior'][0], rounded(lambda: (57*df[0]-9*bounds['seam'][1])/48,False))
    hi = min(bounds['interior'][1], rounded(lambda: (57*df[1]-9*bounds['seam'][0])/48,True))
    require(lo <= hi, 'Incompatible full-distance allocation')
    ei = [envelope(r['E'],error) for r in regional['interior']]
    a = rounded(lambda:(ei[0][0]+ei[1][0])/2,False), rounded(lambda:(ei[0][1]+ei[1][1])/2,True)
    v = rounded(lambda:lo/4,False), rounded(lambda:hi/4,True)
    m = rounded(lambda:a[0]-v[1],False), rounded(lambda:a[1]-v[0],True)
    fraction = None
    raw_a = sum(r['E'] for r in regional['interior'])/2
    if raw_a == 0:
        require(hi <= 8*error, 'Zero error requires zero compatible distance to declared tolerance')
        status = 'UNKNOWN_ZERO_ERROR'
    elif a[0] <= 0:
        status = 'UNKNOWN_NEAR_ZERO_ERROR'
    else:
        fraction = rounded(lambda:v[0]/a[1],False), rounded(lambda:v[1]/a[0],True)
        status = ('M_MAJORITY_FOR_ALL_NECESSARY_ALLOCATIONS_UNDER_DECLARED_ENVELOPE' if fraction[1] < Decimal('.5') else
                  'V_MAJORITY_FOR_ALL_NECESSARY_ALLOCATIONS_UNDER_DECLARED_ENVELOPE' if fraction[0] > Decimal('.5') else
                  'UNKNOWN_MAJORITY_FROM_RETAINED_SCALARS')
    convert = lambda pair: [float_edge(pair[0],False),float_edge(pair[1],True)]
    return dict(status=status, frame_counts=COUNTS, regional_energies=regional, full_D=full_D,
                scalar_envelope_absolute=float_edge(error,True), scalar_envelope_rule='1e-10 * max(1, all cell P/T/E and full_D); no tuned tolerance',
                arithmetic='64-digit Decimal with directed elementary operations and sqrt-ULP enclosure; float endpoints rounded outward',
                partition_checks=closures, regional_distance_constraints=raw_bounds,
                interior_D_interval=convert((lo,hi)), interior_A_raw=raw_a, interior_A_interval=convert(a),
                interior_V_interval=convert(v), interior_M_interval=convert(m),
                interior_V_over_A_interval=None if fraction is None else convert(fraction))


def analyze(plan, documents, csv_rows):
    get = lambda key: documents[plan[key]['path']]
    artifacts, attribution, retrieval, prior = (get(k) for k in ('artifact_index','attribution','retrieval','pair_error'))
    indexed = [x for x in artifacts if Path(x['path']).name == 'all_2160_cells.csv']
    require(len(indexed)==1 and indexed[0]['sha256']==plan['csv_binding']['sha256'] and indexed[0]['bytes']==plan['csv_binding']['bytes'], 'Original CSV artifact binding')
    require(attribution['status']=='COMPLETE_DESCRIPTIVE_ATTRIBUTION_NOT_NEW_QUALITY_OR_CAUSAL_INTERVENTION'
            and attribution['derivative_cells']==2160 and attribution['original_consumer_scalar_equalities']==4320
            and attribution['all_paired_target_energies_equal'] and attribution['all_Cauchy_bounds_pass'], 'Prior complete scalar provenance')
    require(retrieval['status']=='30_CURRENT_METRIC_JSON_SHA_MATCH', 'Original retrieval provenance')
    for e in plan['metric_origins']:
        matches=[x for x in retrieval['bindings'] if x['path']==e['path']]
        require(len(matches)==1 and matches[0]['sha256']==e['sha256'] and matches[0]['bytes']==e['bytes'], 'Same four metric producers as paired analysis')
    require(prior['status']=='FINITE_PAIRED_TARGET_ERROR_IDENTITY_NOT_QUALITY' and len(prior['rows'])==48, 'Admitted prior pair error')
    require(len(csv_rows)==2160, 'Frozen complete CSV row count')
    selected = {}
    for row in csv_rows:
        if row['clip'] not in ('val_chain_00000','val_chain_01000') or row['track']!='E9' or row['component']!='gesture_jerk' or row['group'] not in ('left_arm','right_arm'):
            continue
        require(row['region'] in COUNTS and int(row['seed']) in (1234,4321), 'Exact frozen selection')
        key=(row['clip'],row['group'],row['region'],int(row['seed']))
        require(key not in selected, 'Unique scalar row')
        selected[key]=dict(P=finite(float(row['prediction_energy'])),T=finite(float(row['target_energy'])),E=finite(float(row['squared_error'])))
    require(len(selected)==24, 'Exactly24 selected existing rows')
    results=[]
    for clip in ('val_chain_00000','val_chain_01000'):
        for group in ('left_arm','right_arm'):
            paired=[r for r in prior['rows'] if r['recording']==clip and r['kind']=='gesture' and r['group']==group and r['derivative_order']==3]
            require(len(paired)==1 and paired[0]['frames']==57, 'Exact full paired cell')
            paired=paired[0]
            regional={r:[selected[clip,group,r,s] for s in (1234,4321)] for r in COUNTS}
            require(regional['full'][0]['E']==paired['E1'] and regional['full'][1]['E']==paired['E2']
                    and regional['full'][0]['T']==paired['target_energy'], 'Same original full metric values')
            results.append(dict(recording=clip,group=group,**calculate(regional,paired['D'])))
    return dict(status='COMPLETE_NECESSARY_INTERIOR_ATTRIBUTION_BOUNDS_NOT_QUALITY', rows=results, selected_CSV_rows=24,
                all_four_M_majority_certified=all(r['status'].startswith('M_MAJORITY_') for r in results),
                boundary='Necessary derivative-vector relaxation bounds, not sharp physical trajectory bounds, causal jitter fractions or original generated self-jerk quality admission.')
