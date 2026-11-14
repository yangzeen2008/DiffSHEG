"""Fixed relative-log DC/centered identity and original temporal diagnostics."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace


def original_nodes(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    selected = []
    for name in names:
        found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
                 or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        if len(found) != 1:
            raise ValueError('Unique bound original definition: '+name)
        selected.extend(found)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def load_math(torch, paths):
    rotations = {'__name__': 'bound_rotation_leaf'}
    exec(compile(Path(paths['rotations']).read_text(encoding='utf-8'), paths['rotations'], 'exec'), rotations)
    ns = dict(torch=torch, rotations=SimpleNamespace(**rotations))
    original_nodes(paths['layout'], ['CANONICAL_SPINE_NECK_141_JOINTS'], ns)
    original_nodes(paths['contract'], ['FACIAL_CHANNELS'], ns)
    original_nodes(paths['objectives'], ['_stat', '_physical', '_groups', '_rotation_log', '_temporal'], ns)
    return ns


def decomposition(sequence, vector):
    # sequence: [1,time,joint,xyz] or [1,time,coefficient]. Mean per joint/channel.
    mean = sequence.mean(dim=1, keepdim=True)
    power = lambda x: x.square().sum(-1) if vector else x.square()
    total = float(power(sequence).mean())
    dc = float(power(mean).mean())
    centered = float(power(sequence-mean).mean())
    if not all(math.isfinite(x) and x >= 0 for x in (total, dc, centered)):
        raise ValueError('Finite nonnegative energy required')
    closure = abs(total-dc-centered)
    if closure > 1e-10*max(1., total):
        raise ValueError('DC/centered identity failed')
    maximum = float(sequence.square().sum(-1).sqrt().max()) if vector else float(sequence.abs().max())
    return dict(total_mean_square=total, DC_mean_square=dc, centered_mean_square=centered,
                DC_fraction=None if total == 0 else dc/total, closure_error=closure,
                maximum_principal_norm_radians=maximum if vector else None,
                maximum_abs_coefficient_difference=None if vector else maximum)


def analyze_pair(ns, first, second, stats):
    rp, fp = ns['_physical'](first, **stats)
    rq, fq = ns['_physical'](second, **stats)
    groups, faces = ns['_groups'](ns['CANONICAL_SPINE_NECK_141_JOINTS'])
    d = ns['_rotation_log'](rp.transpose(-1, -2) @ rq)
    static = dict(gesture={name: decomposition(d[..., ids, :], True) for name, ids in groups.items()},
                  face={name: decomposition((fp-fq)[..., ids], False) for name, ids in faces.items()})
    gp, ep = ns['_temporal'](rp, fp, 1/15)
    gq, eq = ns['_temporal'](rq, fq, 1/15)
    rows = []
    for order in (1, 2, 3):
        gdiff, ediff = gp[order-1]-gq[order-1], ep[order]-eq[order]
        support = 60-order
        if gdiff.shape[1] != support or ediff.shape[1] != support:
            raise ValueError('Original internal derivative support')
        for kind, value, mapping, vector in [('gesture', gdiff, groups, True), ('face', ediff, faces, False)]:
            squares = value.square().sum(-1) if vector else value.square()
            for group, ids in mapping.items():
                rms = float(squares[..., ids].mean().sqrt())
                if not math.isfinite(rms):
                    raise ValueError('Finite derivative RMS required')
                rows.append(dict(kind=kind, group=group, derivative_order=order, frames=support,
                                 units=('rad' if vector else 'coefficient')+'/s^'+str(order), RMS=rms))
    return dict(decomposition=static, temporal=rows)


def summarize(rows):
    summaries = []
    for metric in rows[0]['measurements']['temporal']:
        key = tuple(metric[k] for k in ('kind', 'group', 'derivative_order'))
        values = {}
        for contrast in ('source', 'seed'):
            values[contrast] = [m['RMS'] for row in rows if row['contrast'] == contrast
                               for m in row['measurements']['temporal']
                               if tuple(m[k] for k in ('kind', 'group', 'derivative_order')) == key]
            if len(values[contrast]) != 2:
                raise ValueError('Exactly two pairs for each contrast')
        a, b = (math.sqrt(sum(v*v for v in values[c])/2) for c in ('source', 'seed'))
        summaries.append(dict(kind=key[0], group=key[1], derivative_order=key[2], units=metric['units'],
                              source_pairs=values['source'], seed_pairs=values['seed'],
                              source_pooled_RMS=a, seed_pooled_RMS=b, source_over_seed=None if b == 0 else a/b))
    cells = []
    for row in rows:
        if row['contrast'] != 'seed':
            continue
        for side in ('left_arm', 'right_arm'):
            d = row['measurements']['decomposition']['gesture'][side]
            cells.append(dict(first=row['first'], second=row['second'], group=side,
                              DC_fraction=d['DC_fraction'], DC_majority=d['DC_mean_square'] > d['centered_mean_square']))
    if len(cells) != 4:
        raise ValueError('Fixed four arm claim cells required')
    return dict(temporal=summaries, primary_claim=dict(cells=cells, all_four_DC_majority=all(c['DC_majority'] for c in cells)))
