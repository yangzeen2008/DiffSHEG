"""Original physical distance algebra, isolated from producers and dataset init."""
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
    original_nodes(paths['objectives'], ['_stat', '_physical', '_groups', '_rotation_log'], ns)
    return ns


def distances(ns, first, second, stats):
    # Same arithmetic as paired_seed_diagnostics; eligibility is separately named.
    rp, fp = ns['_physical'](first, **stats)
    rq, fq = ns['_physical'](second, **stats)
    groups, faces = ns['_groups'](ns['CANONICAL_SPINE_NECK_141_JOINTS'])
    errors = ns['_rotation_log'](rp.transpose(-1, -2) @ rq).square().sum(-1)
    return dict(gesture_rms_radians={name: float(errors[..., ids].mean().sqrt().cpu()) for name, ids in groups.items()},
                face_rms_coefficients={name: float((fp[..., ids]-fq[..., ids]).square().mean().sqrt().cpu()) for name, ids in faces.items()})


def combine(rows):
    output = []
    for kind in ('gesture_rms_radians', 'face_rms_coefficients'):
        for group in rows[0]['distances'][kind]:
            source = [r['distances'][kind][group] for r in rows if r['contrast'] == 'source']
            seed = [r['distances'][kind][group] for r in rows if r['contrast'] == 'seed']
            if len(source) != 2 or len(seed) != 2 or not all(math.isfinite(x) and x >= 0 for x in source+seed):
                raise ValueError('Four finite fixed-pair distances required')
            a, b = (math.sqrt(sum(v*v for v in x)/2) for x in (source, seed))
            output.append(dict(kind=kind, group=group, source_pairs=source, seed_pairs=seed,
                               source_pooled_rms=a, seed_pooled_rms=b, source_over_seed=None if b == 0 else a/b))
    return output
