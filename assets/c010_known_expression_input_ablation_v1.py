"""Known-only cross-modal feature ablation. Lazy model loading; no production edits."""
import ast
import copy
from pathlib import Path

from assets.e582_expression_input_ablation_v1 import method_unit as existing_e582_unit

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = 'models/transformer.py'
OLD_GUARDS = """
if self.experimental_expression_route not in ('enabled', 'zero'):
    raise ValueError('Explicit enabled/zero experimental expression route required')
if sqrt_alphas is not None:
    raise ValueError('This isolated ablation supports Flow Matching only')
"""
OLD_INSERTION = """
if self.experimental_expression_route == 'zero':
    expr_cond = torch.zeros_like(expr_cond)
"""
GUARDS = """
if self.experimental_known_expression_route not in ('enabled', 'suppress_known'):
    raise ValueError('Explicit enabled/suppress_known route required')
if sqrt_alphas is not None:
    raise ValueError('This isolated ablation supports Flow Matching only')
if getattr(self.opt, 'fm_expression_condition', 'x0') != 'x0' or not bool(getattr(self.opt, 'fm_prefix_condition', False)):
    raise ValueError('Explicit x0 with prefix-condition semantics required')
"""
INSERTION = """
if self.experimental_known_expression_route == 'suppress_known':
    expr_cond = _c010_suppress_known_expression_feature(expr_cond, expression_y['outpainting_mask'])
"""
CONCAT = 'audio_emb = torch.cat((audio_emb, expr_cond), dim=-1)'


def dump(node):
    return ast.dump(node, include_attributes=False)


def nodes(source):
    return ast.parse(source).body


def original_method():
    # Reuse E582's production SHA gate and verified insertion location, no Torch import.
    method = copy.deepcopy(existing_e582_unit().body[0])
    old_guards = nodes(OLD_GUARDS)
    if [dump(n) for n in method.body[:len(old_guards)]] != [dump(n) for n in old_guards]:
        raise RuntimeError('E582 guards changed; review rather than guessing source offsets')
    del method.body[:len(old_guards)]
    old = dump(nodes(OLD_INSERTION)[0])
    indexes = [i for i, n in enumerate(method.body) if dump(n) == old]
    if len(indexes) != 1:
        raise RuntimeError('Expected exactly one E582 whole-route insertion')
    del method.body[indexes[0]]
    source = ast.parse((ROOT/PRODUCTION).read_text('utf8'))
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'UniDiffuser')
    production = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_forward_impl')
    if dump(method) != dump(production):
        raise RuntimeError('Restored E582 method differs from production')
    return method


def method_unit():
    original = original_method()
    method = copy.deepcopy(original)
    concat = dump(nodes(CONCAT)[0])
    indexes = [i for i, n in enumerate(method.body) if dump(n) == concat]
    if len(indexes) != 1:
        raise RuntimeError('Expected one expression-to-gesture concat')
    index = indexes[0]
    injection = nodes(INSERTION)
    method.body[index:index] = injection
    guards = nodes(GUARDS)
    method.body[:0] = guards
    restored = copy.deepcopy(method)
    del restored.body[:len(guards)]
    del restored.body[index:index+len(injection)]
    if dump(restored) != dump(original):
        raise RuntimeError('Changes outside the declared guards and single feature transform')
    return ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))


def suppress_known_expression_feature(condition, known_mask):
    # Only tensor operations; never loads weights, changes state or invokes a network.
    import torch
    if not isinstance(condition, torch.Tensor) or not isinstance(known_mask, torch.Tensor):
        raise TypeError('Tensor condition and mask required')
    if condition.ndim != 3 or condition.shape[-1] != 51 or condition.shape != known_mask.shape:
        raise ValueError('Expected equal B,T,51 condition/mask shapes')
    if not condition.is_floating_point() or known_mask.dtype != torch.bool or condition.device != known_mask.device:
        raise ValueError('Floating condition and same-device boolean mask required')
    if condition.requires_grad or known_mask.requires_grad:
        raise ValueError('Existing x0 condition must already be detached')
    return torch.where(known_mask, torch.zeros_like(condition), condition)


def load_experimental_class():
    # Not invoked by the source/tensor-only CPU checks. Future full-model use needs a separate plan.
    import models.transformer as production
    namespace = dict(vars(production))
    if '_c010_suppress_known_expression_feature' in namespace:
        raise RuntimeError('Unexpected helper name collision')
    namespace['_c010_suppress_known_expression_feature'] = suppress_known_expression_feature
    exec(compile(method_unit(), PRODUCTION+':C010_KNOWN_ONLY', 'exec'), namespace)
    return type('C010KnownExpressionInputUniDiffuser', (production.UniDiffuser,),
                {'_forward_impl': namespace['_forward_impl'], 'experimental_known_expression_route': None})
