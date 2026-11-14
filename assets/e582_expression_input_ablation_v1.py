"""Independent, parameter-preserving FM input ablation; production files stay frozen."""
import ast
import copy
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION = 'models/transformer.py'
EXPECTED_SHA256 = '71523cfd8e7fcfdb2ca9331a5b4905f3598cf76ff33fdcddd14974a07a50f0df'


def method_unit():
    raw = (ROOT / PRODUCTION).read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA256:
        raise RuntimeError('Production model changed; this independent ablation needs review')
    tree = ast.parse(raw.decode('utf8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'UniDiffuser')
    original = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_forward_impl')
    method = copy.deepcopy(original)
    target = ast.dump(ast.parse('audio_emb = torch.cat((audio_emb, expr_cond), dim=-1)').body[0], include_attributes=False)
    indexes = [i for i, n in enumerate(method.body) if ast.dump(n, include_attributes=False) == target]
    if len(indexes) != 1:
        raise RuntimeError('Expected exactly one direct expression-to-gesture concatenation')
    replacement = ast.parse("""
if self.experimental_expression_route == 'zero':
    expr_cond = torch.zeros_like(expr_cond)
""").body
    index = indexes[0]
    method.body[index:index] = replacement
    guard = ast.parse("""
if self.experimental_expression_route not in ('enabled', 'zero'):
    raise ValueError('Explicit enabled/zero experimental expression route required')
if sqrt_alphas is not None:
    raise ValueError('This isolated ablation supports Flow Matching only')
""").body
    method.body[:0] = guard
    # Remove exactly our two guards and single zero-input branch: every other AST node is production.
    restored = copy.deepcopy(method)
    del restored.body[:len(guard)]
    del restored.body[index:index+len(replacement)]
    if ast.dump(restored, include_attributes=False) != ast.dump(original, include_attributes=False):
        raise RuntimeError('Changes beyond the declared experimental input ablation')
    unit = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    return unit


def load_experimental_class():
    # Lazy: source validation and protocol preparation need no Torch/model imports.
    import models.transformer as production
    namespace = dict(vars(production))
    exec(compile(method_unit(), PRODUCTION + ':E582', 'exec'), namespace)
    return type('E582ExpressionInputUniDiffuser', (production.UniDiffuser,),
                {'_forward_impl': namespace['_forward_impl'], 'experimental_expression_route': None})
