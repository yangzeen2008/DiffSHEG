"""Preserve archived UTF-8 source bytes across cold-factory text conversion.

No numerical imports or execution. The existing source SHA checks remain
unchanged; only the identified universal-newline read is replaced.
"""
import ast
from contextlib import contextmanager
import copy
from pathlib import Path

from assets import c010_antithetic_pair_cold_v1 as C


def compile_factory_body():
    tree = ast.parse(Path(C.__file__).read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ColdArmFactory')
    original = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_open_body')
    modified = copy.deepcopy(original)
    slots = [n for n in ast.walk(modified) if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'text']
    C.require(len(slots) == 1, 'One archived source-text read seam')
    old = copy.deepcopy(slots[0].value)
    expected = ast.parse("{n: p.read_text(encoding='utf-8') for n, p in paths.items()}", mode='eval').body
    C.require(ast.dump(old) == ast.dump(expected), 'Exact original newline-normalizing expression')
    slots[0].value = ast.parse("{n: p.read_bytes().decode('utf-8') for n, p in paths.items()}", mode='eval').body
    masked = copy.deepcopy(modified)
    next(n for n in ast.walk(masked) if isinstance(n, ast.Assign) and len(n.targets) == 1
         and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'text').value = old
    C.require(ast.dump(masked) == ast.dump(original), 'All operations outside byte-preserving read unchanged')
    modified.decorator_list = []
    ns = dict(vars(C))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[modified], type_ignores=[])),
                 '<independent-byte-preserving-cold-factory>', 'exec'), ns)
    return ns['_open_body']


class ClosedSourceV4Factory(C.ColdArmFactory):
    _open_body = contextmanager(compile_factory_body())

