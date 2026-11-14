"""Disabled candidate: after restoration check runtime caps, not admission floors.

Preserves v1, its consumed attempt and every original numerical body. No issuer,
entry, new activation, model loading or retry is provided here.
"""
import ast
import copy
import hashlib
from pathlib import Path

from assets import c010_antithetic_owned_worker_v1 as W

WORKER_SHA='7105001dee44b11ddd2301dd6dfad35148682cb596300771073d2e7f5a92a4e1'


def compile_candidate(role_guard):
    raw=Path(W.__file__).read_bytes()
    W.O.require(hashlib.sha256(raw).hexdigest()==WORKER_SHA,'Original consumed worker source')
    original=next(n for n in ast.parse(raw.decode()).body if isinstance(n,ast.FunctionDef) and n.name=='compile_owned_body')
    node=copy.deepcopy(original)
    # Adapt the private AST factory, not the bound original module or registry.
    masked_at=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and
                   len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='masked')
    edit=ast.parse('''
admission_slots = [i for i,n in enumerate(after.body) if isinstance(n,ast.Expr) and
    isinstance(n.value,ast.Call) and ast.unparse(n.value.func) == 'budget.check' and
    len(n.value.keywords) == 1 and n.value.keywords[0].arg == 'preflight' and
    isinstance(n.value.keywords[0].value,ast.Constant) and n.value.keywords[0].value.value is True]
O.require(len(admission_slots) == 1, 'One original post-restoration admission recheck')
admission_index = admission_slots[0]
original_admission = copy.deepcopy(after.body[admission_index])
after.body[admission_index].value.keywords = []
''').body
    node.body[masked_at:masked_at]=edit
    compare_at=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Expr) and
        isinstance(n.value,ast.Call) and any(isinstance(a,ast.Constant) and
        a.value=='All numerical/transaction/control AST outside named seams identical' for a in n.value.args))
    node.body[compare_at:compare_at]=ast.parse('masked.body[admission_index] = original_admission').body
    # Ensure the AST factory itself changed only at the two explicitly added seams.
    masked_factory=copy.deepcopy(node)
    del masked_factory.body[compare_at:compare_at+1]
    del masked_factory.body[masked_at:masked_at+len(edit)]
    W.O.require(ast.dump(masked_factory)==ast.dump(original),'Only new phase-check adaptation and its reverse mask')
    namespace=dict(vars(W))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 '<candidate-post-restore-phase>', 'exec'),namespace)
    return namespace['compile_owned_body'](role_guard)


def compiled_candidate_child_body():
    raw=Path(W.__file__).read_bytes()
    W.O.require(hashlib.sha256(raw).hexdigest()==WORKER_SHA,'Original cold child source')
    node=next(n for n in ast.parse(raw.decode()).body if isinstance(n,ast.FunctionDef) and n.name=='_child_body')
    ns=dict(vars(W),compile_owned_body=compile_candidate)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<candidate-child-namespace-only>','exec'),ns)
    return ns['_child_body']


def child_main(*args,**kwargs):
    raise RuntimeError('POST_RESTORE_PHASE_CANDIDATE_ONLY_NO_ACTIVATION_OR_RETRY')
