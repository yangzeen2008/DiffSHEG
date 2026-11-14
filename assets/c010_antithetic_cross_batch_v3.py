"""One cross-recording batch: change bank selection/identity only, not math.

Retains the accepted v2 phase check and all old source files. No activation is
issued by import. Common noise/t/other seeds isolate the batch change.
"""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace

from assets import c010_antithetic_observer_v1 as O
from assets import c010_antithetic_provenance_v1 as P
from assets import c010_antithetic_nine_term_adapter_v1 as A
from assets import c010_antithetic_owned_worker_v1 as W
from assets import c010_antithetic_post_restore_phase_v2 as F
from assets import c010_antithetic_one_shot_bridge_v2 as Previous

B=Previous.B
ROOT=B.ROOT
INDICES=tuple(range(1605,1621))
POSITIONS=(16,32)
PATHS=B.Paths(ROOT/'logs/c010_antithetic_cross_batch_CPU_20261107_v3',
    ROOT/'logs/c010_antithetic_activation_20261107_cross_batch_v3',
    ROOT/'logs/c010_antithetic_observation_real_20261107_cross_batch_v3',
    'c010_antithetic_E9_nine_cross_batch_20261107_single_v3')
ENTRY=ROOT/'assets/c010_antithetic_cross_batch_entry_v3.py'
MANIFEST=ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/selected_bank_export_manifest_v1.json'
ADMISSION_EVIDENCE=PATHS.prep/'new_selection_checks_v1.json'
BASELINE_EVIDENCE=ROOT/'logs/c010_antithetic_real_v2_readback_CPU_20261107_v1/completion_v1.json'


def _tree(module):
    old,_=B.prepared(B.PATHS)
    row=next(r for r in old['runtime_source_bindings'] if Path(r['path']).resolve()==Path(module.__file__).resolve())
    return ast.parse(B.checked(row,module.__file__).read_text(encoding='utf-8'))


def _compile(node,namespace):
    scope=dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 '<cross-recording-selection-only>','exec'),scope)
    return scope[node.name]


def _replace_indices(node):
    before=copy.deepcopy(node)
    calls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and ast.unparse(n)=='range(664, 680)']
    O.require(len(calls)==1,'One exact exposed-batch index seam')
    calls[0].args=[ast.Constant(1605),ast.Constant(1621)]
    masked=copy.deepcopy(node)
    call=next(n for n in ast.walk(masked) if isinstance(n,ast.Call) and ast.unparse(n)=='range(1605, 1621)')
    call.args=[ast.Constant(664),ast.Constant(680)]
    O.require(ast.dump(masked)==ast.dump(before),'Only the expected batch indices changed')
    return node


def numerical_contract():
    node=next(n for n in _tree(O).body if isinstance(n,ast.FunctionDef) and n.name=='disabled_contract')
    return _compile(_replace_indices(node),vars(O))()


def _bank_reader_type():
    cls=next(n for n in _tree(P).body if isinstance(n,ast.ClassDef) and n.name=='BoundPayloads')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='read_bank')
    before=copy.deepcopy(node)
    node=_replace_indices(node)
    slices=[n for n in ast.walk(node) if isinstance(n,ast.Subscript) and isinstance(n.slice,ast.Slice) and
            n.slice.lower is None and isinstance(n.slice.upper,ast.Constant) and n.slice.upper.value==16]
    O.require(len(slices)==1,'One exact batch array selection')
    slices[0].slice.lower=ast.Constant(16);slices[0].slice.upper=ast.Constant(32)
    masked=copy.deepcopy(node)
    for n in ast.walk(masked):
        if isinstance(n,ast.Call) and ast.unparse(n)=='range(1605, 1621)':n.args=[ast.Constant(664),ast.Constant(680)]
        if (isinstance(n,ast.Subscript) and isinstance(n.slice,ast.Slice) and
                ast.unparse(n.slice)=='16:32'):n.slice.lower=None;n.slice.upper=ast.Constant(16)
    O.require(ast.dump(masked)==ast.dump(before),'Only bank positions and their expected identities changed')
    return type('CrossBatchBoundPayloads',(P.BoundPayloads,),{'read_bank':_compile(node,vars(P))})


def _adapter_type():
    node=next(n for n in _tree(A).body if isinstance(n,ast.ClassDef) and n.name=='RestoredNineTermAdapter')
    return _compile(_replace_indices(node),vars(A))


CrossBatchAdapter=_adapter_type()


def worker_namespace():
    observer=SimpleNamespace(**{**vars(O),'disabled_contract':numerical_contract})
    worker=SimpleNamespace(**{**vars(W),'O':observer,'BoundPayloads':_bank_reader_type()})
    tree=_tree(W)
    cold=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='restored_adapter')
    before=copy.deepcopy(cold)
    slots=[n for n in ast.walk(cold) if isinstance(n,ast.ImportFrom) and
           n.module=='assets.c010_antithetic_nine_term_adapter_v1']
    O.require(len(slots)==1 and ast.unparse(slots[0])==
        'from assets.c010_antithetic_nine_term_adapter_v1 import RestoredNineTermAdapter','One exact adapter import')
    slots[0].module='assets.c010_antithetic_cross_batch_v3'
    slots[0].names=[ast.alias(name='CrossBatchAdapter',asname='RestoredNineTermAdapter')]
    masked=copy.deepcopy(cold)
    slot=next(n for n in ast.walk(masked) if isinstance(n,ast.ImportFrom) and n.module=='assets.c010_antithetic_cross_batch_v3')
    slot.module='assets.c010_antithetic_nine_term_adapter_v1';slot.names=[ast.alias(name='RestoredNineTermAdapter',asname=None)]
    O.require(ast.dump(masked)==ast.dump(before),'Only the batch-asserting adapter import changed in cold restoration')
    worker.restored_adapter=_compile(cold,vars(worker))
    # The accepted phase factory uses this private worker namespace, whose only
    # changed scientific metadata is the batch contract and bank reader.
    raw=Path(F.__file__).read_text(encoding='utf-8')
    phase=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='compile_candidate')
    worker.compile_owned_body=_compile(phase,{**vars(F),'W':worker})
    child=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_child_body')
    return _compile(child,vars(worker)),observer


def candidate_child_body(grant,refs,root):
    child,_=worker_namespace()
    return child(grant,refs,root)


def namespace():
    _,observer=worker_namespace()
    old=Previous.namespace()
    supervisor=SimpleNamespace(**{**vars(B.S),'disabled_contract':numerical_contract})
    nodes=[copy.deepcopy(n) for n in _tree(B).body if isinstance(n,ast.FunctionDef)]
    original=copy.deepcopy(nodes)
    for fn in nodes:
        if fn.name=='prepared':
            slots=[n for n in ast.walk(fn) if isinstance(n,ast.Constant) and n.value=='assets/c010_antithetic_one_shot_entry_v1.py']
            O.require(len(slots)==1,'Exact cross-batch entry identity')
            slots[0].value='assets/c010_antithetic_cross_batch_entry_v3.py'
        if fn.name=='dispatch_child':
            slots=[n for n in ast.walk(fn) if isinstance(n,ast.ImportFrom) and n.module=='assets.c010_antithetic_owned_worker_v1']
            O.require(len(slots)==1,'Exact cross-batch child routing seam')
            slots[0].module='assets.c010_antithetic_cross_batch_v3'
            slots[0].names=[ast.alias(name='candidate_child_body',asname='_child_body')]
    masked=copy.deepcopy(nodes)
    for fn in masked:
        for n in ast.walk(fn):
            if isinstance(n,ast.Constant) and n.value=='assets/c010_antithetic_cross_batch_entry_v3.py':n.value='assets/c010_antithetic_one_shot_entry_v1.py'
            if isinstance(n,ast.ImportFrom) and n.module=='assets.c010_antithetic_cross_batch_v3':
                n.module='assets.c010_antithetic_owned_worker_v1';n.names=[ast.alias(name='_child_body',asname=None)]
    O.require(all(ast.dump(a)==ast.dump(b) for a,b in zip(masked,original)),'Only bridge identity and child route changed')
    ns=dict(vars(B),O=observer,S=supervisor,PATHS=PATHS,RUN_ID=PATHS.run_id,
        RUNTIME_SOURCES=old['RUNTIME_SOURCES']+(Path(__file__).resolve(),ENTRY),
        PRIOR_EVIDENCE=old['PRIOR_EVIDENCE']+(BASELINE_EVIDENCE,ADMISSION_EVIDENCE))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),
                 '<cross-batch-independent-bridge>','exec'),ns)
    return ns


def owner_main():return namespace()['owner_main']()
def child_main(output):return namespace()['child_main'](output)
