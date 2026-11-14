"""New independent prepared attempt; v1 remains consumed and unchanged.

Only the entry identity, fixed-source set and candidate child route differ.
No activation issuer or automatic retry is installed.
"""
import ast
import copy
from pathlib import Path

from assets import c010_antithetic_one_shot_bridge_v1 as B
from assets import c010_antithetic_post_restore_phase_v2 as V

ROOT=B.ROOT
PATHS=B.Paths(ROOT/'logs/c010_antithetic_one_shot_CPU_20261107_v2',
              ROOT/'logs/c010_antithetic_activation_20261107_single_v2',
              ROOT/'logs/c010_antithetic_observation_real_20261107_single_v2',
              'c010_antithetic_E9_nine_20261107_single_v2')
EXTRA_SOURCES=(Path(__file__).resolve(),ROOT/'assets/c010_antithetic_one_shot_entry_v2.py',
               ROOT/'assets/c010_antithetic_post_restore_phase_v2.py')
PRIOR=ROOT/'logs/c010_antithetic_post_restore_phase_CPU_20261107_v2/fixture_result_v1.json'


def candidate_child_body(grant,refs,root):
    return V.compiled_candidate_child_body()(grant,refs,root)


def namespace():
    prior,_=B.prepared(B.PATHS)
    pin=next(row for row in prior['runtime_source_bindings'] if Path(row['path']).resolve()==Path(B.__file__).resolve())
    source=B.checked(pin,B.__file__).read_text(encoding='utf-8')
    tree=ast.parse(source)
    nodes=[copy.deepcopy(n) for n in tree.body if isinstance(n,ast.FunctionDef)]
    changes=[]
    for fn in nodes:
        if fn.name=='prepared':
            constants=[n for n in ast.walk(fn) if isinstance(n,ast.Constant) and
                       n.value=='assets/c010_antithetic_one_shot_entry_v1.py']
            B.O.require(len(constants)==1,'One exact entry source identity')
            constants[0].value='assets/c010_antithetic_one_shot_entry_v2.py'
            changes.append('entry_identity')
        if fn.name=='dispatch_child':
            imports=[n for n in ast.walk(fn) if isinstance(n,ast.ImportFrom) and
                     n.module=='assets.c010_antithetic_owned_worker_v1']
            B.O.require(len(imports)==1 and ast.unparse(imports[0])==
                        'from assets.c010_antithetic_owned_worker_v1 import _child_body','One exact cold-child seam')
            imports[0].module='assets.c010_antithetic_one_shot_bridge_v2'
            imports[0].names=[ast.alias(name='candidate_child_body',asname='_child_body')]
            changes.append('candidate_child_route')
    masked=copy.deepcopy(nodes)
    for fn in masked:
        for n in ast.walk(fn):
            if isinstance(n,ast.Constant) and n.value=='assets/c010_antithetic_one_shot_entry_v2.py':
                n.value='assets/c010_antithetic_one_shot_entry_v1.py'
            if isinstance(n,ast.ImportFrom) and n.module=='assets.c010_antithetic_one_shot_bridge_v2':
                n.module='assets.c010_antithetic_owned_worker_v1';n.names=[ast.alias(name='_child_body',asname=None)]
    original=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    B.O.require(changes==['entry_identity','candidate_child_route'] and
        all(ast.dump(a)==ast.dump(b) for a,b in zip(masked,original)), 'Only two bridge identity/routing seams')
    ns=dict(vars(B),PATHS=PATHS,RUN_ID=PATHS.run_id,
        RUNTIME_SOURCES=B.RUNTIME_SOURCES+EXTRA_SOURCES,PRIOR_EVIDENCE=B.PRIOR_EVIDENCE+(PRIOR,))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),
                 '<independent-v2-observation-bridge>','exec'),ns)
    return ns


def owner_main():return namespace()['owner_main']()
def child_main(output):return namespace()['child_main'](output)
