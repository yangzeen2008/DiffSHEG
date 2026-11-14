"""Current-owner stop scope and reuse of the already completed derived risk.

Input v2's STOP remains immutable; only the new owner's stop controls this
independent JSON role. Original physical/core/cost math is unchanged.
"""
import ast
import copy
import json
from pathlib import Path
import sys
import time

ENTRY_STARTED=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_half_switch_json_closure_v1 as J
from assets import consume_c010_auxiliary_bundle_quality_v1 as Original
R=J.R;M=J.M;V=J.V
PREP=ROOT/'logs/c010_half_switch_json_closure_CPU_20261108_v2'
OUT=ROOT/'logs/c010_half_switch_json_closure_real_LAN_20261108_once_v2'
INPUT=J.INPUT
ENTRY=Path(__file__).resolve()
CAPS=dict(J.CAPS)


def owned_consumer(input_root,output_root,role_check):
    from assets.c010_current_complete_metrics_decision_once_v1 import adapted_consumer
    Parent=adapted_consumer(input_root,output_root,role_check)
    check=M.compile_method(Original,'Consumer','check',
        {"self.root / 'STOP_REQUESTED'":"OUTPUT_ROOT / 'STOP_REQUESTED'"},dict(OUTPUT_ROOT=OUT))
    class CurrentOwner(Parent):
        def check(self):role_check(self);return check(self)
    return CurrentOwner


def decision_method():
    node=copy.deepcopy(next(n for n in ast.parse(Path(R.__file__).read_text('utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='decision'))
    first=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='Parent')
    imports=[copy.deepcopy(n) for n in node.body[:first] if isinstance(n,(ast.Import,ast.ImportFrom))]
    rest=copy.deepcopy(node.body[first:]);old_rest=copy.deepcopy(rest)
    edits=[]
    for block in rest:
        for n in ast.walk(block):
            if isinstance(n,ast.Call) and ast.unparse(n.func)=='adapted_consumer':
                n.func=ast.Name(id='owned_consumer',ctx=ast.Load());n.args[0]=ast.Name(id='INPUT',ctx=ast.Load());edits.append('current-owner/input')
            elif isinstance(n,ast.Call) and ast.unparse(n.func)=='Consumer':n.args[0]=ast.Name(id='INPUT',ctx=ast.Load());edits.append('input')
    masked=copy.deepcopy(rest)
    for block in masked:
        for n in ast.walk(block):
            if isinstance(n,ast.Call) and ast.unparse(n.func)=='owned_consumer':n.func=ast.Name(id='adapted_consumer',ctx=ast.Load());n.args[0]=ast.Name(id='OUT',ctx=ast.Load())
            elif isinstance(n,ast.Call) and ast.unparse(n.func)=='Consumer':n.args[0]=ast.Name(id='OUT',ctx=ast.Load())
    M.require(edits==['current-owner/input','input'] and ast.dump(ast.Module(body=masked,type_ignores=[]))==ast.dump(ast.Module(body=old_rest,type_ignores=[])),
              'Entire collect/compare/core/cost/shard/interaction body retained')
    # Only already-completed selected-risk generation is omitted; retain its
    # source/digest/bindings as a carried analysis, never recompute it.
    node.body=imports+J.ast.parse('plan=role.plan').body+rest
    ns=dict(vars(R),OUT=OUT,INPUT=INPUT,owned_consumer=owned_consumer)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<only-current-owner-stop-and-carried-derived-risk>','exec'),ns)
    return ns['decision']


manifest=M.clone(J.manifest,OUT=OUT)
role_init=M.clone(J.role_init,OUT=OUT,manifest=manifest)
Role=V._clone_class(J.Role,'FinalOnlyJSONRole',dict(OUT=OUT,CAPS=CAPS),{'__init__':role_init})
child=M.clone(R.child,OUT=OUT,Role=Role,decision=decision_method(),neural=J.no_neural)
initialize=M.clone(J.initialize,ENTRY_STARTED=ENTRY_STARTED,CAPS=CAPS)
Owner=V._clone_class(J.Owner,'FinalOnlyJSONOwner',dict(OUT=OUT,ENTRY=ENTRY,CAPS=CAPS),{'__init__':initialize})
owner_body=M.clone(J.owner,PREP=PREP,OUT=OUT,Owner=Owner,CAPS=CAPS)


def owner():
    plan=json.loads((PREP/'plan.json').read_text('utf-8'))
    risk=R.read(plan['carried_derived_risk']['row_index'])
    M.require(risk['rows']==14848 and risk['counts']['new_risk_root_calls']==0 and risk['counts']['derived_rows']==7424,
              'Complete previous derived risk, no repeats/new model observations')
    for row in plan['carried_derived_risk']['parts']:R.checked(row)
    owner_body()


if __name__=='__main__':
    M.require(sys.argv[1:] in (['--owner'],['--child']),'Only independent JSON role')
    if sys.argv[1]=='--owner':owner()
    else:child()
