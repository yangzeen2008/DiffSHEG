"""New scoped production bridge; inactive without separately issued records.

No old literal switch or module is changed. Numerical/control bodies remain
private copies; only admission and the child bootstrap/worker import differ.
"""
import ast
import copy
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_c7_runtime_v2 as Previous
from assets import c010_c7_one_shot_admission_v1 as A

R=Previous.Previous.R
for _name in ('read_json','require','checked','digest','observe_tree','stop_known',
              'BoundedBootstrapSink','PipePump','_owned_exit_observation'):
    globals()[_name]=getattr(R,_name)
closed_gate=A.closed_gate


def runtime_namespace(plan):
    ns,audits=Previous.runtime_namespace(plan)
    ns['closed_gate']=A.closed_gate
    raw=Path(Previous.Previous.__file__).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==
        'f54a85ff2a9a501d71a167dc59401cfba0fd354747bc6c2923df9a3b5c4673ef','Pinned C7 child control source')
    factory=next(n for n in ast.parse(raw.decode('utf-8')).body
                 if isinstance(n,ast.FunctionDef) and n.name=='runtime_namespace')
    original=next(n for n in factory.body if isinstance(n,ast.FunctionDef) and n.name=='dispatch_child')
    adapted=copy.deepcopy(original)
    old_gate=copy.deepcopy(adapted.body[0])
    require('C7_CHILD_SOURCE_ONLY_NO_ACTIVATION' in ast.unparse(old_gate),'Exact child bootstrap slot')
    adapted.body[0]=ast.parse('admission_child_bootstrap()').body[0]
    imports=[n for n in ast.walk(adapted) if isinstance(n,ast.ImportFrom)
             and n.module=='assets.c010_c7_execution_backend_v1']
    require(len(imports)==1,'One C7 worker import slot')
    imports[0].module='assets.c010_c7_execution_backend_v2'
    masked=copy.deepcopy(adapted);masked.body[0]=old_gate
    next(n for n in ast.walk(masked) if isinstance(n,ast.ImportFrom)
         and n.module=='assets.c010_c7_execution_backend_v2').module='assets.c010_c7_execution_backend_v1'
    require(ast.dump(masked)==ast.dump(original),'All non-admission child routing nodes unchanged')
    globals_=dict(ns['child_main'].__globals__,namespace=ns,admission_child_bootstrap=A.child_bootstrap)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[adapted],type_ignores=[])),
                 'C7_one_shot_bound_child_admission_only','exec'),globals_)
    ns['child_main']=globals_['dispatch_child']
    return ns,audits+[dict(node='one_shot_dispatch',admission_and_worker_import_only=True)]


def owner_main(plan,permit):
    A.closed_gate(plan,permit)
    ns,_=runtime_namespace(plan)
    return ns['owner_main'](plan,permit)


def child_main():
    plan,_=A.child_bootstrap()  # Missing current authorization stops before factory/HELLO/model work.
    ns,_=runtime_namespace(plan)
    return ns['child_main']()


if __name__=='__main__':
    require(sys.argv[1:]==['--child'],'Only a separately claimed owner may request child transport')
    child_main()
