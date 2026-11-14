"""Default-closed C7 runtime; only worker import points to namespace-safe v2."""
import ast
import copy
import hashlib
from pathlib import Path

from assets import c010_c7_runtime_v1 as Previous

LIVE_C7_RUNTIME_ENABLED=False


def runtime_namespace(protocol):
    namespace,audits=Previous.runtime_namespace(protocol)
    raw=Path(Previous.__file__).read_bytes()
    Previous.R.require(hashlib.sha256(raw).hexdigest()==
        'f54a85ff2a9a501d71a167dc59401cfba0fd354747bc6c2923df9a3b5c4673ef','Original C7 runtime source')
    factory=next(n for n in ast.parse(raw.decode('utf-8')).body
                 if isinstance(n,ast.FunctionDef) and n.name=='runtime_namespace')
    before=next(n for n in factory.body if isinstance(n,ast.FunctionDef) and n.name=='dispatch_child')
    after=copy.deepcopy(before)
    imports=[n for n in ast.walk(after) if isinstance(n,ast.ImportFrom)
             and n.module=='assets.c010_c7_execution_backend_v1']
    Previous.R.require(len(imports)==1,'Single C7 worker backend import')
    imports[0].module='assets.c010_c7_execution_backend_v2'
    masked=copy.deepcopy(after)
    next(n for n in ast.walk(masked) if isinstance(n,ast.ImportFrom)
         and n.module=='assets.c010_c7_execution_backend_v2').module='assets.c010_c7_execution_backend_v1'
    Previous.R.require(ast.dump(masked)==ast.dump(before),'Only the worker backend import changed')
    globals_=dict(vars(Previous),namespace=namespace,LIVE_C7_RUNTIME_ENABLED=False)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[after],type_ignores=[])),
                 'C7_v2_worker_import_only','exec'),globals_)
    namespace['child_main']=globals_['dispatch_child']
    return namespace,audits+[dict(node='dispatch_child',worker_import_only=True,compiled_body_not_executed=True)]


def owner_main(plan,permit):
    Previous.closed_gate(plan,permit)
    namespace,_=runtime_namespace(plan)
    return namespace['owner_main'](plan,permit)


def child_main():
    Previous.closed_gate()


if __name__=='__main__':
    Previous.closed_gate()
