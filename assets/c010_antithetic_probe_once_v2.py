"""Independent prepared identity fix; never retry or mutate consumed v1.

Same owner/child code objects, fixed scope/deadlines and numerical body as v1.
Only the new identity provider, entry path and two explicit source bindings
are substituted in private globals. No activation is created on import.
"""
import copy
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from assets import c010_antithetic_probe_once_v1 as B
from assets.c010_antithetic_probe_identity_v2 import ClosedIdentityV2Lease
from assets.c010_antithetic_probe_services_v1 import canonical_sha

NEW_SOURCES = ('assets/c010_antithetic_probe_identity_v2.py', 'assets/c010_antithetic_probe_once_v2.py')


class NewWorkerLease(ClosedIdentityV2Lease):
    def __init__(self, grant, contract):
        super().__init__(grant,contract)
        self._bind_new_worker()


def validate_v2(context, definition):
    projected = copy.deepcopy(definition)
    for relative in NEW_SOURCES:
        B.require(projected['source_bindings'].pop(relative,None) == B.binding(ROOT/relative)['sha256'],
                  'Explicit independent v2 source binding')
        path=str(ROOT/relative)
        B.require(path in projected['read_files'],'Only required v2 code may extend reads')
        projected['read_files'].remove(path)
    previous = copy.deepcopy(context)
    previous['definition_sha256']=canonical_sha(projected)
    B.validate_activation(previous,projected)
    B.require(context['definition_sha256']==canonical_sha(definition),'Exact independent v2 definition')


def namespace():
    ns=dict(vars(B),ProbeLease=NewWorkerLease,validate_activation=validate_v2,__file__=str(Path(__file__).resolve()))
    for name in ('owner','child'):
        original=getattr(B,name)
        fn=types.FunctionType(original.__code__,ns,name,original.__defaults__,original.__closure__)
        fn.__kwdefaults__=copy.copy(original.__kwdefaults__)
        ns[name]=fn
    return ns


if __name__=='__main__':
    B.require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact independent v2 mode')
    namespace()['owner' if sys.argv[1]=='--owner' else 'child'](sys.argv[2])
