"""Independent source-byte preparation; no retry of consumed v1/v2/v3.

Same zero-update owner/child/body, v2 identity and v3 IO, new cold read seam.
"""
import copy
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from assets import c010_antithetic_probe_once_v3 as V3
from assets.c010_antithetic_probe_source_v4 import ClosedSourceV4Factory
from assets.c010_antithetic_probe_services_v1 import canonical_sha

NEW_SOURCES = ('assets/c010_antithetic_probe_source_v4.py', 'assets/c010_antithetic_probe_once_v4.py')


def validate_v4(context, definition):
    projected = copy.deepcopy(definition)
    for relative in NEW_SOURCES:
        V3.V2.B.require(projected['source_bindings'].pop(relative, None) == V3.V2.B.binding(ROOT/relative)['sha256'],
                        'Explicit independent v4 source binding')
        path = str(ROOT/relative)
        V3.V2.B.require(path in projected['read_files'], 'Only required v4 code may extend reads')
        projected['read_files'].remove(path)
    previous = copy.deepcopy(context)
    previous['definition_sha256'] = canonical_sha(projected)
    V3.validate_v3(previous, projected)
    V3.V2.B.require(context['definition_sha256'] == canonical_sha(definition), 'Exact independent v4 definition')


def namespace():
    ns = dict(V3.namespace(), validate_activation=validate_v4, __file__=str(Path(__file__).resolve()))
    original = V3.V2.B.P._owned_body
    body = types.FunctionType(original.__code__, dict(original.__globals__, ColdArmFactory=ClosedSourceV4Factory),
                              original.__name__, original.__defaults__, original.__closure__)
    ns['P'] = types.SimpleNamespace(_owned_body=body)
    for name in ('owner', 'child'):
        original = getattr(V3.V2.B, name)
        fn = types.FunctionType(original.__code__, ns, name, original.__defaults__, original.__closure__)
        fn.__kwdefaults__ = copy.copy(original.__kwdefaults__)
        ns[name] = fn
    return ns


if __name__ == '__main__':
    V3.V2.B.require(len(sys.argv) == 3 and sys.argv[1] in ('--owner', '--child'), 'Exact independent v4 mode')
    namespace()['owner' if sys.argv[1] == '--owner' else 'child'](sys.argv[2])
