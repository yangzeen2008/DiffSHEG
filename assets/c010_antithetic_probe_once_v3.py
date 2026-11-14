"""Separately prepared path fix; consumed v1/v2 attempts stay immutable.

Same owner/child numerical code and bounds, v2 identity, v3 path normalization.
Import does not activate a role, create an output root or start a process.
"""
import copy
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from assets import c010_antithetic_probe_once_v2 as V2
from assets.c010_antithetic_probe_path_v3 import ClosedPathV3Services
from assets.c010_antithetic_probe_services_v1 import canonical_sha

NEW_SOURCES = ('assets/c010_antithetic_probe_path_v3.py', 'assets/c010_antithetic_probe_once_v3.py')


def validate_v3(context, definition):
    projected = copy.deepcopy(definition)
    for relative in NEW_SOURCES:
        V2.B.require(projected['source_bindings'].pop(relative, None) == V2.B.binding(ROOT/relative)['sha256'],
                     'Explicit independent v3 source binding')
        path = str(ROOT/relative)
        V2.B.require(path in projected['read_files'], 'Only required v3 code may extend reads')
        projected['read_files'].remove(path)
    previous = copy.deepcopy(context)
    previous['definition_sha256'] = canonical_sha(projected)
    V2.validate_v2(previous, projected)
    V2.B.require(context['definition_sha256'] == canonical_sha(definition), 'Exact independent v3 definition')


def namespace():
    ns = dict(V2.namespace(), ProbeServices=ClosedPathV3Services,
              validate_activation=validate_v3, __file__=str(Path(__file__).resolve()))
    for name in ('owner', 'child'):
        original = getattr(V2.B, name)
        fn = types.FunctionType(original.__code__, ns, name, original.__defaults__, original.__closure__)
        fn.__kwdefaults__ = copy.copy(original.__kwdefaults__)
        ns[name] = fn
    return ns


if __name__ == '__main__':
    V2.B.require(len(sys.argv) == 3 and sys.argv[1] in ('--owner', '--child'), 'Exact independent v3 mode')
    namespace()['owner' if sys.argv[1] == '--owner' else 'child'](sys.argv[2])
