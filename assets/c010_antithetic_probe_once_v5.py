"""Independent cuBLAS environment fix, no retry of consumed v4.

Set the original deterministic cuBLAS workspace in this process before the
owner launches a fresh worker, and again before child dispatch. No system or
user environment is changed; numerical code and deterministic flags remain.
"""
import copy
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from assets import c010_antithetic_probe_once_v4 as V4
from assets.c010_antithetic_probe_services_v1 import canonical_sha

NEW_SOURCES = ('assets/c010_antithetic_probe_once_v5.py',)


def configure_process_environment():
    # Called before either owner/child can import Torch or initialize CUDA.
    V4.V3.V2.B.require('torch' not in sys.modules, 'cuBLAS environment must precede Torch import')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def validate_v5(context, definition):
    projected = copy.deepcopy(definition)
    for relative in NEW_SOURCES:
        V4.V3.V2.B.require(projected['source_bindings'].pop(relative, None) == V4.V3.V2.B.binding(ROOT/relative)['sha256'],
                           'Explicit independent v5 source binding')
        path = str(ROOT/relative)
        V4.V3.V2.B.require(path in projected['read_files'], 'Only required v5 code may extend reads')
        projected['read_files'].remove(path)
    previous = copy.deepcopy(context)
    previous['definition_sha256'] = canonical_sha(projected)
    V4.validate_v4(previous, projected)
    V4.V3.V2.B.require(context['definition_sha256'] == canonical_sha(definition), 'Exact independent v5 definition')


def namespace():
    ns = dict(V4.namespace(), validate_activation=validate_v5, __file__=str(Path(__file__).resolve()))
    for name in ('owner', 'child'):
        original = getattr(V4.V3.V2.B, name)
        fn = types.FunctionType(original.__code__, ns, name, original.__defaults__, original.__closure__)
        fn.__kwdefaults__ = copy.copy(original.__kwdefaults__)
        ns[name] = fn
    return ns


if __name__ == '__main__':
    V4.V3.V2.B.require(len(sys.argv) == 3 and sys.argv[1] in ('--owner', '--child'), 'Exact independent v5 mode')
    configure_process_environment()
    namespace()['owner' if sys.argv[1] == '--owner' else 'child'](sys.argv[2])
