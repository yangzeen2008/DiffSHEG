"""C7 archive-loader namespace seam, preserving all original loader operations.

Only the local preparation-helper allowlist changes. Each allowed live helper
must have its exact workspace path and SHA. Neural modules still resolve to
the bound archive; unknown live utils and preloaded neural modules are denied.
"""
import ast
import copy
import hashlib
from pathlib import Path
import sys

from utils import c010_auxiliary_bundle_real_backend_v1 as B

ROOT = Path(__file__).resolve().parents[1]
HELPERS = {
    'utils.c010_auxiliary_bundle_prepare_v1': 'f2c75adbb69e78359b72da035e6bdbb4d02828132ae12b39a110ce73d266a1a3',
    'utils.c010_auxiliary_bundle_real_backend_v1': '1acf2fa0c871385bbdfa81c04c4309fbd6cbd11ea800ce396f6954bd1db5d788',
    'utils.c010_auxiliary_group_c7_v1': 'f7a1dc68e815bd9634dbb740b4076573ab99aefed5d8910499016093ded2e3aa',
    'utils.c010_arm_screen_gate': 'd226d9ce270b9239ec238c245959238e68b67a581f2ef0f136692ce9362d18f2',
    'utils.c010_arm_screen_metrics': '278477b6feac653cad1d4546f6f7fa3c9315e6dbc4f45d6970eb541f1ae1c074',
    'utils.c010_es_control_driver': '97a1e45dc5825e50720ea8a8ef621bcb764c7fe4ef2a955103249a65b1d3b610',
    'utils.c010_es_control_evaluation': '2378ea8fb06bd62ede5692a4a353794e124b0552200496f1ffa9a43e99816a17',
    'utils.c010_auxiliary_bundle_quality_v1': '8f951d53ab6b3476627f093258118c571e1c2bcc8b848208af7984accade659f',
    'utils.c010_c7_quality_join_v1': 'd1dcb6cb5269e559e9d3a4d5d17f588d1c4a138cd5c0bd63405f1937150305fd',
}


def checked_helpers():
    loaded = {name for name in sys.modules if name == 'utils' or name.startswith('utils.')}
    B.require(loaded <= {'utils'} | set(HELPERS), 'Unknown live C7 helper module')
    B.require(list(sys.modules['utils'].__path__) == [str(ROOT/'utils')], 'Original local helper package path')
    for name in loaded - {'utils'}:
        expected = ROOT/(name.replace('.', '/')+'.py')
        actual = Path(sys.modules[name].__file__).resolve()
        B.require(actual == expected and hashlib.sha256(actual.read_bytes()).hexdigest() == HELPERS[name],
                  'Exact live C7 helper path and SHA: '+name)
    return {'utils'} | set(HELPERS)


def loader_method():
    raw = Path(B.__file__).read_bytes()
    B.require(hashlib.sha256(raw).hexdigest() == HELPERS[B.__name__], 'Original archive loader source')
    tree = ast.parse(raw.decode('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RealBackend')
    before = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_install_archive')
    after = copy.deepcopy(before)
    slots = [n for n in after.body if isinstance(n, ast.Assign) and
             len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'allowed']
    B.require(len(slots) == 1 and ast.unparse(slots[0].value) ==
              "{'utils', 'utils.c010_auxiliary_bundle_prepare_v1', __name__}", 'One original allowlist slot')
    old_value = copy.deepcopy(slots[0].value)
    slots[0].value = ast.parse('checked_helpers()', mode='eval').body
    masked = copy.deepcopy(after)
    next(n for n in masked.body if isinstance(n, ast.Assign) and
         isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'allowed').value = old_value
    B.require(ast.dump(before) == ast.dump(masked), 'Only helper allowlist changed in archive loader')
    namespace = dict(vars(B), checked_helpers=checked_helpers)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[after], type_ignores=[])),
                 'C7_bound_archive_helper_allowlist_only', 'exec'), namespace)
    return namespace['_install_archive']


def install_archive(backend):
    return loader_method()(backend)
