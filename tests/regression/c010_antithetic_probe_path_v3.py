"""New CPU regression for the observed SciPy bytes-path failure only.

No research role, model, dataset, weights, Torch or GPU. Audit hooks are
process-local and not an OS sandbox. Run once in its own CPU interpreter.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets.c010_antithetic_probe_path_v3 import ProbeIOV3


class FixtureLease:
    def __init__(self, root): self.contract = {'root': str(root)}
    def check(self, action):
        assert action == 'FILESYSTEM'


def main():
    started = time.monotonic()
    root = ROOT/'logs/c010_antithetic_probe_path_CPU_20261107_v3'
    root.mkdir(exist_ok=False)
    policy = ProbeIOV3(FixtureLease(root), code_roots=(sys.prefix, sys.base_prefix))
    owned = root/'temporary-bytes.txt'
    # All three concrete forms have exactly the same permissions.
    for form in (str(owned), os.fsencode(owned), owned):
        policy.authorize_open(form, 'xb', os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    denied = []
    cases = [
        (os.fsencode(root.parent/'outside.txt'), 'w', os.O_WRONLY),
        (os.fsencode(root/'sealed'/'item.txt'), 'r', 0),
        (os.fsencode(Path(sys.prefix)/'unselected.tar'), 'r', 0),
        (os.fsencode(root/'trained.tar'), 'wb', os.O_WRONLY),
    ]
    for path, mode, flags in cases:
        try: policy.authorize_open(path, mode, flags)
        except PermissionError: denied.append('path')
        else: raise AssertionError('Boundary widened')
    policy.sealed.add(owned)
    try: policy.authorize_open(os.fsencode(owned), 'wb', os.O_WRONLY)
    except PermissionError: denied.append('published')
    else: raise AssertionError('Published evidence writable')
    try: policy.audit('open', (99, 'r', 0))
    except PermissionError: denied.append('descriptor')
    else: raise AssertionError('Descriptor permissions widened')
    assert len(denied) == 6
    # Exercise the actual tempfile/SciPy import under the actual installed hook.
    policy.install()
    fd, name = tempfile.mkstemp(prefix=b'c010_bytes_', suffix=b'.tmp')
    os.close(fd)
    assert isinstance(name, bytes) and Path(os.fsdecode(name)).resolve().is_relative_to(root)
    os.unlink(name)
    import scipy.stats
    assert 'scipy.stats._unuran.unuran_wrapper' in sys.modules
    assert 'torch' not in sys.modules
    result = dict(status='PASS_NEW_BYTES_PATH_AND_REAL_SCIPY_IMPORT_CPU_ONLY',
                  concrete_path_forms=3, denied_boundary_cases=len(denied),
                  bytes_mkstemp_and_remove=True, real_scipy_stats_import=True,
                  scipy_version=sys.modules['scipy'].__version__, Torch_imported=False,
                  research_roles=0, model_calls=0, VJPs=0, updates=0,
                  generation=0, quality_scores=0, automatic_retry=False, queue=[],
                  elapsed_seconds=time.monotonic()-started,
                  policy='Python audit only; no OS sandbox claim')
    with (root/'result_v1.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
