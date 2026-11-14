"""New CPU-only check of early local cuBLAS setup and worker inheritance."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets.c010_antithetic_probe_once_v5 import configure_process_environment


def main():
    root = ROOT/'logs/c010_antithetic_probe_environment_CPU_20261107_v5'
    root.mkdir(exist_ok=False)
    before = dict(os.environ)
    child = None
    try:
        configure_process_environment()
        expected = dict(before, CUBLAS_WORKSPACE_CONFIG=':4096:8')
        assert dict(os.environ) == expected and 'torch' not in sys.modules
        # A fresh stdlib child receives the setting before any Torch import.
        command = "import json,os,sys; print(json.dumps({'workspace':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),'Torch_imported':'torch' in sys.modules}))"
        process = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', command],
                                 capture_output=True, text=True, timeout=10,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        assert process.returncode == 0
        child = json.loads(process.stdout)
        assert child == dict(workspace=':4096:8', Torch_imported=False)
        sentinel = object()
        sys.modules['torch'] = sentinel
        try:
            try: configure_process_environment()
            except Exception as error: assert 'precede Torch import' in str(error)
            else: raise AssertionError('Late setup accepted')
        finally: del sys.modules['torch']
    finally:
        if 'CUBLAS_WORKSPACE_CONFIG' in before:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = before['CUBLAS_WORKSPACE_CONFIG']
        else: os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
    assert dict(os.environ) == before and 'torch' not in sys.modules
    result = dict(status='PASS_EARLY_LOCAL_CUBLAS_ENV_AND_CPU_CHILD_INHERITANCE',
                  only_one_environment_key_changed=True, parent_environment_restored=True,
                  fresh_stdlib_child=child, child_exited=True, late_setup_rejected=True,
                  Torch_imported=False, research_roles=0, model_calls=0, VJPs=0, updates=0,
                  generation=0, quality_scores=0, automatic_retry=False, queue=[])
    with (root/'result_v1.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == '__main__': main()
