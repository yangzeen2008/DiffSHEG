"""Stdlib-only controlled child. Never imports numerical/model libraries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    if sys.argv[1:] == ['--leaf']:
        time.sleep(30)
        return
    output, mode = Path(sys.argv[1]).resolve(),sys.argv[2]
    if mode not in ('normal','stall','descendant'): raise ValueError('Fixture mode')
    from assets.c010_antithetic_provenance_v1 import RoleGuard
    from assets.c010_antithetic_observer_v1 import disabled_contract,digest
    from assets.c010_antithetic_supervisor_v1 import save
    start = time.monotonic()
    while not (output/'bootstrap_v1.json.ready').exists():
        if time.monotonic()-start > 3: raise RuntimeError('No fixture grant')
        time.sleep(.01)
    bootstrap=json.loads((output/'bootstrap_v1.json').read_text())
    import psutil
    worker=psutil.Process()
    save(output/'registration_v1.json',dict(pid=worker.pid,create_time=worker.create_time(),
        nonce=bootstrap['nonce'],contract_sha256=bootstrap['contract_sha256']))
    while not (output/'grant_v1.json.ready').exists():
        if time.monotonic()-start > 3:raise RuntimeError('No current worker role')
        time.sleep(.01)
    grant = json.loads((output/'grant_v1.json').read_text())
    role = RoleGuard(grant,digest(disabled_contract()),output)
    role()
    leaf = None
    if mode == 'descendant':
        leaf = subprocess.Popen([sys.executable,'-B',str(Path(__file__)),'--leaf'],
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        save(output/'leaf_identity_v1.json',dict(pid=leaf.pid))
    save(output/'hello_v1.json',{k:grant[k] for k in ('worker_pid','worker_create_time','nonce','contract_sha256')})
    if mode != 'normal': time.sleep(30)  # Deliberately cannot cooperate with worker STOP polling.
    role()
    save(output/'worker_completion_v1.json',dict(status='SYNTHETIC_CONTROL_COMPLETE',
        nonce=grant['nonce'],contract_sha256=grant['contract_sha256'],research_model_calls=0,VJPs=0,updates=0))


if __name__ == '__main__': main()
