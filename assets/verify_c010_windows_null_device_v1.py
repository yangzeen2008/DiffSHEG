"""One CPU device-open check and focused denial controls; no Torch or model."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import c010_owned_runtime_control_v3 as R


def main():
    assert os.name == 'nt'
    out = ROOT/'logs/c010_windows_null_device_CPU_20261106'
    owned = out/'fixture_owned'
    assert not owned.exists(), 'One focused CPU fixture only'
    owned.mkdir()
    # Only the original policy methods are exercised. No actor/IO installer,
    # research manifest, live grant, payload allowlist, or neural imports.
    guard = R.RuntimeIO.__new__(R.RuntimeIO)
    guard.root = owned
    guard.events = []
    guard.denied_count = 0
    guard.role = 'worker'
    guard.blocked_development = set()
    guard.generation_unlocked = False
    guard.read_files = {}
    guard.read_trees = []
    guard.absent_bytecode_probes = set()
    checks = []
    sys.addaudithook(guard.audit)
    fd = os.open(os.devnull, os.O_RDWR)
    try:
        assert os.write(fd, b'bounded-null-device-probe') == 25
    finally:
        os.close(fd)
    checks.append(dict(name='ACTUAL_OS_OPEN_RDWR_DEVNULL', passed=True))

    def denied(name, action):
        try:
            action()
        except RuntimeError:
            checks.append(dict(name=name, passed=True))
        else:
            raise AssertionError('Expected policy denial: '+name)

    denied('OUTSIDE_REGULAR_FILE_WRITE', lambda: os.open(str(out/'outside_probe.tmp'), os.O_WRONLY | os.O_CREAT))
    denied('OUTSIDE_DIRECTORY_CREATE', lambda: os.mkdir(str(out/'outside_probe_directory')))
    denied('UNSELECTED_PAYLOAD_READ', lambda: os.open(str(out/'unselected.npy'), os.O_RDONLY))
    denied('SEALED_PATH_READ', lambda: os.open(str(out/'sealed_probe.txt'), os.O_RDONLY))
    denied('NULL_WITH_CREATE_FLAGS', lambda: os.open(os.devnull, os.O_RDWR | os.O_CREAT))
    denied('NULL_WITH_APPEND_FLAGS', lambda: os.open(os.devnull, os.O_RDWR | os.O_APPEND))
    denied('DEVICE_ALIAS_NO_EXCEPTION', lambda: os.open(str(owned/'nul'), os.O_RDWR))
    denied('NETWORK_POLICY', lambda: guard.audit('socket.connect', (None, ('127.0.0.1', 0))))
    assert not (out/'outside_probe.tmp').exists() and not (out/'outside_probe_directory').exists()
    assert not any(k.split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets') for k in sys.modules)
    print(json.dumps(dict(status='PASS_EXACT_WINDOWS_NULL_DEVICE_POLICY_ONLY',
        checks=checks, checks_passed=len(checks), actual_null_device_opens=1,
        accepted_null_events=[e for e in guard.events if e.get('event') == 'open.windows_null_device'],
        negative_denials=guard.denied_count, research_actor_launches=0, IO_installs=0,
        torch_imports=0, payload_reads=0, model_calls=0, optimizer_updates=0,
        full_Torch_import_not_retested=True, new_training_attempt_queued=False)))


if __name__ == '__main__':
    main()
