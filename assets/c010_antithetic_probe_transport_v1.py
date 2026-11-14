"""Default-closed bootstrap/registration transport for a future zero-update probe.

Only a new, explicitly synthetic stdlib role/IO fixture can launch here now.
The fixture never imports Torch, reads real research data, or issues probe roles.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from assets.c010_antithetic_probe_services_v1 import ProbeLease, ProbeIO, actual_identity, canonical_sha


def _require(ok, message):
    if not ok: raise RuntimeError(message)


def write_packet(path, value):
    raw = (json.dumps(value, allow_nan=False, indent=2)+'\n').encode()
    _require(len(raw) <= 1 << 20, 'Bounded control packet')
    with Path(path).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    with Path(str(path)+'.ready').open('xb') as stream:
        stream.write(b'1'); stream.flush(); os.fsync(stream.fileno())


def read_packet(path):
    _require(Path(str(path)+'.ready').exists(), 'Closed packet publication required')
    with Path(path).open('rb') as stream: raw = stream.read((1 << 20)+1)
    _require(len(raw) <= 1 << 20, 'Control packet cap')
    return json.loads(raw)


def probe_monitor_body(source_sha256):
    """Private stage-name adaptation only; no old grants or method mutation."""
    from assets import c010_antithetic_pair_supervision_v1 as S
    raw = Path(S.__file__).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == source_sha256, 'Pinned current pair monitor source')
    tree = ast.parse(raw.decode('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'StageSupervisor')
    original = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_watch_body')
    after = copy.deepcopy(original)
    candidates = [n for n in ast.walk(after) if isinstance(n, ast.Compare) and ast.unparse(n.left) == "expected['stage']"
                  and len(n.comparators) == 1 and isinstance(n.comparators[0], ast.Tuple)]
    _require(len(candidates) == 1 and ast.literal_eval(candidates[0].comparators[0])
             == ('TRAIN_I', 'TRAIN_AT', 'EVALUATE'), 'One stage-name admission slot')
    old = copy.deepcopy(candidates[0].comparators[0])
    candidates[0].comparators[0] = ast.parse("('PROBE_I', 'PROBE_AT')", mode='eval').body
    masked = copy.deepcopy(after)
    next(n for n in ast.walk(masked) if isinstance(n, ast.Compare) and ast.unparse(n.left) == "expected['stage']"
         and isinstance(n.comparators[0], ast.Tuple)).comparators[0] = old
    _require(ast.dump(masked) == ast.dump(original), 'All monitor operations outside stage names preserved')
    ns = dict(vars(S))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[after], type_ignores=[])),
                 '<zero-update-current-stage-monitor>', 'exec'), ns)
    return ns['_watch_body']


class ClosedTransport:
    def new_registered_stage(self, *args, **kwargs):
        raise RuntimeError('PROBE_REAL_TRANSPORT_DISABLED_NO_ACTIVATION')

    def exercise_registration_fixture(self, root):
        """One new real stdlib child, no research worker or model dispatch."""
        from assets.c010_antithetic_pair_supervision_v1 import original_process_controls
        import psutil
        root = Path(root).resolve()
        _require(not root.exists(), 'Fresh one-attempt fixture root')
        root.mkdir(parents=True)
        worker_root = root/'worker'; worker_root.mkdir()
        inputs = root/'fixture_inputs'; inputs.mkdir()
        payload = inputs/'synthetic_payload.npz'; payload.write_bytes(b'synthetic-only')
        forbidden = inputs/'forbidden_fixture.npz'; forbidden.write_bytes(b'not-selected')
        owner = actual_identity()['current']
        started = time.monotonic(); deadline = started+30
        nonce = secrets.token_hex(24)
        contract = dict(schema='c010_zero_update_probe_scope_v1', stage='PROBE_I', nonce=nonce,
            owner=owner, root=str(worker_root), owner_started=started, deadline=deadline,
            training_authorized=False, generation_authorized=False, scoring_authorized=False,
            fixture_only=True)
        bootstrap = dict(contract=contract, payload=str(payload), forbidden=str(forbidden),
                         fixture_root=str(root), fixture_only=True)
        write_packet(worker_root/'bootstrap.json', bootstrap)
        controls = original_process_controls()
        known, child, accepted, failure, completion = {}, None, False, None, None
        with (worker_root/'stdout.txt').open('xb') as stdout:
            try:
                child = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()),
                    '--cpu-role-fixture', str(worker_root)], cwd=str(ROOT), stdout=stdout, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                launcher = psutil.Process(child.pid)
                _require(any(p.pid == owner['pid'] and p.create_time() == owner['create_time'] for p in launcher.parents()),
                         'Current fixture launcher owner')
                known[launcher.pid] = launcher.create_time()
                registration = None
                while time.monotonic() < deadline-5:
                    controls.observe_tree(child, known, enforce=False)
                    _require((worker_root/'stdout.txt').stat().st_size <= 1 << 20, 'Fixture stdout cap')
                    path = worker_root/'registration.json'
                    if Path(str(path)+'.ready').exists():
                        registration = read_packet(path)
                        _require(registration['nonce'] == nonce and registration['contract_sha256'] == canonical_sha(contract)
                                 and registration['stage'] == 'PROBE_I', 'Current fixture registration packet')
                        actual = controls.verify_descendant(child, registration)
                        for p in [actual]+actual.parents():
                            if p.pid == owner['pid']: break
                            known[p.pid] = p.create_time()
                        break
                    _require(child.poll() is None, 'Fixture exited before registration')
                    time.sleep(.01)
                _require(registration is not None, 'Bounded fixture registration deadline')
                grant = dict(schema='c010_zero_update_probe_grant_v1', contract_sha256=canonical_sha(contract),
                    nonce=nonce, stage='PROBE_I', scope='RESTORE_AND_ZERO_UPDATE_ONLY', root=str(worker_root),
                    owner=owner, worker=dict(pid=registration['pid'], create_time=registration['create_time']))
                write_packet(worker_root/'grant.json', grant)
                while child.poll() is None:
                    _require(time.monotonic() < deadline-5, 'Fixture completion deadline')
                    _require(controls.observe_tree(child, known, enforce=False) <= 512 << 20, 'Stdlib fixture RSS cap')
                    _require((worker_root/'stdout.txt').stat().st_size <= 1 << 20, 'Fixture stdout cap')
                    time.sleep(.01)
                _require(child.returncode == 0, 'Fixture child failed')
                completion = read_packet(worker_root/'completion.json')
                _require(completion['worker'] == grant['worker'] and completion['contract_sha256'] == grant['contract_sha256']
                    and completion['status'] == 'STDLIB_ROLE_IO_FIXTURE_COMPLETE' and completion['Torch_imported'] is False,
                    'Current fixture handoff, never research completion')
                exits = controls._owned_exit_observation(known)
                _require(exits['all_recorded_owned_identities_exited'], 'Fixture identities must actually exit')
                accepted = True
            except BaseException as exc:
                failure = dict(type=type(exc).__name__, message=str(exc))
            finally:
                cleanup_error = None
                if child is not None:
                    try:
                        controls.observe_tree(child, known, enforce=False)
                        controls.stop_known(known, deadline)
                        child.wait(timeout=max(.01, min(5, deadline-time.monotonic())))
                    except BaseException as exc:
                        cleanup_error = dict(type=type(exc).__name__, message=str(exc))
                exits = controls._owned_exit_observation(known)
        result = dict(status='PASS_STDLIB_ROLE_IO_FIXTURE_ONLY' if accepted and cleanup_error is None
                      and exits['all_recorded_owned_identities_exited'] else 'STOP',
            failure=failure, cleanup_error=cleanup_error, exits=exits, completion=completion,
            real_child_launches=1 if child is not None else 0, research_worker_launches=0,
            real_model_calls=0, VJPs=0, updates=0, generation=0, quality_scores=0,
            elapsed_seconds=time.monotonic()-started, automatic_retry=False, queue=[])
        write_packet(root/'fixture_result.json', result)
        return result


def _fixture_worker(root):
    root = Path(root).resolve()
    bootstrap = read_packet(root/'bootstrap.json')
    contract = bootstrap['contract']
    _require(bootstrap['fixture_only'] is True and contract['fixture_only'] is True
        and contract['root'] == str(root), 'Only the new stdlib fixture may enter')
    payload = Path(bootstrap['payload']).resolve()
    _require(payload.parent == root.parent/'fixture_inputs' and payload.name == 'synthetic_payload.npz'
             and payload.stat().st_size <= 64, 'No real payloads in registration fixture')
    me = actual_identity()['current']
    write_packet(root/'registration.json', dict(pid=me['pid'], create_time=me['create_time'],
        nonce=contract['nonce'], stage=contract['stage'], contract_sha256=canonical_sha(contract)))
    while not Path(str(root/'grant.json')+'.ready').exists():
        _require(time.monotonic() < contract['deadline']-5, 'Fixture grant deadline')
        time.sleep(.01)
    grant = read_packet(root/'grant.json')
    lease = ProbeLease(grant, contract)
    lease.check('PUBLISH')
    io = ProbeIO(lease, read_files=[payload], code_roots=[sys.prefix, sys.base_prefix], fixture_only=True)
    io.install_minimal_fixture()
    _require(payload.read_bytes() == b'synthetic-only', 'Selected synthetic input')
    denials = []
    for name, action in [('unselected_read', lambda: Path(bootstrap['forbidden']).read_bytes()),
                         ('outside_write', lambda: (root.parent/'forbidden_write.txt').write_text('bad')),
                         ('parameter_update_role', lambda: lease.check('UPDATE_PARAMETERS'))]:
        try: action()
        except (RuntimeError, PermissionError): denials.append(name)
        else: raise RuntimeError('Fixture expected denial: '+name)
    owned = root/'owned_once.txt'
    with owned.open('xb') as stream: stream.write(b'original')
    io.seal(owned)
    try: owned.write_bytes(b'replacement')
    except PermissionError: denials.append('published_overwrite')
    else: raise RuntimeError('Published fixture output was overwritten')
    _require(owned.read_bytes() == b'original' and 'torch' not in sys.modules, 'No overwrite or neural import')
    write_packet(root/'completion.json', dict(status='STDLIB_ROLE_IO_FIXTURE_COMPLETE', worker=me,
        contract_sha256=canonical_sha(contract), denials=denials, Torch_imported=False,
        real_model_calls=0, VJPs=0, updates=0, generation=0, quality_scores=0))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--cpu-role-fixture':
        _fixture_worker(sys.argv[2])
    else:
        raise SystemExit('REAL_ZERO_UPDATE_WORKER_DISABLED_NO_CURRENT_ACTIVATION')
