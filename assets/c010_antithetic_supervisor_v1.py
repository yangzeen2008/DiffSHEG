"""Default-closed supervisor. Only bounded stdlib fixture children can be run.

Reuses unchanged, pinned process identity/cleanup functions. Does not import
the old activated training runtime or dispatch any research worker.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from assets.c010_antithetic_observer_v1 import Limits, disabled_contract, digest, require
from assets.c010_antithetic_resources_v1 import output_usage

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT/'assets/c010_owned_runtime_control_v5.py'
CONTROL_SHA = '070435d0a301e1b566a0c5dcf299ef7ac27a031ccf81bb69293d82c0e7d3ddf9'
FIXTURE = ROOT/'assets/c010_antithetic_control_fixture_v1.py'


def control_functions():
    raw = CONTROL.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CONTROL_SHA, 'Original process control source pin')
    tree = ast.parse(raw.decode('utf-8'))
    names = ('observe_tree','stop_known','_owned_exit_observation','verify_descendant','current_identity')
    selected = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    require(len(selected) == 5, 'Exact original process helpers')
    ns = dict(time=time,require=require,GIB=1 << 30)
    exec(compile(ast.Module(body=selected,type_ignores=[]), '<original-process-helpers>', 'exec'), ns)
    return {name:ns[name] for name in names}


def save(path, value):
    raw = (json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    require(len(raw) <= 1 << 20, 'Bounded supervisor metadata')
    with Path(path).open('xb') as stream:
        stream.write(raw);stream.flush();os.fsync(stream.fileno())
    # Readers of concurrently published control files wait for this marker.
    # Its exclusive creation follows closing the full data file, avoiding a
    # read of the transient empty/partial file without using replace/link.
    with Path(str(path)+'.ready').open('xb') as marker:
        marker.write(b'1');marker.flush();os.fsync(marker.fileno())


def read(path):
    with Path(path).open('rb') as stream: raw = stream.read((1 << 20)+1)
    require(len(raw) <= 1 << 20, 'Bounded child metadata')
    return json.loads(raw)


def register_worker(child,output,grant,controls,known,deadline):
    """Reuse original live-descendant verification for Windows venv launchers."""
    import psutil
    launcher=psutil.Process(child.pid)
    grant.update(launcher_pid=launcher.pid,launcher_create_time=launcher.create_time())
    known[launcher.pid]=launcher.create_time()
    save(Path(output)/'bootstrap_v1.json',grant)
    while True:
        controls['observe_tree'](child,known,enforce=True)
        require(time.monotonic() < deadline,'Current worker registration deadline')
        require(child.poll() is None,'Bootstrap exited before registration')
        path=Path(output)/'registration_v1.json'
        if Path(str(path)+'.ready').exists():
            packet=read(path)
            require(packet.get('nonce') == grant['nonce'] and packet.get('contract_sha256') == grant['contract_sha256'],
                    'Current bootstrap registration token')
            actual=controls['verify_descendant'](child,packet)
            ancestry=[]
            for parent in actual.parents():
                ancestry.append(dict(pid=parent.pid,create_time=parent.create_time()))
                if parent.pid == grant['owner_pid']:break
            require(bool(ancestry) and ancestry[-1] == dict(pid=grant['owner_pid'],
                    create_time=grant['owner_create_time']),'Registered worker must descend from current owner')
            for ancestor in ancestry[:-1]:known[ancestor['pid']]=ancestor['create_time']
            grant.update(worker_pid=actual.pid,worker_create_time=actual.create_time(),ancestry=ancestry)
            known[actual.pid]=actual.create_time()
            save(Path(output)/'grant_v1.json',grant)
            return grant
        time.sleep(.01)


def _supervise(child, output, grant, controls, *, total_seconds, active_seconds, cleanup_seconds,
               startup_seconds, external_stop=lambda:False, validate_handoff=None, registered=None):
    """New observation-specific transport; child must already be owned/identified.

    Same body for a future separately admitted research worker, but only the
    fixture launcher below calls it now. Worker-claimed numeric completion
    alone cannot override a supervisor STOP or a remaining live identity.
    """
    output = Path(output).resolve()
    known = {} if registered is None else registered
    known.update({child.pid:grant['launcher_create_time'],grant['worker_pid']:grant['worker_create_time']})
    start, active_start = time.monotonic(),None
    reason, failure = None,None
    max_rss = 0
    accepted, handoff = False,None
    try:
        while True:
            now = time.monotonic()
            max_rss = max(max_rss,controls['observe_tree'](child,known,enforce=True))
            output_usage(output)
            require((output/'worker_stdout.txt').stat().st_size <= 1 << 20, 'Bounded worker stdout')
            if external_stop() or (output/'STOP_REQUESTED').exists(): reason = 'EXTERNAL_STOP'
            elif now-start >= total_seconds-cleanup_seconds: reason = 'TOTAL_ACTIVE_BOUNDARY'
            elif active_start is None and now-start >= startup_seconds: reason = 'STARTUP_DEADLINE'
            elif active_start is not None and now-active_start >= active_seconds: reason = 'ACTIVE_DEADLINE'
            if reason: break
            hello = output/'hello_v1.json'
            if active_start is None and Path(str(hello)+'.ready').exists():
                h = read(hello)
                require(h == {k:grant[k] for k in ('worker_pid','worker_create_time','nonce','contract_sha256')},
                        'Current worker HELLO binding')
                active_start = now
            code = child.poll()
            if code is not None:
                require(code == 0 and active_start is not None, 'Worker exited before a clean current handoff')
                if validate_handoff is None:
                    completion = read(output/'worker_completion_v1.json')
                    require(completion == dict(status='SYNTHETIC_CONTROL_COMPLETE',nonce=grant['nonce'],
                        contract_sha256=grant['contract_sha256'],research_model_calls=0,VJPs=0,updates=0),
                        'Bound exact synthetic handoff')
                else:
                    handoff=validate_handoff(output,grant)
                exits = controls['_owned_exit_observation'](known)
                require(exits['all_recorded_owned_identities_exited'], 'Worker left a recorded descendant alive')
                accepted = True
                break
            time.sleep(.025)
    except BaseException as exc:
        failure = dict(type=type(exc).__name__,message=str(exc))
        reason = reason or 'SUPERVISOR_CHECK_FAILED'
    finally:
        cleanup_start = time.monotonic()
        deadline = min(start+total_seconds,cleanup_start+cleanup_seconds)
        if not accepted:
            if not (output/'STOP_REQUESTED').exists():
                try: save(output/'STOP_REQUESTED',dict(reason=reason,automatic_retry=False))
                except BaseException as exc:
                    failure = failure or dict(type=type(exc).__name__,message=str(exc))
            # Give normal finally blocks a bounded chance; always preserve forced termination as STOP.
            grace = min(deadline,time.monotonic()+min(.3,cleanup_seconds/4))
            while child.poll() is None and time.monotonic() < grace:
                controls['observe_tree'](child,known,enforce=False)
                time.sleep(.025)
        cleanup_error = None
        for stage,action in [('discover',lambda:controls['observe_tree'](child,known,enforce=False)),
                ('stop_recorded',lambda:controls['stop_known'](known,deadline)),
                ('wait_child',lambda:child.wait(timeout=max(.05,min(5,deadline-time.monotonic()))))]:
            try: action()
            except BaseException as exc:
                cleanup_error = cleanup_error or dict(stage=stage,type=type(exc).__name__,message=str(exc))
        exits = controls['_owned_exit_observation'](known)
        passed=accepted and cleanup_error is None and exits['all_recorded_owned_identities_exited']
        result = dict(status=('PASS_SYNTHETIC_CONTROL_ONLY' if validate_handoff is None else
            'PASS_OWNED_ZERO_UPDATE_OBSERVATION') if passed else 'STOP',
            stop_reason=reason,failure=failure,cleanup_error=cleanup_error,exits=exits,
            maximum_observed_tree_RSS_bytes=max_rss,elapsed_seconds=time.monotonic()-start,
            synthetic_control_only=validate_handoff is None,
            worker_handoff_accepted=accepted,updates=0,
            actual_research_model_calls=0 if validate_handoff is None else
                None if handoff is None else handoff['actual_research_model_calls'],
            actual_research_VJPs=0 if validate_handoff is None else
                None if handoff is None else handoff['actual_research_VJPs'],
            automatic_retry=False,queue=[])
        save(output/'owner_result_v1.json',result)
    return result


def run_control_fixture(output, mode, *, fixture_sha256):
    """Only this pinned non-model fixture is spawnable; short test budgets only."""
    require(mode in ('normal','stall','descendant'), 'Known non-model control fixture')
    require(hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == fixture_sha256, 'Exact new fixture source')
    controls = control_functions()
    output = Path(output).resolve()
    require(output.parent.is_dir() and 'c010_antithetic_control_CPU_' in str(output.parent),
            'Dedicated new synthetic control output only')
    output.mkdir(exist_ok=False)
    import psutil
    owner = psutil.Process()
    grant = dict(schema='c010_antithetic_role_v1',scope='SYNTHETIC_CONTROL_ONLY',
        nonce=secrets.token_hex(32),contract_sha256=digest(disabled_contract()),output_root=str(output),
        owner_pid=owner.pid,owner_create_time=owner.create_time())
    with (output/'worker_stdout.txt').open('xb') as stdout:
        child = subprocess.Popen([sys.executable,'-B','-X','utf8',str(FIXTURE),str(output),mode],
            cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),
            stdout=stdout,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            known={}
            register_worker(child,output,grant,controls,known,time.monotonic()+3)
            return _supervise(child,output,grant,controls,total_seconds=8,active_seconds=.6,
                cleanup_seconds=2,startup_seconds=3,registered=known)
        finally:
            # Covers bootstrap/publication failure before the main supervision loop.
            if child.poll() is None:
                try: controls['observe_tree'](child,known,enforce=False)
                finally:
                    controls['stop_known'](known,time.monotonic()+2)
                    child.wait(timeout=2)


def owner_main(*args, **kwargs):
    raise RuntimeError('REAL_OBSERVATION_OWNER_DISABLED_NO_CURRENT_ACTIVATION')


def child_main(*args, **kwargs):
    raise RuntimeError('REAL_OBSERVATION_CHILD_DISABLED_NO_CURRENT_ROLE')


def _launch_owned_once(output,refs,entry_binding):
    """Dormant one-shot launcher. No public entry calls this version's body.

    The future activation bridge must bind current instructions and its child
    entry source; this function issues no reusable or historical training grant.
    """
    from assets.c010_antithetic_resources_v1 import ReadonlyResources
    from assets.c010_antithetic_owned_worker_v1 import validate_real_handoff
    import psutil
    output=Path(output).resolve()
    require(output.parent == ROOT/'logs' and output.name.startswith('c010_antithetic_observation_real_'),
            'New independent observation root only')
    entry=Path(entry_binding['path']).resolve()
    raw=entry.read_bytes()
    require(entry.parent == ROOT/'assets' and entry.name.startswith('c010_antithetic_') and
            len(raw) == entry_binding['bytes'] and
            hashlib.sha256(raw).hexdigest() == entry_binding['sha256'], 'Current child entry source binding')
    controls=control_functions()
    start=time.monotonic()
    output.mkdir(exist_ok=False)
    limits=Limits()
    preflight=ReadonlyResources(output)()  # Bounded nvidia-smi + read-only host/disk query, only after future activation.
    require(preflight['GPU_free_bytes'] >= limits.minimum_GPU_free_bytes and
            preflight['host_available_bytes'] >= limits.minimum_host_available_bytes and
            preflight['disk_free_bytes'] >= limits.output_bytes, 'Actual observation resource admission')
    save(output/'provenance_v1.json',refs)
    owner=psutil.Process()
    grant=dict(schema='c010_antithetic_role_v1',scope='ZERO_UPDATE_OBSERVATION_ONLY',nonce=secrets.token_hex(32),
        contract_sha256=digest(disabled_contract()),provenance_sha256=digest(refs),output_root=str(output),
        owner_pid=owner.pid,owner_create_time=owner.create_time(),preflight=preflight,
        owner_started_monotonic=start,owner_deadline_monotonic=start+limits.owner_seconds)
    save(output/'claim_v1.json',dict(single_attempt=True,contract_sha256=grant['contract_sha256'],
        provenance_sha256=grant['provenance_sha256'],entry_source=entry_binding,training_authorized=False))
    with (output/'worker_stdout.txt').open('xb') as stdout:
        child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(entry),'--owned-child',str(output)],
            cwd=ROOT,stdout=stdout,stderr=subprocess.STDOUT,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8'),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        known={}
        try:
            register_worker(child,output,grant,controls,known,start+limits.setup_publication_reserve_seconds)
            elapsed=time.monotonic()-start
            require(elapsed < limits.setup_publication_reserve_seconds, 'Startup/publication reserve')
            return _supervise(child,output,grant,controls,total_seconds=limits.owner_seconds-elapsed,
                active_seconds=limits.active_seconds,cleanup_seconds=limits.cleanup_seconds,
                startup_seconds=limits.setup_publication_reserve_seconds-elapsed,
                validate_handoff=validate_real_handoff,registered=known)
        finally:
            if child.poll() is None:
                try: controls['observe_tree'](child,known,enforce=False)
                finally:
                    controls['stop_known'](known,min(start+limits.owner_seconds,time.monotonic()+limits.cleanup_seconds))
                    child.wait(timeout=5)
