"""One fresh, explicitly scoped 4-root/4-VJP/zero-update acceptance bridge.

Old preparation entries stay closed. This bridge needs an exclusive current
activation context, exact source bindings, process ancestry and a new claim.
There is no training/generation/scoring dispatch or retry path.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import traceback
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from assets.c010_antithetic_learning_backend_v1 import Budget, Limits, OwnedOutput, Counters, require
from assets.c010_antithetic_probe_services_v1 import ProbeLease, ProbeServices, actual_identity, canonical_sha
from assets.c010_antithetic_probe_transport_v1 import write_packet, read_packet, probe_monitor_body
from assets.c010_antithetic_pair_supervision_v1 import WorkerResourceProbe, original_process_controls, StageSupervisor
from assets import c010_antithetic_zero_update_probe_v1 as P

PREPARED_PLAN = ROOT/'logs/c010_antithetic_probe_services_CPU_20261107_v1/zero_update_plan_v1.json'
ENTRY_RELATIVE = 'assets/c010_antithetic_probe_once_v1.py'


def binding(path):
    path = Path(path).resolve(); raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def bound_json(value):
    p = Path(value['path']); raw = p.read_bytes()
    require(len(raw) <= 1 << 20 and len(raw) == value['bytes']
            and hashlib.sha256(raw).hexdigest() == value['sha256'], 'Current metadata binding')
    return json.loads(raw)


def validate_activation(context, definition):
    require(context['scope'] == 'ONE_NEW_LEARNING_PATH_ZERO_UPDATE_ACCEPTANCE'
        and context['user_instruction'] == '继续推进'
        and context['single_attempt'] is True and context['automatic_retry'] is False,
        'Current single zero-update instruction, not a training permit')
    require(context['expected_total'] == dict(root_calls=4, VJPs=4, updates=0, generation=0, quality_scores=0),
            'Exact bounded current scope')
    require(context['training_authorized'] is False and context['generation_authorized'] is False
        and context['scoring_authorized'] is False, 'No broader authorization')
    require(context['definition_sha256'] == canonical_sha(definition), 'Exact current definition')
    require(Path(context['prepared_plan_binding']['path']).resolve() == PREPARED_PLAN, 'The previously reviewed probe only')
    prepared = bound_json(context['prepared_plan_binding'])
    original_definition = bound_json(prepared['services_definition'])
    expected_definition = copy.deepcopy(original_definition)
    expected_definition['source_bindings'][ENTRY_RELATIVE] = binding(ROOT/ENTRY_RELATIVE)['sha256']
    expected_definition['read_files'] = sorted(set(original_definition['read_files']+[str(ROOT/ENTRY_RELATIVE)]))
    require(definition == expected_definition, 'Only the new bridge source may extend the frozen definition')
    for relative, expected in definition['source_bindings'].items():
        require(hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected, 'Frozen runtime source: '+relative)


class ProbeJob:
    synthetic_only = False
    def __init__(self, child, root, family_root, registration, launcher_identity, expected):
        self.child, self.worker_root, self.root = child, Path(root), Path(family_root)
        self.registration, self.launcher_identity, self.expected = registration, launcher_identity, expected

    def read_telemetry(self):
        paths = sorted((self.worker_root/'evidence'/'telemetry').glob('*.json'))
        if not paths: return None
        raw = paths[-1].read_bytes(); require(len(raw) <= 1 << 20, 'Bounded telemetry')
        return json.loads(raw)

    def stop_requested(self):
        return (self.root/'STOP_REQUESTED').exists() or (self.worker_root/'STOP_REQUESTED').exists()

    def request_stop(self, reason):
        path = self.worker_root/'STOP_REQUESTED'
        if not path.exists(): write_packet(path, dict(reason=reason, automatic_retry=False))

    def validate_completion(self, expected):
        packet = read_packet(self.worker_root/'completion.json')
        require({k: packet[k] for k in expected} == expected, 'Current completion identity')
        require(packet['status'] == 'COMPLETE_ZERO_UPDATE_LEARNING_PATH_ACCEPTANCE_ONLY', 'Probe did not complete')
        c = packet['result']['counters']
        require((c['root_calls'], c['VJP_attempts'], c['VJPs_completed'], c['step_attempts'], c['steps_completed'], c['clip_calls'])
            == (2, 2, 2, 0, 0, 0), 'Actual bounded observation counters')
        require(packet['API_counts'] == dict(optimizer_constructions=1, grad_attempts=2, save_attempts=1), 'API footprint')
        result = packet['result']
        require(result['model_unchanged'] and result['Adam_unchanged'] and result['buffers_and_RNG_restored'],
                'Actual state and roundtrip acceptance')
        return packet


def register(child, worker_root, contract, controls, known, deadline):
    import psutil
    launcher = psutil.Process(child.pid)
    owner = contract['owner']
    require(any(p.pid == owner['pid'] and p.create_time() == owner['create_time'] for p in launcher.parents()),
            'Current launcher ancestry')
    launcher_identity = dict(pid=launcher.pid, create_time=launcher.create_time())
    known[launcher.pid] = launcher.create_time()
    while True:
        require(time.monotonic() < deadline, 'Worker registration deadline')
        require(controls.observe_tree(child, known, enforce=False) <= 16 << 30, 'Registration tree RSS cap')
        require((worker_root/'stdout.txt').stat().st_size <= 1 << 20, 'Bootstrap stdout cap')
        path = worker_root/'registration.json'
        if Path(str(path)+'.ready').exists():
            packet = read_packet(path)
            expected = dict(stage=contract['stage'], nonce=contract['nonce'], contract_sha256=canonical_sha(contract))
            require({k: packet[k] for k in expected} == expected, 'New worker registration binding')
            actual = controls.verify_descendant(child, packet)
            ancestry = actual.parents()
            require(any(p.pid == owner['pid'] and p.create_time() == owner['create_time'] for p in ancestry),
                    'Actual worker belongs to current owner')
            for p in [actual]+ancestry:
                if p.pid == owner['pid']: break
                known[p.pid] = p.create_time()
            grant = dict(schema='c010_zero_update_probe_grant_v1', contract_sha256=canonical_sha(contract),
                nonce=contract['nonce'], stage=contract['stage'], scope='RESTORE_AND_ZERO_UPDATE_ONLY',
                root=str(worker_root), owner=owner, worker=dict(pid=actual.pid, create_time=actual.create_time()))
            write_packet(worker_root/'grant.json', grant)
            return packet, launcher_identity, expected
        require(child.poll() is None, 'Worker exited before current registration')
        time.sleep(.02)


def owner(context_path):
    context = json.loads(Path(context_path).read_text(encoding='utf-8'))
    definition = bound_json(context['definition_binding'])
    validate_activation(context, definition)
    family_root = Path(context['output_root']).resolve()
    require(family_root.is_relative_to(ROOT/'logs') and not family_root.exists(), 'Fresh explicitly named owned run')
    # Preflight observes availability, never evicts another process or retries.
    import psutil
    memory = psutil.virtual_memory().available
    import shutil
    disk = shutil.disk_usage(ROOT).free
    gpu = subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    require(len(gpu) == 1 and float(gpu[0])*2**20 >= 10 << 30, 'Initial 10 GiB free GPU floor')
    require(memory >= 16 << 30 and disk >= 8 << 30, 'Initial host/disk floors')
    family_root.mkdir()
    started, current = time.monotonic(), actual_identity()['current']
    claim = dict(context_binding=binding(context_path), owner=current, started=started,
                 scope=context['scope'], single_attempt=True, automatic_retry=False)
    write_packet(family_root/'claim.json', claim)
    write_packet(family_root/'preflight.json', dict(host_available_bytes=memory,disk_free_bytes=disk,GPU_free_MiB=gpu))
    limits = Limits(**definition['limits'])
    controls, results = original_process_controls(), []
    monitor = probe_monitor_body(definition['source_bindings']['assets/c010_antithetic_pair_supervision_v1.py'])
    for arm in ('I', 'AT'):
        worker_root = family_root/('PROBE_'+arm); worker_root.mkdir()
        contract = dict(schema='c010_zero_update_probe_scope_v1', stage='PROBE_'+arm, nonce=secrets.token_hex(24),
            owner=current, root=str(worker_root), family=str(family_root), owner_started=started,
            deadline=min(started+limits.total_seconds-limits.cleanup_seconds,time.monotonic()+limits.arm_seconds),
            definition_sha256=canonical_sha(definition), training_authorized=False,
            generation_authorized=False, scoring_authorized=False, fixture_only=False)
        write_packet(worker_root/'bootstrap.json', dict(contract=contract, definition_binding=context['definition_binding'],
                     activation_binding=binding(context_path)))
        known, child = {}, None
        try:
            with (worker_root/'stdout.txt').open('xb') as stdout:
                child = subprocess.Popen([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--child',str(worker_root)],
                    cwd=str(ROOT),stdout=stdout,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                packet, launcher, expected = register(child,worker_root,contract,controls,known,
                    min(contract['deadline'],time.monotonic()+30))
                job = ProbeJob(child,worker_root,family_root,packet,launcher,expected)
                observed = monitor(StageSupervisor(),job,controls,expected=expected,limits=limits,owner_started=started)
        except BaseException as exc:
            cleanup_error = None
            if child is not None:
                try:
                    controls.observe_tree(child,known,enforce=False)
                    controls.stop_known(known,min(started+limits.total_seconds,time.monotonic()+limits.cleanup_seconds))
                    child.wait(timeout=5)
                except BaseException as cleanup: cleanup_error=str(cleanup)
            observed = dict(status='STOP',failure=dict(type=type(exc).__name__,message=str(exc)),cleanup_error=cleanup_error,
                            exits=controls._owned_exit_observation(known),handoff=None)
        terminal = None
        path=worker_root/'completion.json'
        if Path(str(path)+'.ready').exists():
            terminal=read_packet(path)  # Diagnostic STOP readback never overrides owner status.
        record=dict(arm=arm,supervisor=observed,worker_terminal=terminal)
        results.append(record)
        write_packet(family_root/('stage_'+arm+'.json'),record)
        if observed['status']!='PASS_STAGE_HANDOFF_ONLY': break
    passed=len(results)==2 and all(r['supervisor']['status']=='PASS_STAGE_HANDOFF_ONLY' for r in results)
    native=[None if r['worker_terminal'] is None else r['worker_terminal']['observed_counters'] for r in results]
    final=dict(status='PASS_NEW_LEARNING_PATH_ZERO_UPDATE_ACCEPTANCE' if passed else 'STOP',stages=results,
        observed_native_counters=native,all_four_roots_and_VJPs_accepted=passed,
        updates=0,generation=0,quality_scores=0,elapsed_seconds=time.monotonic()-started,
        automatic_retry=False,queue=[])
    write_packet(family_root/'owner_result.json',final)
    print(json.dumps(dict(status=final['status'],elapsed_seconds=final['elapsed_seconds'],stages=len(results),
                         updates=0,generation=0,quality_scores=0,output=str(family_root)),ensure_ascii=False),flush=True)
    return final


def child(worker_root):
    worker_root=Path(worker_root).resolve()
    bootstrap=read_packet(worker_root/'bootstrap.json');contract=bootstrap['contract']
    definition=bound_json(bootstrap['definition_binding'])
    context=bound_json(bootstrap['activation_binding'])
    validate_activation(context,definition)
    require(contract['root']==str(worker_root) and canonical_sha(definition)==contract['definition_sha256'], 'Owned bootstrap')
    me=actual_identity()['current']
    write_packet(worker_root/'registration.json',dict(pid=me['pid'],create_time=me['create_time'],stage=contract['stage'],
        nonce=contract['nonce'],contract_sha256=canonical_sha(contract)))
    while not Path(str(worker_root/'grant.json')+'.ready').exists():
        require(time.monotonic()<contract['deadline'],'Current grant deadline');time.sleep(.02)
    grant=read_packet(worker_root/'grant.json')
    lease=ProbeLease(grant,contract);lease.check('PUBLISH')
    probe=WorkerResourceProbe();budget=Budget(Limits(**definition['limits']),probe.sample,started=contract['owner_started'])
    output=OwnedOutput(worker_root/'evidence',budget)
    services=ProbeServices();result,error=None,None
    class ObservedCounters(Counters):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);services.observation_counter=self
    body=types.FunctionType(P._owned_body.__code__,dict(P._owned_body.__globals__,Counters=ObservedCounters),
                            P._owned_body.__name__,P._owned_body.__defaults__,P._owned_body.__closure__)
    try:
        services._initialize_owned(lease,definition,probe=probe,budget=budget,output=output)
        budget.stage_start(contract['stage'],definition['limits']['arm_seconds'])
        result=body(services,contract['stage'].removeprefix('PROBE_'),contract['family'])
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    finally:
        services.close() if getattr(services,'guard',None) is not None else None
    guard=getattr(services,'guard',None);counter=getattr(services,'observation_counter',None)
    packet=dict(status='STOP' if error else result['status'],worker=me,stage=contract['stage'],nonce=contract['nonce'],
        contract_sha256=canonical_sha(contract),error=error,result=result,
        observed_counters=None if counter is None else counter.receipt(),
        API_counts=None if guard is None else dict(optimizer_constructions=guard.optimizer_constructions,
            grad_attempts=guard.grad_attempts,save_attempts=guard.save_attempts),
        IO_denials=None if not hasattr(services,'io') else services.io.denied,
        updates=0,generation=0,quality_scores=0,automatic_retry=False,queue=[])
    write_packet(worker_root/'completion.json',packet)
    if error: raise SystemExit(1)


if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1] in ('--owner','--child'),'Exact new bridge mode')
    if sys.argv[1]=='--owner': owner(sys.argv[2])
    else: child(sys.argv[2])
