"""Prepared single minimum-update bridge: independent scopes, no auto retry.

No work on import. Only an exact current 8-root/8-VJP/2-update context can
dispatch a fresh owner; zero-update contracts and consumed roots are rejected.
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
import traceback
import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from assets import c010_antithetic_probe_once_v5 as V5
from assets import c010_antithetic_minimum_update_body_v1 as M
from assets.c010_antithetic_minimum_update_services_v1 import MinimumUpdateLease, MinimumUpdateServices, PER_ARM
from assets.c010_antithetic_probe_services_v1 import actual_identity, canonical_sha
from assets.c010_antithetic_probe_transport_v1 import read_packet, write_packet
from assets.c010_antithetic_pair_supervision_v1 import WorkerResourceProbe, StageSupervisor, original_process_controls
from assets.c010_antithetic_learning_backend_v1 import Budget, Limits, OwnedOutput, Counters, require

B = V5.V4.V3.V2.B
PLAN = ROOT/'logs/c010_antithetic_minimum_update_CPU_20261107_v1/plan_v1.json'
ENTRY = 'assets/c010_antithetic_minimum_update_once_v1.py'
TOTAL = dict(root_calls=8, VJPs=8, updates=2, generation=0, quality_scores=0)
API = dict(optimizer_constructions=1, grad_attempts=4, grad_completed=4, clip_attempts=1,
           clip_completed=1, step_attempts=1, step_completed=1, save_attempts=1, failed=False)
NATIVE = dict(counter_origin='REAL_BRANCH_HOOKS', completed_microbatches=2, root_calls=4,
              VJP_attempts=4, VJPs_completed=4, clip_calls=1, step_attempts=1, steps_completed=1,
              possible_partial_step=False, actual_research_updates=1)


def validate_activation(context, definition):
    require(context['scope'] == 'ONE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE'
            and context['user_instruction'] == '继续推进' and context['standing_user_instruction']
            and context['single_attempt'] is True and context['automatic_retry'] is False,
            'Current independent bounded-training instruction, never a probe permit')
    require(context['expected_total'] == TOTAL and context['training_authorized'] is True
            and context['minimum_update_only'] is True and context['generation_authorized'] is False
            and context['scoring_authorized'] is False, 'Exact minimum-update scope')
    require(Path(context['prepared_plan_binding']['path']).resolve() == PLAN, 'Bound reviewed minimum-update plan')
    plan = B.bound_json(context['prepared_plan_binding'])
    original = B.bound_json(plan['services_definition'])
    expected = copy.deepcopy(original)
    expected['source_bindings'][ENTRY] = B.binding(ROOT/ENTRY)['sha256']
    expected['read_files'] = sorted(set(original['read_files']+[str(ROOT/ENTRY)]))
    require(definition == expected and context['definition_sha256'] == canonical_sha(definition),
            'Only the new minimum-update bridge may extend the frozen definition')
    require(context['output_root'] == plan['output_root'] and definition['limits'] == plan['limits'],
            'Exact fresh root and original time/resource limits')
    acceptance = B.bound_json(plan['prior_acceptance'])
    require(acceptance['status'] == 'PASS_EXACT_4_ROOTS_4_VJPS_0_UPDATES', 'Completed learning-path admission required')
    require(B.bound_json(plan['CPU_result'])['status'] == 'PASS_NEW_MINIMUM_UPDATE_ROLE_API_CPU_FIXTURES_ONLY',
            'New update role CPU preparation required')
    for rel, sha in definition['source_bindings'].items():
        require(B.binding(ROOT/rel)['sha256'] == sha, 'Frozen minimum-update source: '+rel)
    return plan


def minimum_monitor(source_sha):
    from assets import c010_antithetic_pair_supervision_v1 as S
    raw = Path(S.__file__).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == source_sha, 'Frozen pair supervisor source')
    cls = next(n for n in ast.parse(raw.decode()).body if isinstance(n, ast.ClassDef) and n.name == 'StageSupervisor')
    original = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_watch_body')
    modified = copy.deepcopy(original)
    slots = [n for n in ast.walk(modified) if isinstance(n, ast.Compare)
             and ast.unparse(n.left) == "expected['stage']" and len(n.comparators) == 1
             and isinstance(n.comparators[0], ast.Tuple)]
    require(len(slots) == 1 and ast.literal_eval(slots[0].comparators[0]) == ('TRAIN_I', 'TRAIN_AT', 'EVALUATE'),
            'One original stage admission slot')
    old = copy.deepcopy(slots[0].comparators[0])
    slots[0].comparators[0] = ast.parse("('MINSTEP_I', 'MINSTEP_AT')", mode='eval').body
    masked = copy.deepcopy(modified)
    next(n for n in ast.walk(masked) if isinstance(n, ast.Compare)
         and ast.unparse(n.left) == "expected['stage']" and isinstance(n.comparators[0], ast.Tuple)).comparators[0] = old
    require(ast.dump(masked) == ast.dump(original), 'No monitor changes beyond new stage names')
    ns = dict(vars(S))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[modified], type_ignores=[])),
                 '<minimum-update-stage-monitor>', 'exec'), ns)
    return ns['_watch_body']


def registration_body():
    original = B.register
    changes = {'c010_zero_update_probe_grant_v1': 'c010_minimum_update_grant_v1',
               'RESTORE_AND_ZERO_UPDATE_ONLY': 'ONE_ORIGINAL_ADAM_UPDATE'}
    for value in changes: require(original.__code__.co_consts.count(value) == 1, 'One original grant field seam')
    code = original.__code__.replace(co_consts=tuple(changes.get(v, v) if isinstance(v, str) else v
                                                     for v in original.__code__.co_consts))
    require(code.co_code == original.__code__.co_code, 'Registration bytecode unchanged')
    return types.FunctionType(code, original.__globals__, original.__name__, original.__defaults__, original.__closure__)


class MinimumJob(B.ProbeJob):
    def validate_completion(self, expected):
        packet = read_packet(self.worker_root/'completion.json')
        require({k: packet[k] for k in expected} == expected and packet['error'] is None,
                'Current minimum-update completion token')
        require(packet['status'] == 'COMPLETE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE_ONLY'
                and packet['observed_counters'] == NATIVE and packet['API_counts'] == API,
                'Exact completed real minimum update and API footprint')
        result = packet['result']
        worker = dict(pid=self.registration['pid'], create_time=self.registration['create_time'])
        require(packet['worker'] == result['worker'] == worker and result['counters'] == NATIVE,
                'Actual worker and native counters, not a substituted result')
        require(result['arm'] == expected['stage'].removeprefix('MINSTEP_')
                and result['family'] == str(self.root) and result['restore_anchor']['Adam_step'] == 1510
                and result['Adam_step'] == 1511 and result['completed_epoch'] is False
                and result['clean_update_boundary'] is True and result['automatic_resume'] is False,
                'Original parent, one clean partial-epoch update, no automatic resume')
        for name in ('model', 'Adam', 'parameters'):
            require(result['entry_'+name] != result['updated_'+name], 'Actual updated state: '+name)
        require(len(result['bn_entry']) == 2 and result['bn_after'] ==
                {k: v+2 for k, v in result['bn_entry'].items()}, 'First branch BN commitment per microbatch')
        require(result['updates'] == packet['known_completed_updates'] == 1
                and packet['possible_partial_step'] is False and packet['actual_updates_certified'] == 1
                and result['generation'] == result['quality_scores'] == packet['generation'] == packet['quality_scores'] == 0,
                'Minimum training only, not quality generation/scoring')
        snapshot = result['snapshot']; path = Path(snapshot['path']).resolve()
        require(path == self.worker_root/'evidence'/('minimum_update_'+result['arm']+'.tar')
                and path.is_file() and path.stat().st_size == snapshot['bytes']
                and type(snapshot['sha256']) is str and len(snapshot['sha256']) == 64,
                'Current arm owned diagnostic snapshot')
        return packet


def owner(context_path):
    started = time.monotonic()
    context = json.loads(Path(context_path).read_text(encoding='utf-8'))
    definition = B.bound_json(context['definition_binding'])
    validate_activation(context, definition)
    root = Path(context['output_root']).resolve()
    require(root.is_relative_to(ROOT/'logs') and not root.exists(), 'Fresh single minimum-update run only')
    limits = Limits(**definition['limits'])
    root.mkdir(); current = actual_identity()['current']
    write_packet(root/'claim.json', dict(owner=current, started=started, context_binding=B.binding(context_path),
                 scope=context['scope'], single_attempt=True, automatic_retry=False))
    # Consume this accepted identity before preflight. A refusal is also a
    # terminal single attempt, with no worker or grant issued.
    try:
        import psutil
        import shutil
        free = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, check=True, timeout=10).stdout.strip().splitlines()
        host, disk = psutil.virtual_memory().available, shutil.disk_usage(ROOT).free
        require(len(free) == 1 and float(free[0])*2**20 >= 10 << 30 and host >= 16 << 30 and disk >= 8 << 30,
                'Original GPU/host/disk preflight floors')
        require(time.monotonic()-started < limits.setup_seconds, 'Setup remains inside fixed owner budget')
    except BaseException as exc:
        final = dict(status='STOP', failure=dict(phase='PREFLIGHT', type=type(exc).__name__, message=str(exc)),
                     stages=[], observed_native_counters=[], workers_started=0, known_completed_updates=0,
                     possible_partial_step=False, actual_updates_certified=0, generation=0, quality_scores=0,
                     elapsed_seconds=time.monotonic()-started, automatic_retry=False, queue=[])
        write_packet(root/'owner_result.json', final)
        print(json.dumps(dict(status='STOP', phase='PREFLIGHT', workers_started=0, actual_updates_certified=0)), flush=True)
        return final
    write_packet(root/'preflight.json', dict(host_available_bytes=host, disk_free_bytes=disk, GPU_free_MiB=free))
    controls, records = original_process_controls(), []
    monitor = minimum_monitor(definition['source_bindings']['assets/c010_antithetic_pair_supervision_v1.py'])
    register = registration_body()
    for arm in ('I', 'AT'):
        wr = root/('MINSTEP_'+arm); wr.mkdir()
        contract = dict(schema='c010_minimum_update_scope_v1', stage='MINSTEP_'+arm, nonce=secrets.token_hex(24),
            owner=current, root=str(wr), family=str(root), owner_started=started,
            deadline=min(started+limits.total_seconds-limits.cleanup_seconds, time.monotonic()+limits.arm_seconds),
            definition_sha256=canonical_sha(definition), training_authorized=True, minimum_update_only=True,
            generation_authorized=False, scoring_authorized=False, per_arm=PER_ARM, fixture_only=False)
        write_packet(wr/'bootstrap.json', dict(contract=contract, definition_binding=context['definition_binding'],
                     activation_binding=B.binding(context_path)))
        known, process = {}, None
        try:
            with (wr/'stdout.txt').open('xb') as stdout:
                process = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), '--child', str(wr)],
                    cwd=str(ROOT), stdout=stdout, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'),
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                packet, launcher, expected = register(process, wr, contract, controls, known,
                    min(contract['deadline'], time.monotonic()+30))
                job = MinimumJob(process, wr, root, packet, launcher, expected)
                observed = monitor(StageSupervisor(), job, controls, expected=expected, limits=limits, owner_started=started)
        except BaseException as error:
            cleanup_error = None
            if process is not None:
                try:
                    controls.observe_tree(process, known, enforce=False)
                    controls.stop_known(known, min(started+limits.total_seconds, time.monotonic()+limits.cleanup_seconds))
                    process.wait(timeout=5)
                except BaseException as cleanup: cleanup_error = str(cleanup)
            observed = dict(status='STOP', failure=dict(type=type(error).__name__, message=str(error)),
                            cleanup_error=cleanup_error, exits=controls._owned_exit_observation(known), handoff=None)
        terminal = read_packet(wr/'completion.json') if Path(str(wr/'completion.json')+'.ready').exists() else None
        record = dict(arm=arm, supervisor=observed, worker_terminal=terminal)
        records.append(record); write_packet(root/('stage_'+arm+'.json'), record)
        if observed['status'] != 'PASS_STAGE_HANDOFF_ONLY': break
    passed = len(records) == 2 and all(s['supervisor']['status'] == 'PASS_STAGE_HANDOFF_ONLY' for s in records)
    anchors_match = passed and records[0]['worker_terminal']['result']['restore_anchor'] == records[1]['worker_terminal']['result']['restore_anchor']
    native = [None if s['worker_terminal'] is None else s['worker_terminal']['observed_counters'] for s in records]
    completed = sum(c['steps_completed'] for c in native if c is not None)
    partial = any(c['possible_partial_step'] for c in native if c is not None)
    unknown = any(c is None for c in native)
    final = dict(status='PASS_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE' if passed and anchors_match else 'STOP',
                 stages=records, observed_native_counters=native, common_restore_anchor_matches=anchors_match,
                 known_completed_updates=completed, possible_partial_step=True if partial else None if unknown else False,
                 actual_updates_certified=None if partial or unknown else completed, generation=0, quality_scores=0,
                 no_quality_claim=True, elapsed_seconds=time.monotonic()-started, automatic_retry=False, queue=[])
    write_packet(root/'owner_result.json', final)
    print(json.dumps({k: final[k] for k in ('status', 'elapsed_seconds', 'known_completed_updates',
                                          'possible_partial_step', 'actual_updates_certified', 'generation', 'quality_scores')}), flush=True)
    return final


def child(root):
    wr = Path(root).resolve(); bootstrap = read_packet(wr/'bootstrap.json'); c = bootstrap['contract']
    definition = B.bound_json(bootstrap['definition_binding']); context = B.bound_json(bootstrap['activation_binding'])
    validate_activation(context, definition)
    require(c['root'] == str(wr) and c['family'] == context['output_root']
            and c['definition_sha256'] == canonical_sha(definition), 'Current minimum-update bootstrap')
    me = actual_identity()['current']
    write_packet(wr/'registration.json', dict(**me, stage=c['stage'], nonce=c['nonce'], contract_sha256=canonical_sha(c)))
    while not Path(str(wr/'grant.json')+'.ready').exists():
        require(time.monotonic() < c['deadline'], 'Current minimum-update registration deadline'); time.sleep(.02)
    lease = MinimumUpdateLease(read_packet(wr/'grant.json'), c); lease.check('PUBLISH')
    probe = WorkerResourceProbe(); budget = Budget(Limits(**definition['limits']), probe.sample, started=c['owner_started'])
    output = OwnedOutput(wr/'evidence', budget); services = MinimumUpdateServices()
    class ObservedCounters(Counters):
        def __init__(self, *a, **k): super().__init__(*a, **k); services.observation_counter = self
    body = types.FunctionType(M._owned_body.__code__, dict(M._owned_body.__globals__, Counters=ObservedCounters),
                              M._owned_body.__name__, M._owned_body.__defaults__, M._owned_body.__closure__)
    result = error = None
    try:
        services._initialize_owned(lease, definition, probe=probe, budget=budget, output=output)
        budget.stage_start(c['stage'], definition['limits']['arm_seconds'])
        result = body(services, c['stage'].removeprefix('MINSTEP_'), c['family'])
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
    finally:
        services.close() if getattr(services, 'guard', None) is not None else None
    counter, guard = getattr(services, 'observation_counter', None), getattr(services, 'guard', None)
    native = None if counter is None else counter.receipt()
    completed = 0 if native is None else native['steps_completed']
    partial = None if native is None else native['possible_partial_step']
    packet = dict(status='STOP' if error else result['status'], worker=me, stage=c['stage'], nonce=c['nonce'],
                  contract_sha256=canonical_sha(c), error=error, result=result, observed_counters=native,
                  API_counts=None if guard is None else guard.receipt(), IO_denials=getattr(getattr(services, 'io', None), 'denied', None),
                  known_completed_updates=completed, possible_partial_step=partial,
                  actual_updates_certified=None if partial is not False else completed,
                  generation=0, quality_scores=0, automatic_retry=False, queue=[])
    write_packet(wr/'completion.json', packet)
    if error: raise SystemExit(1)


if __name__ == '__main__':
    require(len(sys.argv) == 3 and sys.argv[1] in ('--owner', '--child'), 'Exact minimum-update mode')
    V5.configure_process_environment()
    (owner if sys.argv[1] == '--owner' else child)(sys.argv[2])
