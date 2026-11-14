"""Shared bounded inference lifecycle; imports neither NumPy nor Torch."""
from pathlib import Path
import ast
import copy
import json
import math
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import c010_known_expression_pair_protocol_v1 as contract
from assets import probe_e250_cold_sampling_cost_v2 as c

PREP = 'logs/c010_known_expression_pair_execution_preflight_20261024_r2'
RUN = 'logs/c010_known_expression_pair_inference_20261024'
PROTOCOL = 'logs/c010_known_expression_paired_preparation_20261024/paired_inference_protocol_v1.json'
LAUNCHER = 'assets/run_c010_known_expression_pair_v2.py'
WORKER = 'assets/c010_known_expression_pair_worker_v2.py'
SOURCES = [LAUNCHER, WORKER, 'assets/c010_known_expression_pair_runtime_v2.py', 'assets/run_c010_known_expression_pair_v1.py', 'assets/c010_known_expression_pair_worker_v1.py', 'assets/c010_known_expression_pair_runtime_v1.py']
require = c.require
read = contract.read
bind = contract.binding
check = contract.check


def save(folder, name, value):
    raw = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode('utf8')
    require(len(raw) < 8 << 20 and export_bytes(folder)+len(raw) < 128 << 20, 'Bounded new metadata exports')
    with (folder/name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return bind((folder/name).relative_to(ROOT).as_posix())


def export_bytes(folder):
    return sum(f.stat().st_size for f in folder.rglob('*') if f.is_file())


def clock(token, stop):
    require(token['owner_deadline_ns']-token['owner_start_ns'] == 1440*10**9, 'Original fixed 1440-second owner')
    require(token['owner_start_ns'] <= time.monotonic_ns() < token['owner_deadline_ns'], 'C010_OWNER_DEADLINE')
    require(not stop.exists(), 'C010_STOP')


def verify_plan(plan, phase='ALL'):
    check(plan['protocol_binding'])
    protocol = read(plan['protocol_binding']['path'])
    for item in plan['entry_bindings'] + protocol['source_bindings']:
        check(item)
    check(protocol['old_plan_binding'])
    for item in read(protocol['old_plan_binding']['path'])['source_bindings']:
        check(item)
    for key in ('environment_binding', 'platform_binding', 'configuration', 'selection_binding'):
        check(protocol[key])
    if phase in ('ALL', 'GPU'):
        check(protocol['checkpoint']); check(protocol['banks']['monitor_generation'])
        for row in protocol['baseline_captures']:
            check(row['binding'])
    if phase in ('ALL', 'CPU'):
        check(protocol['banks']['monitor_scoring']); check(protocol['scoring']['topology_binding'])
        for item in protocol['baseline_scores']:
            check(item)
    return protocol


def closed(clean):
    handle = clean['popen_close']
    require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts']
            and handle['physical_handle_closed'] and handle['primary_failure'] is None
            and not handle['secondary_failures'], 'Original Job empty and physical handles closed')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    original = handle['original_process']
    return not_live(dict(pid=original['pid'], native_birth_100ns=original['native_create_time_100ns']))


def owned(folder, phase, token, environment, guard=None):
    """Adapt E580 owner dispatch/time bounds; reuse original native Job and cleanup."""
    c.framework_free()
    qpc, unused, closer, support = c.helpers()
    jobs = qpc.load_bound_module(environment['phase_job_factory_source']['binding'])
    job = proc = construction = cleanup = None
    errors = []; peak = 0; began = time.monotonic(); ready_at = None
    def budget():
        nonlocal peak, ready_at
        if guard:
            require(time.monotonic()-began < 8, 'C010_GUARD_WATCHDOG')
            if (folder/'guard_ready_v1.json').exists():
                ready_at = ready_at or time.monotonic()
                if guard == 'STOP' and not (folder/'STOP.json').exists():
                    save(folder, 'STOP.json', dict(reason='CPU preflight of actual STOP path'))
                if guard == 'HANG':
                    require(time.monotonic()-ready_at < .5, 'C010_FORCED_GUARD_WATCHDOG')
        else:
            clock(token, folder/'STOP.json')
            require(time.monotonic()-began < (900 if phase == 'GPU' else 480), 'C010_PHASE_DEADLINE')
            require(export_bytes(folder) < 128 << 20, 'Owner export cap')
        if job is not None:
            members = job.members(); peak = max(peak, sum(r['rss_bytes'] for r in members.values()))
            require(len(members) <= 1 and peak < (256 << 20 if guard else 8 << 30), 'One owned child and RSS cap: '+json.dumps(members))
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as exc:
            construction = exc; raise
        env = dict(os.environ, **environment['expected_GPU' if phase == 'GPU' and not guard else 'expected_CPU'],
                   C010_PAIR_NONCE=token['nonce'], OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        args = ['--run', folder.relative_to(ROOT).as_posix(), '--phase', phase]
        if guard:
            args += ['--guard', guard]
        with (folder/(phase+'_stdout.txt')).open('xb') as stdout, (folder/(phase+'_stderr.txt')).open('xb') as stderr:
            proc = subprocess.Popen([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT/WORKER)]+args,
                                    cwd=ROOT, env=env, stdout=stdout, stderr=stderr, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget(); time.sleep(.01 if guard else .1)
        require(proc.returncode == 0, 'Actual worker exit code zero')
    except BaseException as exc:
        errors.append(dict(type=type(exc).__name__, message=str(exc)))
    finally:
        if construction is not None:
            try:
                job = jobs.recover_failed_job(construction)
            except BaseException as exc:
                errors.append(dict(stage='recover', message=str(exc)))
        if job is not None:
            cleanup = support.cleanup_original(proc, job, closer.close_original_popen_handle,
                lambda stage, exc: errors.append(dict(stage=stage, message=str(exc))))
    outcome = dict(errors=errors, owned_cleanup=cleanup, resources_closed=bool(cleanup and closed(cleanup)),
                   peak_RSS_bytes=peak, seconds=time.monotonic()-began)
    save(folder, phase+'_owned_outcome_v1.json', outcome)
    return outcome


def score_function():
    """Extract the unchanged genuine E580 per-case body, excluding training checks."""
    path = 'assets/e580_paired_recipe_score_worker_v3.py'
    tree = ast.parse((ROOT/path).read_text('utf8'))
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For) and ast.unparse(n.target) == '(index, source)']
    require(len(loops) == 1, 'One original E580 per-case scoring block')
    body = loops[0].body
    end = next(i for i,n in enumerate(body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'name')
    require(isinstance(body[end-1], ast.Assign) and ast.unparse(body[end-1].targets[0]) == 'row', 'Original complete score row before publication')
    function = ast.parse('def score(arrays,index,bank,source,capture,plan,budget,np,torch,Rotation,compute_rollout_objectives,profile,primitive_values,p,topology):\n pass').body[0]
    function.body = copy.deepcopy(body[:end]) + [ast.Return(value=ast.Name(id='row', ctx=ast.Load()))]
    unit = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(math=math)
    exec(compile(unit, path+':UNCHANGED_CASE_BODY', 'exec'), namespace)
    return namespace['score'], ast.unparse(unit)
