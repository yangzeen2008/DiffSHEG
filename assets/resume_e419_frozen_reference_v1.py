"""Reuse the admitted E417 reference; consume a new launch only after inventory.

Preparation uses a genuine archived capture, with parameter-file opens blocked.
The original stopped case and its reference remain immutable.
"""
from pathlib import Path
import ast
import importlib
import json
import os
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/resume_e419_frozen_reference_v1.py'
NS = 'logs/e419_frozen_reference_resume_20261018'
OUT = ROOT / NS
OLD = 'logs/e417_reference_first_direction_preparation_20261018'
PROBE = 'assets/probe_e419_direction_resume_v1.py'
REVIEW = 'assets/audit_e419_direction_resume_v1.py'
PROTECTION = 'assets/column_protection_e419_v1.py'
SCOPE = 'ONE_E419_REUSE_ADMITTED_REFERENCE_SINGLE_JVP_ZERO_UPDATES'


def read(path):
    return json.loads((ROOT / path).read_bytes())


def probe():
    return importlib.import_module('assets.probe_e419_direction_resume_v1')


def publish(path, value):
    ast.parse(value)
    with (ROOT / path).open('x', encoding='utf8', newline='\n') as handle:
        handle.write(value)


def reference_ready(p, *, budget=lambda: None):
    """Small bound files and original identities; never open a parameter map."""
    protocol = p.load('protocol_v1.json')
    lineage = protocol['reference_reuse']
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row, budget)
    for row in protocol['materials']:
        budget()
        if row['binding']['bytes'] < 4 << 20:
            p.verify(p.clean_row(row), budget)
        else:
            p.require(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'],
                      'Original large material identity unchanged')
    for key in ('original_reference_binding', 'independent_admission_binding',
                'original_reference_plan_binding', 'original_stop_binding'):
        bound = lineage[key]
        p.require(p.snapshot(bound['path'], budget)['binding'] == bound,
                  'Admitted reference lineage unchanged')
    ref = p.load('stable_parameter_reference_v1.json')
    p.require((OUT / 'stable_parameter_reference_v1.json').read_bytes()
              == (ROOT / lineage['original_reference_binding']['path']).read_bytes(),
              'Byte-identical frozen reference, original binding not rewritten')
    admission = read(lineage['independent_admission_binding']['path'])
    original = read(lineage['original_stop_binding']['path'])
    p.require(admission['status'] == 'PASS_E418_COMPLETED_CPU_REFERENCE_ONLY_GPU_RESOURCE_GATE_STOP'
              and admission['original_reference_binding'] == lineage['original_reference_binding']
              and original['inner_resources_never_constructed']
              and ref['status'] == 'PASS_E417_FULL_PARAMETER_REFERENCE_FROZEN_BEFORE_JVP'
              and ref['protocol_binding'] == lineage['original_protocol_binding']
              and ref['all22_full_SHA_and_named_verified'] and ref['all_input_handles_closed']
              and ref['complete_coordinates'] == 156042224
              and ref['fully_read_bytes'] == 27463431424 and ref['raw_JVP_not_observed']
              and ref['source_gradient_binding'] == protocol['signed_gradient_binding']
              and ref['positive_raw_normalizer'] == protocol['direction_raw_norm'],
              'Same complete pre-output reference and unused actual JVP')
    plan = read(lineage['original_reference_plan_binding']['path'])
    p.require(p.load('CPU_reference_plan_v1.json') == plan,
              'Copied reference plan preserves the original layout and map identities')
    for row in plan['parameter_maps']:
        budget()
        p.require(c.identity(c.plain(ROOT / row['binding']['path'])) == row['identity'],
                  'Every original fully verified parameter map identity unchanged')
    p.require(ref['full22_file_bindings'] == [x['binding'] for x in plan['parameter_maps']],
              'Same full22 map order')
    return ref


def inventory():
    result = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.free',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    row = [x.strip() for x in result.stdout.strip().split(',')]
    exact = result.returncode == 0 and len(row) == 3 and row[:2] == [c.UUID, c.GPU_NAME]
    free = int(row[2]) if exact else None
    return dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
                exact_device=exact, free_MiB=free, required_free_MiB=10240,
                GPU_gate_passed=exact and free >= 10240, model_calls=0)


def prepare():
    c.framework_free()
    c.require(not OUT.exists(), 'Fresh continuation namespace')
    old = read(OLD + '/protocol_v1.json')
    admission = read(OLD + '/CPU_reference_independent_admission_v1.json')
    c.require(admission['new_actual_JVPs'] == 0 and admission['STOP_not_reclassified'],
              'Original stopped case has no actual JVP')
    for row in old['sources'] + old['protected']:
        c.verify(row)
    text = (ROOT / 'assets/probe_e417_direction_v1.py').read_text('utf8')
    text = text.replace("SOURCE='assets/probe_e417_direction_v1.py'", "SOURCE='" + PROBE + "'")
    text = text.replace("REVIEW='assets/audit_e417_direction_v1.py'", "REVIEW='" + REVIEW + "'")
    text = text.replace("START='assets/start_e417_direction_v1.py'", "START='" + SOURCE + "'")
    text = text.replace("COORD='logs/run_e417_direction_pipeline_20261018_v1.py'", "COORD='" + SOURCE + "'")
    text = text.replace("BATCH_NS='" + OLD + "'", "BATCH_NS='" + NS + "'")
    text = text.replace("SCOPE='ONE_E417_REFERENCE_FIRST_DIRECTION_AND_CPU_TOTAL_2100_SECONDS'",
                        "SCOPE='" + SCOPE + "'")
    # Only current-case labels change. The immutable reference keeps E417 status.
    text = text.replace('COMPLETE_ONE_E417_', 'COMPLETE_ONE_E419_').replace(
                        'E417_ONE_DIRECTION_STOP_', 'E419_ONE_DIRECTION_STOP_')
    publish(PROBE, text)
    review = (ROOT / 'assets/audit_e417_direction_v1.py').read_text('utf8')
    review = review.replace('from assets import probe_e417_direction_v1 as p',
                            'from assets import probe_e419_direction_resume_v1 as p')
    review = review.replace("SOURCE='assets/audit_e417_direction_v1.py'", "SOURCE='" + REVIEW + "'")
    review = review.replace('from assets.column_protection_e417_v1 import protect',
                            'from assets.column_protection_e419_v1 import protect')
    review = review.replace('COMPLETE_ONE_E417_', 'COMPLETE_ONE_E419_').replace(
        'PASS_E417_REFERENCE_FIRST_REAL_JVP30_', 'PASS_E419_REFERENCE_FIRST_REAL_JVP30_').replace(
        'PASS_E417_ACTUAL_RESPONSE_REVIEW', 'PASS_E419_ACTUAL_RESPONSE_REVIEW')
    publish(REVIEW, review)
    protection = (ROOT / 'assets/column_protection_e417_v1.py').read_text('utf8').replace(
        'from assets import probe_e417_direction_v1 as p',
        'from assets import probe_e419_direction_resume_v1 as p')
    publish(PROTECTION, protection)
    OUT.mkdir()
    p = probe()
    for name in ('stable_parameter_reference_v1.json', 'CPU_reference_plan_v1.json'):
        with (OUT / name).open('xb') as handle:
            handle.write((ROOT / OLD / name).read_bytes())
    lineage = dict(original_reference_binding=c.snapshot(OLD+'/stable_parameter_reference_v1.json')['binding'],
        independent_admission_binding=c.snapshot(OLD+'/CPU_reference_independent_admission_v1.json')['binding'],
        original_reference_plan_binding=c.snapshot(OLD+'/CPU_reference_plan_v1.json')['binding'],
        original_stop_binding=c.snapshot(OLD+'/actual_outcome_v1.json')['binding'],
        original_protocol_binding=c.snapshot(OLD+'/protocol_v1.json')['binding'])
    paths = list(dict.fromkeys([r['binding']['path'] for r in old['sources']]
                              + [SOURCE, PROBE, REVIEW, PROTECTION,
                                 'assets/finalize_e418_reference_ready_GPU_blocked_v1.py']))
    material = old['materials'] + [dict(role=role, **c.snapshot(path)) for role, path in (
        ('frozen_reference', lineage['original_reference_binding']['path']),
        ('reference_admission', lineage['independent_admission_binding']['path']))]
    protocol = dict(old, status='PREPARED_E419_REUSE_FROZEN_REFERENCE_NO_NEW_JVP',
        sources=[c.snapshot(path) for path in paths], materials=material, reference_reuse=lineage,
        prospective_scope='Continue the unused same single JVP using the admitted frozen reference. No original-case retry, reference reread, new VJP, solve, finite point, update, training or follow-on batch.',
        reference_CPU_seconds=0, reuse_reference_check_seconds=60,
        reference_before_GPU_required=True, launch_only_after_fresh_resource_gate=True,
        repeated_duration_permission_required=False)
    pb = p.save('protocol_v1.json', protocol)
    cpu = p.save('CPU_review_plan_v1.json', dict(status='FROZEN_E419_REAL_JVP30_AND_FULL_PROTECTION',
        protocol_binding=pb, source_binding=c.snapshot(REVIEW)['binding'],
        CPU_seconds=240, latest_owner_second=2040, CPU_RSS_bytes=2 << 30))
    p.save('user_authorization_v1.json', dict(scope=SCOPE, direct_human_reply_confirmed=True,
        human_instruction='按方案继续推进主线',
        prior_human_duration_instruction='不要再问我了，多少分钟都允许',
        duration_selected_by_operator_seconds=2100, protocol_binding=pb,
        CPU_plan_binding=cpu, source_binding=c.snapshot(SOURCE)['binding'],
        maximum_unused_actual_JVPs=1, parameter_VJPs=0, new_parameter_points=0,
        new_solves=0, new_updates=0, automatic_retries=0, training_authorized=False))
    p.save('preflight_attempt_v1.json', dict(parent_pid=os.getpid(), maximum_CPU_seconds=90,
        historical_capture='logs/e404_certificate_direction_preparation_20261018/direction_primal_and_tangent_v1.npz',
        parameter_map_opens_forbidden=True, new_GPU_calls=0))
    _, jobs, closer, support = p.helpers()
    proc = job = construction = cleanup = None
    errors = []
    began = time.monotonic()
    def budget():
        p.require(time.monotonic()-began < 110 and not (OUT/'STOP.json').exists(),
                  'CPU preparation 110 seconds/STOP')
        if job is not None:
            members = job.members()
            p.require(len(members) <= 1 and sum(x['rss_bytes'] for x in members.values()) < 2 << 30,
                      'One CPU preflight process/2GiB')
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as error:
            construction = error
            raise
        with (OUT/'preflight_stdout.txt').open('xb') as out, (OUT/'preflight_stderr.txt').open('xb') as err:
            proc = subprocess.Popen([p.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT/SOURCE),
                '--preflight-worker'], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''),
                stdout=out, stderr=err, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                time.sleep(.1)
        p.require(proc.returncode == 0, 'Genuine archived capture and reused reference preflight')
    except BaseException as error:
        errors.append(dict(type=type(error).__name__, message=str(error)))
    finally:
        if construction is not None:
            job = jobs.recover_failed_job(construction)
        if job is not None:
            cleanup = support.cleanup_original(proc, job, closer.close_original_popen_handle,
                lambda stage, error: errors.append(dict(stage=stage, message=str(error))))
    p.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed']
              and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],
              'CPU preparation original Job/handle closed')
    receipt = p.save('preflight_outcome_v1.json', dict(
        status='PASS_E419_REFERENCE_REUSE_AND_GENUINE_CAPTURE_PREFLIGHT' if not errors else 'STOP_E419_CPU_PREPARATION',
        errors=errors, owned_cleanup=cleanup, CPU_parent_seconds=time.monotonic()-began,
        actual_GPU_calls=0, full_parameter_reads=0, actual_JVPs=0))
    p.require(not errors, 'Complete CPU preparation: '+str(errors))
    print(json.dumps(dict(status='PASS_E419_CPU_PREPARATION', receipt=receipt)), flush=True)


def preflight_worker():
    p = probe()
    p.common.framework_free()
    began = time.monotonic()
    p.require(os.getppid() == p.load('preflight_attempt_v1.json')['parent_pid'], 'Actual CPU owner')
    plan = p.load('CPU_reference_plan_v1.json')
    forbidden = {str((ROOT/x['binding']['path']).resolve()).casefold() for x in plan['parameter_maps']}
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            p.require(os.path.abspath(os.fsdecode(args[0])).casefold() not in forbidden,
                      'No parameter-map opens during resumed CPU preparation')
    sys.addaudithook(audit)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import psutil
    process = psutil.Process()
    def budget():
        p.require(time.monotonic()-began < 90 and process.memory_info().rss < 2 << 30,
                  'Real CPU preflight 90 seconds/2GiB')
        p.require(not any(name.split('.')[0] in ('torch', 'models', 'datasets', 'trainers', 'scipy')
                          for name in sys.modules), 'CPU replay has no model, GPU or solver')
    ref = reference_ready(p, budget=budget)
    protocol = p.load('protocol_v1.json')
    materials = {x['role']: x for x in protocol['materials']}
    capture_path = p.load('preflight_attempt_v1.json')['historical_capture']
    with np.load(ROOT/capture_path, allow_pickle=False) as z:
        captured = {k: z[k].copy() for k in z.files}
    with np.load(ROOT/materials['anchor_raw']['binding']['path'], allow_pickle=False) as z:
        anchor = {k: z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/materials['normals']['binding']['path'], allow_pickle=False) as z:
        normals = z['normals'].copy()
    oldref = read('logs/e407_stable_native_reference_20261018_r2/uniform_stable_native28_reference_v2.json')
    spec = dict(read(materials['normal_spec']['binding']['path']),
        actual_stable_expected_native28=[x['stable_expected_native_adjoint'] for x in oldref['native28']])
    from assets.one_direction_data_e417_v1 import review_capture
    historical = review_capture(np, captured, anchor, normals, spec, protocol,
                                budget, p.require, direction_index=20)
    qpc, *_ = p.helpers()
    clock = qpc.clock_module().NativeQPC()
    sample = clock.sample()
    _, birth_seconds = p.common.native_birth()
    descriptor = qpc.clock_module().make_descriptor(sample, owner_nonce=uuid.uuid4().hex,
        owner_pid=os.getpid(), owner_create_time=birth_seconds, wall_seconds=2100)
    qpc.validate_descriptor(descriptor)
    p.check(protocol)
    budget()
    p.save('preflight_v1.json', dict(status='PASS_E419_ACTUAL_REFERENCE_REUSE_AND_ARCHIVED_CAPTURE',
        historical28_and13_primal3_history_replay=historical,
        reused_direction_named_digest=ref['rounded_direction_named_digest'],
        exact_frozen_reference_binding=p.snapshot(NS+'/stable_parameter_reference_v1.json')['binding'],
        original_reference_binding=protocol['reference_reuse']['original_reference_binding'],
        actual2100_descriptor=descriptor, parameter_map_open_audit_hook_installed=True,
        parameter_file_opens=0, new_GPU_calls=0, new_actual_JVPs=0,
        new_direction_materialized=False, CPU_seconds=time.monotonic()-began))


def coordinator():
    p = probe()
    p.common.framework_free()
    protocol = p.load('protocol_v1.json')
    auth = p.load('user_authorization_v1.json')
    p.require(auth['scope'] == SCOPE and auth['direct_human_reply_confirmed']
              and auth['protocol_binding'] == p.snapshot(NS+'/protocol_v1.json')['binding'],
              'Current continuation authorization, one unused JVP')
    qpc, jobs, closer, support = p.helpers()
    clock = qpc.clock_module().NativeQPC()
    _, birth_seconds = p.common.native_birth()
    descriptor = qpc.clock_module().make_descriptor(clock.sample(), owner_nonce=uuid.uuid4().hex,
        owner_pid=os.getpid(), owner_create_time=birth_seconds, wall_seconds=2100)
    p.save('pipeline_deadline_v1.json', dict(descriptor=descriptor,
        protocol_binding=auth['protocol_binding'], reference_reused=True, reference_full_rereads=0))
    job = active = construction = cleanup = None
    errors, closures, results = [], [], {}
    stage = 'reference_reuse'
    def elapsed():
        return (qpc.require_domain(descriptor, clock.sample())-descriptor['owner_start_tick'])/descriptor['frequency_hz']
    def budget(limit):
        p.require(elapsed() < limit and not (OUT/'STOP.json').exists(), 'Original continuation clock/STOP')
        if job is not None:
            members = job.members()
            p.require(len(members) <= (3 if stage == 'GPU' else 1)
                and sum(x['rss_bytes'] for x in members.values())
                    < (protocol['host_rss_bytes'] if stage == 'GPU' else 2 << 30),
                'Owned phase process and RSS limits')
    def phase(label, path, limit, hard_tick):
        nonlocal active, stage
        stage = label
        with (OUT/(label+'_stdout.txt')).open('xb') as out, (OUT/(label+'_stderr.txt')).open('xb') as err:
            active = subprocess.Popen([p.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT/path), '--run'],
                cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=out, stderr=err, creationflags=4)
            job.attach_and_resume(active)
            while active.poll() is None:
                budget(limit)
                p.require(qpc.require_domain(descriptor, clock.sample()) < hard_tick, 'Exact phase deadline')
                time.sleep(.1)
            rc = active.returncode
            closed = closer.close_original_popen_handle(active)
            p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,
                      'Original phase process handle closed')
            closures.append(dict(stage=label, result=closed))
            active = None
            results[label] = rc
        p.require(rc == 0, 'Actual continuation phase completed: '+label)
    try:
        ref = reference_ready(p, budget=lambda: budget(60))
        p.save('reference_reuse_verified_before_GPU_v1.json', dict(
            status='PASS_SAME_FULL_REFERENCE_REUSED_BEFORE_NEW_OUTPUT', sample=clock.sample(),
            actual_reference_binding=p.snapshot(NS+'/stable_parameter_reference_v1.json')['binding'],
            original_freeze_sample=ref['freeze_sample'], parameter_file_opens=0))
        try:
            job = jobs.create_owned_job(check=lambda: budget(60))
        except BaseException as error:
            construction = error
            raise
        now = clock.sample()
        frequency = descriptor['frequency_hz']
        gpu_tick = min(now['tick']+500*frequency, descriptor['owner_start_tick']+1800*frequency)
        p.save('GPU_phase_deadline_v1.json', dict(descriptor=descriptor, start_sample=now,
            supervisor_deadline_tick=min(now['tick']+480*frequency, descriptor['owner_start_tick']+1780*frequency),
            independent_deadline_tick=gpu_tick,
            reference_binding=p.snapshot(NS+'/stable_parameter_reference_v1.json')['binding'],
            protocol_binding=auth['protocol_binding']))
        phase('GPU', PROBE, 1800, gpu_tick)
        outcome = p.load('actual_outcome_v1.json')
        clean = outcome['owned_cleanup']
        p.require(not outcome['errors'] and clean['job_empty'] and clean['job_close']['closed']
                  and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],
                  'GPU closed before CPU response review')
        phase('response_CPU', REVIEW, 2040, min(clock.sample()['tick']+240*frequency,
                                               descriptor['owner_start_tick']+2040*frequency))
        p.require(p.load('author_review_v1.json')['status']
                  == 'PASS_E419_REFERENCE_FIRST_REAL_JVP30_AND_ALL_PROTECTIONS',
                  'All30 real adjoints and complete physical protections')
    except BaseException as error:
        errors.append(dict(stage=stage, type=type(error).__name__, message=str(error)))
    finally:
        if construction is not None:
            job = jobs.recover_failed_job(construction)
        if job is not None:
            cleanup = support.cleanup_original(active, job, closer.close_original_popen_handle,
                lambda label, error: errors.append(dict(stage=label, message=str(error))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or cleanup['failure_facts']:
            errors.append(dict(type='CleanupIncomplete'))
    if elapsed() >= 2100:
        errors.append(dict(type='OwnerDeadlineExceeded'))
    bound = p.save('coordinator_result_v1.json', dict(
        status='PASS_E419_REUSED_REFERENCE_REAL_JVP30_AND_FULL_PROTECTION' if not errors else 'STOP_E419_NO_RETRY',
        errors=errors, stage_returncodes=results, total_seconds=elapsed(),
        original_deadline_descriptor=descriptor, coordinator_owned_handle_closures=closures,
        outer_owned_cleanup=cleanup, reference_full_rereads=0,
        actual_JVPs=1 if results.get('GPU') == 0 else 0,
        new_parameter_points=0, new_solves=0, new_updates=0, training_authorized=False))
    print(json.dumps(dict(binding=bound, errors=errors)), flush=True)
    return int(bool(errors))


def launch():
    p = probe()
    p.common.framework_free()
    p.require(p.load('preflight_outcome_v1.json')['status']
              == 'PASS_E419_REFERENCE_REUSE_AND_GENUINE_CAPTURE_PREFLIGHT', 'Genuine CPU preparation admitted')
    reference_ready(p)
    current = inventory()
    if not current['GPU_gate_passed']:
        with (OUT/'resource_wait_inventory_v1.jsonl').open('ab') as handle:
            handle.write((json.dumps(current, sort_keys=True)+'\n').encode())
        p.require(not (OUT/'root_attempt_v1.json').exists(), 'Resource wait consumes no attempt')
        print(json.dumps(dict(status='WAIT_E419_GPU_RESOURCE_GATE_LAUNCH_NOT_CONSUMED',
                              inventory=current, full_reference_rereads=0)), flush=True)
        return 0
    p.require(not (OUT/'root_attempt_v1.json').exists(), 'Single continuation, no automatic retry')
    p.save('root_attempt_v1.json', dict(root_pid=os.getpid(), inventory=current,
        authorization_binding=p.snapshot(NS+'/user_authorization_v1.json')['binding'],
        total_case_seconds=2100, root_guard_seconds=2110, automatic_retries=0))
    _, _, closer, _ = p.helpers()
    began = time.monotonic()
    proc = closed = None
    errors = []
    try:
        with (OUT/'root_stdout.txt').open('xb') as out, (OUT/'root_stderr.txt').open('xb') as err:
            proc = subprocess.Popen([p.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT/SOURCE), '--coordinator'],
                cwd=ROOT, stdout=out, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
            proc.wait(timeout=2110)
        p.require(proc.returncode == 0, 'Actual reused-reference continuation completed')
    except BaseException as error:
        errors.append(dict(type=type(error).__name__, message=str(error)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            closed = closer.close_original_popen_handle(proc)
            p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,
                      'Original coordinator physical handle closed')
    bound = p.save('root_coordinator_outcome_v1.json', dict(
        status='PASS_E419_ROOT_AND_HANDLE_CLOSED' if not errors else 'STOP_E419_ROOT_NO_RETRY',
        errors=errors, original_coordinator_handle_close=closed,
        root_elapsed_seconds=time.monotonic()-began, automatic_retries=0,
        new_parameter_points=0, new_solves=0, new_updates=0, training_authorized=False))
    print(json.dumps(dict(binding=bound, errors=errors)), flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['--prepare']:
        prepare()
    elif sys.argv[1:] == ['--preflight-worker']:
        preflight_worker()
    elif sys.argv[1:] == ['--launch']:
        sys.exit(launch())
    elif sys.argv[1:] == ['--coordinator']:
        sys.exit(coordinator())
    else:
        raise SystemExit('Explicit preparation or accepted one-JVP continuation only')
