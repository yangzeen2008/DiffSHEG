"""Default: framework-free CPU validation. Real training requires a separate human action receipt."""
from pathlib import Path
import argparse, ast, ctypes, hashlib, json, os, struct, subprocess, sys, time, uuid, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import execute_e580_selected_bank_v1 as bank_export
from assets.e580_paired_recipe_methods_v1 import method_unit

NS = 'logs/e580_matched_pilot_bank_and_driver_20261020'
RUN = 'logs/e580_matched_recipe_pilot_20261020'
PLAN = NS + '/paired_pilot_launch_plan_v1.json'
SELF = 'assets/run_e580_matched_recipe_pilot_v1.py'
c = bank_export.c
require = c.require
read = bank_export.read
bind = bank_export.bind
save = bank_export.save


def check(binding, budget=lambda: None):
    require(c.snapshot(binding['path'], budget)['binding'] == binding, 'Frozen input: ' + binding['path'])


def clock(token, stop):
    require(token['owner_deadline_ns'] - token['owner_start_ns'] == 1800 * 10**9, 'One original 1800-second owner')
    require(token['owner_start_ns'] <= time.monotonic_ns() < token['owner_deadline_ns'], 'E580_OWNER_DEADLINE')
    require(not stop.exists(), 'E580_STOP')


def validate():
    c.framework_free()
    plan = read(PLAN)
    for binding in plan['input_bindings']:
        check(binding)
    shapes = {}
    # Parse actual uncompressed NPY headers with stdlib; no NumPy/Torch/model imports.
    for role, binding in plan['banks'].items():
        check(binding)
        fields = {}
        with zipfile.ZipFile(ROOT / binding['path']) as archive:
            for info in archive.infolist():
                require(info.compress_type == zipfile.ZIP_STORED and info.filename.endswith('.npy'), 'Plain exclusive NPY fields')
                with archive.open(info) as stream:
                    require(stream.read(6) == b'\x93NUMPY', 'Real NPY header')
                    version = stream.read(2)
                    size = struct.unpack('<H' if version == b'\x01\x00' else '<I', stream.read(2 if version == b'\x01\x00' else 4))[0]
                    header = ast.literal_eval(stream.read(size).decode('latin1').strip())
                require(not header['fortran_order'] and header['descr'] in ('<f4', '<i8', '<i4'), 'Finite numeric bank schema')
                fields[info.filename[:-4]] = dict(shape=list(header['shape']), dtype=header['descr'])
        require(fields == plan['bank_schema'][role], 'Exact exported schema ' + role)
        shapes[role] = fields
    _, names = method_unit()
    require(names == plan['exact_trainer_methods'], 'Exact real trainer closure')
    a, b = [read(binding['path'])['configuration'] for binding in plan['variant_bindings']]
    require(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)) == ['fm_expression_condition', 'name'], 'Only frozen recipe/admin difference')
    require([a['fm_expression_condition'], b['fm_expression_condition']] == ['x0', 'velocity'], 'Original recipe order')
    rows = read(plan['schedule_binding']['path'])['rows']
    require(len(rows) == 240 and all(len(r['indices']) == 8 for r in rows), '240 exact batch8 steps')
    require(plan['expected_forwards'] == 6400 + 482 + 4 == 6886 and plan['hard_forward_cap'] == 7000, 'Actual NFE arithmetic')
    require(plan['optimizer_update_cap'] == 482 and plan['owner_seconds'] == 1800, 'Original proposed costs')
    c.framework_free()
    return dict(status='PASS_CPU_DATA_SOURCE_AND_SCHEDULE_VALIDATION', selected_records=416,
        exact_trainer_methods=names, checked_bank_shapes=shapes, optimizer_updates=0,
        model_loaded=False, GPU_started=False, actual_training_runtime_tested=False)


def available_memory():
    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(key, ctypes.c_ulonglong) for key in
            ('total_phys', 'avail_phys', 'total_page', 'avail_page', 'total_virtual', 'avail_virtual', 'avail_extended')]
    status = Status(); status.length = ctypes.sizeof(status)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)), 'Actual host memory query')
    return status.avail_phys


def owned(folder, phase, token, env, guard=None):
    qpc, unused, closer, support = c.helpers()
    jobs = qpc.load_bound_module(env['phase_job_factory_source']['binding'])
    job = proc = cleanup = construction = None
    errors = []; peak = 0; triggered = False
    began = time.monotonic()
    def budget():
        nonlocal peak, triggered
        clock(token, folder / 'STOP.json')
        require(time.monotonic() - began < (5 if guard else 1500 if phase == 'GPU' else 180), 'Phase deadline')
        if job is not None:
            members = job.members()
            peak = max(peak, sum(row['rss_bytes'] for row in members.values()))
            require(len(members) <= 1 and peak < (256 << 20 if guard else 8 << 30), 'One owned worker/RSS cap')
        if guard == 'STOP' and not triggered and (folder / 'guard_ready_v1.json').exists():
            save(folder, 'STOP.json', dict(reason='Actual original paired-owner STOP guard'))
            triggered = True
    try:
        try:
            job = jobs.create_owned_job(check=budget)
        except BaseException as exc:
            construction = exc; raise
        environment = dict(os.environ, **env['expected_GPU' if phase == 'GPU' and not guard else 'expected_CPU'],
            E580_PILOT_NONCE=token['nonce'], OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        source = SELF if guard else 'assets/e580_paired_recipe_' + ('gpu' if phase == 'GPU' else 'score') + '_worker_v1.py'
        args = ['--guard-worker', str(folder.relative_to(ROOT)), guard] if guard else []
        with (folder / (phase + '_stdout.txt')).open('xb') as stdout, (folder / (phase + '_stderr.txt')).open('xb') as stderr:
            proc = subprocess.Popen([c.BASE, '-I', '-S', '-B', '-X', 'utf8', str(ROOT / source)] + args,
                cwd=ROOT, env=environment, stdout=stdout, stderr=stderr, creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                # STOP/deadline guards certify worker detection as well as owner cleanup.
                if guard:
                    require(time.monotonic() - began < 5, 'Actual guard watchdog')
                    if guard == 'STOP' and not triggered and (folder / 'guard_ready_v1.json').exists():
                        save(folder, 'STOP.json', dict(reason='Actual production STOP guard')); triggered = True
                else:
                    budget()
                time.sleep(.01 if guard else .1)
        require(proc.returncode == 0, 'Actual worker returned zero')
    except BaseException as exc:
        errors.append(dict(type=type(exc).__name__, message=str(exc)))
    finally:
        if construction is not None:
            try: job = jobs.recover_failed_job(construction)
            except BaseException as exc: errors.append(dict(stage='recover', message=str(exc)))
        if job is not None:
            cleanup = support.cleanup_original(proc, job, closer.close_original_popen_handle,
                lambda stage, exc: errors.append(dict(stage=stage, message=str(exc))))
    result = dict(errors=errors, owned_cleanup=cleanup, resources_closed=bool(cleanup and bank_export.closed(cleanup)),
        peak_RSS_bytes=peak, seconds=time.monotonic()-began)
    save(folder, phase + '_owned_outcome_v1.json', result)
    return result


def guard_worker(folder_name, mode):
    c.framework_free(); folder = ROOT / folder_name; token = read(folder_name + '/token_v1.json')
    require(os.getppid() == token['parent_pid'] and os.environ['E580_PILOT_NONCE'] == token['nonce'], 'Actual guard identity')
    check(token['executor_binding'])
    save(folder, 'guard_ready_v1.json', dict(framework_imported=False))
    try:
        while True: clock(token, folder / 'STOP.json'); time.sleep(.005)
    except RuntimeError as exc:
        require(str(exc) == ('E580_STOP' if mode == 'STOP' else 'E580_OWNER_DEADLINE'), 'Exact production stop')
        save(folder, 'guard_result_v1.json', dict(status='PASS_ACTUAL_1800S_OWNER_GUARD', condition=str(exc)))


def execute(authorization):
    # This branch is never entered by CPU preparation/heartbeat validation.
    c.framework_free(); validate(); action = read(authorization)
    require(action.get('action') == 'START_ONE_E580_MATCHED_RECIPE_TRAINING_PILOT', 'Explicit human training action')
    require(action.get('human_requested_training') is True and action.get('launch_plan_binding') == bind(PLAN), 'Human action bound to this exact plan')
    require(action.get('maximum_attempts') == 1, 'No automatic continuation/retry')
    folder = ROOT / RUN; folder.mkdir(exist_ok=False)
    start = time.monotonic_ns(); token = dict(parent_pid=os.getpid(), nonce=uuid.uuid4().hex,
        owner_start_ns=start, owner_deadline_ns=start+1800*10**9, plan_binding=bind(PLAN), authorization_binding=bind(authorization))
    save(folder, 'run_consumed_v1.json', token)
    result = dict(status='STOP_INCOMPLETE_OR_UNPAIRED', phases=[], errors=[], training_admitted=False)
    try:
        plan = read(PLAN); env = read(plan['environment_binding']['path'])
        require(available_memory() >= 10 << 30, 'Need10GiB available physical host RAM')
        # The purpose-built NVIDIA query checks exactly the frozen UUID, without initializing CUDA.
        uuid_value = env['expected_GPU']['CUDA_VISIBLE_DEVICES']
        query = subprocess.run(['nvidia-smi', '-i', uuid_value, '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10, creationflags=0x08000000, check=True)
        actual_uuid, free_mib = query.stdout.strip().split(',')
        require(actual_uuid.strip() == uuid_value and int(free_mib) * (1 << 20) >= 9 << 30, 'Original GPU UUID and9GiB free')
        result['training_admitted'] = True
        for phase in ('GPU', 'CPU'):
            clock(token, folder / 'STOP.json')
            require(token['owner_deadline_ns'] - time.monotonic_ns() > (240 if phase == 'GPU' else 60) * 10**9, 'Reserve remaining scoring and cleanup')
            outcome = owned(folder, phase, token, env); result['phases'].append(outcome)
            require(not outcome['errors'] and outcome['resources_closed'], 'Actual phase complete and resources closed')
            proc = outcome['owned_cleanup']['popen_close']['original_process']
            from assets.audit_e273_single_real_field_precision_v1 import not_live
            not_live(dict(pid=proc['pid'], native_birth_100ns=proc['native_create_time_100ns']))
        result['status'] = read(RUN + '/CPU_score_result_v1.json')['status']
    except BaseException as exc:
        result['errors'].append(dict(type=type(exc).__name__, message=str(exc)))
    result['owner_seconds'] = (time.monotonic_ns()-start)/1e9
    save(folder, 'actual_outcome_v1.json', result)
    print(json.dumps(result, ensure_ascii=False))
    return not result['errors']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--execute-with-human-training-authorization')
    parser.add_argument('--guard-worker', nargs=2)
    args = parser.parse_args()
    if args.guard_worker: guard_worker(*args.guard_worker)
    elif args.execute_with_human_training_authorization: sys.exit(0 if execute(args.execute_with_human_training_authorization) else 1)
    else: print(json.dumps(validate(), ensure_ascii=False))
