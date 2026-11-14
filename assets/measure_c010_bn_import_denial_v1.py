"""One import-denial observer. No checkpoint input or model construction path."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/c010_bn_import_denial_real_LAN_20261108_once_v1'
WORK = ROOT/'.lan-runtime/bn_import_denial_v1'
CONTEXT = ROOT/'logs/c010_bn_import_denial_CPU_20261108_v1/plan.json'
START = time.monotonic()


def require(value,message):
    if not value:
        raise RuntimeError(message)


def save(name,value):
    data = json.dumps(value,indent=2,allow_nan=False).encode('utf-8')
    require(len(data) <= 1 << 20,'Bounded scalar output')
    with (RUN/name).open('xb') as f:
        f.write(data)


def main():
    import psutil
    me = psutil.Process()
    plan = json.loads(CONTEXT.read_text('utf-8'))
    require(plan['role'] == 'bn_import_denial_observer_once' and
            plan['remaining_wall_seconds'] == 10 and plan['owner_wall_seconds'] == 15 and
            plan['checkpoint_inputs'] == [], 'Exact import-only CPU10/owner15 scope')
    require(sys.version_info[:3] == (3,9,13) and
            Path(sys.base_prefix).resolve() == Path(plan['runtime_base_prefix']).resolve(),'Private Python identity')
    RUN.mkdir(exist_ok=False)
    identity = dict(pid=me.pid,create_time=me.create_time())
    save('claim.json',dict(identity=identity,nonce=plan['nonce']))
    base = Path(sys.base_prefix).resolve()
    # Preserve the failed import policy: neither current worker source nor any
    # checkpoint is readable. The original helper allowlist is retained unused.
    allowed = {str(Path(plan['original_helper']['path']).resolve())}
    outputs = {'preflight_cpu.json','analysis.json','result.json','STOP.json'}
    denied = []
    sequence = 0
    phase = 'ATTACH'
    null_opens = 0
    peak = 0
    python_rng = random.getstate()
    python_flags = (sys.getswitchinterval(),sys.dont_write_bytecode)
    numpy_rng = None
    np = None
    error = None
    frames = []
    imported = []

    def record(event,**values):
        if len(denied) < 32:
            denied.append(dict(sequence=sequence,phase=phase,event=event,**values))

    def audit(event,args):
        nonlocal sequence,null_opens
        sequence += 1
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn','socket.connect','socket.bind'):
            record(event,kind='FORBIDDEN_SPAWN_OR_NETWORK')
            raise PermissionError('No spawn or network')
        if event == 'import' and str(args[0]).split('.')[0] in ('models','trainers'):
            record(event,kind='FORBIDDEN_PRODUCTION_IMPORT',module=str(args[0]))
            raise PermissionError('No production model/trainer imports')
        if event != 'open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        if os.name == 'nt' and os.fsdecode(args[0]).casefold() == os.devnull.casefold():
            mode,flags = args[1],args[2]
            mask = os.O_RDWR | getattr(os,'O_BINARY',0) | getattr(os,'O_NOINHERIT',0)
            require(mode is None and isinstance(flags,int) and not flags & ~mask and
                    flags & (os.O_WRONLY|os.O_RDWR) == os.O_RDWR,'Exact NUL RDWR only')
            null_opens += 1
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode,flags = args[1] or '',args[2]
        writing = any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:
            if not (path.parent == RUN and path.name in outputs):
                record(event,kind='WRITE_DENIED',path=str(path),mode=mode,flags=flags)
                raise RuntimeError('Only current named scalar outputs')
        elif path.is_relative_to(ROOT):
            library = (path.is_relative_to(ROOT/'.venv') or path.is_relative_to(base/'Lib') or
                       path.is_relative_to(base/'DLLs') or path == base/'python39.zip')
            if not (str(path) in allowed or path == CONTEXT or path == WORK/'monitor_ready.json' or library):
                record(event,kind='PROJECT_READ_DENIED',path=str(path),mode=mode,flags=flags)
                raise RuntimeError('No unbound project reads')
    sys.addaudithook(audit)

    def check():
        nonlocal peak
        peak = max(peak,me.memory_info().rss)
        require(time.monotonic()-START < 10 and peak <= 2 << 30 and not me.children(recursive=True),
                'CPU10/2GiB/no children')

    try:
        while not (WORK/'monitor_ready.json').exists():
            check()
            time.sleep(.02)
        attach = json.loads((WORK/'monitor_ready.json').read_text())
        require(attach['pid'] == me.pid and attach['nonce'] == plan['nonce'],'Exact current owner attach')
        resource = dict(available_RAM_bytes=psutil.virtual_memory().available,
                        available_disk_bytes=psutil.disk_usage(str(ROOT)).free)
        save('preflight_cpu.json',resource)
        require(resource['available_RAM_bytes'] >= 4 << 30 and resource['available_disk_bytes'] >= 16 << 30,
                'Original CPU floors')
        phase = 'IMPORT_NUMPY'
        import numpy as np
        imported.append('numpy')
        numpy_rng = np.random.get_state()
        check()
        phase = 'IMPORT_TORCH'
        import torch
        imported.append('torch')
        check()
    except BaseException as exc:
        error = repr(exc)
        cursor = exc.__traceback__
        while cursor is not None:
            code = cursor.tb_frame.f_code
            frames.append(dict(filename=code.co_filename,function=code.co_name,line=cursor.tb_lineno))
            cursor = cursor.tb_next
    phase = 'FINAL_REPORT'
    random.setstate(python_rng)
    restoration = dict(Python_RNG=random.getstate() == python_rng,
                       Python_flags=(sys.getswitchinterval(),sys.dont_write_bytecode) == python_flags)
    if numpy_rng is not None:
        np.random.set_state(numpy_rng)
        actual = np.random.get_state()
        restoration['NumPy_RNG'] = (actual[0] == numpy_rng[0] and np.array_equal(actual[1],numpy_rng[1]) and
                                    actual[2:] == numpy_rng[2:])
    captured = any(x.get('kind') == 'PROJECT_READ_DENIED' for x in denied)
    analysis = dict(status='IMPORT_DENIAL_CAPTURED_NOT_MODEL_OR_RUNTIME_ADMISSION' if captured else 'IMPORT_DENIAL_NOT_REPRODUCED',
                    import_error=error,imported_modules=imported,denied_events=denied,
                    original_exception_frames=frames,exact_original_permission_policy_preserved=True,
                    checkpoint_inputs=[],checkpoint_reads=0,new_model_quality_measurements=0,
                    Torch_import_host_state='UNKNOWN_NOT_CAPTURED',null_device_opens=null_opens)
    save('analysis.json',analysis)
    complete = captured and all(restoration.values()) and time.monotonic()-START < 10
    result = dict(status='COMPLETE_BN_IMPORT_DENIAL_DIAGNOSTIC_NOT_RESEARCH_ADMISSION' if complete else 'STOP_DIAGNOSTIC_NOT_CAPTURED',
                  identity=identity,nonce=plan['nonce'],groups_completed=int(captured),
                  state_restoration=restoration,Torch_host_state='UNKNOWN_NOT_CAPTURED',
                  elapsed_seconds=time.monotonic()-START,max_RSS_bytes=peak,
                  checkpoint_reads=0,new_model_quality_measurements=0,
                  import_phase_GPU_or_library_API_counts='NOT_CERTIFIED',historical_unknowns='PRESERVED')
    save('result.json' if complete else 'STOP.json',result)
    if not complete:
        raise RuntimeError('Diagnostic did not capture required bounded evidence')
    print(json.dumps(dict(status=result['status'],groups=1)),flush=True)


if __name__ == '__main__':
    main()
