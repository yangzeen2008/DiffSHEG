"""Read bound retained CSV/JSON; four necessary interior attribution intervals."""
import ast
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
from types import SimpleNamespace

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/c010_interior_attribution_bounds_real_LAN_20261108_once_v1'
WORK = ROOT/'.lan-runtime/interior_attribution_bounds_v1'
CONTEXT = ROOT/'logs/c010_interior_attribution_bounds_CPU_20261108_v1/plan.json'
START = time.monotonic()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    raw = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    require(len(raw) <= 1 << 20, 'Single scalar JSON1MiB')
    with (RUN/name).open('xb') as f:
        f.write(raw)


def main():
    import psutil
    me = psutil.Process()
    plan = json.loads(CONTEXT.read_text(encoding='utf-8'))
    require(plan['role'] == 'existing_E9_interior_attribution_bounds_CPU_once', 'Exact role')
    require(sys.version_info[:3] == (3, 9, 13) and Path(sys.base_prefix).resolve() == Path(plan['runtime_base_prefix']).resolve(), 'Private Python identity')
    require(plan['remaining_wall_seconds'] == 30 and plan['owner_wall_seconds'] == 60, 'Frozen30/60 bounds')
    RUN.mkdir(exist_ok=False)
    identity = dict(pid=me.pid, create_time=me.create_time())
    save('claim.json', dict(identity=identity, nonce=plan['nonce']))
    allowed = {str(Path(e['path']).resolve()) for e in plan['input_bindings']}
    outputs = {'preflight_cpu.json', 'analysis.json', 'input_final_SHA.json', 'result.json', 'STOP.json'}
    base = Path(sys.base_prefix).resolve()

    def audit(event, args):
        if event in ('subprocess.Popen', 'os.system', 'os.fork', 'os.posix_spawn', 'socket.connect', 'socket.bind'):
            raise PermissionError('CPU reader cannot spawn/connect')
        if event == 'import' and str(args[0]).split('.')[0] in ('torch', 'numpy', 'models', 'trainers'):
            raise PermissionError('No neural imports')
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1] or '', args[2]
        writing = any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing:
            require(p.parent == RUN and p.name in outputs, 'Only current named scalar output writable')
        elif p.is_relative_to(ROOT):
            library = p.is_relative_to(ROOT/'.venv') or p.is_relative_to(base/'Lib') or p.is_relative_to(base/'DLLs') or p == base/'python39.zip'
            require(str(p) in allowed or p == CONTEXT or p == WORK/'monitor_ready.json' or library, 'Unbound project read: '+str(p))
    sys.addaudithook(audit)
    peak = 0
    reads = []
    decoded_bytes = 0
    host = restoration = None
    error = None
    pairing = {}
    rows = []
    final_hashes = []

    def check():
        nonlocal peak
        peak = max(peak, me.memory_info().rss)
        require(time.monotonic()-START < 30, 'Worker30 deadline')
        require(peak <= 2 << 30 and not me.children(recursive=True), 'CPU tree2GiB/no child')
        require(sum(p.stat().st_size for p in RUN.iterdir() if p.is_file()) <= 1 << 20, 'Scalar output1MiB')

    try:
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START < 10, 'Current owner registration')
            time.sleep(.02)
        attach = json.loads((WORK/'monitor_ready.json').read_text())
        require(attach['pid'] == me.pid and attach['nonce'] == plan['nonce'], 'Current monitor identity')
        check()
        resource = dict(available_RAM_bytes=psutil.virtual_memory().available, available_disk_bytes=psutil.disk_usage(str(ROOT)).free)
        save('preflight_cpu.json', resource)
        require(resource['available_RAM_bytes'] >= 4 << 30 and resource['available_disk_bytes'] >= 16 << 30, 'CPU RAM4GiB/disk16GiB')
        require(sum(e['bytes'] for e in plan['input_bindings']) <= 2 << 20, 'Bound input2MiB')
        for e in plan['input_bindings']:
            check()
            p = Path(e['path'])
            require(p.resolve() == p and not p.is_symlink() and p.stat().st_size == e['bytes'] and sha(p) == e['sha256'], 'Input SHA/size/path: '+str(p))
        for item in plan['original_function_AST_bindings']:
            tree = ast.parse(Path(item['path']).read_text(encoding='utf-8'))
            matches = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == item['name']]
            require(len(matches) == 1 and hashlib.sha256(ast.dump(matches[0], include_attributes=False).encode()).hexdigest() == item['sha256'], 'Exact original full-support math source')
        documents = {}
        for e in plan['json_bindings']:
            check()
            reads.append(dict(path=e['path'], completed=False, bytes=e['bytes']))
            documents[e['path']] = json.loads(Path(e['path']).read_text(encoding='utf-8'))
            reads[-1]['completed'] = True
        reads.append(dict(path=plan['csv_binding']['path'], completed=False, bytes=plan['csv_binding']['bytes'], format='CSV'))
        with Path(plan['csv_binding']['path']).open('r', encoding='utf-8-sig', newline='') as f:
            reader=csv.DictReader(f)
            require(reader.fieldnames==plan['input_header'], 'Exact original CSV header')
            csv_rows=list(reader)
        reads[-1]['completed']=True
        host = random.getstate()
        hns = {'__name__': 'current_bound_scalar_identity'}
        exec(compile(Path(plan['helper_source']).read_text(encoding='utf-8'), '<bound-scalar-identity>', 'exec'), hns)
        analysis = hns['analyze'](plan, documents, csv_rows)
        rows = analysis['rows']
        save('analysis.json', analysis)
        check()
    except BaseException as exc:
        error = repr(exc)
    finally:
        if host is not None:
            try:
                random.setstate(host)
                restoration = dict(Python_RNG=random.getstate() == host,
                    forbidden_modules_absent=not any(n.split('.')[0] in ('torch','numpy','models','trainers') for n in sys.modules))
                require(all(restoration.values()), 'JSON-only state and import boundary')
            except BaseException as exc:
                error = (error or '') + ' RESTORATION '+repr(exc)
        try:
            for e in plan['input_bindings']:
                final_hashes.append(dict(path=e['path'], match=Path(e['path']).stat().st_size == e['bytes'] and sha(e['path']) == e['sha256']))
            require(all(e['match'] for e in final_hashes), 'Final input SHA unchanged')
            save('input_final_SHA.json', dict(files=final_hashes, match=True))
        except BaseException as exc:
            error = (error or '') + ' FINAL_SHA '+repr(exc)
        gc.collect()
        elapsed = time.monotonic()-START
        if elapsed >= 30 and error is None:
            error = 'Worker30 terminal deadline'
        report = dict(status='COMPLETE_EXISTING_INTERIOR_ATTRIBUTION_BOUNDS_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY', error=error,
            identity=identity, nonce=plan['nonce'], json_reads=reads, arrays_decoded=0, decoded_bytes=0, groups_completed=len(rows),
            state_restoration=restoration, max_RSS_bytes=peak, elapsed_seconds=elapsed, model_calls=0, GPU_calls=0, VJP=0, updates=0,
            generation=0, quality_scores=0, historical_neural_RNG_flags='UNKNOWN_PRESERVED')
        save('result.json' if error is None else 'STOP.json', report)
    if error:
        raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'], identity=identity, groups=len(rows))), flush=True)


if __name__ == '__main__':
    main()
