"""Explicit E195 CPU source custody and durable publication; import has no I/O.

These observations grant no GPU, model, scientific reference or training rights.
The synthetic fixture uses a fresh namespace and keeps all earlier attempts.
"""
from pathlib import Path
import copy
import hashlib
import json
import os
import re
import stat
import sys

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e195_native_cpu_reference_20261011_v2'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
DIAGNOSTIC_CAPS = dict(wall_seconds=120, host_rss_bytes=512 << 20)
SEAL_RESERVE = 256 << 10


class ReferenceError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise ReferenceError(message)


def failure(stage, error):
    try:
        message = str(error)[:2048]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(stage=stage, type=type(error).__name__, message=message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def plain(path, directory=False):
    path = Path(path).absolute()
    for item in (path, *path.parents):
        info = item.lstat()
        require(not item.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain file ancestry without reparse points')
    info = path.stat()
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Expected regular file or plain directory')
    return info


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def relative(value):
    require(type(value) is str and value and ':' not in value and '\\' not in value
            and not value.startswith('/')
            and all(part not in ('', '.', '..') for part in value.split('/')),
            'Canonical relative source path')
    return value


def validate_sources(rows):
    require(type(rows) is list and 1 <= len(rows) <= 128, 'Bounded source custody list')
    paths = []
    for row in rows:
        require(type(row) is dict and set(row) == {'binding', 'identity'}, 'Closed source row')
        binding = row['binding']
        require(type(binding) is dict and set(binding) == {'path', 'bytes', 'sha256'}, 'Closed binding')
        paths.append(relative(binding['path']))
        require(type(binding['bytes']) is int and 0 < binding['bytes'] <= 1 << 20,
                'Bounded positive source bytes')
        require(type(binding['sha256']) is str and re.fullmatch('[0-9a-f]{64}', binding['sha256']),
                'Exact SHA256')
        ident = row['identity']
        require(type(ident) is dict and set(ident) == {'device', 'inode', 'size', 'mtime_ns', 'ctime_ns'}
                and all(type(number) is int and number > 0 for number in ident.values())
                and ident['size'] == binding['bytes'], 'Exact original source identity')
    require(paths == sorted(set(paths)), 'Sorted unique source list')
    require(sum(row['binding']['bytes'] for row in rows) <= 16 << 20, 'Separate source input cap')
    return rows


def read_source(row):
    validate_sources([row])
    binding = row['binding']
    path = ROOT / binding['path']
    before = plain(path)
    require(identity(before) == row['identity'], 'Captured original source inode')
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        require(stat.S_ISREG(opened.st_mode) and identity(opened) == row['identity'],
                'Opened original source handle')
        raw = stream.read(binding['bytes'] + 1)
        require(identity(os.fstat(stream.fileno())) == row['identity'], 'Stable source handle')
    require(identity(plain(path)) == row['identity'] and len(raw) == binding['bytes']
            and hashlib.sha256(raw).hexdigest() == binding['sha256'], 'Stable original source raw SHA')
    return raw


def capture_sources(paths, check=None):
    rows = []
    for value in sorted(set(paths)):
        if check is not None:
            check()
        path = ROOT / relative(value)
        info = plain(path)
        require(0 < info.st_size <= 1 << 20, 'Bounded source before read')
        with path.open('rb') as stream:
            require(identity(os.fstat(stream.fileno())) == identity(info), 'Original capture handle')
            raw = stream.read((1 << 20) + 1)
            require(identity(os.fstat(stream.fileno())) == identity(info), 'Stable capture handle')
        require(identity(plain(path)) == identity(info) and len(raw) == info.st_size,
                'Source unchanged during capture')
        rows.append(dict(binding=dict(path=value, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
                         identity=identity(info)))
    return copy.deepcopy(validate_sources(rows))


def recheck_sources(rows, check=None):
    for row in validate_sources(rows):
        if check is not None:
            check()
        read_source(row)
    return True


def install_source_finder(rows):
    """Compile exact bound project modules; never expose the whole workspace."""
    import importlib.abc
    import importlib.util
    import types
    validate_sources(rows)
    modules = {}
    for row in rows:
        path = row['binding']['path']
        if path.endswith('.py') and path.split('/')[0] in ('assets', 'utils'):
            name = path[:-3].replace('/', '.')
            require(not name.endswith('.__init__'), 'Package initializer is not a CPU module')
            modules[name] = row

    class Loader(importlib.abc.Loader):
        def __init__(self, name, row):
            self.name, self.row = name, row
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            path = str(ROOT / self.row['binding']['path'])
            module.__file__, module.__cached__ = path, None
            raw = read_source(self.row)
            exec(compile(raw, path, 'exec', dont_inherit=True), module.__dict__)
            read_source(self.row)
            owned[self.name] = module

    owned = {}
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            head = fullname.split('.')[0]
            if head in ('torch', 'models', 'datasets', 'trainers', 'pynvml', 'nvidia',
                        'requests', 'paramiko', 'cv2'):
                raise ReferenceError('Scientific/device/network import refused: ' + fullname)
            if head not in ('assets', 'utils'):
                return None
            if fullname in ('assets', 'utils'):
                raise ReferenceError('Canonical CPU namespace already installed')
            require(fullname in modules, 'Undeclared project source import: ' + fullname)
            row = modules[fullname]
            return importlib.util.spec_from_file_location(fullname,
                str(ROOT / row['binding']['path']), loader=Loader(fullname, row))

    for name in ('assets', 'utils'):
        require(name not in sys.modules, 'No preexisting project package in isolated process')
        package = types.ModuleType(name)
        package.__path__, package.__package__ = [], name
        sys.modules[name] = package
    finder = Finder()
    finder.owned_modules = owned
    sys.meta_path.insert(0, finder)
    return finder


def decode_parent_receipt(value, maximum):
    """Lossless JSON decoding with the pre-existing consumer bound, no authority."""
    import base64,zlib
    require(type(value) is dict and set(value)=={'schema','codec','decoded_bytes','decoded_sha256','payload_base64'}
        and value['schema']=='BOUND_PARENT_RECEIPT_ZLIB_V1' and value['codec']=='zlib', 'Closed compressed parent receipt')
    require(type(maximum) is int and 0 < maximum <= 4 << 20
        and type(value['decoded_bytes']) is int and 2 << 20 < value['decoded_bytes'] <= maximum,
        'Original four-MiB consumer decoded limit')
    require(type(value['payload_base64']) is str and len(value['payload_base64']) <= 2 << 20
        and type(value['decoded_sha256']) is str and len(value['decoded_sha256'])==64, 'Bounded encoded payload')
    packed=base64.b64decode(value['payload_base64'].encode('ascii'),validate=True)
    decoder=zlib.decompressobj();raw=decoder.decompress(packed,maximum+1)
    require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
        and len(raw)==value['decoded_bytes'] and len(raw)<=maximum
        and hashlib.sha256(raw).hexdigest()==value['decoded_sha256'], 'Complete original parent JSON bytes and SHA')
    def pairs(items):
        result={}
        for key,item in items:
            require(key not in result,'Duplicate decoded JSON key');result[key]=item
        return result
    value=json.loads(raw.decode('utf8'),object_pairs_hook=pairs,
        parse_constant=lambda unused:(_ for _ in ()).throw(ReferenceError('Nonfinite decoded parent JSON')))
    require((canonical(value)+'\n').encode('utf8')==raw,'Exact canonical original decoded bytes')
    return value

def encode_parent_receipt(raw):
    import base64,zlib
    require(type(raw) is bytes and 2 << 20 < len(raw) <= 4 << 20,'Original consumer limit before parent compression')
    value=dict(schema='BOUND_PARENT_RECEIPT_ZLIB_V1',codec='zlib',decoded_bytes=len(raw),
        decoded_sha256=hashlib.sha256(raw).hexdigest(),payload_base64=base64.b64encode(zlib.compress(raw)).decode('ascii'))
    require((canonical(decode_parent_receipt(value,4<<20))+'\n').encode('utf8')==raw,'Actual lossless encoder roundtrip')
    return (canonical(value)+'\n').encode('utf8')

def read_json(path, max_bytes=2 << 20):
    info = plain(path)
    require(info.st_size <= max_bytes, 'Bounded metadata file')
    with Path(path).open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == identity(info), 'Original metadata handle')
        raw = stream.read(max_bytes + 1)
        require(identity(os.fstat(stream.fileno())) == identity(info), 'Stable metadata handle')
    require(identity(plain(path)) == identity(info) and len(raw) == info.st_size, 'Stable metadata file')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    def nonfinite(value):
        raise ReferenceError('Nonfinite JSON: ' + value)
    value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs, parse_constant=nonfinite)
    canonical(value)  # Also reject exponent overflow such as 1e400.
    if Path(path).name=='parent_receipt_v1.json' and type(value) is dict and value.get('schema')=='BOUND_PARENT_RECEIPT_ZLIB_V1':
        value=decode_parent_receipt(value,min(max_bytes,4<<20))
    return value


def publish(path, value):
    raw = (canonical(value) + '\n').encode('utf8')
    if Path(path).name=='parent_receipt_v1.json' and len(raw)>2<<20:
        raw=encode_parent_receipt(raw)
    require(len(raw) <= 2 << 20, 'Bounded exclusive metadata publication')
    plain(Path(path).parent, directory=True)
    with Path(path).open('xb') as stream:
        written = stream.write(raw)
        require(written == len(raw), 'Complete metadata write')
        stream.flush()
        os.fsync(stream.fileno())
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def export_bytes(directory=OUT):
    """Recursive raw size, including pending publications; reject linked paths."""
    plain(directory, directory=True)
    total = 0
    for base, dirs, names in os.walk(directory, followlinks=False):
        for name in dirs:
            plain(Path(base) / name, directory=True)
        for name in names:
            path = Path(base) / name
            try:
                total += plain(path).st_size
            except FileNotFoundError:
                require('.pending' in name, 'Only journal pending publication may disappear')
    return total


def wait_original_process_signal(process, deadline):
    """Wait for the exact Popen handle within its caller's shared two-second horizon.

    Popen.returncode can be populated before the kernel handle becomes signaled.
    It must not bypass the final independent termination observation.
    """
    import subprocess, time, ctypes as c
    from ctypes import wintypes as w
    require(os.name == 'nt' and type(process) is subprocess.Popen,
            'Exact original Windows Popen for signal wait')
    handle = process._handle
    require(type(handle) is subprocess.Handle and not handle.closed, 'Same original open handle')
    k = c.WinDLL('kernel32', use_last_error=True)
    k.WaitForSingleObject.argtypes = [w.HANDLE,w.DWORD]
    k.WaitForSingleObject.restype = w.DWORD
    remaining = max(0., deadline-time.monotonic())
    milliseconds = min(2000, int(remaining*1000))
    c.set_last_error(0)
    result = int(k.WaitForSingleObject(w.HANDLE(int(handle)),milliseconds))
    last_error = int(c.get_last_error())
    require(result == 0, 'Original process signal wait failed or shared cleanup horizon exhausted: '+str((result,last_error)))
    return dict(return_value=result, last_error=last_error, timeout_milliseconds=milliseconds,
                same_original_handle=True, deadline_renewed=False)

def cleanup_original(process, job, closer, ledger):
    """Always attempt physical cleanup, independent of a failing owner clock.

    A bounded wait after kill is cleanup work. It never grants more execution
    time, restarts a process, or suppresses a budget failure.
    """
    import time
    cleanup_wait_deadline = time.monotonic() + 2
    facts = dict(stop_attempted=False, wait_attempted=False, job_empty=False,
                 popen_close=None, job_close=None, cleanup_wait_horizon_seconds=2,
                 cleanup_wait_clock='monotonic_wait_only_never_execution_authority',
                 failure_facts=[], ledger_failure_facts=[])
    def attempt(stage, operation):
        try:
            return operation()
        except BaseException as error:
            facts['failure_facts'].append(failure(stage, error))
            try:
                ledger(stage, error)
            except BaseException as ledger_error:
                facts['ledger_failure_facts'].append(failure('cleanup_failure_ledger', ledger_error))
            if stage == 'popen_physical_close':
                facts['popen_close'] = getattr(error, 'popen_close_observation', None)
            return None
    if job is not None:
        facts['stop_attempted'] = True
        attempt('job_hard_stop', job.hard_stop)
    if process is not None:
        code = attempt('original_popen_poll', process.poll)
        if code is None:
            attempt('original_popen_kill', process.kill)
        facts['wait_attempted'] = True
        attempt('original_popen_wait', lambda: process.wait(timeout=max(0, cleanup_wait_deadline-time.monotonic())))
        facts['process_signal_wait'] = attempt('original_process_signal_wait', lambda: wait_original_process_signal(process, cleanup_wait_deadline))
        facts['popen_close'] = attempt('popen_physical_close', lambda: closer(process)) or facts['popen_close']
    if job is not None:
        def empty():
            for unused in range(201):
                if not job.members():
                    return True
                remaining = cleanup_wait_deadline-time.monotonic()
                require(remaining > 0, 'Original shared cleanup wait horizon exhausted')
                time.sleep(min(.01, remaining))
            raise ReferenceError('Original Job remained populated after stop')
        facts['job_empty'] = attempt('job_empty_query', empty) is True
        facts['job_close'] = attempt('original_job_checked_close', job.close)
    return facts
