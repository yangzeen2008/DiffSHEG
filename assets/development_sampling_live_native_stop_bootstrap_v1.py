"""E198 raw source bootstrap; one owned STOP, no model admission."""
from pathlib import Path
import hashlib
import importlib.abc
import importlib.util
import json
import os
import stat
import sys
import types

ROOT = Path(__file__).absolute().parents[1]
NAMESPACE = 'logs/e198_native_owned_stop_20261011'
OUT = ROOT / NAMESPACE
SOURCE = 'assets/development_sampling_live_native_stop_bootstrap_v1.py'
SCHEMA = 'e198_native_owned_stop_protocol_v1'
CAPS = dict(wall_seconds=900, field_calls=10000, cuda_allocated_bytes=2 << 30,
            host_rss_bytes=8 << 30, raw_export_bytes=32 << 20)
DIAGNOSTIC_CAPS = dict(wall_seconds=60, host_rss_bytes=512 << 20)
OUTER_WATCHDOG = dict(wall_seconds=90, host_rss_bytes=512 << 20,
                     poll_seconds=.01, cleanup_seconds=2)
OWNED_STOP = dict(ready_required=True, requests_allowed=1, cooperative_grace_seconds=5,
    deadline_anchor='original_publish_before_qpc_tick', atomic_publication=True,
    pending_basename='STOP.pending.json', final_basename='STOP.json',
    expected_reason='OWNED_STOP', blocked_action_callback_entries=0)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def read_raw(path, maximum):
    path = Path(path)
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain bootstrap ancestry')
    before = identity(path.lstat())
    require(stat.S_ISREG(path.lstat().st_mode) and 0 < before['size'] <= maximum,
            'Bounded positive bootstrap file')
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == before, 'Original bootstrap open handle')
        raw = stream.read(before['size']+1)
        require(identity(os.fstat(stream.fileno())) == before, 'Original bootstrap handle unchanged')
    require(identity(path.lstat()) == before and len(raw) == before['size'], 'Original bootstrap path unchanged')
    return raw, before


def strict_json(raw):
    def pairs(rows):
        value = {}
        for key, item in rows:
            require(key not in value, 'Duplicate metadata key')
            value[key] = item
        return value
    value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda text: (_ for _ in ()).throw(ValueError('Nonfinite metadata')))
    json.dumps(value, allow_nan=False)
    return value


def read_source(row):
    binding = row['binding']
    raw, current = read_raw(ROOT / binding['path'], 1 << 20)
    require(current == row['identity'] and len(raw) == binding['bytes']
        and hashlib.sha256(raw).hexdigest() == binding['sha256'], 'Original frozen source bytes/inode')
    return raw


def install_sources(rows):
    require(type(rows) is list and 1 <= len(rows) <= 128, 'Bounded complete project source rows')
    modules = {}
    for row in rows:
        path = row['binding']['path']
        require(type(path) is str and ':' not in path and '\\' not in path and not path.startswith('/')
                and all(part not in ('', '.', '..') for part in path.split('/')), 'Confined source path')
        if path.startswith('assets/') and path.endswith('.py'):
            name = path[:-3].replace('/', '.')
            require(name not in modules, 'One source per declared module')
            modules[name] = row
    require(not any(name in sys.modules for name in ('assets', 'models', 'datasets', 'utils', 'torch', 'numpy')),
            'Fresh isolated project/framework namespace')
    owned = {}
    class Loader(importlib.abc.Loader):
        def __init__(self, name, row):
            self.name, self.row = name, row
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            require(self.name not in owned, 'No project reload')
            module.__file__, module.__cached__ = str(ROOT / self.row['binding']['path']), None
            raw = read_source(self.row)
            exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
            read_source(self.row)
            owned[self.name] = self.row['binding']
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            head = fullname.split('.')[0]
            require(head not in ('models', 'datasets', 'utils', 'trainers', 'torch', 'numpy',
                'cv2', 'pynvml', 'nvidia', 'requests', 'paramiko'), 'Model/device/network import refused')
            if head != 'assets':
                return None
            require(target is None and fullname in modules, 'Only declared project leaves without reload')
            return importlib.util.spec_from_file_location(fullname,
                str(ROOT / modules[fullname]['binding']['path']), loader=Loader(fullname, modules[fullname]))
    package = types.ModuleType('assets')
    package.__path__, package.__package__ = [], 'assets'
    sys.modules['assets'] = package
    finder = Finder()
    finder.owned_modules = owned
    sys.meta_path.insert(0, finder)
    return finder


def load():
    require(os.name == 'nt' and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,
            'Direct isolated no-site Windows process required')
    raw, unused = read_raw(OUT / 'protocol_v1.json', 2 << 20)
    protocol = strict_json(raw)
    protocol_binding = dict(path=NAMESPACE+'/protocol_v1.json', bytes=len(raw),
                            sha256=hashlib.sha256(raw).hexdigest())
    require(protocol['schema'] == SCHEMA and protocol['caps'] == CAPS
        and protocol['diagnostic_caps'] == DIAGNOSTIC_CAPS
        and all(type(value) is int for value in protocol['caps'].values())
        and all(type(value) is int for value in protocol['diagnostic_caps'].values()),
        'Exact typed native resource-only protocol')
    require(type(protocol['owned_stop']) is dict and set(protocol['owned_stop']) == set(OWNED_STOP)
        and all(type(protocol['owned_stop'][key]) is type(value)
            and protocol['owned_stop'][key] == value for key, value in OWNED_STOP.items())
        and type(protocol['outer_watchdog']) is dict
        and set(protocol['outer_watchdog']) == set(OUTER_WATCHDOG)
        and all(type(protocol['outer_watchdog'][key]) is type(value)
            and protocol['outer_watchdog'][key] == value for key, value in OUTER_WATCHDOG.items()),
        'Immutable typed one-request STOP and original outer watchdog limits')
    own = [row for row in protocol['sources'] if row['binding']['path'] == SOURCE]
    require(len(own) == 1, 'Bound bootstrap original source')
    read_source(own[0])
    actors = {'--native-resource-parent': 'assets/development_sampling_live_native_stop_parent_v1.py',
              '--native-resource-worker': 'assets/development_sampling_live_native_stop_worker_v1.py'}
    require(len(sys.argv) == 2 and sys.argv[1] in actors
            and str(Path(sys.argv[0]).absolute()) == str(ROOT / actors[sys.argv[1]]),
            'Exact direct original parent or worker entry')
    actor = [row for row in protocol['sources'] if row['binding']['path'] == actors[sys.argv[1]]]
    require(len(actor) == 1, 'One original direct actor source')
    read_source(actor[0])
    finder = install_sources(protocol['sources'])
    from assets import development_sampling_native_reference_support_v2 as support
    review = support.read_json(OUT / 'source_peer_review_v1.json')
    require(review['status'] == 'PASS' and not review['blocking_findings']
            and review['sources'] == protocol['sources']
            and review['protocol_binding'] == protocol_binding, 'Exact completed source review')
    controls = support.read_json(OUT / 'control_receipt_v1.json')
    marker = support.read_json(OUT / 'controls_consumed_v1.json')
    require(marker == dict(attempt=1, automatic_retries=0, protocol_binding=protocol_binding)
            and type(marker['attempt']) is int and type(marker['automatic_retries']) is int,
            'One original protocol-bound controls attempt')
    marker_raw, unused = read_raw(OUT / 'controls_consumed_v1.json', 128 << 10)
    marker_binding = dict(path=NAMESPACE+'/controls_consumed_v1.json', bytes=len(marker_raw),
                          sha256=hashlib.sha256(marker_raw).hexdigest())
    require(controls['status'] == 'PASS' and controls['tests'] == 10
            and controls['failures'] == controls['errors'] == controls['skipped'] == 0
            and all(type(controls[key]) is int for key in ('tests','failures','errors','skipped'))
            and controls['protocol_binding'] == protocol_binding
            and controls['control_marker_binding'] == marker_binding
            and controls['sources'] == protocol['sources'], 'Unique exact complete source controls first')
    return support, protocol, finder
