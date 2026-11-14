"""Explicit, CPU fixture-only Windows runtime binding.

Import and describe are pure metadata operations. File custody and loading are
separate explicit calls; this module does not issue a research capability or
claim a complete standard-library/DLL dependency closure.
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
SCHEMA = 'development_sampling_cpu_runtime_v1'
SNAPSHOT_SCHEMA = 'development_sampling_cpu_runtime_snapshot_v1'
LOAD_SCHEMA = 'development_sampling_cpu_runtime_load_v1'
CONFIG_PATH = '.venv/pyvenv.cfg'
PACKAGE_PATH = '.venv/Lib/site-packages/psutil'
MODULE_FILES = {
    'psutil': PACKAGE_PATH + '/__init__.py',
    'psutil._common': PACKAGE_PATH + '/_common.py',
    'psutil._ntuples': PACKAGE_PATH + '/_ntuples.py',
    'psutil._psutil_windows': PACKAGE_PATH + '/_psutil_windows.pyd',
    'psutil._pswindows': PACKAGE_PATH + '/_pswindows.py',
}
PROFILE_KEYS = {'schema', 'fixture_only', 'execution_ready', 'base_executable',
    'base_version', 'launch_flags', 'worker_creation_flags', 'child_creation_flags',
    'venv_config_binding', 'psutil_bindings', 'image_bindings'}
_OWNED = {}


class RuntimeContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise RuntimeContractError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=True, allow_nan=False)


def profile_sha256(profile):
    return hashlib.sha256(canonical(validate_profile(profile)).encode('ascii')).hexdigest()


def _absolute_path(value):
    require(type(value) is str and value and '\x00' not in value,
        'Nonempty absolute canonical runtime path')
    path = Path(value)
    require(path.is_absolute() and str(path) == value and '..' not in path.parts,
        'Absolute canonical runtime path')
    return path


def _binding(value, *, expected_path=None, image=False):
    require(type(value) is dict and set(value) == {'path', 'bytes', 'sha256'},
        'Closed runtime file binding')
    require(type(value['path']) is str and value['path'] == expected_path,
        'Exact runtime binding path')
    require(type(value['bytes']) is int and 0 < value['bytes'] <=
        (16 * 1024 * 1024 if image else 1024 * 1024), 'Positive bounded runtime bytes')
    require(type(value['sha256']) is str and re.fullmatch('[0-9a-f]{64}', value['sha256']) is not None,
        'Lowercase runtime SHA-256')
    return copy.deepcopy(value)


def validate_profile(profile, root=ROOT):
    """Validate only types and declared metadata; never open or import a file."""
    require(type(profile) is dict and set(profile) == PROFILE_KEYS, 'Closed CPU runtime profile')
    require(profile['schema'] == SCHEMA and type(profile['schema']) is str
        and profile['fixture_only'] is True and profile['execution_ready'] is False,
        'CPU fixture-only runtime does not confer execution readiness')
    base = _absolute_path(profile['base_executable'])
    require(base.name == 'python.exe', 'Exact console base Python image')
    require(type(profile['base_version']) is list and len(profile['base_version']) == 3
        and all(type(item) is int for item in profile['base_version'])
        and profile['base_version'] == [3, 9, 13], 'Exact CPython 3.9.13 tuple')
    require(type(profile['launch_flags']) is list and profile['launch_flags'] == ['-I', '-S', '-B']
        and all(type(item) is str for item in profile['launch_flags']), 'Exact isolated source-only launch flags')
    require(type(profile['worker_creation_flags']) is int and profile['worker_creation_flags'] == 12
        and type(profile['child_creation_flags']) is int and profile['child_creation_flags'] == 8,
        'Detached suspended worker and detached child, without breakaway')
    _binding(profile['venv_config_binding'], expected_path=CONFIG_PATH)
    expected = sorted(MODULE_FILES.values())
    require(type(profile['psutil_bindings']) is list and len(profile['psutil_bindings']) == 5,
        'Exactly five Windows psutil files')
    for binding, path in zip(profile['psutil_bindings'], expected):
        _binding(binding, expected_path=path)
    images = sorted([str(base), str(base.parent / 'python39.dll')])
    require(type(profile['image_bindings']) is list and len(profile['image_bindings']) == 2,
        'Exactly base Python and adjacent python39.dll')
    for binding, path in zip(profile['image_bindings'], images):
        _absolute_path(binding.get('path') if type(binding) is dict else None)
        _binding(binding, expected_path=path, image=True)
    require(Path(root).is_absolute(), 'Absolute runtime custody root')
    return copy.deepcopy(profile)


def _bindings(profile):
    return sorted([profile['venv_config_binding'], *profile['psutil_bindings'],
        *profile['image_bindings']], key=lambda item: item['path'])


def _file_path(binding, root):
    return Path(binding['path']) if Path(binding['path']).is_absolute() else Path(root) / binding['path']


def _plain_file(path):
    for member in (path, *path.parents):
        info = member.lstat()
        require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Runtime file and ancestors are plain, without links or reparse points')
    info = path.stat()
    require(stat.S_ISREG(info.st_mode), 'Regular bound runtime file')
    return info


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _read_bound(binding, root, expected=None, retain=False):
    path = _file_path(binding, root)
    before = _plain_file(path)
    require(before.st_size == binding['bytes'], 'Bound runtime byte count')
    digest = hashlib.sha256()
    chunks = []
    count = 0
    with path.open('rb') as handle:
        opened = os.fstat(handle.fileno())
        require(_identity(opened) == _identity(before), 'Original runtime file handle identity')
        while True:
            chunk = handle.read(131072)
            if not chunk:
                break
            count += len(chunk)
            require(count <= binding['bytes'], 'Runtime stream remains bounded')
            digest.update(chunk)
            if retain:
                chunks.append(chunk)
        require(_identity(os.fstat(handle.fileno())) == _identity(before), 'Runtime handle unchanged during read')
    after = _plain_file(path)
    require(_identity(before) == _identity(after) and count == binding['bytes']
        and digest.hexdigest() == binding['sha256'], 'Original runtime identity and SHA-256 unchanged')
    row = dict(binding=copy.deepcopy(binding), path=binding['path'], device=before.st_dev,
        inode=before.st_ino, size=before.st_size, mtime_ns=before.st_mtime_ns)
    if expected is not None:
        require(row == expected, 'Captured runtime inode, bytes and timestamp remain original')
    return row, b''.join(chunks) if retain else None


def _validate_config(raw, profile):
    try:
        text = raw.decode('utf8')
    except UnicodeDecodeError as exc:
        raise RuntimeContractError('UTF-8 virtualenv configuration') from exc
    fields = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        require('=' in line, 'Plain key/value virtualenv configuration')
        key, value = (item.strip() for item in line.split('=', 1))
        require(key and key not in fields, 'Unique virtualenv configuration keys')
        fields[key] = value
    base = Path(profile['base_executable'])
    require(fields.get('implementation') == 'CPython'
        and fields.get('version_info') == '3.9.13.final.0'
        and fields.get('include-system-site-packages') == 'false', 'Exact isolated CPython virtualenv configuration')
    require(fields.get('base-executable') == str(base)
        and fields.get('home') == str(base.parent)
        and fields.get('base-prefix') == str(base.parent)
        and fields.get('base-exec-prefix') == str(base.parent), 'Virtualenv configuration joins exact base image')


def capture_runtime(profile, root=ROOT):
    """Explicit stream SHA and stable file identity capture; no image import."""
    profile = validate_profile(profile, root)
    files = []
    for binding in _bindings(profile):
        row, raw = _read_bound(binding, root, retain=binding['path'] == CONFIG_PATH)
        if binding['path'] == CONFIG_PATH:
            _validate_config(raw, profile)
        files.append(row)
    return dict(schema=SNAPSHOT_SCHEMA, profile=profile, files=files)


def _validate_snapshot(snapshot, root):
    require(type(snapshot) is dict and set(snapshot) == {'schema', 'profile', 'files'}
        and snapshot['schema'] == SNAPSHOT_SCHEMA, 'Closed original runtime snapshot')
    profile = validate_profile(snapshot['profile'], root)
    bindings = _bindings(profile)
    require(type(snapshot['files']) is list and len(snapshot['files']) == 8,
        'Exactly eight runtime custody entries')
    for row, binding in zip(snapshot['files'], bindings):
        require(type(row) is dict and set(row) == {'binding', 'path', 'device', 'inode', 'size', 'mtime_ns'}
            and row['binding'] == binding and row['path'] == binding['path'], 'Ordered exact runtime snapshot binding')
        require(all(type(row[key]) is int and row[key] > 0 for key in ('device', 'inode', 'size', 'mtime_ns'))
            and row['size'] == binding['bytes'], 'Positive original runtime file identities')
    return profile


def recheck_runtime(snapshot, root=ROOT):
    """Return false on any malformed, replaced, missing or modified file."""
    try:
        profile = _validate_snapshot(snapshot, root)
        for row in snapshot['files']:
            _, raw = _read_bound(row['binding'], root, expected=row, retain=row['path'] == CONFIG_PATH)
            if row['path'] == CONFIG_PATH:
                _validate_config(raw, profile)
        return True
    except (RuntimeContractError, OSError, TypeError, ValueError, KeyError):
        return False


def sanitize_environment(environment):
    require(type(environment) is dict and all(type(key) is str and type(value) is str
        and key and '=' not in key and '\x00' not in key and '\x00' not in value
        for key, value in environment.items()), 'Closed string process environment')
    require(len({key.casefold() for key in environment}) == len(environment), 'Unambiguous Windows environment names')
    return {key: value for key, value in environment.items()
        if not key.upper().startswith('PYTHON')
        and key.upper() not in ('__PYVENV_LAUNCHER__', 'VIRTUAL_ENV')}


def validate_isolated_worker(profile):
    profile = validate_profile(profile)
    require(sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.flags.dont_write_bytecode == 1,
        'Actual worker uses isolated no-site no-bytecode flags')
    require(type(sys.executable) is str and os.path.normcase(sys.executable) ==
        os.path.normcase(profile['base_executable']), 'Actual worker directly uses bound base executable')
    require(tuple(sys.version_info[:3]) == tuple(profile['base_version']), 'Actual worker exact base version')
    require(os.path.normcase(getattr(sys, '_base_executable', '')) == os.path.normcase(profile['base_executable']),
        'Actual worker base executable has no redirector override')
    return copy.deepcopy(profile)


def _native_platform():
    return os.name


def _receipt(profile, root):
    by_path = {row['path']: row for row in profile['psutil_bindings']}
    return dict(schema=LOAD_SCHEMA, profile=profile_sha256(profile),
        source_bytecode_cache_bypassed=True, native_extension_exact_path=True,
        modules=[dict(name=name, path=str(_file_path(by_path[path], root)),
            sha256=by_path[path]['sha256']) for name, path in sorted(MODULE_FILES.items())],
        actual_authority=False)


def _make_finder(profile, snapshot, root):
    # No ordinary sys.path exposure, source loader or site.addsitedir is used.
    import importlib.abc
    import importlib.machinery
    import importlib.util
    rows = {row['path']: row for row in snapshot['files']}
    modules = {}

    class SourceLoader(importlib.abc.Loader):
        def __init__(self, name, row):
            self.name, self.row = name, row

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            modules[self.name] = module
            _, raw = _read_bound(self.row['binding'], root, expected=self.row, retain=True)
            path = str(_file_path(self.row['binding'], root))
            module.__file__ = path
            module.__cached__ = None
            exec(compile(raw, path, 'exec', dont_inherit=True), module.__dict__)

    class ExtensionLoader(importlib.abc.Loader):
        def __init__(self, name, row):
            self.name, self.row = name, row
            self.path = str(_file_path(row['binding'], root))
            self.delegate = importlib.machinery.ExtensionFileLoader(name, self.path)

        def create_module(self, spec):
            _read_bound(self.row['binding'], root, expected=self.row)
            module = self.delegate.create_module(spec)
            modules[self.name] = module
            return module

        def exec_module(self, module):
            _read_bound(self.row['binding'], root, expected=self.row)
            self.delegate.exec_module(module)
            _read_bound(self.row['binding'], root, expected=self.row)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != 'psutil' and not fullname.startswith('psutil.'):
                return None
            require(fullname in MODULE_FILES, 'Only exact five bound psutil modules may load')
            row = rows[MODULE_FILES[fullname]]
            location = str(_file_path(row['binding'], root))
            loader = ExtensionLoader(fullname, row) if fullname == 'psutil._psutil_windows' else SourceLoader(fullname, row)
            spec = importlib.util.spec_from_file_location(fullname, location, loader=loader,
                submodule_search_locations=[str(Path(location).parent)] if fullname == 'psutil' else None)
            require(spec is not None, 'Exact runtime file import specification')
            return spec

    finder = Finder()
    finder.modules = modules
    return finder


def _owned_modules_match(entry, profile, root):
    expected = set(MODULE_FILES)
    current = {name: module for name, module in sys.modules.items()
        if name == 'psutil' or name.startswith('psutil.')}
    require(set(current) == expected and set(entry['modules']) == expected,
        'Only complete privately loaded psutil module set may be reused')
    for name, module in current.items():
        location = str(Path(root) / MODULE_FILES[name])
        require(module is entry['modules'][name] and getattr(module, '__file__', None) == location
            and getattr(getattr(module, '__spec__', None), 'origin', None) == location,
            'Original privately loaded module object and exact file location')
    require(entry['root'] == str(Path(root)) and entry['profile'] == profile, 'Original runtime root and profile')


def load_psutil(profile, snapshot, root=ROOT):
    """Explicit native extension import after all file custody is verified."""
    profile = validate_profile(profile, root)
    require(_native_platform() == 'nt', 'Windows-only CPU fixture runtime')
    require(_validate_snapshot(snapshot, root) == profile and recheck_runtime(snapshot, root),
        'Original complete runtime custody before import')
    digest = profile_sha256(profile)
    existing = {name for name in sys.modules if name == 'psutil' or name.startswith('psutil.')}
    if existing:
        require(digest in _OWNED, 'Preexisting psutil has no private runtime provenance')
        entry = _OWNED[digest]
        _owned_modules_match(entry, profile, root)
        require(entry['snapshot'] == snapshot, 'Same original runtime snapshot on reuse')
        return entry['modules']['psutil'], copy.deepcopy(entry['receipt'])
    import importlib
    finder = _make_finder(profile, snapshot, root)
    sys.meta_path.insert(0, finder)
    try:
        module = importlib.import_module('psutil')
        require(set(finder.modules) == set(MODULE_FILES), 'Exact five-file Windows psutil import closure')
        require(getattr(module, '__version__', None) == '7.2.2', 'Original bound psutil version')
        receipt = _receipt(profile, root)
        entry = dict(modules=dict(finder.modules), root=str(Path(root)), profile=copy.deepcopy(profile),
            snapshot=copy.deepcopy(snapshot), receipt=receipt)
        _owned_modules_match(entry, profile, root)
        require(recheck_runtime(snapshot, root), 'Runtime custody unchanged after explicit load')
        _OWNED[digest] = entry
        return module, copy.deepcopy(receipt)
    except BaseException:
        for name, module in finder.modules.items():
            if sys.modules.get(name) is module:
                del sys.modules[name]
        raise
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)


def describe():
    return dict(schema=SCHEMA, fixture_only=True, execution_ready=False,
        native_calls=0, process_launches=0, model_calls=0, actual_authority=False,
        standard_library_closure_claimed=False, operating_system_dll_closure_claimed=False)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv not in ([], ['--describe']):
        return 2
    print(canonical(describe()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
