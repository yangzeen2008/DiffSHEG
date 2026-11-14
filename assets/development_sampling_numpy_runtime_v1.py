"""Explicit source-bound NumPy for isolated E195 CPU fixtures.

capture(*, root=ROOT, check=None) independently captures current file custody.
validate_profile(profile) validates declared metadata without I/O.
load_numpy(profile, snapshot, *, root=ROOT, check=None) returns (module, receipt).
recheck(snapshot, *, root=ROOT, check=None) returns a boolean custody observation.

Only the 105 observed E193 NumPy modules may load. Python source is compiled
directly; extensions use an exact-path loader. The local OpenBLAS directory is
bound separately. A retained finder prevents later package/bytecode fallback.
This is CPU fixture infrastructure, never scientific or GPU admission, and is
not a complete standard-library, interpreter or operating-system DLL closure.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_numpy_runtime_v1'
SNAPSHOT_SCHEMA = 'development_sampling_numpy_snapshot_v1'
LOAD_SCHEMA = 'development_sampling_numpy_load_v1'
PACKAGE = '.venv/lib/site-packages/numpy'
LIBS = '.venv/Lib/site-packages/numpy.libs'
CANDIDATE = dict(path='logs/e193_full_cpu_dispatch_20261011_v2/protocol_v1.json',
    bytes=21612, sha256='655332048a3c4669c02ab2d52060caf9a46fe4b14e44fa3d6211b4eb3f7cf642')
DLL = 'libopenblas64__v0.3.23-293-gc2f4bdbb-gcc_10_3_0-2bde3a66a51006b2b53eb373ff767a3f.dll'
LOAD_ORDER = '.load-order-numpy-1.26.4'
OPTIONAL = 'numpy._distributor_init_local'
OPTIONAL_PATH = PACKAGE + '/_distributor_init_local.py'
MAX_MODULE_BYTES = 16 << 20
MAX_DLL_BYTES = 64 << 20
CHUNK_BYTES = 128 << 10
FORBIDDEN = frozenset(('torch', 'models', 'datasets', 'trainers', 'pynvml',
    'nvidia', 'requests', 'paramiko', 'cv2'))
MODULE_RELATIVE_PATHS = tuple('''__config__.py
__init__.py
_distributor_init.py
_globals.py
_pytesttester.py
_typing/__init__.py
_typing/_array_like.py
_typing/_char_codes.py
_typing/_dtype_like.py
_typing/_nbit.py
_typing/_nested_sequence.py
_typing/_scalars.py
_typing/_shape.py
_utils/__init__.py
_utils/_convertions.py
_utils/_inspect.py
compat/__init__.py
compat/py3k.py
core/__init__.py
core/_add_newdocs.py
core/_add_newdocs_scalars.py
core/_asarray.py
core/_dtype.py
core/_dtype_ctypes.py
core/_exceptions.py
core/_internal.py
core/_machar.py
core/_methods.py
core/_multiarray_tests.cp39-win_amd64.pyd
core/_multiarray_umath.cp39-win_amd64.pyd
core/_string_helpers.py
core/_type_aliases.py
core/_ufunc_config.py
core/arrayprint.py
core/defchararray.py
core/einsumfunc.py
core/fromnumeric.py
core/function_base.py
core/getlimits.py
core/memmap.py
core/multiarray.py
core/numeric.py
core/numerictypes.py
core/overrides.py
core/records.py
core/shape_base.py
core/umath.py
ctypeslib.py
dtypes.py
exceptions.py
fft/__init__.py
fft/_pocketfft.py
fft/_pocketfft_internal.cp39-win_amd64.pyd
fft/helper.py
lib/__init__.py
lib/_datasource.py
lib/_iotools.py
lib/_version.py
lib/arraypad.py
lib/arraysetops.py
lib/arrayterator.py
lib/format.py
lib/function_base.py
lib/histograms.py
lib/index_tricks.py
lib/mixins.py
lib/nanfunctions.py
lib/npyio.py
lib/polynomial.py
lib/scimath.py
lib/shape_base.py
lib/stride_tricks.py
lib/twodim_base.py
lib/type_check.py
lib/ufunclike.py
lib/utils.py
linalg/__init__.py
linalg/_umath_linalg.cp39-win_amd64.pyd
linalg/linalg.py
ma/__init__.py
ma/core.py
ma/extras.py
matrixlib/__init__.py
matrixlib/defmatrix.py
polynomial/__init__.py
polynomial/_polybase.py
polynomial/chebyshev.py
polynomial/hermite.py
polynomial/hermite_e.py
polynomial/laguerre.py
polynomial/legendre.py
polynomial/polynomial.py
polynomial/polyutils.py
random/__init__.py
random/_bounded_integers.cp39-win_amd64.pyd
random/_common.cp39-win_amd64.pyd
random/_generator.cp39-win_amd64.pyd
random/_mt19937.cp39-win_amd64.pyd
random/_pcg64.cp39-win_amd64.pyd
random/_philox.cp39-win_amd64.pyd
random/_pickle.py
random/_sfc64.cp39-win_amd64.pyd
random/bit_generator.cp39-win_amd64.pyd
random/mtrand.cp39-win_amd64.pyd
version.py'''.splitlines())
MODULE_PATHS = tuple(PACKAGE + '/' + path for path in MODULE_RELATIVE_PATHS)
LIB_PATHS = (LIBS + '/' + LOAD_ORDER, LIBS + '/' + DLL)
PROFILE_KEYS = {'schema', 'fixture_only', 'execution_ready', 'numpy_version',
    'candidate_protocol', 'module_bindings', 'library_bindings', 'optional_absent'}
_OWNED = {}


class NumpyRuntimeError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise NumpyRuntimeError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _check(check):
    require(check is None or callable(check), 'Optional original-budget check callable')
    if check is not None:
        check()


def _binding(row, path, maximum):
    require(type(row) is dict and set(row) == {'path', 'bytes', 'sha256'}
        and row['path'] == path and type(row['bytes']) is int
        and 0 < row['bytes'] <= maximum and type(row['sha256']) is str
        and re.fullmatch('[0-9a-f]{64}', row['sha256']) is not None,
        'Exact bounded NumPy file binding: ' + path)


def validate_profile(profile):
    """Pure closed metadata validation; profile labels confer no authority."""
    require(type(profile) is dict and set(profile) == PROFILE_KEYS
        and profile['schema'] == SCHEMA and profile['fixture_only'] is True
        and profile['execution_ready'] is False and profile['numpy_version'] == '1.26.4'
        and profile['candidate_protocol'] == CANDIDATE
        and profile['optional_absent'] == [OPTIONAL_PATH], 'Closed CPU-only NumPy profile')
    rows = profile['module_bindings']
    require(type(rows) is list and len(rows) == 105, 'Exactly 105 observed NumPy modules')
    for row, path in zip(rows, MODULE_PATHS):
        _binding(row, path, MAX_MODULE_BYTES)
    rows = profile['library_bindings']
    require(type(rows) is list and len(rows) == 2, 'Exact local NumPy DLL and load-order bindings')
    for row, path in zip(rows, LIB_PATHS):
        _binding(row, path, MAX_DLL_BYTES if path.endswith('.dll') else 4096)
    return copy.deepcopy(profile)


def _root(root):
    require(Path(root).is_absolute(), 'Absolute NumPy custody root')
    return Path(root)


def _plain(path, *, directory=False):
    path = Path(path)
    for member in (path, *path.parents):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Plain NumPy path and ancestors, without links or reparse points')
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Original regular NumPy directory/file required')
    return info


def _identity(info):
    # Access time and Windows path/fstat permission projections are excluded.
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns,
        file_type=stat.S_IFMT(info.st_mode))


def _read(path, *, maximum, binding=None, expected=None, retain=False, check=None):
    _check(check)
    before = _plain(path)
    require(0 < before.st_size <= maximum, 'Positive bounded NumPy file bytes')
    identity = _identity(before)
    digest = hashlib.sha256()
    chunks, count = [], 0
    with Path(path).open('rb') as stream:
        require(_identity(os.fstat(stream.fileno())) == identity, 'Original NumPy open handle identity')
        while True:
            chunk = stream.read(CHUNK_BYTES)
            if not chunk:
                break
            count += len(chunk)
            require(count <= before.st_size, 'NumPy read stayed within original byte count')
            digest.update(chunk)
            if retain:
                chunks.append(chunk)
            _check(check)
        require(_identity(os.fstat(stream.fileno())) == identity, 'Original NumPy handle stable during read')
    require(_identity(_plain(path)) == identity and count == before.st_size,
        'Original NumPy path identity and bytes stable during read')
    result = dict(bytes=count, sha256=digest.hexdigest())
    if binding is not None:
        require(result == {key: binding[key] for key in ('bytes', 'sha256')}, 'Original bound NumPy bytes')
    if expected is not None:
        require(identity == expected, 'Original captured NumPy file identity')
    _check(check)
    return result, identity, b''.join(chunks) if retain else None


def _candidate(root, check=None):
    _, _, raw = _read(root / CANDIDATE['path'], maximum=1 << 20,
        binding=CANDIDATE, retain=True, check=check)
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, 'Duplicate candidate protocol key')
            value[key] = item
        return value
    value = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(NumpyRuntimeError('Nonfinite candidate JSON')))
    rows = [row for row in value['runtime_bindings']
            if type(row) is dict and type(row.get('path')) is str
            and row['path'].startswith(PACKAGE + '/')]
    require([row['path'] for row in rows] == list(MODULE_PATHS), 'Frozen exact E193 NumPy module candidates')
    for row in rows:
        _binding(row, row['path'], MAX_MODULE_BYTES)
    return copy.deepcopy(rows)


def _library_directory(root):
    path = root / LIBS
    before = _identity(_plain(path, directory=True))
    names = sorted(item.name for item in path.iterdir())
    require(names == sorted((DLL, LOAD_ORDER)), 'Closed original two-file NumPy library directory')
    for name in names:
        _plain(path / name)
    require(_identity(_plain(path, directory=True)) == before, 'Stable original NumPy library directory')
    return dict(path=LIBS, identity=before, names=names)


def _optional_absence(root):
    parent = root / PACKAGE
    identity = _identity(_plain(parent, directory=True))
    try:
        (root / OPTIONAL_PATH).lstat()
    except FileNotFoundError:
        pass
    else:
        raise NumpyRuntimeError('Explicitly optional distributor module must remain absent')
    require(_identity(_plain(parent, directory=True)) == identity, 'Stable optional-module parent directory')
    return dict(path=OPTIONAL_PATH, parent_path=PACKAGE, parent_identity=identity)


def capture(*, root=ROOT, check=None):
    """Capture original physical identities without importing NumPy or DLLs."""
    root = _root(root)
    modules = _candidate(root, check)
    directory = _library_directory(root)
    absence = _optional_absence(root)
    files, libraries = [], []
    for binding in modules:
        _, identity, _ = _read(root / binding['path'], maximum=MAX_MODULE_BYTES,
            binding=binding, check=check)
        files.append(dict(binding=copy.deepcopy(binding), identity=identity))
    for path in LIB_PATHS:
        observed, identity, raw = _read(root / path,
            maximum=MAX_DLL_BYTES if path.endswith('.dll') else 4096,
            retain=path.endswith(LOAD_ORDER), check=check)
        binding = dict(path=path, **observed)
        if path.endswith(LOAD_ORDER):
            require(raw.decode('utf8').split() == [DLL], 'Exact one-DLL NumPy load order')
        libraries.append(binding)
        files.append(dict(binding=copy.deepcopy(binding), identity=identity))
    profile = validate_profile(dict(schema=SCHEMA, fixture_only=True, execution_ready=False,
        numpy_version='1.26.4', candidate_protocol=copy.deepcopy(CANDIDATE),
        module_bindings=modules, library_bindings=libraries, optional_absent=[OPTIONAL_PATH]))
    result = dict(schema=SNAPSHOT_SCHEMA, profile=profile, files=files,
                  libs_directory=directory, optional_absent=absence)
    require(recheck(result, root=root, check=check), 'Original NumPy custody at capture completion')
    return result


def _validate_identity(value, *, directory=False):
    require(type(value) is dict and set(value) == {'device', 'inode', 'size', 'mtime_ns', 'ctime_ns', 'file_type'}
        and all(type(item) is int and item >= 0 for item in value.values())
        and value['device'] > 0 and value['inode'] > 0 and value['mtime_ns'] > 0
        and value['ctime_ns'] > 0 and value['file_type'] == (stat.S_IFDIR if directory else stat.S_IFREG),
        'Original typed NumPy physical identity')


def _validate_snapshot(snapshot):
    require(type(snapshot) is dict and set(snapshot) == {'schema', 'profile', 'files',
        'libs_directory', 'optional_absent'} and snapshot['schema'] == SNAPSHOT_SCHEMA,
        'Closed original NumPy custody snapshot')
    profile = validate_profile(snapshot['profile'])
    bindings = profile['module_bindings'] + profile['library_bindings']
    require(type(snapshot['files']) is list and len(snapshot['files']) == len(bindings),
            'Complete original NumPy file custody')
    for row, binding in zip(snapshot['files'], bindings):
        require(type(row) is dict and set(row) == {'binding', 'identity'} and row['binding'] == binding,
                'Ordered original NumPy snapshot bindings')
        _validate_identity(row['identity'])
        require(row['identity']['size'] == binding['bytes'], 'Physical NumPy size joins declared binding')
    directory = snapshot['libs_directory']
    require(type(directory) is dict and set(directory) == {'path', 'identity', 'names'}
        and directory['path'] == LIBS and directory['names'] == sorted((DLL, LOAD_ORDER)),
        'Original closed local DLL directory snapshot')
    _validate_identity(directory['identity'], directory=True)
    absent = snapshot['optional_absent']
    require(type(absent) is dict and set(absent) == {'path', 'parent_path', 'parent_identity'}
        and absent['path'] == OPTIONAL_PATH and absent['parent_path'] == PACKAGE,
        'Original explicit optional absence snapshot')
    _validate_identity(absent['parent_identity'], directory=True)
    return profile


def recheck(snapshot, *, root=ROOT, check=None):
    """False on malformed/replaced/changed custody; budget-check errors propagate."""
    root = _root(root)
    callback_failure = [None]
    def observed_check():
        try:
            check()
        except BaseException as error:
            callback_failure[0] = error
            raise
    require(check is None or callable(check), 'Optional original-budget check callable')
    checked = None if check is None else observed_check
    try:
        profile = _validate_snapshot(snapshot)
        require(profile['module_bindings'] == _candidate(root, checked), 'Exact original E193 module bytes')
        require(snapshot['libs_directory'] == _library_directory(root), 'Original DLL directory custody')
        require(snapshot['optional_absent'] == _optional_absence(root), 'Original optional module absence')
        for row in snapshot['files']:
            binding = row['binding']
            _read(root / binding['path'], maximum=MAX_DLL_BYTES if binding['path'].endswith('.dll') else MAX_MODULE_BYTES,
                binding=binding, expected=row['identity'], check=checked)
        return True
    except (NumpyRuntimeError, OSError, TypeError, ValueError, KeyError, UnicodeError):
        if callback_failure[0] is not None:
            raise callback_failure[0]
        return False


def _module_name(path):
    suffix = path[len(PACKAGE) + 1:]
    if suffix == '__init__.py':
        return 'numpy'
    if suffix.endswith('/__init__.py'):
        suffix = suffix[:-len('/__init__.py')]
    elif suffix.endswith('.py'):
        suffix = suffix[:-3]
    else:
        suffix = suffix[:-len('.cp39-win_amd64.pyd')]
    return 'numpy.' + suffix.replace('/', '.')


def _make_finder(profile, snapshot, root, check=None):
    import importlib.abc
    import importlib.machinery
    import importlib.util
    rows = {_module_name(row['binding']['path']): row
            for row in snapshot['files'] if row['binding']['path'].startswith(PACKAGE + '/')}
    modules = {}

    def read(row, retain=False):
        return _read(root / row['binding']['path'], maximum=MAX_MODULE_BYTES,
            binding=row['binding'], expected=row['identity'], retain=retain, check=check)[2]

    class SourceLoader(importlib.abc.Loader):
        def __init__(self, name, row):
            self.name, self.row = name, row

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            modules[self.name] = module
            path = str(root / self.row['binding']['path'])
            raw = read(self.row, retain=True)
            module.__file__, module.__cached__ = path, None
            exec(compile(raw, path, 'exec', dont_inherit=True), module.__dict__)
            read(self.row)

    class ExtensionLoader(importlib.abc.Loader):
        def __init__(self, name, row):
            self.name, self.row = name, row
            self.delegate = importlib.machinery.ExtensionFileLoader(name, str(root / row['binding']['path']))

        def create_module(self, spec):
            read(self.row)
            module = self.delegate.create_module(spec)
            modules[self.name] = module
            read(self.row)
            return module

        def exec_module(self, module):
            read(self.row)
            self.delegate.exec_module(module)
            read(self.row)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            require(fullname.split('.')[0] not in FORBIDDEN, 'CPU fixture forbids framework/data/network import')
            if fullname != 'numpy' and not fullname.startswith('numpy.'):
                return None
            if fullname == OPTIONAL:
                require(_optional_absence(root) == snapshot['optional_absent'], 'Original optional distributor absence')
                raise ModuleNotFoundError('Explicit absent bound optional module', name=fullname)
            require(fullname in rows, 'Unbound NumPy module import forbidden: ' + fullname)
            row = rows[fullname]
            location = str(root / row['binding']['path'])
            loader = ExtensionLoader(fullname, row) if location.endswith('.pyd') else SourceLoader(fullname, row)
            package = row['binding']['path'].endswith('/__init__.py')
            return importlib.util.spec_from_file_location(fullname, location, loader=loader,
                submodule_search_locations=[str(Path(location).parent)] if package else None)

    finder = Finder()
    finder.modules, finder.rows = modules, rows
    return finder


def _native_platform():
    return os.name


def _current_modules():
    return {name: module for name, module in sys.modules.items()
            if name == 'numpy' or name.startswith('numpy.')}


def _owned_match(entry, profile, snapshot, root):
    require(entry['root'] == str(root) and entry['profile'] == profile and entry['snapshot'] == snapshot
        and entry['finder'] in sys.meta_path, 'Original private NumPy loader and snapshot')
    current = _current_modules()
    require(set(current) == set(entry['modules']) and current.get('numpy') is entry['modules'].get('numpy'),
        'Original complete private loaded NumPy module registry')
    for name, module in current.items():
        require(name in entry['finder'].rows and module is entry['modules'][name], 'Original privately loaded NumPy object')
        path = str(root / entry['finder'].rows[name]['binding']['path'])
        require(getattr(module, '__file__', None) == path
            and getattr(getattr(module, '__spec__', None), 'origin', None) == path,
            'Original bound NumPy file location')


def load_numpy(profile, snapshot, *, root=ROOT, check=None):
    """Load only bound files; keep the closed-package finder after success."""
    root = _root(root)
    profile = validate_profile(profile)
    require(_native_platform() == 'nt' and _validate_snapshot(snapshot) == profile,
            'Original Windows CPU NumPy custody required')
    require(sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.dont_write_bytecode,
            'Direct isolated no-site no-bytecode worker required')
    require(not any(name.split('.')[0] in FORBIDDEN for name in sys.modules), 'Fresh CPU worker without forbidden frameworks')
    require(recheck(snapshot, root=root, check=check), 'Complete original NumPy custody before load')
    key = hashlib.sha256(canonical(profile).encode('utf8')).hexdigest()
    if _current_modules():
        require(key in _OWNED, 'Preexisting NumPy lacks private source provenance')
        entry = _OWNED[key]
        _owned_match(entry, profile, snapshot, root)
        return entry['modules']['numpy'], copy.deepcopy(entry['receipt'])
    import importlib
    finder = _make_finder(profile, snapshot, root, check)
    sys.meta_path.insert(0, finder)
    try:
        module = importlib.import_module('numpy')
        require(module.__version__ == profile['numpy_version'], 'Exact privately loaded NumPy version')
        require(set(_current_modules()) == set(finder.modules) and set(finder.modules) <= set(finder.rows),
                'Only source-bound NumPy modules entered the canonical registry')
        require(recheck(snapshot, root=root, check=check), 'Complete original NumPy custody after load')
        receipt = dict(schema=LOAD_SCHEMA, profile_sha256=key, numpy_version=module.__version__,
            loaded_module_names=sorted(finder.modules), allowed_module_count=105,
            source_bytecode_cache_bypassed=True, native_extension_exact_paths=True,
            local_dll_directory_bound=True, closed_package_finder_retained=True,
            interpreter_closure_claimed=False, standard_library_closure_claimed=False,
            operating_system_dll_closure_claimed=False, actual_authority=False,
            gpu_capability_issued=False, scientific_arrays_decoded=False)
        entry = dict(root=str(root), profile=copy.deepcopy(profile), snapshot=copy.deepcopy(snapshot),
                     finder=finder, modules=finder.modules, receipt=receipt)
        _owned_match(entry, profile, snapshot, root)
        _OWNED[key] = entry
        return module, copy.deepcopy(receipt)
    except BaseException:
        for name, module in tuple(finder.modules.items()):
            if sys.modules.get(name) is module:
                del sys.modules[name]
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        raise


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', fixture_only=True,
        execution_ready=False, bound_module_count=105, local_library_count=2,
        numpy_imported=False, native_calls=0, process_launches=0, model_calls=0,
        actual_authority=False, gpu_capability_issued=False, optimizer_updates=0,
        standard_library_closure_claimed=False, operating_system_dll_closure_claimed=False)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv not in ([], ['--describe']):
        return 2
    print(canonical(describe()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
