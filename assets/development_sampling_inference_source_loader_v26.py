"""Captured inference source importer for a canonical model-init-only entry.

Import/default description uses only the standard library and performs no
project-file, native, framework or model work. Explicit capture binds nine
ordinary source files. Only six leaf modules execute after canonical live
admission; package initializers are bound but replaced by empty package shells.
The private temporary-directory helper exercises that same importer without
granting authority or importing a framework. It is not a Python code sandbox.
"""
from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import importlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import threading
import types
import weakref

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_inference_source_loader_guarded_v1'
MODEL_SOURCE_NAMES = (
    'models/__init__.py', 'models/transformer.py', 'models/flow_matching.py',
    'datasets/__init__.py', 'datasets/rotation_converter.py', 'utils/__init__.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py')
PACKAGES = ('models', 'datasets', 'utils')
LEAVES = {path[:-3].replace('/', '.'): path for path in MODEL_SOURCE_NAMES
          if not path.endswith('/__init__.py')}
MAX_FILE_BYTES = 1 << 20
MAX_TOTAL_BYTES = 16 << 20
_KEY = object()
_SESSIONS = weakref.WeakKeyDictionary()
_FIXTURE_ALLOWED = frozenset(('__future__', 'math', 'json', 'typing', 'collections',
                              'array', 'struct', 'hashlib', 'weakref', 're', 'enum'))
_FIXTURE_DENIED = frozenset(('torch', 'numpy', 'cv2', 'tqdm', 'psutil', 'ctypes',
    '_ctypes', 'subprocess', '_winapi', 'multiprocessing', 'socket', 'requests',
    'paramiko', 'pynvml', 'nvidia', 'cuda', 'cupy', 'numba', 'cffi'))
_PRELOADED_FRAMEWORKS = frozenset(('torch', 'numpy', 'cv2', 'tqdm', 'psutil',
    'requests', 'paramiko', 'pynvml', 'nvidia', 'cuda', 'cupy', 'numba', 'cffi'))
_TRAINING = frozenset(('trainers', 'trainer', 'train'))


class SourceLoaderError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise SourceLoaderError(message)


def _hashes(value):
    require(type(value) is dict and set(value) == set(MODEL_SOURCE_NAMES),
            'Exactly the nine canonical inference source paths are required')
    for digest in value.values():
        require(type(digest) is str and re.fullmatch('[0-9a-f]{64}', digest) is not None,
                'Every source hash must be a lowercase SHA256')
    return dict(sorted(value.items()))


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path, *, directory=False):
    for parent in reversed(path.parents):
        info = parent.lstat()
        require(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
                and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Every source ancestor must be an ordinary directory')
    info = path.lstat()
    require(not stat.S_ISLNK(info.st_mode)
            and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'Symlink and reparse sources are forbidden')
    require(stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode),
            'Ordinary source directory/file required')
    return info


def _read(root, relative, digest, check, original=None):
    check()
    path = root / relative
    before = _plain(path)
    require(0 <= before.st_size <= MAX_FILE_BYTES
            and (before.st_size > 0 or relative == 'utils/__init__.py'),
            'Only the empty utils initializer may have zero source bytes')
    identity = _identity(before)
    if original is not None:
        require(identity == original, 'Original captured source identity changed')
    with path.open('rb') as stream:
        require(_identity(os.fstat(stream.fileno())) == identity,
                'Opened source must join the original file')
        raw = stream.read(MAX_FILE_BYTES + 1)
        require(_identity(os.fstat(stream.fileno())) == identity,
                'Source handle identity changed while reading')
    require(len(raw) == identity['size'] and len(raw) <= MAX_FILE_BYTES
            and _identity(_plain(path)) == identity,
            'Source path or bytes changed while reading')
    require(hashlib.sha256(raw).hexdigest() == digest,
            'Current raw source SHA256 differs from the captured declaration')
    check()
    require(_identity(_plain(path)) == identity,
            'Source identity changed during the after-read budget check')
    return raw, identity


def _state(session):
    require(type(session) is Session and session in _SESSIONS,
            'Canonical registered captured source session required')
    return _SESSIONS[session]


def _fact(error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(type=type(error).__name__[:160], message=message)


def _receipt(record):
    return dict(schema=SCHEMA, status=record['status'], root=str(record['root']),
        fixture_only=record['fixture_only'], actual_authority=False,
        gpu_capability_issued=False, model_calls=0, cuda_api_calls=0,
        optimizer_updates=0, training_authorized=False,
        source_rows=[dict(binding=dict(path=path, bytes=len(record['raws'][path]),
                         sha256=record['hashes'][path]),
                         identity=copy.deepcopy(record['identities'][path]))
                     for path in sorted(record['hashes'])],
        total_source_bytes=sum(len(raw) for raw in record['raws'].values()),
        bound_source_count=9, executable_leaf_count=6,
        initializers_executed=False,
        package_shells_created=list(record['packages_created']),
        package_paths_empty=record['packages_created'] == list(PACKAGES),
        import_attempted=record['import_attempted'],
        finder_installed=record['finder'] is not None,
        imported_modules=list(record['imported']),
        leaf_attempts=sorted(record['leaf_spent']),
        module_facts=copy.deepcopy(record['module_facts']),
        failure=copy.deepcopy(record['failure']), raw_source_exposed=False,
        definition_policy_facts=copy.deepcopy(record.get('definition_policy_facts', [])),
        forward_guard_registered=record.get('forward_guard') is not None,
        forward_guard_receipt=None if record.get('forward_guard') is None else record['forward_guard'].receipt(),
        current_native_worker_connected=False, runtime_dependency_closure_verified=False,
        hostile_inprocess_monkeypatch_protection=False)


def _failure(record, error):
    if record['failure'] is None:
        record['failure'] = _fact(error)
    record['status'] = 'IMPORT_REJECTED_PARTIAL_RETAINED'
    try:
        error.inference_source_loader_receipt = _receipt(record)
    except BaseException:
        pass


def _deny(record, ok, message):
    if not ok:
        error = SourceLoaderError(message)
        _failure(record, error)
        raise error


class Session:
    __slots__ = ('__weakref__',)

    def __new__(cls, key=None):
        require(cls is Session and key is _KEY, 'Only explicit source capture creates a session')
        return super().__new__(cls)

    def receipt(self):
        return _receipt(_state(self))

    def import_admitted(self, capability, *, forward_guard):
        # The canonical current gate is always first, including failed/repeated
        # sessions. Candidate JSON and fixture code never grant live rights.
        from assets import development_sampling_model_init_admission_v24 as admission
        try:
            permission = admission.require_model_init_capability(capability, stage='MODEL_INIT_ONLY')
            require(type(capability) is admission.ModelInitCapability
                    and type(permission) is dict,
                    'Canonical registered model-init-only capability and original permission required')
        except BaseException as error:
            try:
                record = _state(self)
                record['import_attempted'] = True
                _failure(record, error)
            except BaseException:
                pass
            raise
        record = _state(self)
        require(not record['import_attempted'], 'One original import attempt; no retry or restart')
        record['import_attempted'] = True
        try:
            require(record['root'] == ROOT and record['fixture_only'] is False,
                    'Actual source import requires original repository root and non-fixture capture')
            material = permission.get('material')
            require(type(material) is dict and material.get('fixture_only') is False,
                    'Actual material preparation must accompany live admission')
            require_forward_guard(forward_guard, phase='source_import')
            record['forward_guard'] = forward_guard
            require(_hashes(material.get('model_source_hashes')) == record['hashes'],
                    'Live material source mapping must equal original captured sources')
            return _import(record, fixture=False)
        except BaseException as error:
            _failure(record, error)
            raise


def capture_sources(source_hashes, *, root, check):
    """Explicit bounded raw capture only: no source/framework execution."""
    hashes = _hashes(source_hashes)
    require(callable(check), 'An explicit budget check is required')
    require(isinstance(root, (str, os.PathLike)), 'Explicit source root required')
    root = Path(root).absolute()
    _plain(root, directory=True)
    raws, identities = {}, {}
    total = 0
    for relative, digest in hashes.items():
        raw, identity = _read(root, relative, digest, check)
        total += len(raw)
        require(total <= MAX_TOTAL_BYTES, 'Aggregate captured source input exceeds 16MiB')
        raws[relative], identities[relative] = raw, identity
    # A later read cannot silently change an earlier captured path.
    for relative, identity in identities.items():
        require(_identity(_plain(root / relative)) == identity,
                'Earlier captured source identity changed during complete capture')
    session = Session(_KEY)
    _SESSIONS[session] = dict(root=root, hashes=hashes, raws=raws, identities=identities,
        check=check, fixture_only=False, import_attempted=False, finder=None,
        imported=[], module_facts=[], packages_created=[], leaf_spent=set(),
        failure=None, forward_guard=None, definition_policy_facts=[], status='SOURCES_CAPTURED_NO_EXECUTION')
    return session


def _recheck(record, relative):
    raw, _ = _read(record['root'], relative, record['hashes'][relative],
                   record['check'], record['identities'][relative])
    require(raw == record['raws'][relative], 'Original captured raw source bytes changed')


def require_forward_guard(guard, *, phase='source_import', allow_denied=False):
    from assets import development_sampling_preconstruction_forward_guard_v1 as guards
    torch = sys.modules.get('torch')
    require(torch is not None and type(guard) is guards.ForwardGuard
        and guards._ACTIVE is guard and guard._active and guard._entry_complete
        and guard.module_base is torch.nn.Module, 'Original active Torch Module forward guard required')
    guard._owner_only()
    mandatory = (torch.compile, torch.jit.script, torch.jit.trace, torch.jit.trace_module, threading.Thread.start)
    require(all(type(function) is types.FunctionType and any(row[0] is function and function.__code__ is row[2]
        for row in guard._functions) for function in mandatory), 'Actual compile/script/trace/thread entry functions must be guarded')
    require(guard.phase == phase, 'Exact protected initialization phase required')
    require(allow_denied or guard.attempts == 0, 'Caught forward denial cannot become successful initialization')
    require(all(function.__code__ is denied and function.__defaults__ is defaults
        and function.__kwdefaults__ is kwdefaults and function.__closure__ is closure
        for function, original, denied, label, defaults, kwdefaults, closure in guard._functions),
        'Original persistent forward entry code and signature remain installed')
    require(all(vars(owner).get(name) is replacement and (replacement.__func__
        if isinstance(replacement, (classmethod, staticmethod)) else replacement).__code__ is code
        for owner, name, original, replacement, label, code in guard._attributes),
        'Original subclass-registration descriptors remain installed')
    require(all(row['installed'] is True and row['namespace'].get(row['key']) is row['callback']
        for row in guard._globals), 'Original denial callback globals remain installed')
    return guard


def _definition_policy(raw, filename):
    tree = ast.parse(raw, filename=filename)
    allowed_calls = []
    entry_names = frozenset(('forward', '_forward_impl', '__call__', '_wrapped_call_impl', '_call_impl', '_slow_forward'))
    def no_calls(node):
        require(not any(isinstance(child, ast.Call) for child in ast.walk(node)),
            'Executable module/class/default/base calls are outside guarded source definitions')
    def decorators(node, method=False):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in entry_names:
            require(not node.decorator_list, 'Decorated forward entry aliases are outside reviewed source definitions')
        for decorator in node.decorator_list:
            allowed = (method and isinstance(decorator, ast.Call) and not decorator.args and not decorator.keywords
                and isinstance(decorator.func, ast.Attribute) and decorator.func.attr == 'no_grad'
                and isinstance(decorator.func.value, ast.Name) and decorator.func.value.id == 'torch')
            if allowed:
                allowed_calls.append(dict(kind='torch.no_grad', line=decorator.lineno))
            else:
                require(isinstance(decorator, ast.Name) and decorator.id in ('staticmethod', 'classmethod', 'property')
                    and not isinstance(node, ast.ClassDef), 'Only reviewed builtin or exact method no_grad decorators admitted')
    def definition(node, method=False):
        decorators(node, method=method)
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                no_calls(base)
            require(not node.keywords, 'Class keywords and metaclass dispatch are outside reviewed definitions')
            for statement in node.body:
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    definition(statement, method=not isinstance(statement, ast.ClassDef))
                elif isinstance(statement, ast.Pass) or (isinstance(statement, ast.Expr)
                        and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)):
                    pass
                elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                    require(statement.value is not None, 'Explicit literal class assignment required')
                    targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                    def name_target(target):
                        return isinstance(target, ast.Name) or (isinstance(target, (ast.Tuple, ast.List))
                            and all(name_target(member) for member in target.elts))
                    require(all(name_target(target) for target in targets), 'Only plain name class assignment targets admitted')
                    try:
                        ast.literal_eval(statement.value)
                    except (ValueError, TypeError, SyntaxError):
                        raise SourceLoaderError('Only literal class values admitted before subclass registration')
                    if isinstance(statement, ast.AnnAssign):
                        no_calls(statement.annotation)
                else:
                    raise SourceLoaderError('Only reviewed class definitions admitted before subclass registration')
        else:
            for value in (*node.args.defaults, *(value for value in node.args.kw_defaults if value is not None)):
                no_calls(value)
            for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if argument.annotation is not None:
                    no_calls(argument.annotation)
            for argument in (node.args.vararg, node.args.kwarg):
                if argument is not None and argument.annotation is not None:
                    no_calls(argument.annotation)
            if node.returns is not None:
                no_calls(node.returns)
            # Inspect nested definition expressions, without banning init math.
            for child in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    definition(child)
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definition(statement)
        else:
            no_calls(statement)
    return dict(status='PASS_REVIEWED_DEFINITION_POLICY', allowed_definition_calls=allowed_calls,
        class_body_forward_execution_admitted=False, decorated_forward_entries_admitted=False,
        hostile_symbol_rebinding_covered=False)


class _LeafLoader(importlib.abc.Loader):
    def __init__(self, record, fullname):
        self.record, self.fullname = record, fullname

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        record = self.record
        require(record['failure'] is None,
                'A sticky import failure forbids execution of every remaining leaf')
        require(self.fullname not in record['leaf_spent'],
                'Each original leaf executes at most once; reload/retry is forbidden')
        record['leaf_spent'].add(self.fullname)
        relative = LEAVES[self.fullname]
        fact = dict(module=self.fullname, path=relative, stage='PRECHECK',
                    raw_compiled=False, execution_returned=False, postcheck_passed=False)
        record['module_facts'].append(fact)
        try:
            if not record['fixture_only']:
                require_forward_guard(record.get('forward_guard'))
            policy = _definition_policy(record['raws'][relative], str(record['root'] / relative))
            record.setdefault('definition_policy_facts', []).append(dict(path=relative, **policy))
            _recheck(record, relative)
            module.__file__ = str(record['root'] / relative)
            module.__cached__ = None
            if record['fixture_only']:
                def fixture_import(name, globals=None, locals=None, fromlist=(), level=0):
                    return _fixture_import(record, name, globals, locals, fromlist, level)
                module.__builtins__ = dict(vars(builtins), __import__=fixture_import)
            code = compile(record['raws'][relative], module.__file__, 'exec', dont_inherit=True)
            fact.update(stage='EXECUTING', raw_compiled=True)
            exec(code, module.__dict__)
            if not record['fixture_only']:
                require_forward_guard(record.get('forward_guard'))
            fact.update(stage='EXECUTION_RETURNED', execution_returned=True)
            require(record['failure'] is None,
                    'A source-caught importer denial cannot become successful execution')
            fact.update(stage='POSTCHECK')
            _recheck(record, relative)
            fact.update(stage='COMPLETE', postcheck_passed=True)
            record['imported'].append(self.fullname)
        except BaseException as error:
            fact['failure'] = _fact(error)
            _failure(record, error)
            raise


class _SourceFinder(importlib.abc.MetaPathFinder):
    def __init__(self, record):
        self.record = record

    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split('.')[0]
        _deny(self.record, top not in _TRAINING,
              'Training modules are outside inference source custody')
        if self.record['fixture_only']:
            _deny(self.record, top not in _FIXTURE_DENIED,
                  'Heavy/native imports are forbidden in CPU fixture execution')
        if top not in PACKAGES:
            return None
        _deny(self.record, fullname in LEAVES,
              'Undeclared project module is outside captured inference sources')
        _deny(self.record, self.record['failure'] is None,
              'A sticky import failure forbids loading any remaining leaf')
        _deny(self.record, fullname not in self.record['leaf_spent'],
              'An original attempted leaf cannot be reloaded or restarted')
        return importlib.util.spec_from_loader(fullname, _LeafLoader(self.record, fullname),
                                               origin=str(self.record['root'] / LEAVES[fullname]))


def _fixture_import(record, name, globals=None, locals=None, fromlist=(), level=0):
    if level:
        _deny(record, type(globals) is dict and type(globals.get('__package__')) is str,
              'Explicit fixture relative package required')
        absolute = importlib.util.resolve_name('.' * level + name, globals['__package__'])
    else:
        absolute = name
    top = absolute.split('.')[0]
    _deny(record, top in PACKAGES or top in _FIXTURE_ALLOWED,
          'Fixture source imports only bound leaves and the fixed safe standard-library set')
    _deny(record, top not in _TRAINING and top not in _FIXTURE_DENIED,
          'Fixture source cannot import frameworks, native or training modules')
    return builtins.__import__(name, globals, locals, fromlist, level)


def _import(record, *, fixture):
    if not fixture:
        require_forward_guard(record.get('forward_guard'))
    # Validate every held leaf before executing any project leaf.
    for relative in LEAVES.values():
        _definition_policy(record['raws'][relative], str(record['root'] / relative))
    require(not any(name.split('.')[0] in (*PACKAGES, *_TRAINING)
                    for name in sys.modules), 'Fresh inference/training module namespace required')
    if fixture:
        require(not any(name.split('.')[0] in _PRELOADED_FRAMEWORKS for name in sys.modules),
                'CPU fixture cannot reuse a preloaded framework/model library')
    for relative in record['hashes']:
        _recheck(record, relative)
    record['fixture_only'] = fixture
    finder = _SourceFinder(record)
    record['finder'] = finder
    sys.meta_path.insert(0, finder)
    # Keep the finder and all partial facts on every failure. A process owns
    # this namespace once; there is no post-failure remove/retry convenience.
    for name in PACKAGES:
        package = types.ModuleType(name)
        package.__package__, package.__path__ = name, []
        package.__file__, package.__cached__ = str(record['root'] / name / '__init__.py'), None
        package.__spec__ = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        package.__spec__.submodule_search_locations = []
        sys.modules[name] = package
        record['packages_created'].append(name)
    record['status'] = 'IMPORT_STARTED'
    if not fixture:
        require_forward_guard(record.get('forward_guard'))
    model = importlib.import_module('models.transformer')
    sampler = importlib.import_module('models.flow_matching')
    for relative in record['hashes']:
        _recheck(record, relative)
    require(record['failure'] is None,
            'A sticky importer denial cannot become an admitted/fixture import terminal')
    require(hasattr(model, 'UniDiffuser') and hasattr(sampler, 'FlowMatching'),
            'Bound canonical inference modules must supply the two constructors')
    if not fixture:
        require_forward_guard(record.get('forward_guard'))
    record['status'] = 'CPU_FIXTURE_IMPORTED_NO_AUTHORITY' if fixture else 'ADMITTED_SOURCE_IMPORTED'
    return model.UniDiffuser, sampler.FlowMatching


def _import_fixture(session):
    """Private importer control for generated sources in a system temp child."""
    record = _state(session)
    require(not record['import_attempted'], 'One original fixture import attempt; no retry')
    record['import_attempted'] = True
    record['fixture_only'] = True
    try:
        import tempfile
        temp_root = Path(tempfile.gettempdir()).absolute()
        root = record['root']
        require(root != temp_root and temp_root in root.parents
                and root != ROOT and ROOT not in root.parents and root not in ROOT.parents,
                'Private fixtures require a non-workspace system temporary child directory')
        return _import(record, fixture=True)
    except BaseException as error:
        _failure(record, error)
        raise


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', bound_source_count=9,
        executable_leaf_count=6, initializers_executed=False, actual_authority=False,
        gpu_capability_issued=False, real_issuer_connected=False, current_native_worker_connected=False,
        explicit_registered_forward_guard_required=True, definition_policy_required=True, model_calls=0,
        cuda_api_calls=0, optimizer_updates=0, runtime_dependency_closure_verified=False)


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv) not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
