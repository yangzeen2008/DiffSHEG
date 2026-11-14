"""One isolated E191 CPU entry handover worker; default performs no work."""
from __future__ import annotations

import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import re
import stat
import sys
import types

ROOT = Path(__file__).absolute().parents[1]
SOURCE_PATH = 'assets/development_sampling_native_entry_worker_v3.py'
SUPERVISOR_PATH = 'assets/development_sampling_native_entry_supervisor_v3.py'
NAMESPACE = 'logs/e191_native_close_integration_20261011/cpu_native_entry_v3'
MAX_ENV_BYTES = 16 << 10


class WorkerError(ValueError):
    pass


def require(value, message):
    if not value:
        raise WorkerError(message)


def strict_metadata(text):
    require(type(text) is str and 0 < len(text.encode('utf8')) < MAX_ENV_BYTES, 'Bounded CPU worker metadata text')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate worker metadata key'); result[key] = value
        return result
    def constant(value): raise WorkerError('Nonfinite worker metadata')
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (TypeError, ValueError) as error:
        raise WorkerError('Strict finite worker metadata') from error


def validate_environment(environment):
    require(type(environment) is dict and all(type(key) is str and type(value) is str
            for key, value in environment.items()), 'Closed string CPU worker environment')
    require(len({key.casefold() for key in environment}) == len(environment), 'Unambiguous environment keys')
    allowed = {'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'DIFFSHEG_E191_CPU_ONLY', 'CUDA_VISIBLE_DEVICES',
               'DIFFSHEG_E191_OUTPUT', 'DIFFSHEG_E191_SOURCE_CLUSTER_JSON',
               'DIFFSHEG_E191_RUNTIME_PROFILE_JSON', 'DIFFSHEG_E191_DESCRIPTOR_JSON'}
    require(all(key.upper() in allowed for key in environment), 'Only original minimal CPU worker environment')
    require(environment.get('DIFFSHEG_E191_CPU_ONLY') == '1'
            and environment.get('CUDA_VISIBLE_DEVICES') == '', 'Explicit CPU handover; devices hidden')
    require(not any(key.upper().startswith('PYTHON') or key.upper() in ('VIRTUAL_ENV', '__PYVENV_LAUNCHER__')
                    for key in environment), 'No Python/redirector environment override')
    require(environment.get('DIFFSHEG_E191_OUTPUT') == str(ROOT / NAMESPACE), 'Fresh fixed E191 worker output')
    sources = strict_metadata(environment.get('DIFFSHEG_E191_SOURCE_CLUSTER_JSON', ''))
    profile = strict_metadata(environment.get('DIFFSHEG_E191_RUNTIME_PROFILE_JSON', ''))
    descriptor = strict_metadata(environment.get('DIFFSHEG_E191_DESCRIPTOR_JSON', ''))
    require(type(sources) is list and type(profile) is dict and type(descriptor) is dict, 'Distinct CPU bootstrap metadata types')
    return sources, profile, descriptor


def load_supervisor_from_bound_source(sources):
    """Small CPU source bootstrap; does not confer native or GPU authority."""
    require(type(sources) is list, 'Original CPU source binding list')
    selected = [row for row in sources if type(row) is dict and row.get('path') == SUPERVISOR_PATH]
    require(len(selected) == 1, 'One fixed CPU supervisor source binding')
    row = selected[0]
    require(set(row) == {'path', 'bytes', 'sha256'} and type(row['bytes']) is int
            and 0 < row['bytes'] <= 1 << 20 and type(row['sha256']) is str
            and re.fullmatch('[0-9a-f]{64}', row['sha256']) is not None, 'Bounded supervisor source identity')
    path = ROOT / SUPERVISOR_PATH
    def plain():
        for member in (path, *path.parents):
            info = member.lstat()
            require(not member.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain worker source ancestry')
        info = path.lstat()
        require(stat.S_ISREG(info.st_mode) and info.st_ino > 0 and info.st_size == row['bytes'],
                'Regular original bound supervisor source')
        return info
    before = plain()
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    with path.open('rb') as stream:
        require(identity(os.fstat(stream.fileno())) == identity(before), 'Original supervisor open inode')
        raw = stream.read(row['bytes'] + 1)
        require(identity(os.fstat(stream.fileno())) == identity(before), 'Original supervisor handle unchanged')
    require(identity(plain()) == identity(before) and len(raw) == row['bytes']
            and hashlib.sha256(raw).hexdigest() == row['sha256'], 'Original compiled supervisor bytes/inode')
    name = SUPERVISOR_PATH[:-3].replace('/', '.')
    require(name not in sys.modules, 'Fresh worker canonical supervisor registry')
    if 'assets' not in sys.modules:
        package = types.ModuleType('assets'); package.__path__ = [str(ROOT / 'assets')]
        sys.modules['assets'] = package
    require([os.path.normcase(str(Path(item).absolute())) for item in sys.modules['assets'].__path__]
            == [os.path.normcase(str(ROOT / 'assets'))], 'Original worker canonical assets package root')
    module = types.ModuleType(name); module.__file__ = str(path); module.__package__ = 'assets'
    module.__cached__ = None; sys.modules[name] = module
    try:
        exec(compile(raw, str(path), 'exec', dont_inherit=True), module.__dict__)
    except BaseException:
        del sys.modules[name]; raise
    return module


class _NoInference(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        require(fullname.split('.')[0] not in ('torch', 'numpy', 'models', 'datasets', 'trainers',
                'pynvml', 'nvidia', 'requests', 'paramiko', 'cv2'), 'CPU entry forbids framework/data/network imports')
        return None


def close_worker_custody(native, token, *, primary=None):
    if token is None: return None
    try:
        return native.close_cpu_custody(token)
    except BaseException as error:
        if primary is None: raise
        primary.native_worker_close_failure = dict(type=type(error).__name__, message=str(error))
        return None


def run_cpu_worker(environment=None):
    environment = dict(os.environ) if environment is None else environment
    sources, profile, inherited_descriptor = validate_environment(environment)
    require(sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.flags.ignore_environment == 1
            and sys.flags.dont_write_bytecode == 1, 'Original direct isolated no-site no-bytecode worker')
    observer = _NoInference(); sys.meta_path.insert(0, observer)
    supervisor = load_supervisor_from_bound_source(sources)
    bootstrap = supervisor.prepare_cpu_bootstrap(sources)
    record = supervisor._bootstrap(bootstrap)
    native_clock = record['clock'].NativeQPC()
    first = native_clock.sample()  # First native observation before owned runtime/source rechecks.
    import importlib
    import time
    runtime = importlib.import_module('assets.development_sampling_cpu_runtime_v1')
    runtime.validate_isolated_worker(profile)
    qpc = importlib.import_module('assets.development_sampling_qpc_contract_v1')
    qpc.validate_descriptor(inherited_descriptor); qpc.require_domain(inherited_descriptor, first)
    wait_deadline = min(inherited_descriptor['owner_deadline_tick'],
        inherited_descriptor['owner_start_tick'] + 30 * inherited_descriptor['frequency_hz'])
    def check():
        sample = native_clock.sample(); qpc.require_domain(inherited_descriptor, sample)
        require(inherited_descriptor['owner_start_tick'] <= sample['tick'] < wait_deadline,
                'Original owner or fixed30s worker wait exhausted')
        return sample
    check()
    # Canonical runtime loader binds only the original eight runtime files.
    runtime_snapshot = runtime.capture_runtime(profile); check()
    runtime.load_psutil(profile, runtime_snapshot); check()
    native = importlib.import_module('assets.development_sampling_native_custody_v3')
    support = importlib.import_module('assets.development_sampling_native_entry_support_v3')
    token = None; close_receipt = None; envelope = None; entry = None; ack = None; primary = None
    try:
        while not (ROOT / NAMESPACE / 'owned_envelope.json').exists():
            check(); time.sleep(.01)
        envelope, _ = supervisor.read_json('owned_envelope.json')
        native.validate_envelope(envelope)
        require(supervisor.canonical(envelope['source_bindings']) == supervisor.canonical(sources)
                and supervisor.canonical(envelope['runtime_profile']) == supervisor.canonical(profile)
                and supervisor.canonical(envelope['descriptor']) == supervisor.canonical(inherited_descriptor),
                'Original worker bootstrap and candidate envelope context')
        require(envelope['command'] == supervisor.command(profile['base_executable'], worker=True), 'Exact fixed worker argv')
        token = native.issue_worker_custody(envelope)
        entry = support.consume_worker_entry(token, expected_context=envelope)
        supervisor.publish_json('worker_identity.json', dict(schema='e191_worker_identity_v3',
            worker=envelope['worker'], owner=envelope['owner'], descriptor=inherited_descriptor,
            source=next(row for row in sources if row['path'] == SOURCE_PATH),
            first_native_sample=first, runtime_snapshot=runtime_snapshot, cpu_only=True, actual_authority=False))
        entry_binding = supervisor.publish_json('worker_entry_consumed.json', entry)
        while not (ROOT / NAMESPACE / 'parent_entry_consumed.json').exists():
            check(); time.sleep(.01)
        ack, _ = supervisor.read_json('parent_entry_consumed.json')
        require(type(ack) is dict and set(ack) == {'schema', 'context', 'parent_native_consumption',
                'worker_entry_binding', 'worker_entry_identity', 'pair_join', 'actual_authority'} and ack['schema'] == 'e191_parent_entry_ack_v3'
                and ack['actual_authority'] is False, 'Closed original parent CPU acknowledgement')
        require(supervisor.canonical(ack['context']) == supervisor.canonical(envelope)
                and supervisor.canonical(ack['worker_entry_binding']) == supervisor.canonical(entry_binding)
                and supervisor.canonical(ack['worker_entry_identity']) == supervisor.canonical(
                    supervisor.published_identity('worker_entry_consumed.json')),
                'Acknowledgement binds this original worker entry file and context')
        pair = support.validate_entry_pair(ack['parent_native_consumption'], entry, expected_context=envelope)
        require(supervisor.canonical(pair) == supervisor.canonical(ack['pair_join']), 'Exact original native entry pair')
        check()
    except BaseException as error:
        primary = error
        raise
    finally:
        close_receipt = close_worker_custody(native, token, primary=primary)
    require(close_receipt is not None and close_receipt['duplicate_handle_closed'] is True
            and close_receipt['close_handle_checked'] is True, 'Original query-only Job handle checked close')
    supervisor.capture_sources(sources, expected=record['files'], check=check)
    require(runtime.recheck_runtime(runtime_snapshot), 'Original worker runtime unchanged at completion')
    check()
    supervisor.publish_json('worker_complete.json', dict(schema='e191_worker_complete_v3',
        status='CPU_NATIVE_WORKER_COMPLETED', context=envelope, query_handle_closed=True,
        query_handle_close_receipt=close_receipt, completion_sample=check(),
        actual_authority=False, model_calls=0, arrays_decoded=False, gpu_capability_issued=False))
    return 0


def describe():
    return dict(schema='development_sampling_native_entry_worker_v3', status='DESCRIBE_ONLY_NO_IO',
        namespace=NAMESPACE, native_calls=0, process_launches=0, model_calls=0,
        arrays_decoded=False, actual_authority=False, gpu_capability_issued=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args in ([], ['--describe']):
        print(json.dumps(describe(), sort_keys=True)); return 0
    if args != ['--cpu-worker']: return 2
    try: return run_cpu_worker()
    except BaseException as error:
        sys.stderr.write(type(error).__name__ + ': ' + str(error) + '\n'); return 2


if __name__ == '__main__':
    raise SystemExit(main())
