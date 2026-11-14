"""Production raw clock contract and explicit frozen loaders; import has no I/O.

Pure validation below matches the already sealed E181 clock schema. Native
clock and Job code is loaded only by explicit byte-bound calls, without
executing repository package initializers. UTC freshness remains separate.
"""
import math
import re

BACKEND = 'WINDOWS_QPC_RAW_V1'
SCHEMA = 'development_sampling_owned_qpc_clock_e305_1800_v1'
CLEANUP_SCHEMA = 'development_sampling_owned_qpc_cleanup_e305_1800_v1'
MAX_TICK = (1 << 63) - 1
SAMPLE_KEYS = ('backend', 'host_id', 'boot_id', 'frequency_hz', 'tick')
DESCRIPTOR_KEYS = ('schema', 'backend', 'host_id', 'boot_id', 'frequency_hz',
    'owner_nonce', 'owner_pid', 'owner_create_time', 'owner_start_tick',
    'owner_deadline_tick', 'wall_seconds')
CLEANUP_KEYS = ('schema', 'descriptor', 'stop_tick', 'cleanup_deadline_tick', 'cleanup_grace_seconds')
CLOCK_BINDING = {'path': 'assets/development_sampling_owned_clock_e305_v1.py', 'bytes': 24459, 'sha256': 'a1623a806f835bc965cc0f5f118ef9154552189916d88bd12d8b8d8476a9fc01'}


class QPCContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise QPCContractError(message)


def integer(value, minimum=0, maximum=MAX_TICK):
    require(type(value) is int and minimum <= value <= maximum, 'Exact bounded integer required')
    return value


def keys(value, expected):
    require(type(value) is dict and set(value) == set(expected), 'Closed raw clock fields required')


def validate_sample(value):
    keys(value, SAMPLE_KEYS)
    require(type(value['backend']) is str and value['backend'] == BACKEND, 'Raw native QPC backend required')
    require(type(value['host_id']) is str and re.fullmatch('[0-9a-f]{64}', value['host_id']) is not None,
        'Hashed current host identity required')
    require(type(value['boot_id']) is str and re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',
        value['boot_id']) is not None, 'Canonical current boot UUID required')
    integer(value['frequency_hz'], 1); integer(value['tick'])
    return value


def validate_descriptor(value):
    keys(value, DESCRIPTOR_KEYS)
    require(type(value['schema']) is str and value['schema'] == SCHEMA, 'Distinct raw clock schema required')
    validate_sample({name: value[name] for name in ('backend', 'host_id', 'boot_id', 'frequency_hz')}
        | {'tick': value['owner_start_tick']})
    require(type(value['owner_nonce']) is str and re.fullmatch('[0-9a-f]{32}', value['owner_nonce']) is not None,
        'Exact owner nonce required')
    integer(value['owner_pid'], 1, (1 << 31) - 1)
    require(type(value['owner_create_time']) is float and math.isfinite(value['owner_create_time'])
        and value['owner_create_time'] > 0, 'Finite exact process birth float required')
    integer(value['wall_seconds'], 1, 1800)
    expected = value['owner_start_tick'] + value['wall_seconds'] * value['frequency_hz']
    integer(expected); integer(value['owner_deadline_tick'])
    require(value['owner_deadline_tick'] == expected, 'Immutable original deadline required')
    return value


def require_domain(descriptor, sample):
    validate_descriptor(descriptor); validate_sample(sample)
    require(all(descriptor[key] == sample[key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz')),
        'Current raw clock domain differs')
    require(sample['tick'] >= descriptor['owner_start_tick'], 'Counter before original owner start')
    return sample['tick']


def validate_cleanup_descriptor(value):
    keys(value, CLEANUP_KEYS)
    require(type(value['schema']) is str and value['schema'] == CLEANUP_SCHEMA, 'Distinct cleanup schema required')
    descriptor = validate_descriptor(value['descriptor'])
    integer(value['stop_tick'], descriptor['owner_start_tick'])
    integer(value['cleanup_deadline_tick'])
    require(type(value['cleanup_grace_seconds']) is int and value['cleanup_grace_seconds'] == 2
        and value['cleanup_deadline_tick'] == value['stop_tick'] + 2 * descriptor['frequency_hz'],
        'Fixed stop plus two-second cleanup deadline required')
    return value


def timing_values(descriptor, stop_sample, cleanup_descriptor, end_sample):
    """Integer timing join; admission applies its own original execution cap."""
    stop = require_domain(descriptor, stop_sample)
    validate_cleanup_descriptor(cleanup_descriptor)
    require(cleanup_descriptor['descriptor'] == descriptor and cleanup_descriptor['stop_tick'] == stop,
        'Cleanup belongs to the original owner and actual stop')
    end = require_domain(descriptor, end_sample)
    require(stop <= end <= cleanup_descriptor['cleanup_deadline_tick'], 'Original fixed cleanup interval required')
    return dict(execution_elapsed_ticks=stop-descriptor['owner_start_tick'],
        cleanup_elapsed_ticks=end-stop, elapsed_ticks=end-descriptor['owner_start_tick'])


def load_bound_module(binding, *, root=None):
    """Explicit private source load; normal import and pure validators never call it."""
    import hashlib
    from pathlib import Path
    import stat
    import types
    keys(binding, ('path', 'bytes', 'sha256'))
    require(type(binding['path']) is str and binding['path'] and '\\' not in binding['path']
        and not binding['path'].startswith('/') and ':' not in binding['path']
        and all(part not in ('', '.', '..') for part in binding['path'].split('/')), 'Fixed relative source path required')
    integer(binding['bytes'], 1, 1 << 20)
    require(type(binding['sha256']) is str and re.fullmatch('[0-9a-f]{64}', binding['sha256']) is not None,
        'Frozen source digest required')
    root = Path(__file__).resolve().parents[1] if root is None else Path(root).absolute()
    path = root / binding['path']
    for ancestor in (root, *path.relative_to(root).parents):
        current = ancestor if ancestor.is_absolute() else root / ancestor
        info = current.lstat()
        require(not current.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
            'No reparse source ancestors')
    before = path.lstat()
    require(stat.S_ISREG(before.st_mode) and not path.is_symlink()
        and not getattr(before, 'st_file_attributes', 0) & 0x400 and before.st_size == binding['bytes'],
        'Plain exact bounded source required')
    with path.open('rb') as stream: raw = stream.read(binding['bytes'] + 1)
    after = path.lstat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) ==
        (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        and len(raw) == binding['bytes'] and hashlib.sha256(raw).hexdigest() == binding['sha256'],
        'Bound source changed or differs')
    module = types.ModuleType('_diffsheg_bound_' + binding['sha256'])
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


def clock_module(*, root=None):
    return load_bound_module(CLOCK_BINDING, root=root)
