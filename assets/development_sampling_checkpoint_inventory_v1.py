"""Bounded, non-executing inventory of the reviewed Torch ZIP metadata format.

Only PROTO 2, four declared GLOBAL symbols and the explicit opcode subset
below are accepted. GLOBAL/REDUCE/BUILD never import or call a pickle target.
Only encoder storage payloads can be read. scan closes every file; hash_encoder
opens one new held ZIP and checks its original path/handle identity throughout.
Raw checkpoint SHA is a declaration here, verified by the caller outside the
component. Byte-convention agreement is not a Torch/model/GPU initialization.
"""
from collections import namedtuple
import hashlib
import math
import os
from pathlib import Path
import pickletools
import stat
import struct
from types import SimpleNamespace
import zipfile

SCHEMA = 'development_sampling_checkpoint_inventory_v1'
PICKLE_CAP = 2 << 20
OPCODE_CAP = 100000
MEMO_CAP = 100000
ZIP_MEMBER_CAP = 100000
ZIP_DIRECTORY_CAP = 16 << 20
CHECKPOINT_CAP = 2 << 30
STORAGE_CAP = 128 << 20
ENCODER_RAW_CAP = 1 << 30
GLOBALS = frozenset(('collections OrderedDict', 'torch FloatStorage',
                     'torch LongStorage', 'torch._utils _rebuild_tensor_v2'))
OPCODES = frozenset(('PROTO', 'STOP', 'EMPTY_DICT', 'BINPUT', 'MARK', 'BINUNICODE',
    'BININT1', 'GLOBAL', 'TUPLE', 'BINPERSID', 'EMPTY_TUPLE', 'NEWFALSE', 'REDUCE',
    'BINGET', 'BININT', 'BININT2', 'TUPLE2', 'SETITEMS', 'TUPLE1', 'LONG_BINPUT',
    'TUPLE3', 'EMPTY_LIST', 'BINFLOAT', 'NONE', 'APPENDS', 'APPEND', 'NEWTRUE',
    'LONG_BINGET', 'SETITEM', 'BUILD'))
DTYPES = {'torch FloatStorage': ('torch.float32', 4), 'torch LongStorage': ('torch.int64', 8)}
Symbol = namedtuple('Symbol', 'name')
StorageRef = namedtuple('StorageRef', 'key dtype itemsize elements location')
TensorRef = namedtuple('TensorRef', 'storage offset shape stride requires_grad')
_MARK = object()


class InventoryError(ValueError):
    pass


class _Ordered(dict):
    pass


def require(condition, message):
    if not condition:
        raise InventoryError(message)


def _integer(value, *, minimum=0, maximum=(1 << 63)-1):
    require(type(value) is int and minimum <= value <= maximum, 'Bounded exact integer metadata')
    return value


def _key(value):
    require(type(value) in (str, int, float, bool, type(None), tuple), 'Primitive dictionary key only')
    if type(value) is tuple:
        for child in value:
            _key(child)
    hash(value)
    return value


def tensor_bounds(ref):
    require(type(ref) is TensorRef and type(ref.storage) is StorageRef, 'Exact symbolic tensor/storage')
    require(type(ref.shape) is tuple and type(ref.stride) is tuple
            and len(ref.shape) == len(ref.stride) <= 32, 'Bounded exact shape/stride tuples')
    count = 1
    for size, stride in zip(ref.shape, ref.stride):
        _integer(size); _integer(stride)
        count *= size
        require(count * ref.storage.itemsize <= STORAGE_CAP, 'Bounded tensor byte slice')
    expected = 1
    if count:
        for size, stride in reversed(tuple(zip(ref.shape, ref.stride))):
            require(size == 1 or stride == expected, 'Only standard contiguous encoder tensors')
            expected *= size
    offset = _integer(ref.offset)
    require(offset <= ref.storage.elements and count <= ref.storage.elements-offset,
            'Tensor storage offset/range remains inside declared storage')
    return offset * ref.storage.itemsize, count * ref.storage.itemsize


def parse_metadata(raw, *, check=lambda: None):
    partial = dict(stage='parse_metadata', processed_opcode_count=0, last_opcode=None,
                   encoder_tensor_refs=None, selected_storage_count=None)
    try:
        return _parse_metadata(raw, check=check, partial=partial)
    except BaseException as error:
        if not hasattr(error, 'inventory_partial'): error.inventory_partial = dict(partial)
        raise


def _parse_metadata(raw, *, check, partial):
    """Interpret only a closed metadata grammar, without pickle deserialization."""
    require(type(raw) is bytes and 0 < len(raw) <= PICKLE_CAP and callable(check), 'Bounded data.pkl bytes and CPU-only check')
    check()
    stack, memo, storages = [], {}, {}
    count, stopped = 0, False
    def pop():
        require(bool(stack) and stack[-1] is not _MARK, 'Metadata stack underflow or MARK misuse')
        return stack.pop()
    def marked():
        index = len(stack)-1
        while index >= 0 and stack[index] is not _MARK:
            index -= 1
        require(index >= 0, 'Original MARK required')
        values = stack[index+1:]
        del stack[index:]
        return values
    def items(target, values):
        require(type(target) in (dict, _Ordered) and len(values) % 2 == 0, 'Dictionary SETITEM(S) target')
        for key, value in zip(values[::2], values[1::2]):
            key = _key(key)
            require(key not in target, 'Duplicate dictionary metadata key')
            target[key] = value
    for opcode, argument, position in pickletools.genops(raw):
        name = opcode.name
        count += 1
        partial.update(processed_opcode_count=count, last_opcode=name)
        check()
        require(count <= OPCODE_CAP and name in OPCODES, 'Closed opcode budget and whitelist')
        if count == 1:
            require(name == 'PROTO' and type(argument) is int and argument == 2, 'Only reviewed PROTO 2')
            continue
        require(name != 'PROTO', 'No repeated pickle protocol')
        if name == 'STOP':
            require(position == len(raw)-1 and len(stack) == 1 and type(stack[0]) is dict,
                    'One exact root dictionary and no trailing pickle bytes')
            stopped = True
            break
        if name == 'MARK': stack.append(_MARK)
        elif name == 'EMPTY_DICT': stack.append({})
        elif name == 'EMPTY_LIST': stack.append([])
        elif name == 'EMPTY_TUPLE': stack.append(())
        elif name in ('BINUNICODE', 'BININT1', 'BININT', 'BININT2', 'BINFLOAT'):
            if name == 'BINUNICODE':
                require(type(argument) is str and len(argument) <= PICKLE_CAP, 'Bounded Unicode metadata')
            elif name == 'BINFLOAT':
                require(type(argument) is float and math.isfinite(argument), 'Finite float metadata')
            else: _integer(argument, minimum=-(1 << 63))
            stack.append(argument)
        elif name in ('NONE', 'NEWFALSE', 'NEWTRUE'):
            stack.append(None if name == 'NONE' else name == 'NEWTRUE')
        elif name == 'GLOBAL':
            require(argument in GLOBALS, 'Unrecognized GLOBAL is never executable')
            stack.append(Symbol(argument))
        elif name in ('BINPUT', 'LONG_BINPUT'):
            _integer(argument, maximum=MEMO_CAP-1)
            require(argument not in memo and bool(stack) and stack[-1] is not _MARK, 'Unique bounded memo store')
            memo[argument] = stack[-1]
        elif name in ('BINGET', 'LONG_BINGET'):
            _integer(argument, maximum=MEMO_CAP-1)
            require(argument in memo, 'Original memo reference required')
            stack.append(memo[argument])
        elif name == 'TUPLE': stack.append(tuple(marked()))
        elif name in ('TUPLE1', 'TUPLE2', 'TUPLE3'):
            width = int(name[-1]); values = [pop() for unused in range(width)]
            stack.append(tuple(reversed(values)))
        elif name == 'BINPERSID':
            value = pop()
            require(type(value) is tuple and len(value) == 5 and value[0] == 'storage'
                    and type(value[1]) is Symbol and value[1].name in DTYPES, 'Declared storage persistent ID only')
            key, location, elements = value[2:]
            require(type(key) is str and key and len(key) <= 20 and key.isascii() and key.isdigit()
                    and (key == '0' or not key.startswith('0')), 'Canonical numeric storage key')
            require(type(location) is str and (location == 'cpu' or
                    location.startswith('cuda:') and location[5:].isascii() and location[5:].isdigit()
                    and len(location[5:]) <= 3), 'Storage location is metadata only')
            _integer(elements)
            dtype, itemsize = DTYPES[value[1].name]
            ref = StorageRef(key, dtype, itemsize, elements, location)
            require(key not in storages or storages[key] == ref, 'Repeated storage metadata cannot change')
            storages[key] = ref
            stack.append(ref)
        elif name == 'REDUCE':
            arguments, symbol = pop(), pop()
            require(type(symbol) is Symbol and type(arguments) is tuple, 'Only symbolic REDUCE with tuple arguments')
            if symbol.name == 'collections OrderedDict':
                require(arguments == (), 'Only empty declared OrderedDict construction')
                stack.append(_Ordered())
            else:
                require(symbol.name == 'torch._utils _rebuild_tensor_v2' and len(arguments) == 6,
                        'Only reviewed symbolic tensor reconstruction')
                storage, offset, shape, stride, grad, hooks = arguments
                require(type(storage) is StorageRef and type(grad) is bool and type(hooks) is _Ordered
                        and not hooks and not vars(hooks), 'Tensor has declared storage and no executable hooks')
                ref = TensorRef(storage, offset, shape, stride, grad)
                # Optimizer refs are metadata too; only the selected encoder
                # enforces contiguous/slice/storage caps after parsing.
                require(type(shape) is tuple and type(stride) is tuple and len(shape) == len(stride) <= 32,
                        'Symbolic tensor shape/stride metadata')
                _integer(offset)
                for value in shape + stride: _integer(value)
                stack.append(ref)
        elif name == 'SETITEM':
            value, key = pop(), pop()
            require(bool(stack), 'SETITEM original target')
            items(stack[-1], [key, value])
        elif name == 'SETITEMS':
            values = marked()
            require(bool(stack), 'SETITEMS original target')
            items(stack[-1], values)
        elif name in ('APPEND', 'APPENDS'):
            values = [pop()] if name == 'APPEND' else marked()
            require(bool(stack) and type(stack[-1]) is list, 'Exact list append target')
            stack[-1].extend(values)
        elif name == 'BUILD':
            state = pop()
            require(bool(stack) and type(stack[-1]) is _Ordered and type(state) is dict
                    and set(state) == {'_metadata'} and type(state['_metadata']) in (dict, _Ordered)
                    and not vars(stack[-1]), 'Only inert OrderedDict._metadata BUILD')
            metadata = state['_metadata']
            require(all(type(key) is str and type(value) is dict and set(value) == {'version'}
                        and type(value['version']) is int for key, value in metadata.items()),
                    'Only declared state-dict version metadata')
            stack[-1]._metadata = metadata
        require(len(stack) <= OPCODE_CAP, 'Bounded symbolic stack')
    require(stopped, 'Original pickle STOP required')
    root = stack[0]
    require('encoder' in root and type(root['encoder']) in (dict, _Ordered)
            and 0 < len(root['encoder']) <= OPCODE_CAP, 'One nonempty flat encoder state dictionary')
    encoder = root['encoder']
    require(all(type(key) is str and type(value) is TensorRef for key, value in encoder.items()),
            'Encoder contains only declared tensor entries')
    partial['encoder_tensor_refs'] = len(encoder)
    selected, tensor_bytes = {}, 0
    for ref in encoder.values():
        unused, slice_bytes = tensor_bounds(ref)
        tensor_bytes += slice_bytes
        require(tensor_bytes <= ENCODER_RAW_CAP, 'Bounded aggregate tensor slices, including repeated aliases')
        size = ref.storage.elements * ref.storage.itemsize
        require(size <= STORAGE_CAP, 'Bounded selected encoder storage')
        selected[ref.storage.key] = ref.storage
        partial['selected_storage_count'] = len(selected)
    require(sum(ref.elements * ref.itemsize for ref in selected.values()) <= ENCODER_RAW_CAP,
            'Bounded unique encoder storage total; optimizer payload excluded')
    check()
    return encoder, selected, count


def _identity(info):
    return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _plain(path):
    for member in (path, *path.parents):
        info = member.lstat()
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                'Plain checkpoint path ancestry')
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= CHECKPOINT_CAP, 'Bounded regular checkpoint')
    return _identity(info)


def _central_guard(stream, size):
    """Bound ordinary and fixed ZIP64 EOCD before ZipFile allocates members."""
    width = min(size, 65557)
    stream.seek(size-width); tail = stream.read(width)
    offset = tail.rfind(b'PK\x05\x06')
    require(offset >= 0 and offset+22 <= len(tail), 'Ordinary bounded ZIP EOCD required')
    signature, disk, directory_disk, disk_count, count, bytes_, start, comment = struct.unpack(
        '<4s4H2LH', tail[offset:offset+22])
    end = size-width+offset
    require(disk == directory_disk == 0 and offset+22+comment == len(tail), 'Single-disk exact ZIP EOCD')
    if end >= 20:
        stream.seek(end-20); locator = stream.read(20)
        if locator[:4] == b'PK\x06\x07':
            signature64, disk64, record_offset, disks64 = struct.unpack('<4sLQL', locator)
            require(disk64 == 0 and disks64 == 1 and record_offset == end-76,
                    'Original fixed ZIP64 locator and immediately preceding record')
            stream.seek(end-76); header = stream.read(56)
            require(len(header) == 56, 'Complete fixed ZIP64 header')
            sig, payload, made, needed, disk64, directory64, local_count, total_count, bytes64, start64 = struct.unpack(
                '<4sQ2H2L4Q', header)
            require(sig == b'PK\x06\x06' and payload == 44 and disk64 == directory64 == 0
                    and local_count == total_count and 0 < total_count <= ZIP_MEMBER_CAP
                    and 0 < bytes64 <= ZIP_DIRECTORY_CAP and start64+bytes64 <= end-76
                    and disk_count == count == total_count and bytes_ == bytes64 and start == start64,
                    'Bounded matching ordinary/fixed ZIP64 directory; no overriding declarations')
            end = end-76
    require(0 < disk_count == count <= ZIP_MEMBER_CAP and 0 < bytes_ <= ZIP_DIRECTORY_CAP
            and start+bytes_ <= end, 'Bounded original central directory')
    stream.seek(0)


def _archive_metadata(archive, *, check=lambda: None):
    check()
    infos = archive.infolist()
    require(0 < len(infos) <= ZIP_MEMBER_CAP and len({info.filename for info in infos}) == len(infos),
            'Bounded unique ZIP members')
    for info in infos:
        parts = info.filename.split('/')
        require(info.filename and len(info.filename) <= 1024 and '\\' not in info.filename
                and not info.filename.startswith('/') and all(part not in ('.', '..') for part in parts)
                and not info.flag_bits & 1 and info.compress_type == zipfile.ZIP_STORED
                and not stat.S_ISLNK(info.external_attr >> 16), 'Only plain unencrypted stored ZIP members')
    candidates = [info for info in infos if info.filename.endswith('/data.pkl')]
    require(len(candidates) == 1, 'One nested data.pkl member')
    metadata = candidates[0]
    prefix = metadata.filename[:-len('data.pkl')]
    require(prefix and prefix.count('/') == 1 and metadata.file_size <= PICKLE_CAP
            and all(info.filename.startswith(prefix) for info in infos), 'One original archive root')
    check(); raw = archive.read(metadata); check()
    require(len(raw) == metadata.file_size, 'Complete bounded pickle metadata')
    encoder, storages, opcodes = parse_metadata(raw, check=check)
    members = {}
    for key, ref in storages.items():
        check()
        info = archive.getinfo(prefix+'data/'+key)
        require(info.file_size == ref.elements * ref.itemsize, 'Encoder storage member size matches metadata')
        members[key] = dict(name=info.filename, bytes=info.file_size, CRC=info.CRC,
                            header_offset=info.header_offset)
    byteorder = next((info for info in infos if info.filename == prefix+'byteorder'), None)
    require(byteorder is not None and byteorder.file_size <= 8, 'Explicit bounded byteorder metadata')
    check(); endian = archive.read(byteorder); check()
    require(endian == b'little', 'Explicit reviewed little-endian storage archive')
    return encoder, storages, members, dict(path=metadata.filename, bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest()), opcodes, len(infos)


class _TensorView:
    """A CPU byte adapter; it is neither a Torch tensor nor a model object."""
    def __init__(self, ref, reader):
        self.ref, self.reader = ref, reader
        self.dtype, self.shape = ref.storage.dtype, ref.shape
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def numpy(self): return self
    def tobytes(self): return self.reader(self.ref)


class Inventory:
    def __init__(self, path, identity, encoder, storages, members, pickle_binding, opcodes, member_count):
        self.path, self.identity = path, identity
        self.encoder, self.storages, self.members = encoder, storages, members
        self.pickle_binding, self.opcodes, self.member_count = pickle_binding, opcodes, member_count
    def receipt(self):
        return dict(schema=SCHEMA, status='ENCODER_SYMBOLIC_INVENTORY_ONLY',
            checkpoint_path=str(self.path), checkpoint_identity=dict(self.identity),
            checkpoint_raw_sha256_verified=False, pickle_binding=dict(self.pickle_binding),
            opcode_count=self.opcodes, zip_members=self.member_count,
            encoder_tensor_refs=len(self.encoder), encoder_storage_count=len(self.storages),
            encoder_storage_bytes=sum(ref.elements * ref.itemsize for ref in self.storages.values()),
            encoder_tensor_slice_bytes=sum(tensor_bounds(ref)[1] for ref in self.encoder.values()),
            encoder=[dict(key=key, dtype=ref.storage.dtype, shape=list(ref.shape), stride=list(ref.stride),
                storage_key=ref.storage.key, storage_elements=ref.storage.elements, offset_elements=ref.offset,
                requires_grad_declared=ref.requires_grad) for key, ref in self.encoder.items()],
            optimizer_payload_read=False, pickle_globals_executed=False, actual_tensor_instantiated=False,
            actual_authority=False, framework_imported=False, native_calls=0, model_calls=0, gpu_calls=0)
    def hash_encoder(self, *, nested_hash, check=lambda: None, budget_check=lambda: None):
        partial = dict(stage='hash_encoder', checkpoint_path=str(self.path), original_identity=dict(self.identity),
                       completed_encoder_byte_reads=[], selected_bytes_read=0)
        try:
            return self._hash_encoder(nested_hash=nested_hash, check=check, budget_check=budget_check, partial=partial)
        except BaseException as error:
            if not hasattr(error, 'inventory_partial'): error.inventory_partial = dict(partial)
            if not hasattr(error, 'inventory_hash_partial'): error.inventory_hash_partial = dict(partial)
            raise

    def _hash_encoder(self, *, nested_hash, check, budget_check, partial):
        """Read one selected contiguous slice per adapter tobytes, under one ZIP.

        Caller supplies the AST-extracted historical hash and a CPU-only check.
        No complete checkpoint SHA is recomputed at tensor boundaries. Path and
        held descriptor metadata identities are checked before/after each read.
        """
        require(callable(nested_hash) and callable(check) and callable(budget_check), 'Explicit pure CPU hash/check callables')
        budget_check()
        require(_plain(self.path) == self.identity, 'Original checkpoint path identity before byte hash')
        reads = []
        with self.path.open('rb') as stream:
            require(_identity(os.fstat(stream.fileno())) == self.identity, 'Original held checkpoint identity')
            _central_guard(stream, self.identity['size'])
            with zipfile.ZipFile(stream) as archive:
                current = _archive_metadata(archive, check=budget_check)
                require(current[:4] == (self.encoder, self.storages, self.members, self.pickle_binding),
                        'Same selected metadata and central directory under original held file')
                def reader(ref):
                    budget_check()
                    require(_plain(self.path) == self.identity and _identity(os.fstat(stream.fileno())) == self.identity,
                            'Original checkpoint metadata before contiguous storage slice')
                    offset, size = tensor_bounds(ref)
                    require(partial['selected_bytes_read']+size <= ENCODER_RAW_CAP, 'Bounded cumulative selected byte reads')
                    with archive.open(self.members[ref.storage.key]['name'], 'r') as storage:
                        require(storage.seek(offset) == offset, 'Original selected storage slice offset')
                        chunks, remaining = [], size
                        while remaining:
                            budget_check()
                            chunk = storage.read(min(remaining, 1 << 20))
                            require(chunk, 'Selected tensor bytes cannot truncate')
                            chunks.append(chunk); remaining -= len(chunk)
                        raw = b''.join(chunks)
                    require(len(raw) == size and _identity(os.fstat(stream.fileno())) == self.identity
                            and _plain(self.path) == self.identity, 'Complete stable selected tensor bytes')
                    reads.append(dict(storage_key=ref.storage.key, offset_bytes=offset, bytes=size))
                    partial['completed_encoder_byte_reads'] = list(reads)
                    partial['selected_bytes_read'] = sum(row['bytes'] for row in reads)
                    budget_check()
                    return raw
                tree = {key:_TensorView(ref, reader) for key, ref in self.encoder.items()}
                digest = nested_hash(tree, SimpleNamespace(Tensor=_TensorView), check=check)
                expected_reads = [dict(storage_key=ref.storage.key, offset_bytes=tensor_bounds(ref)[0],
                    bytes=tensor_bounds(ref)[1]) for key, ref in sorted(self.encoder.items())]
                require(reads == expected_reads, 'Every original encoder entry read once in historical key order')
                require(type(digest) is str and len(digest) == 64
                        and all(value in '0123456789abcdef' for value in digest), 'Historical byte-convention digest')
            require(_identity(os.fstat(stream.fileno())) == self.identity, 'Original checkpoint held identity after byte hash')
        require(_plain(self.path) == self.identity, 'Original checkpoint path identity after byte hash')
        budget_check()
        return dict(status='CPU_ENCODER_BYTE_CONVENTION_HASH_ONLY', sha256=digest,
            tensor_byte_reads=reads, selected_bytes_read=sum(row['bytes'] for row in reads),
            checkpoint_raw_sha256_verified=False, optimizer_payload_read=False,
            actual_tensor_instantiated=False, framework_imported=False, actual_authority=False,
            native_calls=0, model_calls=0, gpu_calls=0)


def scan(path, *, expected_binding=None, expected_identity=None, check=lambda: None):
    partial = dict(stage='scan', checkpoint_path=str(path) if type(path) in (str, type(Path())) else None,
                   original_identity=None, metadata_parse_partial=None)
    try:
        return _scan(path, expected_binding=expected_binding, expected_identity=expected_identity, check=check, partial=partial)
    except BaseException as error:
        partial['metadata_parse_partial'] = getattr(error, 'inventory_partial', None)
        if not hasattr(error, 'inventory_scan_partial'): error.inventory_scan_partial = dict(partial)
        if not hasattr(error, 'inventory_partial'): error.inventory_partial = dict(partial)
        raise


def _scan(path, *, expected_binding, expected_identity, check, partial):
    """Inspect data.pkl and selected storage directory entries; retain no handle."""
    require(type(path) in (str, type(Path())) and callable(check), 'Explicit plain checkpoint path and CPU-only check')
    check()
    path = Path(path).absolute()
    before = _plain(path)
    partial['original_identity'] = dict(before)
    if expected_identity is not None:
        require(type(expected_identity) is dict and set(expected_identity) == set(before)
                and all(type(value) is int for value in expected_identity.values())
                and expected_identity == before, 'Original five-field checkpoint identity')
    if expected_binding is not None:
        require(type(expected_binding) is dict and set(expected_binding) == {'path', 'bytes', 'sha256'}
                and type(expected_binding['path']) is str and type(expected_binding['bytes']) is int
                and expected_binding['bytes'] == before['size'] and type(expected_binding['sha256']) is str
                and len(expected_binding['sha256']) == 64
                and all(value in '0123456789abcdef' for value in expected_binding['sha256']),
                'Declared checkpoint bytes/SHA, without claiming a component raw-SHA check')
        declared = Path(expected_binding['path'])
        require(path == declared.absolute(), 'Exact declared checkpoint lexical path')
    with path.open('rb') as stream:
        require(_identity(os.fstat(stream.fileno())) == before, 'Original metadata-scan held file')
        _central_guard(stream, before['size'])
        with zipfile.ZipFile(stream) as archive:
            metadata = _archive_metadata(archive, check=check)
        require(_identity(os.fstat(stream.fileno())) == before, 'Original metadata-scan handle unchanged')
    require(_plain(path) == before, 'Original metadata-scan path unchanged')
    check()
    return Inventory(path, before, *metadata)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', pickle_bytes_cap=PICKLE_CAP,
        opcode_cap=OPCODE_CAP, selected_storage_bytes_cap=STORAGE_CAP,
        selected_encoder_storage_bytes_cap=ENCODER_RAW_CAP, held_file_after_scan=False,
        raw_checkpoint_sha_verified_by_component=False, framework_imported=False,
        pickle_globals_executed=False, optimizer_payload_read=False, actual_authority=False,
        native_calls=0, model_calls=0, gpu_calls=0, training_authorized=False)
