"""Six CPU controls using synthetic ZIP/pickle metadata and fake byte adapters.

No reviewed checkpoint, optimizer payload, Torch, model or GPU is read or run.
The historical hash is AST-extracted and receives only a pure byte-view class.
Temporary archives are tiny fixtures. These checks do not execute pickle globals.
"""
import ast
import builtins
import hashlib
import io
from pathlib import Path
import stat
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

from assets import development_sampling_checkpoint_inventory_v1 as inventory

ROOT = Path(__file__).absolute().parents[2]
COMPONENT = ROOT/'assets/development_sampling_checkpoint_inventory_v1.py'
FROZEN_HASH = ROOT/'assets/probe_development_sampling_source_cost_v7.py'
PREFIX = 'fixture.tar/'


def unicode_(value):
    raw = value.encode('utf8')
    return b'X'+struct.pack('<I', len(raw))+raw


def integer(value):
    return b'J'+struct.pack('<i', value)


def tuple_(values):
    return b'('+b''.join(integer(value) for value in values)+b't'


def ordered():
    return b'ccollections\nOrderedDict\n)R'


def tensor(*, key='0', storage='FloatStorage', elements=4, offset=0,
           shape=(4,), stride=(1,), hooks=None, grad=b'\x89'):
    persistent = (b'('+unicode_('storage')+b'ctorch\n'+storage.encode('ascii')+b'\n'+
        unicode_(key)+unicode_('cpu')+integer(elements)+b'tQ')
    return (b'ctorch._utils\n_rebuild_tensor_v2\n('+persistent+integer(offset)+
            tuple_(shape)+tuple_(stride)+grad+(ordered() if hooks is None else hooks)+b'tR')


def metadata(entries=None, *, optimizer=None, build=True):
    entries = [('weight', tensor())] if entries is None else entries
    encoded = ordered()+b'('+b''.join(unicode_(key)+value for key, value in entries)+b'u'
    if build:
        versions = b'}('+unicode_('')+b'}'+unicode_('version')+integer(1)+b'su'
        encoded += b'}'+unicode_('_metadata')+versions+b'sb'
    raw = b'\x80\x02}('+unicode_('encoder')+encoded
    if optimizer is not None:
        raw += unicode_('optimizer')+optimizer
    return raw+b'u.'


def synthetic_archive(raw=None, *, storage_bytes=None, extra=(), byteorder=b'little', compression=zipfile.ZIP_STORED):
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w', compression=compression) as archive:
        archive.writestr(PREFIX+'data.pkl', metadata() if raw is None else raw)
        if byteorder is not None:
            archive.writestr(PREFIX+'byteorder', byteorder)
        for key, value in (storage_bytes or {'0': struct.pack('<4f', 1., 2., 3., 4.)}).items():
            archive.writestr(PREFIX+'data/'+key, value)
        for name, value in extra:
            archive.writestr(name, value)
    return data.getvalue()


def historical_hash():
    tree = ast.parse(FROZEN_HASH.read_bytes(), filename=str(FROZEN_HASH))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'nested_tensor_hash']
    if len(functions) != 1:
        raise AssertionError('One exact historical nested tensor hash')
    namespace = dict(hashlib=hashlib)
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    exec(compile(module, '<historical-hash-pure-byte-fixture>', 'exec'), namespace)
    return namespace['nested_tensor_hash']


def fake_member(name, size, *, compression=0, flags=0, attrs=0):
    return types.SimpleNamespace(filename=name, file_size=size, compress_type=compression,
        flag_bits=flags, external_attr=attrs, CRC=123, header_offset=10)


def fixed_zip64(raw, *, directory_bytes=None, count_delta=0, payload=44, locator_delta=0, disks=1):
    end = raw.rfind(b'PK\x05\x06')
    values = struct.unpack('<4s4H2LH', raw[end:end+22])
    count, bytes_, start = values[4:7]
    header = struct.pack('<4sQ2H2L4Q', b'PK\x06\x06', payload, 798, 45, 0, 0,
        count+count_delta, count+count_delta, bytes_ if directory_bytes is None else directory_bytes, start)
    locator = struct.pack('<4sLQL', b'PK\x06\x07', 0, end+locator_delta, disks)
    return raw[:end]+header+locator+raw[end:]


class MetadataArchive:
    """Directory-only fake; its optimizer bytes are an explicit read canary."""
    def __init__(self, raw, *, selected_size=16, byteorder=b'little'):
        self.raw, self.byteorder, self.reads = raw, byteorder, []
        self.infos = [fake_member(PREFIX+'data.pkl', len(raw)), fake_member(PREFIX+'byteorder', len(byteorder)),
            fake_member(PREFIX+'data/0', selected_size), fake_member(PREFIX+'data/999', 1 << 30)]
    def infolist(self): return self.infos
    def getinfo(self, name):
        return next(info for info in self.infos if info.filename == name)
    def read(self, value):
        name = value.filename if hasattr(value, 'filename') else value
        self.reads.append(name)
        if name == PREFIX+'data.pkl': return self.raw
        if name == PREFIX+'byteorder': return self.byteorder
        raise AssertionError('Inventory attempted a storage/optimizer payload read')


class CheckpointInventoryChecks(unittest.TestCase):
    def test_reviewed_symbols_build_and_cpu_byte_convention_without_framework(self):
        imported_before = set(sys.modules)
        encoder, storages, count = inventory.parse_metadata(metadata())
        self.assertEqual(list(encoder), ['weight'])
        self.assertEqual(encoder._metadata, {'': {'version': 1}})
        self.assertNotIn('_metadata', encoder)
        self.assertEqual(count > 0, True)
        self.assertEqual(storages['0'].dtype, 'torch.float32')
        self.assertEqual(inventory.tensor_bounds(encoder['weight']), (0, 16))
        with tempfile.TemporaryDirectory(prefix='diffsheg_inventory_fixture_') as directory:
            path = Path(directory)/'fixture.zip'; raw = synthetic_archive(); path.write_bytes(raw)
            identity = inventory._identity(path.stat())
            binding = dict(path=str(path.absolute()), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            budget_calls = []
            item = inventory.scan(path, expected_binding=binding, expected_identity=identity,
                                  check=lambda: budget_calls.append('scan'))
            self.assertGreater(len(budget_calls), 1)
            receipt = item.receipt()
            self.assertEqual((receipt['encoder_tensor_refs'], receipt['encoder_storage_count'],
                              receipt['encoder_storage_bytes']), (1, 1, 16))
            self.assertFalse(receipt['checkpoint_raw_sha256_verified'])
            self.assertFalse(receipt['optimizer_payload_read'])
            self.assertFalse(receipt['actual_tensor_instantiated'])
            calls = []
            result = item.hash_encoder(nested_hash=historical_hash(), check=lambda: calls.append('hash boundary'),
                                       budget_check=lambda: budget_calls.append('hash budget'))
            expected = hashlib.sha256(b'dict'+repr(('str', 'weight')).encode()+
                str(('torch.float32', (4,))).encode()+struct.pack('<4f', 1., 2., 3., 4.)).hexdigest()
            self.assertEqual(result['sha256'], expected)
            self.assertEqual(len(calls), 18)
            self.assertEqual(result['selected_bytes_read'], 16)
            self.assertEqual(result['tensor_byte_reads'], [dict(storage_key='0', offset_bytes=0, bytes=16)])
            self.assertFalse(result['framework_imported'])
            self.assertFalse(result['checkpoint_raw_sha256_verified'])
            self.assertEqual((result['native_calls'], result['model_calls'], result['gpu_calls']), (0, 0, 0))
        imported_after = set(sys.modules)-imported_before
        self.assertFalse(any(name == root or name.startswith(root+'.')
            for name in imported_after for root in ('torch', 'numpy', 'psutil', 'models', 'trainers')))

    def test_globals_reducers_hooks_and_build_never_execute_pickle_targets(self):
        imports = []
        def forbidden_import(*args, **kwargs):
            imports.append(args)
            raise AssertionError('Metadata parser imported a pickle GLOBAL')
        malicious = (b'\x80\x02cos\nsystem\n.', b'\x80\x02cbuiltins\neval\n.',
                     b'\x80\x02ctorch\nDoubleStorage\n.', b'\x80\x02ctorch._utils\n_rebuild_parameter\n.')
        with mock.patch.object(builtins, '__import__', side_effect=forbidden_import):
            for raw in malicious:
                with self.subTest(raw=raw), self.assertRaises(inventory.InventoryError):
                    inventory.parse_metadata(raw)
        self.assertEqual(imports, [])
        nonempty_hooks = ordered()+unicode_('execute')+integer(1)+b's'
        for raw in (metadata([('weight', tensor(hooks=nonempty_hooks))]),
                    metadata([('weight', tensor(grad=integer(1)))]),
                    b'\x80\x02}('+unicode_('encoder')+ordered()+b'}'+unicode_('__setstate__')+integer(1)+b'sbu.'):
            with self.assertRaises(inventory.InventoryError):
                inventory.parse_metadata(raw)
        tree = ast.parse(COMPONENT.read_bytes())
        self.assertFalse(any(isinstance(node, (ast.Import, ast.ImportFrom)) and
            any(item.name in ('pickle', 'torch', 'numpy', 'psutil', 'ctypes', 'subprocess') for item in node.names)
            for node in ast.walk(tree)))
        self.assertFalse(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ('loads', 'load', 'find_class', 'persistent_load', 'import_module', 'Popen')
            for node in ast.walk(tree)))

    def test_closed_protocol_opcodes_memo_trailing_and_duplicate_refusals(self):
        invalid = (b'\x80\x04N.', b'\x80\x02\x93.', b'\x80\x02\x81.', b'\x80\x02h\x00.',
            b'\x80\x02}q\x00q\x00.', metadata()+b'payload', metadata([('weight', tensor()), ('weight', tensor())]),
            metadata([('weight', tensor(key='../0'))]))
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                inventory.parse_metadata(raw)
        with self.assertRaises(inventory.InventoryError):
            inventory.parse_metadata(b'X'*(inventory.PICKLE_CAP+1))
        with mock.patch.object(inventory, 'OPCODE_CAP', 5):
            with self.assertRaises(inventory.InventoryError):
                inventory.parse_metadata(metadata())
        with mock.patch.object(inventory, 'MEMO_CAP', 1):
            with self.assertRaises(inventory.InventoryError):
                inventory.parse_metadata(b'\x80\x02}q\x01.')

    def test_contiguity_offsets_storage_limits_and_alias_accounting(self):
        cases = [tensor(shape=(2, 2), stride=(1, 2)), tensor(offset=-1), tensor(offset=1),
            tensor(elements=(inventory.STORAGE_CAP//4)+1, shape=(1,), stride=(1,)),
            tensor(shape=(-1,), stride=(1,))]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(inventory.InventoryError):
                inventory.parse_metadata(metadata([('weight', value)]))
        large = [('key'+str(index), tensor(key=str(index), elements=inventory.STORAGE_CAP//4,
                                         shape=(1,), stride=(1,))) for index in range(9)]
        with self.assertRaises(inventory.InventoryError):
            inventory.parse_metadata(metadata(large))
        aliased_large = [('alias'+str(index), tensor(elements=inventory.STORAGE_CAP//4,
            shape=(inventory.STORAGE_CAP//4,), stride=(1,))) for index in range(9)]
        with self.assertRaises(inventory.InventoryError):
            inventory.parse_metadata(metadata(aliased_large))
        entries = [('first', tensor(shape=(2,), stride=(1,), offset=0)),
                   ('second', tensor(shape=(2,), stride=(1,), offset=2))]
        encoder, storages, unused = inventory.parse_metadata(metadata(entries))
        self.assertEqual(len(storages), 1)
        self.assertEqual(sum(ref.elements*ref.itemsize for ref in storages.values()), 16)
        self.assertEqual(inventory.tensor_bounds(encoder['second']), (8, 8))
        inconsistent = metadata([('first', tensor()), ('second', tensor(elements=5, shape=(1,), stride=(1,)))])
        with self.assertRaises(inventory.InventoryError):
            inventory.parse_metadata(inconsistent)
        long_raw = metadata([('counter', tensor(storage='LongStorage', elements=1, shape=(), stride=()))])
        encoder, storages, unused = inventory.parse_metadata(long_raw)
        self.assertEqual(inventory.tensor_bounds(encoder['counter']), (0, 8))
        self.assertEqual(storages['0'].dtype, 'torch.int64')

    def test_archive_directory_bounds_and_optimizer_payload_exclusion(self):
        raw = metadata(optimizer=tensor(key='999', elements=1 << 28, shape=(1,), stride=(1,)))
        archive = MetadataArchive(raw)
        encoder, storages, members, binding, opcodes, count = inventory._archive_metadata(archive)
        self.assertEqual(set(storages), {'0'})
        self.assertEqual(set(members), {'0'})
        self.assertEqual(archive.reads, [PREFIX+'data.pkl', PREFIX+'byteorder'])
        self.assertEqual(binding['sha256'], hashlib.sha256(raw).hexdigest())
        for change in ('storage_size', 'compression', 'encryption', 'symlink', 'duplicate', 'outside', 'bigendian'):
            altered = MetadataArchive(metadata())
            if change == 'storage_size': altered.infos[2].file_size = 15
            elif change == 'compression': altered.infos[0].compress_type = zipfile.ZIP_DEFLATED
            elif change == 'encryption': altered.infos[0].flag_bits = 1
            elif change == 'symlink': altered.infos[2].external_attr = stat.S_IFLNK << 16
            elif change == 'duplicate': altered.infos.append(altered.infos[0])
            elif change == 'outside': altered.infos.append(fake_member('other/data', 1))
            elif change == 'bigendian': altered.byteorder = b'big'
            with self.subTest(change=change), self.assertRaises(inventory.InventoryError):
                inventory._archive_metadata(altered)
            self.assertTrue(set(altered.reads) <= {PREFIX+'data.pkl', PREFIX+'byteorder'})
        with self.assertRaises(inventory.InventoryError):
            inventory._central_guard(io.BytesIO(b'not a zip'), 9)
        raw_zip = synthetic_archive()
        with mock.patch.object(inventory, 'ZIP_DIRECTORY_CAP', 1):
            with self.assertRaises(inventory.InventoryError):
                inventory._central_guard(io.BytesIO(raw_zip), len(raw_zip))
        valid_zip64 = fixed_zip64(raw_zip)
        inventory._central_guard(io.BytesIO(valid_zip64), len(valid_zip64))
        for kwargs in (dict(directory_bytes=inventory.ZIP_DIRECTORY_CAP+1), dict(count_delta=1),
                       dict(payload=45), dict(locator_delta=1), dict(disks=2)):
            altered = fixed_zip64(raw_zip, **kwargs)
            with self.subTest(zip64=kwargs), self.assertRaises(inventory.InventoryError):
                inventory._central_guard(io.BytesIO(altered), len(altered))

    def test_budget_first_cause_original_identity_and_closed_handle_lifecycle(self):
        with tempfile.TemporaryDirectory(prefix='diffsheg_inventory_fixture_') as directory:
            path = Path(directory)/'fixture.zip'; raw = synthetic_archive(); path.write_bytes(raw)
            original_open = Path.open
            opened = []
            def recording_open(file, *args, **kwargs):
                stream = original_open(file, *args, **kwargs)
                opened.append(stream)
                return stream
            with mock.patch.object(Path, 'open', recording_open):
                item = inventory.scan(path)
                self.assertTrue(opened and all(stream.closed for stream in opened))
                failure = RuntimeError('original CPU-only budget veto')
                def veto(): raise failure
                with self.assertRaises(RuntimeError) as caught:
                    inventory.scan(path, check=veto)
                self.assertIs(caught.exception, failure)
                first_partial = failure.inventory_partial
                self.assertEqual(first_partial['stage'], 'scan')
                with self.assertRaises(RuntimeError) as caught:
                    item.hash_encoder(nested_hash=historical_hash(), check=veto)
                self.assertIs(caught.exception, failure)
                self.assertIs(failure.inventory_partial, first_partial)
                self.assertEqual(failure.inventory_hash_partial['completed_encoder_byte_reads'], [])
                self.assertTrue(all(stream.closed for stream in opened))
                with self.assertRaises(RuntimeError) as caught:
                    item.hash_encoder(nested_hash=historical_hash(), budget_check=veto)
                self.assertIs(caught.exception, failure)
                self.assertTrue(all(stream.closed for stream in opened))
                after_bytes = RuntimeError('original fake hash postcheck after bytes returned')
                calls = []
                def fail_after_bytes():
                    calls.append(True)
                    if len(calls) == 14: raise after_bytes
                with self.assertRaises(RuntimeError) as caught:
                    item.hash_encoder(nested_hash=historical_hash(), check=fail_after_bytes)
                self.assertIs(caught.exception, after_bytes)
                self.assertEqual(after_bytes.inventory_partial['selected_bytes_read'], 16)
                self.assertEqual(after_bytes.inventory_partial['completed_encoder_byte_reads'],
                                 [dict(storage_key='0', offset_bytes=0, bytes=16)])
                self.assertEqual(after_bytes.tensor_hash_receipt['tensor_states'][0][5], 2)
                self.assertTrue(all(stream.closed for stream in opened))
            incorrect = dict(item.identity); incorrect['inode'] += 1
            with self.assertRaises(inventory.InventoryError):
                inventory.scan(path, expected_identity=incorrect)
            before = path.stat().st_size
            with path.open('ab') as stream: stream.write(b'x')
            with self.assertRaises(inventory.InventoryError):
                item.hash_encoder(nested_hash=historical_hash())
            self.assertEqual(path.stat().st_size, before+1)
        describe = inventory.describe()
        self.assertEqual(describe['status'], 'DESCRIBE_ONLY_NO_IO')
        self.assertFalse(describe['actual_authority'])
        self.assertFalse(describe['pickle_globals_executed'])
        self.assertEqual((describe['native_calls'], describe['model_calls'], describe['gpu_calls']), (0, 0, 0))
        failure = RuntimeError('symbolic parser CPU veto')
        calls = []
        def parser_veto():
            calls.append(True)
            if len(calls) == 8: raise failure
        with self.assertRaises(RuntimeError) as caught:
            inventory.parse_metadata(metadata(), check=parser_veto)
        self.assertIs(caught.exception, failure)
        self.assertEqual(failure.inventory_partial['stage'], 'parse_metadata')
        self.assertGreater(failure.inventory_partial['processed_opcode_count'], 0)
        self.assertIsNotNone(failure.inventory_partial['last_opcode'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
