"""E182 fake-QPC CPU controls; no native clock, Job, process or GPU launches."""
import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from assets import development_sampling_shared_metadata_v6 as shared
from assets import development_sampling_qpc_contract_v1 as contract
CLOCK = contract.clock_module()
SAMPLE = dict(backend=contract.BACKEND, host_id='a'*64,
    boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=1000000, tick=1000000)
DESCRIPTOR = CLOCK.make_descriptor(SAMPLE, owner_nonce='b'*32, owner_pid=100,
    owner_create_time=1000.0, wall_seconds=2)


class FakeSamples:
    def __init__(self): self.tick = 1000000; self.calls = 0
    def __call__(self):
        self.calls += 1; self.tick += 10
        return dict(SAMPLE, tick=self.tick)
    def sleep(self, seconds): self.tick += int(seconds*1000000)


class MetadataControls(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.target = self.root/'worker_resources.json'
        self.pending = self.root/'worker_resources.json.pending'
        self.clock = FakeSamples(); self.stop = False
        self.patch_clock = mock.patch.object(shared, '_clock_module', return_value=CLOCK)
        self.patch_clock.start()
        self.patch_opener = mock.patch.object(shared, '_opener',
            return_value=lambda path: os.open(path, os.O_RDONLY))
        self.patch_opener.start()
    def tearDown(self):
        self.patch_opener.stop(); self.patch_clock.stop(); self.directory.cleanup()
    def kwargs(self):
        return dict(descriptor=copy.deepcopy(DESCRIPTOR), sample_reader=self.clock,
            owned_stop_reader=lambda: self.stop, sleep=self.clock.sleep)
    def prepare(self):
        self.target.write_bytes(b'{"value":0}\n'); self.pending.write_bytes(b'{"value":1}\n')
    def replacement(self, **extra):
        kw = self.kwargs(); kw.update(extra)
        return shared.bounded_replace_metadata(self.pending, self.target, **kw)
    def error(self, code):
        failure = OSError('synthetic bounded same-I/O failure'); failure.winerror = code
        return failure

    def test_default_description_has_no_file_clock_or_native_io(self):
        with mock.patch.object(Path,'open',side_effect=AssertionError('default I/O')), \
            mock.patch.object(shared,'_clock_module',side_effect=AssertionError('default clock')), \
            mock.patch('builtins.print'):
            self.assertEqual(shared.main([]),0)

    def test_valid_typed_json_remains_independent_of_qpc(self):
        self.assertEqual(shared.parse_json_bytes(b'{"flag":true,"count":12}'), {'flag':True,'count':12})

    def test_duplicate_json_keys_reject(self):
        with self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(b'{"x":1,"x":2}')

    def test_nonfinite_json_reject(self):
        for raw in (b'NaN',b'1e999',b'Infinity'):
            with self.subTest(raw=raw),self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(raw)

    def test_invalid_utf8_reject(self):
        with self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(b'"\xff"')

    def test_metadata_byte_limit_reject(self):
        with self.assertRaises(shared.SharedMetadataError): shared.parse_json_bytes(b'{"x":1}',maximum=3)

    def test_same_io_replace_succeeds_once(self):
        self.prepare(); receipt = self.replacement()
        self.assertEqual(receipt['status'],'REPLACED'); self.assertEqual(len(receipt['attempts']),1)
        self.assertEqual(self.target.read_bytes(),b'{"value":1}\n'); self.assertFalse(self.pending.exists())

    def test_two_transient_retries_use_fixed_original_descriptor(self):
        self.prepare(); attempts = []
        def operation(left,right):
            attempts.append(1)
            if len(attempts) < 3: raise self.error(32)
            os.replace(left,right)
        with mock.patch.object(shared,'_windows',return_value=True): receipt = self.replacement(replace=operation)
        self.assertEqual(len(attempts),3)
        waits = [row['wait']['requested_milliseconds'] for row in receipt['clock_io_receipt']['attempts'] if 'wait' in row]
        self.assertEqual(waits,[5,10]); self.assertEqual(receipt['clock_descriptor'],DESCRIPTOR)

    def test_five_calls_exhaust_without_worker_or_task_retry(self):
        self.prepare(); operation = mock.Mock(side_effect=self.error(5))
        with mock.patch.object(shared,'_windows',return_value=True),self.assertRaises(OSError) as caught:
            self.replacement(replace=operation)
        receipt = caught.exception.metadata_replace_receipt
        self.assertEqual(operation.call_count,5); self.assertEqual(len(receipt['attempts']),5)
        self.assertEqual(receipt['automatic_task_retries'],0); self.assertFalse(receipt['budget_extension'])
        self.assertEqual(self.target.read_bytes(),b'{"value":0}\n'); self.assertTrue(self.pending.exists())

    def test_nontransient_error_preserves_original_error_and_one_call(self):
        self.prepare(); failure = self.error(112); operation = mock.Mock(side_effect=failure)
        with mock.patch.object(shared,'_windows',return_value=True),self.assertRaises(OSError) as caught:
            self.replacement(replace=operation)
        self.assertIs(caught.exception,failure); self.assertEqual(operation.call_count,1)

    def test_windows_error_on_nonwindows_is_not_retried(self):
        self.prepare(); operation = mock.Mock(side_effect=self.error(32))
        with mock.patch.object(shared,'_windows',return_value=False),self.assertRaises(OSError):
            self.replacement(replace=operation)
        self.assertEqual(operation.call_count,1)

    def test_direct_stop_prevents_entering_replace(self):
        self.prepare(); self.stop=True; operation=mock.Mock()
        with self.assertRaises(ValueError): self.replacement(replace=operation)
        operation.assert_not_called()

    def test_typed_stop_rejects_boolean_lookalike(self):
        self.prepare(); operation=mock.Mock()
        with self.assertRaises(ValueError): self.replacement(replace=operation,owned_stop_reader=lambda:0)
        operation.assert_not_called()

    def test_old_float_deadline_api_rejected(self):
        self.prepare()
        with self.assertRaises(TypeError): shared.bounded_replace_metadata(self.pending,self.target,
            deadline=3.0,owned_stop_reader=lambda:False,clock=lambda:1.0)

    def test_deadline_includes_clock_source_loading(self):
        self.prepare(); self.clock.tick=DESCRIPTOR['owner_deadline_tick']; operation=mock.Mock()
        with self.assertRaises(ValueError): self.replacement(replace=operation)
        operation.assert_not_called()

    def test_clock_source_loader_return_then_deadline_rejects(self):
        self.prepare(); operation=mock.Mock()
        def loaded(): self.clock.tick=DESCRIPTOR['owner_deadline_tick']; return CLOCK
        with mock.patch.object(shared,'_clock_module',side_effect=loaded),self.assertRaises(ValueError) as caught:
            self.replacement(replace=operation)
        self.assertEqual(caught.exception.metadata_clock_source_receipt['status'],'CLOCK_SOURCE_LOAD_FAILED_OR_INTERRUPTED')
        operation.assert_not_called()

    def test_foreign_clock_domain_rejects_before_io(self):
        self.prepare(); operation=mock.Mock()
        with self.assertRaises(ValueError): self.replacement(replace=operation,sample_reader=lambda:dict(SAMPLE,frequency_hz=2))
        operation.assert_not_called()

    def test_successful_replace_fact_survives_post_io_stop(self):
        self.prepare()
        def operation(left,right): os.replace(left,right); self.stop=True
        with self.assertRaises(ValueError) as caught: self.replacement(replace=operation)
        receipt=caught.exception.metadata_replace_receipt
        self.assertEqual(receipt['attempts'][0]['status'],'REPLACED')
        self.assertEqual(receipt['clock_io_receipt']['attempts'][0]['status'],'RETURNED')
        self.assertEqual(self.target.read_bytes(),b'{"value":1}\n')

    def test_successful_replace_fact_survives_clock_interrupt(self):
        self.prepare(); original=self.clock
        def operation(left,right): os.replace(left,right); original.tick=DESCRIPTOR['owner_deadline_tick']
        with self.assertRaises(ValueError) as caught: self.replacement(replace=operation)
        self.assertEqual(caught.exception.metadata_replace_receipt['attempts'][0]['status'],'REPLACED')

    def test_baseexception_preserves_entered_io_fact(self):
        self.prepare()
        with self.assertRaises(KeyboardInterrupt) as caught:
            self.replacement(replace=mock.Mock(side_effect=KeyboardInterrupt('synthetic')))
        self.assertEqual(caught.exception.metadata_replace_receipt['attempts'][0]['status'],'INTERRUPTED')

    def test_retry_wait_cannot_extend_original_deadline(self):
        self.prepare(); operation=mock.Mock(side_effect=self.error(32))
        self.clock.tick=DESCRIPTOR['owner_deadline_tick']-4000
        with mock.patch.object(shared,'_windows',return_value=True),self.assertRaises(ValueError) as caught:
            self.replacement(replace=operation)
        self.assertEqual(operation.call_count,1)
        self.assertEqual(caught.exception.metadata_replace_receipt['clock_descriptor'],DESCRIPTOR)

    def test_first_link_existing_foreign_canonical_untouched(self):
        self.prepare(); original=self.target.read_bytes()
        with self.assertRaises(shared.SharedMetadataError): shared.bounded_link_metadata(
            self.pending,self.target,**self.kwargs())
        self.assertEqual(self.target.read_bytes(),original)

    def test_first_link_unlinks_only_original_pending(self):
        self.pending.write_bytes(b'{"value":1}\n')
        receipt=shared.bounded_link_metadata(self.pending,self.target,**self.kwargs())
        self.assertEqual(receipt['status'],'LINKED'); self.assertEqual(receipt['pending_unlink'],'UNLINKED')
        self.assertFalse(self.pending.exists()); self.assertTrue(self.target.exists())

    def test_link_returned_then_stop_retains_failed_raw_canonical(self):
        self.pending.write_bytes(b'{"value":1}\n')
        def operation(left,right): os.link(left,right); self.stop=True
        with self.assertRaises(ValueError) as caught:
            shared.bounded_link_metadata(self.pending,self.target,link=operation,**self.kwargs())
        receipt=caught.exception.metadata_replace_receipt
        self.assertEqual(receipt['attempts'][0]['status'],'LINKED')
        self.assertEqual(receipt['own_canonical_cleanup'],'RETAINED_FAILED_RAW_CANONICAL')
        self.assertTrue(self.pending.exists()); self.assertTrue(self.target.exists())

    def test_first_publication_write_fsync_link_succeeds(self):
        receipt=shared.publish_json_metadata(self.target,{'value':1},**self.kwargs())
        self.assertEqual(receipt['status'],'PUBLISHED'); self.assertTrue(receipt['write']['fsynced'])
        self.assertEqual(shared.read_json(self.target),{'value':1})

    def test_fsync_failure_retains_successful_write_and_pending(self):
        with self.assertRaises(KeyboardInterrupt) as caught:
            shared.publish_json_metadata(self.target,{'value':1},fsync=mock.Mock(side_effect=KeyboardInterrupt()),**self.kwargs())
        row=caught.exception.metadata_publish_receipt['write']
        self.assertTrue(row['flushed']); self.assertTrue(row['fsync_entered'])
        self.assertTrue(row['bytes_written']>0); self.assertTrue(self.pending.exists())

    def test_fsync_return_then_stop_retains_fsynced_fact(self):
        def fsync(fd): self.stop=True
        with self.assertRaises(ValueError) as caught:
            shared.publish_json_metadata(self.target,{'value':1},fsync=fsync,**self.kwargs())
        self.assertTrue(caught.exception.metadata_publish_receipt['write']['fsynced'])

    def test_first_only_cannot_replace_foreign_existing_metadata(self):
        self.target.write_bytes(b'{"value":0}\n')
        with self.assertRaises(shared.SharedMetadataError): shared.publish_json_metadata(
            self.target,{'value':1},first_only=True,**self.kwargs())
        self.assertEqual(shared.read_json(self.target),{'value':0})

    def test_existing_pending_cannot_be_overwritten(self):
        self.pending.write_bytes(b'{"foreign":1}\n')
        with self.assertRaises(shared.SharedMetadataError): shared.publish_json_metadata(self.target,{'value':1},**self.kwargs())
        self.assertEqual(self.pending.read_bytes(),b'{"foreign":1}\n')

    def test_guarded_json_reader_rejects_post_read_stop(self):
        self.target.write_bytes(b'{"value":1}\n')
        original=shared.read_bytes
        def read(*args,**kwargs): value=original(*args,**kwargs); self.stop=True; return value
        with mock.patch.object(shared,'read_bytes',side_effect=read),self.assertRaises(ValueError):
            shared.read_json(self.target,descriptor=DESCRIPTOR,sample_reader=self.clock,owned_stop_reader=lambda:self.stop)

    def test_partial_reader_guard_arguments_rejected(self):
        with self.assertRaises(shared.SharedMetadataError): shared.read_json(self.target,descriptor=DESCRIPTOR)

    def test_conservative_pending_scan_keeps_actual_bytes(self):
        self.pending.write_bytes(b'{"value":1}\n')
        self.assertEqual(shared.encoded_bytes_snapshot(self.root),self.pending.stat().st_size)

    def test_plain_unknown_artifact_export_cap_rejects(self):
        (self.root/'unknown').write_bytes(b'x'*32)
        with self.assertRaises(shared.SharedMetadataError): shared.encoded_bytes_snapshot(self.root,maximum=8)


if __name__=='__main__': unittest.main()
