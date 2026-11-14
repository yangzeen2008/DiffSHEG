"""Private synthetic file controls; no research arrays, native API or model.

Exactly one test executes the frozen full reference/timing scheduler. Other
numeric fixtures explicitly manufacture synthetic journal metadata without
model calls. The optional fresh archive is supplied by the one-shot driver.
"""
import builtins
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

ROOT = Path(__file__).absolute().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from assets import development_sampling_reference_files_v1 as files
from assets import development_sampling_runtime_v1 as runtime
from assets import development_sampling_job_support_v1 as support
from assets import development_sampling_qpc_contract_v1 as qpc
from assets import run_development_sampling_job_v1 as job

E188_PRIVATE_FIXTURE_ARCHIVE = None
E188_ROUNDTRIP_EVIDENCE = None


class Clock:
    def __init__(self, nonce='b'):
        self.tick = 10000000
        self.nonce = nonce * 32
    def sample(self):
        self.tick += 1
        return dict(backend=qpc.BACKEND, host_id='a'*64,
                    boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=1000000, tick=self.tick)
    def descriptor(self):
        return dict(schema=qpc.SCHEMA, backend=qpc.BACKEND, host_id='a'*64,
            boot_id='12345678-1234-1234-1234-123456789abc', frequency_hz=1000000,
            owner_nonce=self.nonce, owner_pid=101, owner_create_time=10.0,
            owner_start_tick=10000000, owner_deadline_tick=910000000, wall_seconds=900)
    def __call__(self):
        return self.tick / 1000000
    def advance(self, seconds):
        self.tick += max(1, int(seconds*1000000))


def monitor(nonce='b'):
    clock = Clock(nonce)
    value = support.Monitor(descriptor=clock.descriptor(), owner=dict(pid=101,create_time=10.0),
        sample_reader=clock.sample, resource_reader=lambda:dict(cuda_allocated_bytes=0,cuda_reserved_bytes=0,host_rss_bytes=32<<20),
        fixture_only=True, stop_reader=lambda:False)
    return clock, value


def raw(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')


def sha(value):
    return hashlib.sha256(value.tobytes(order='C')).hexdigest()


def manufactured_fixture(directory, *, transform=None, corrupt_history=False, chain_sha=None):
    """Synthetic metadata fixture, not execution of the frozen reference job."""
    scope = files.create_fixture_scope(directory)
    clock, counted = monitor()
    journal = support.Journal(files.fixture_directory(scope),counted,mode='reference')
    state_sha = hashlib.sha256(b'synthetic_readonly_v1').hexdigest()
    journal.json('model_identity_before.json',dict(status='STATE_BEFORE_SINGLE_JOB',state_sha256=state_sha,
                                                  fixture_only=True,optimizer_updates=0))
    refs = runtime.fixture_reference()  # Synthetic random arrays; zero observed forwards.
    if corrupt_history:
        refs['seed144123'][0,1,0,0] += np.float32(1)
    schedule = [(144123,0,'reference_warmup')]
    schedule += [(seed,wi,'reference') for seed in runtime.SEEDS for wi in range(16)]
    completed = []
    for number,(seed,wi,kind) in enumerate(schedule,1):
        value = refs['seed%d'%seed][:,wi].copy()
        prefix = None if wi==0 else refs['seed%d'%seed][:,wi-1,10:30]
        metadata = dict(mode='reference',steps=50,seed=seed+wi,seed_base=seed,window_index=wi,
            kind=kind,repetition=None,timed=False,own_generated_history=kind=='reference',
            prefix_present=wi!=0,prefix_raw_sha256=None if prefix is None else sha(prefix),
            commit_slice=[0,30] if wi==0 else [20,30],lookahead_discarded=4)
        journal.begin_window(metadata)
        counted.field_calls += 200  # Declared synthetic metadata counts, no inference call.
        complete = journal.complete_window(number,value,metadata,.002,200)
        completed.append(complete)
        if number in (17,33):
            index = 0 if number==17 else 1
            chain = refs['seed%d'%runtime.SEEDS[index]]
            journal.complete_chain(dict(steps=50,seed=runtime.SEEDS[index],kind='reference',repetition=None,
                timed=False,window_seconds=[.002]*16,window_field_calls=[200]*16,sampling_seconds=.032,
                first_window_seconds=.002,later_windows_seconds=.030,
                normalized_sha256=sha(chain) if chain_sha is None else chain_sha),completed[-16:])
    outputs = np.stack([refs['seed%d'%seed] for seed in runtime.SEEDS])
    if transform is not None:
        outputs = transform(outputs)
    result = dict(fixture_only=True,scientific_completion=False,parent_cleanup_verified=False,
        backend_cleanup_finished=True,state_unchanged=True,gradients_absent=True,optimizer_updates=0,
        model_hash_before=state_sha,model_hash_after=state_sha,normalized_outputs={'step_50':outputs},
        timing=dict(mode='reference',observed_field_calls=6600,completed_windows=33,completed_chains=2))
    return scope,result,journal


def npy(value):
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer,value,allow_pickle=True)
    return buffer.getvalue()


def archive(payload, *, members=None, compression=zipfile.ZIP_STORED):
    buffer = io.BytesIO()
    rows = [('step_50.npy',payload)] if members is None else members
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        with zipfile.ZipFile(buffer,'w',compression=compression) as zipped:
            for name,data in rows:
                zipped.writestr(name,data)
    return buffer.getvalue()


def zeros(shape=files.REFERENCE_SHAPE,dtype=np.float32):
    return np.zeros(shape,dtype=dtype)


class ReferenceFilesChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.private = tempfile.TemporaryDirectory(prefix='e188-reference-controls-')
        cls.directory = Path(cls.private.name)
        cls.scope,cls.result,cls.journal = manufactured_fixture(cls.directory/'metadata')
        cls.bindings = copy.deepcopy(cls.journal.paths)
        cls.raws = {name:(cls.journal.directory/name).read_bytes() for name in cls.bindings}
        cls.valid_npy = npy(zeros())
    @classmethod
    def tearDownClass(cls):
        cls.private.cleanup()

    def fixture(self,temp,**kwargs):
        return manufactured_fixture(Path(temp)/'reference',**kwargs)

    def token(self,temp,**kwargs):
        scope,result,journal = self.fixture(temp,**kwargs)
        token = files.publish_fixture_reference(scope,result,journal)
        return token,journal

    def records(self,raws=None,bindings=None):
        return files._validate_records(self.raws if raws is None else raws,
            self.bindings if bindings is None else bindings,expected_model_sha=self.result['model_hash_before'])

    def test_01_default_source_and_describe_no_file_array_or_process_io(self):
        source = (ROOT/'assets/development_sampling_reference_files_v1.py').read_bytes()
        original = builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split('.')[0] in ('numpy','torch','subprocess','psutil','models','datasets'):
                raise AssertionError('Forbidden default import '+name)
            return original(name,*args,**kwargs)
        namespace = dict(__name__='e188_default_control',__file__=str(ROOT/'assets/development_sampling_reference_files_v1.py'))
        with mock.patch.object(builtins,'__import__',side_effect=guarded),mock.patch.object(Path,'open',side_effect=AssertionError('Default file IO')):
            exec(compile(source,namespace['__file__'],'exec'),namespace)
            value = namespace['describe']()
        self.assertFalse(value['arrays_decoded']);self.assertFalse(value['actual_authority'])

    def test_02_unknown_cli_and_path_alias_reject_without_io(self):
        with mock.patch.object(Path,'open',side_effect=AssertionError('CLI file IO')),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(files.main(['--execute',str(ROOT/'bvh_output')]),2)
            self.assertEqual(files.main(['--describe','--execute']),2)

    def test_03_reserved_scope_and_reference_constructors_refuse(self):
        for cls in (files.FixtureScope,files.FixtureReference):
            with self.assertRaises(files.ReferenceFilesError):cls()

    def test_04_forged_bool_mapping_callback_and_objects_reject_before_io(self):
        for value in (None,True,{},lambda:True,object.__new__(files.FixtureScope),object.__new__(files.FixtureReference)):
            with self.subTest(value=type(value).__name__),mock.patch.object(Path,'lstat',side_effect=AssertionError('Forged token IO')):
                with self.assertRaises(files.ReferenceFilesError):files.load_fixture_reference(value)
                with self.assertRaises(files.ReferenceFilesError):files.fixture_directory(value)

    def test_05_real_entry_always_refuses_before_array_material_or_file_io(self):
        for value in (None,True,{},lambda:True,object.__new__(files.FixtureReference)):
            with self.subTest(value=type(value).__name__),mock.patch.object(Path,'open',side_effect=AssertionError('Real IO')),mock.patch.object(np,'load',side_effect=AssertionError('Real decode')):
                with self.assertRaisesRegex(files.ReferenceFilesError,'not implemented'):files.load_real_reference(value,path=ROOT/'bvh_output')

    def test_06_workspace_research_and_material_paths_cannot_be_scopes(self):
        for path in (ROOT,ROOT/'bvh_output/new_fixture',ROOT/'logs/e184_bounded_actual_sampling_20261011/new_fixture',ROOT/'checkpoints/new_fixture'):
            with self.subTest(path=str(path)),self.assertRaisesRegex(files.ReferenceFilesError,'Workspace research paths'):
                files.create_fixture_scope(path)

    def test_07_parent_traversal_is_rejected_before_path_io(self):
        with mock.patch.object(Path,'lstat',side_effect=AssertionError('Traversal IO')):
            with self.assertRaisesRegex(files.ReferenceFilesError,'traversal'):files.create_fixture_scope(self.directory/'..'/'escape')

    def test_08_existing_directory_refuses_preserving_contents(self):
        with tempfile.TemporaryDirectory(prefix='e188-existing-') as temp:
            path=Path(temp)/'existing';path.mkdir();(path/'kept').write_bytes(b'original')
            with self.assertRaisesRegex(files.ReferenceFilesError,'Fresh exclusive'):files.create_fixture_scope(path)
            self.assertEqual((path/'kept').read_bytes(),b'original')

    def test_09_original_directory_replacement_rejects_before_file_reads(self):
        with tempfile.TemporaryDirectory(prefix='e188-directory-') as temp:
            token,journal=self.token(temp);directory=journal.directory
            directory.rename(Path(temp)/'saved_original');directory.mkdir()
            with mock.patch.object(Path,'open',side_effect=AssertionError('Replaced directory read')):
                with self.assertRaisesRegex(files.ReferenceFilesError,'directory'):files.load_fixture_reference(token)

    def test_10_one_publication_attempt_cannot_retry_or_replace(self):
        with tempfile.TemporaryDirectory(prefix='e188-exclusive-') as temp:
            scope,result,journal=self.fixture(temp);files.publish_fixture_reference(scope,result,journal)
            with self.assertRaisesRegex(files.ReferenceFilesError,'no retry'):files.publish_fixture_reference(scope,result,journal)

    def test_11_fake_or_wrong_directory_journal_cannot_publish(self):
        with tempfile.TemporaryDirectory(prefix='e188-journal-') as temp:
            scope=files.create_fixture_scope(Path(temp)/'fresh')
            with self.assertRaisesRegex(files.ReferenceFilesError,'Original private fixture Journal'):files.publish_fixture_reference(scope,{},dict(fixture_only=True))

    def test_12_unknown_or_incomplete_reference_cannot_publish(self):
        with tempfile.TemporaryDirectory(prefix='e188-unknown-') as temp:
            scope,result,journal=self.fixture(temp);journal.active_window={'number':34};journal.window_count=32
            with self.assertRaisesRegex(files.ReferenceFilesError,'no unknown window'):files.publish_fixture_reference(scope,result,journal)
            self.assertNotIn(files.REFERENCE_NAME,journal.paths)

    def test_13_metadata_bool_step_wrong_seed_and_25_schedule_reject(self):
        for key,value in (('steps',True),('steps',25),('seed_base',244123),('window_index',15),('kind','measured')):
            raws=dict(self.raws);row=json.loads(raws['window_0002_started.json']);row[key]=value;raws['window_0002_started.json']=raw(row)
            with self.subTest(key=key,value=value),self.assertRaises(files.ReferenceFilesError):self.records(raws)

    def test_14_missing_or_extra_complete_file_set_rejects(self):
        rows=list(self.bindings.values())[:-1]
        with mock.patch.object(files,'_read_original',side_effect=AssertionError('Incomplete file read')):
            with self.assertRaisesRegex(files.ReferenceFilesError,'file set'):files._capture(self.journal.directory,rows,self.journal.monitor)

    def test_15_aggregate_read_budget_rejects_before_any_read(self):
        rows=copy.deepcopy(list(self.bindings.values()))
        for row in rows:
            if row['path'].endswith('.npz'):row['bytes']=files.MAX_FILE_BYTES
        with mock.patch.object(files,'_read_original',side_effect=AssertionError('Overbudget read')):
            with self.assertRaisesRegex(files.ReferenceFilesError,'32MiB'):files._capture(self.journal.directory,rows,self.journal.monitor)

    def test_16_oversized_json_binding_rejects_before_any_read(self):
        rows=copy.deepcopy(list(self.bindings.values()));next(row for row in rows if row['path'].endswith('.json'))['bytes']=files.MAX_JSON_BYTES+1
        with mock.patch.object(files,'_read_original',side_effect=AssertionError('Oversize JSON read')):
            with self.assertRaisesRegex(files.ReferenceFilesError,'JSON before file read'):files._capture(self.journal.directory,rows,self.journal.monitor)

    def test_17_original_stat_size_rejects_before_open(self):
        with tempfile.TemporaryDirectory(prefix='e188-stat-') as temp:
            path=Path(temp)/'value.npz';path.write_bytes(b'four')
            binding=dict(path=path.name,bytes=3,sha256=hashlib.sha256(b'fou').hexdigest())
            with mock.patch.object(Path,'open',side_effect=AssertionError('Wrong-size open')):
                with self.assertRaisesRegex(files.ReferenceFilesError,'before opening'):files._read_original(Path(temp),binding)

    def test_18_valid_reference_preflight_is_stdlib_only(self):
        with mock.patch.object(np,'load',side_effect=AssertionError('Preflight decode')):
            value=files.preflight_reference(archive(self.valid_npy))
        self.assertEqual(value['shape'],list(files.REFERENCE_SHAPE));self.assertFalse(value['arrays_decoded'])

    def test_19_duplicate_extra_or_path_member_rejects(self):
        for rows in ([('step_50.npy',self.valid_npy)]*2,[('step_50.npy',self.valid_npy),('extra.npy',b'bad')],[('../step_50.npy',self.valid_npy)]):
            with self.subTest(names=[row[0] for row in rows]),self.assertRaises(files.ReferenceFilesError):files.preflight_reference(archive(b'',members=rows))

    def test_20_object_dtype_and_pickle_payload_rejects(self):
        with mock.patch.object(np,'load',side_effect=AssertionError('Object decode')):
            with self.assertRaises(files.ReferenceFilesError):files.preflight_reference(archive(npy(np.array([object()],dtype=object))))

    def test_21_float64_rejects_without_numpy_load(self):
        with mock.patch.object(np,'load',side_effect=AssertionError('Float64 decode')):
            with self.assertRaises(files.ReferenceFilesError):files.preflight_reference(archive(npy(zeros(dtype=np.float64))))

    def test_22_wrong_shape_and_shape_bool_headers_reject(self):
        with self.assertRaises(files.ReferenceFilesError):files.preflight_reference(archive(npy(zeros(shape=(2,4,15,34,192)))))
        payload=self.valid_npy.replace(b'(2, 4, 16, 34, 192)',b'(2, 4, 16, 34, True)')
        with self.assertRaises(files.ReferenceFilesError):files.preflight_reference(archive(payload))

    def test_23_fortran_reference_rejects(self):
        with self.assertRaisesRegex(files.ReferenceFilesError,'C-order'):files.preflight_reference(archive(npy(np.asfortranarray(zeros()))))

    def test_24_oversized_npy_header_rejects_before_numpy(self):
        payload=b'\x93NUMPY\x02\x00'+struct.pack('<I',files.MAX_NPY_HEADER+1)+b' '*(files.MAX_NPY_HEADER+1)+bytes(np.prod(files.REFERENCE_SHAPE)*4)
        with mock.patch.object(np,'load',side_effect=AssertionError('Header decode')):
            with self.assertRaises(files.ReferenceFilesError):files.preflight_reference(archive(payload))

    def test_25_trailing_bytes_or_executable_header_literal_reject(self):
        with self.assertRaises(files.ReferenceFilesError):files.preflight_reference(archive(self.valid_npy+b'x'))
        expression=b"__import__('os').system('forbidden')"
        header=expression+b' '*(128-len(expression)-1)+b'\n'
        payload=b'\x93NUMPY\x01\x00'+struct.pack('<H',len(header))+header+bytes(np.prod(files.REFERENCE_SHAPE)*4)
        with self.assertRaisesRegex(files.ReferenceFilesError,'Literal'):files.preflight_reference(archive(payload))

    def test_26_compressed_expansion_rejects_before_member_read(self):
        compressed=archive(self.valid_npy,compression=zipfile.ZIP_DEFLATED)
        with mock.patch.object(zipfile.ZipFile,'read',side_effect=AssertionError('ZIP expansion')):
            with self.assertRaisesRegex(files.ReferenceFilesError,'uncompressed'):files.preflight_reference(compressed)

    def test_27_final_window_element_changed_before_publication_rejects_numeric_join(self):
        def change(value):value[1,3,15,33,191]+=np.float32(1);return value
        with tempfile.TemporaryDirectory(prefix='e188-final-element-') as temp:
            token,_=self.token(temp,transform=change)
            with self.assertRaisesRegex(files.ReferenceFilesError,'32 windows'):files.load_fixture_reference(token)

    def test_28_seed_swap_same_shape_rejects_numeric_join(self):
        with tempfile.TemporaryDirectory(prefix='e188-seed-order-') as temp:
            token,_=self.token(temp,transform=lambda value:value[::-1].copy())
            with self.assertRaisesRegex(files.ReferenceFilesError,'32 windows'):files.load_fixture_reference(token)

    def test_29_clip_swap_same_shape_rejects_numeric_join(self):
        with tempfile.TemporaryDirectory(prefix='e188-clip-order-') as temp:
            token,_=self.token(temp,transform=lambda value:value[:,::-1].copy())
            with self.assertRaisesRegex(files.ReferenceFilesError,'32 windows'):files.load_fixture_reference(token)

    def test_30_window_roll_same_shape_rejects_numeric_join(self):
        with tempfile.TemporaryDirectory(prefix='e188-window-order-') as temp:
            token,_=self.token(temp,transform=lambda value:np.roll(value,1,axis=2))
            with self.assertRaisesRegex(files.ReferenceFilesError,'32 windows'):files.load_fixture_reference(token)

    def test_31_self_history_bitwise_mismatch_rejects_despite_valid_window_hash(self):
        with tempfile.TemporaryDirectory(prefix='e188-own-prefix-') as temp:
            token,_=self.token(temp,corrupt_history=True)
            with self.assertRaisesRegex(files.ReferenceFilesError,'own generated prefix'):files.load_fixture_reference(token)

    def test_32_chain_normalized_hash_mismatch_rejects(self):
        with tempfile.TemporaryDirectory(prefix='e188-chain-sha-') as temp:
            token,_=self.token(temp,chain_sha='0'*64)
            with self.assertRaisesRegex(files.ReferenceFilesError,'chain normalized SHA'):files.load_fixture_reference(token)

    def test_33_same_bytes_replaced_inode_rejects(self):
        with tempfile.TemporaryDirectory(prefix='e188-inode-') as temp:
            token,journal=self.token(temp);path=journal.directory/files.REFERENCE_NAME
            before=path.stat().st_ino;replacement=Path(temp)/'replacement.npz';replacement.write_bytes(path.read_bytes())
            os.replace(replacement,path);self.assertNotEqual(path.stat().st_ino,before)
            with self.assertRaises(files.ReferenceFilesError):files.load_fixture_reference(token)

    def test_34_original_mtime_drift_rejects(self):
        with tempfile.TemporaryDirectory(prefix='e188-mtime-') as temp:
            token,journal=self.token(temp);path=journal.directory/files.REFERENCE_NAME;info=path.stat()
            os.utime(path,ns=(info.st_atime_ns,info.st_mtime_ns+10000000))
            with self.assertRaisesRegex(files.ReferenceFilesError,'mtime/ctime'):files.load_fixture_reference(token)

    def test_35_original_source_window_tamper_rejects(self):
        with tempfile.TemporaryDirectory(prefix='e188-source-window-') as temp:
            token,journal=self.token(temp);path=journal.directory/'window_0033_output.npz'
            with path.open('r+b') as stream:stream.seek(-1,2);stream.write(b'x')
            with self.assertRaises(files.ReferenceFilesError):files.load_fixture_reference(token)

    def test_36_tamper_after_decode_is_caught_by_final_custody_recheck(self):
        with tempfile.TemporaryDirectory(prefix='e188-after-load-') as temp:
            token,journal=self.token(temp);original=files._decode;changed=[False]
            def decode(value,name,np_module):
                result=original(value,name,np_module)
                if not changed[0]:
                    changed[0]=True
                    with (journal.directory/files.REFERENCE_NAME).open('ab') as stream:stream.write(b'x')
                return result
            with mock.patch.object(files,'_decode',side_effect=decode):
                with self.assertRaises(files.ReferenceFilesError):files.load_fixture_reference(token)
            self.assertTrue(changed[0])

    def test_37_nonfinite_reference_cannot_publish(self):
        with tempfile.TemporaryDirectory(prefix='e188-nonfinite-') as temp:
            scope,result,journal=self.fixture(temp);result['normalized_outputs']['step_50'][1,3,15,33,191]=np.nan
            with self.assertRaisesRegex(files.ReferenceFilesError,'Finite C float32'):files.publish_fixture_reference(scope,result,journal)
            self.assertNotIn(files.REFERENCE_NAME,journal.paths)

    def test_39_owner_deadline_renewal_rejects_before_original_file_read(self):
        with tempfile.TemporaryDirectory(prefix='e188-renewal-') as temp:
            token,journal=self.token(temp)
            value=list(journal.monitor.guard._descriptor)
            index=tuple(journal.monitor.guard.descriptor).index('owner_deadline_tick')
            value[index]+=1000000;journal.monitor.guard._descriptor=tuple(value)
            with mock.patch.object(files,'_read_original',side_effect=AssertionError('Renewed owner file IO')):
                with self.assertRaisesRegex(files.ReferenceFilesError,'cannot be renewed'):files.load_fixture_reference(token)

    def test_38_once_full_reference_file_reload_timing_and_bad_last_window_gate(self):
        global E188_ROUNDTRIP_EVIDENCE
        with contextlib.ExitStack() as stack:
            if E188_PRIVATE_FIXTURE_ARCHIVE is None:
                base=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='e188-complete-roundtrip-')))
            else:
                base=Path(E188_PRIVATE_FIXTURE_ARCHIVE).absolute()
                self.assertEqual(base,files.ARCHIVED_PRIVATE_DIRECTORY.parent)
                base.mkdir()  # Original one-shot driver provides an absent archive.
            scope=files.create_fixture_scope(base/'reference');clock,counted=monitor()
            journal=support.Journal(files.fixture_directory(scope),counted,mode='reference')
            backend=runtime.FixtureBackend(counted,clock=clock)
            result=job.run_fixture_job('reference',backend,counted,journal,clock=clock)
            self.assertIsNone(result['primary_failure']);self.assertEqual(counted.field_calls,6600)
            token=files.publish_fixture_reference(scope,result,journal)
            loaded=files.load_fixture_reference(token);receipt=files.fixture_reference_receipt(token)
            self.assertEqual(set(loaded),{'seed144123','seed244123'})
            for index,seed in enumerate(runtime.SEEDS):
                self.assertEqual(loaded['seed%d'%seed].tobytes(),result['normalized_outputs']['step_50'][index].tobytes())
            timing_clock,timing_counted=monitor('c');timing_journal=support.Journal(base/'timing',timing_counted,mode='timing')
            timing_backend=runtime.FixtureBackend(timing_counted,clock=timing_clock)
            timing=job.run_fixture_job('timing',timing_backend,timing_counted,timing_journal,clock=timing_clock,
                reference=loaded,seed=144123,repetition=0,measured_order=[25,50])
            self.assertIsNone(timing['primary_failure']);self.assertEqual(timing_counted.field_calls,8500)
            self.assertEqual((timing_journal.window_count,timing_journal.chain_count),(51,3))
            gate=json.loads((timing_journal.directory/'untimed50_identity_gate.json').read_text(encoding='utf8'))
            self.assertEqual(gate['field_calls'],3400);self.assertFalse(gate['step25_calls_started'])
            failed={key:value.copy() for key,value in loaded.items()};failed['seed144123'][3,15,33,191]+=np.float32(1)
            bad_clock,bad_counted=monitor('d');bad_journal=support.Journal(base/'rejected_replay',bad_counted,mode='timing')
            bad_backend=runtime.FixtureBackend(bad_counted,clock=bad_clock)
            rejection=job.run_fixture_job('timing',bad_backend,bad_counted,bad_journal,clock=bad_clock,
                reference=failed,seed=144123,repetition=0,measured_order=[25,50])
            self.assertEqual(bad_counted.field_calls,3400);self.assertNotIn(25,bad_backend.samples)
            self.assertIn('Full50 reference gate failed',rejection['primary_failure']['message'])
            self.assertEqual((bad_journal.window_count,bad_journal.chain_count),(17,1))
            bound=copy.deepcopy(receipt['reference_binding']);physical=journal.directory/bound['path']
            bound['path']=physical.relative_to(ROOT).as_posix() if physical.is_relative_to(ROOT) else str(physical)
            E188_ROUNDTRIP_EVIDENCE=dict(schema='e188_private_reference_roundtrip_v1',status='PASS_PRIVATE_REFERENCE_FILE_ROUNDTRIP',
                fixture_only=True,array_source='PRIVATE_SYNTHETIC_ONLY',
                reference=dict(field_calls=6600,windows=33,chains=2),
                timing=dict(field_calls=8500,windows=51,chains=3,measured_order=[25,50],identity_gate_field_calls=3400),
                rejected_replay=dict(field_calls=3400,windows=17,chains=1,step25_started=False,primary_failure=rejection['primary_failure'],secondary_failures=rejection['secondary_failures']),
                normalized_file=bound,reference_windows_joined=32,reference_chains_joined=2,own_history_prefix_joins=30,
                original_reference_files_identity_verified=True,original_reference_directory=receipt['directory_identity'],
                original_reference_files=receipt['files'],reference_fixture_receipt=receipt,
                actual_model_calls=0,actual_gpu_launches=0,native_job_qpc_calls=0,optimizer_updates=0,
                actual_authority=False,real_reference_admitted=False,scientific_completion=False,training_authorized=False)


if __name__=='__main__':
    unittest.main(verbosity=2)
