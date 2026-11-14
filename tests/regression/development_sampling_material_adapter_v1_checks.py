"""E189 private actual-shape CPU bank controls; no real bank/model/GPU reads."""
from __future__ import annotations

import builtins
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

import numpy as np

ROOT = Path(__file__).absolute().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import development_sampling_full_material_v2 as material
from assets import development_sampling_material_adapter_v1 as adapter


def fixture():
    clips = []
    for ci, name in enumerate(adapter.FIXED_CLIPS):
        start = ci * 1000
        clips.append(dict(clip=name, speaker=ci, start=start, count=98,
            target_frames=1005, full_seconds_frames=1005, end_index_exclusive=start+98,
            window_indices=list(range(start+10,start+26)), source_start_frame15=100,
            common_frames=180, original_split='train', split='train'))
    joined = np.empty((4,184,192), dtype=np.float32)
    value = np.arange(184,dtype=np.float32)[:,None]/1000 + np.arange(192,dtype=np.float32)[None,:]/10000
    for ci in range(4):
        joined[ci] = value + np.float32(ci/10)
    joined[:,10,0] = 0.
    targets = np.stack([joined[:,10*wi:10*wi+34] for wi in range(16)], axis=1)
    starts = [(100+10*wi)*16000//15 for wi in range(16)]
    audio = np.empty((4,16,36266),dtype=np.float32)
    for ci in range(4):
        wave = np.arange(starts[0], starts[-1]+36266, dtype=np.float32) + ci*1000000
        for wi, sample in enumerate(starts):
            audio[ci,wi] = wave[sample-starts[0]:sample-starts[0]+36266]
    mel = np.empty((4,16,34,128),dtype=np.float32)
    hubert = np.empty((4,16,34,1024),dtype=np.float32)
    for ci in range(4):
        for wi in range(16):
            mel[ci,wi] = ci*100+wi+1
            hubert[ci,wi] = ci*1000+2*wi+1
    aa_mean = np.linspace(-.1,.1,141,dtype=np.float32)
    aa_std = np.full(141,.025,dtype=np.float32)
    face_mean = np.linspace(.05,.1,51,dtype=np.float32)
    face_std = np.full(51,.4,dtype=np.float32)
    bank = dict(audio=audio, mel=mel, hubert=hubert,
        speaker=np.repeat(np.arange(4,dtype=np.int32)[:,None,None],16,axis=1),
        target=targets, target_joined=joined, aa_mean=aa_mean, aa_std=aa_std,
        face_mean=face_mean, face_std=face_std,
        raw_gt_axis_angle=joined[...,:141].astype(np.float64)*aa_std.astype(np.float64)+aa_mean.astype(np.float64),
        raw_gt_face=joined[...,141:].astype(np.float64)*face_std.astype(np.float64)+face_mean.astype(np.float64),
        official_aa_mean=aa_mean.astype(np.float64), official_aa_std=aa_std.astype(np.float64),
        official_face_mean=face_mean.astype(np.float64), official_face_std=face_std.astype(np.float64))
    return bank, clips


def archive(bank, *, method=zipfile.ZIP_DEFLATED, mutate=None, comment=b''):
    output = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        with zipfile.ZipFile(output, 'w', compression=method) as target:
            for name, value in bank.items():
                raw = io.BytesIO(); np.save(raw, value, allow_pickle=True)
                payload = raw.getvalue()
                filename = name+'.npy'
                if mutate is not None:
                    filename, payload = mutate(name, filename, payload)
                target.writestr(filename, payload)
            target.comment = comment
    return output.getvalue()


def role(profile, name):
    return next(row for row in profile['materials'] if row['role'] == name)


class Guard:
    def __init__(self):
        self.calls = 0
    def __call__(self):
        self.calls += 1


class MaterialAdapterChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.clips = fixture()
        cls.validator_raw = (ROOT / adapter.VALIDATOR['path']).read_bytes()
        cls.assert_validator_hash = hashlib.sha256(cls.validator_raw).hexdigest()
        namespace = {'__name__':'_e189_private_fixture_validator'}
        exec(compile(cls.validator_raw, 'private-bound-validator', 'exec', dont_inherit=True), namespace)
        cls.audit = namespace['validate_bank'](cls.bank, cls.clips)
        cls.bank_raw = archive(cls.bank)

    def prepared(self, directory, *, bank_raw=None, card_change=None, clips=None, validator_raw=None):
        root = Path(directory)
        profile = material.trusted_profile(); profile['fixture_only'] = True
        payloads = {}
        for row in profile['materials']:
            payloads[row['path']] = b'' if row['role'] == 'source_utils_init' else b'private e189:' + row['role'].encode('ascii')
        payloads[role(profile,'bank')['path']] = self.bank_raw if bank_raw is None else bank_raw
        bank_row = role(profile,'bank')
        bank_row['bytes'] = len(payloads[bank_row['path']])
        bank_row['sha256'] = hashlib.sha256(payloads[bank_row['path']]).hexdigest()
        card = dict(schema='e175_development_condition_bank_v1',
            bank={k:bank_row[k] for k in ('path','bytes','sha256')},
            clips=copy.deepcopy(self.clips if clips is None else clips),
            array_audit=copy.deepcopy(self.audit), model_calls=0, cuda_calls=0)
        if card_change:
            card_change(card)
        payloads[role(profile,'card')['path']] = json.dumps(card,sort_keys=True,allow_nan=False).encode('utf8')
        for row in profile['materials']:
            raw = payloads[row['path']]; row['bytes'] = len(raw)
            row['sha256'] = hashlib.sha256(raw).hexdigest()
            path = root / row['path']; path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        source = root / adapter.VALIDATOR['path']; source.parent.mkdir(parents=True,exist_ok=True)
        source.write_bytes(self.validator_raw if validator_raw is None else validator_raw)
        guard = Guard()
        custody = material.capture_material_files(root, profile, fixture_only=True, check=guard)
        return root, custody, guard

    def rejected_bank(self, mutation):
        bank = {name:value.copy() for name,value in self.bank.items()}
        mutation(bank)
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root, custody, check = self.prepared(directory,bank_raw=archive(bank))
            with self.assertRaises(ValueError):
                adapter.load_verified_bank(custody,root=root,check=check)

    def test_01_default_description_and_unknown_cli_no_io(self):
        with mock.patch.object(Path,'open',side_effect=AssertionError('Default I/O forbidden')), \
             mock.patch.object(Path,'lstat',side_effect=AssertionError('Default metadata forbidden')), \
             mock.patch('sys.stdout',io.StringIO()), \
             mock.patch('builtins.__import__',side_effect=AssertionError('Default import forbidden')):
            self.assertFalse(adapter.describe()['arrays_decoded'])
            self.assertEqual(adapter.main([]),0)
            self.assertEqual(adapter.main(['--describe']),0)
            self.assertEqual(adapter.main(['--execute']),2)

    def test_02_registered_deflated_private_bank_complete_physical_audit(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory)
            original = custody.receipt()
            token = adapter.load_verified_bank(custody,root=root,check=check)
            receipt = token.receipt()
            self.assertIs(type(token),adapter.VerifiedBank)
            self.assertTrue(receipt['physical_bank_array_audit_verified'])
            self.assertTrue(receipt['fixture_only'])
            self.assertEqual(receipt['physical_array_audit'],self.audit)
            self.assertEqual(receipt['archive']['member_count'],16)
            self.assertTrue(all(row['compression_method']==8 for row in receipt['archive']['members']))
            self.assertEqual(custody.receipt()['raw_read_passes'],original['raw_read_passes'])
            self.assertGreater(check.calls,64)
            for field in ('actual_authority','gpu_capability_issued','checkpoint_deserialized','encoder_current_verified',
                          'model_imported','native_clock_observed','real_backend_admitted','real_reference_admitted',
                          'training_authorized','sealed_holdout_read','target_evidence_renewed','original_owner_extended'):
                self.assertIs(receipt[field],False,field)
            self.assertFalse(receipt['complete_checkpoint_rehash_in_adapter'])

    def test_03_stored_original_numeric_members_supported(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory,bank_raw=archive(self.bank,method=zipfile.ZIP_STORED))
            token = adapter.load_verified_bank(custody,root=root,check=check)
            self.assertTrue(all(r['compression_method']==0 for r in token.receipt()['archive']['members']))

    def test_04_arrays_have_immutable_bytes_backing_and_independent_metadata_views(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory)
            token = adapter.load_verified_bank(custody,root=root,check=check)
            arrays = adapter.verified_arrays(token)
            self.assertEqual(set(arrays),set(adapter.BANK_SPEC))
            for name,value in arrays.items():
                self.assertFalse(value.flags.writeable)
                self.assertEqual(value.tobytes(),self.bank[name].tobytes())
                with self.assertRaises(ValueError):
                    value.setflags(write=True)
            arrays['speaker'].shape = (64,)
            arrays.clear()
            self.assertEqual(adapter.verified_arrays(token)['speaker'].shape,(4,16,1))

    def test_05_forged_material_token_refused_before_io_numpy_or_guard(self):
        for value in (True,{},lambda:True,object.__new__(material.MaterialCustody)):
            with self.subTest(kind=type(value).__name__), \
                 mock.patch.object(Path,'open',side_effect=AssertionError('Forbidden read')), \
                 mock.patch.object(Path,'lstat',side_effect=AssertionError('Forbidden metadata')), \
                 self.assertRaises(ValueError):
                adapter.load_verified_bank(value,root=ROOT,check=lambda: (_ for _ in ()).throw(AssertionError('Guard must not execute')))

    def test_06_forged_verified_tokens_refused_before_numpy(self):
        with self.assertRaises(adapter.AdapterError):
            adapter.VerifiedBank()
        for value in (True,{},lambda:True,object.__new__(adapter.VerifiedBank)):
            with self.assertRaises(adapter.AdapterError):
                adapter.verified_arrays(value)

    def test_07_wrong_original_root_refused_before_file_read(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory)
            with mock.patch.object(Path,'open',side_effect=AssertionError('Forbidden read')), self.assertRaises(adapter.AdapterError):
                adapter.load_verified_bank(custody,root=root/'other',check=check)

    def test_08_explicit_check_required_before_file_read(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,_ = self.prepared(directory)
            with mock.patch.object(Path,'open',side_effect=AssertionError('Forbidden read')), self.assertRaises(adapter.AdapterError):
                adapter.load_verified_bank(custody,root=root,check=True)

    def test_09_same_bytes_replaced_original_bank_inode_refused(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory)
            target = root / role(custody.receipt()['profile'],'bank')['path']
            old = target.with_name('private-original.npz'); target.rename(old)
            target.write_bytes(self.bank_raw)
            with self.assertRaises(ValueError):
                adapter.load_verified_bank(custody,root=root,check=check)

    def test_10_same_bytes_replaced_original_card_inode_refused(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory)
            target = root / role(custody.receipt()['profile'],'card')['path']; raw=target.read_bytes()
            target.rename(target.with_name('private-original-card.json')); target.write_bytes(raw)
            with self.assertRaises(ValueError):
                adapter.load_verified_bank(custody,root=root,check=check)

    def test_11_byte_bound_validator_change_refused_before_numpy_decode(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory,validator_raw=self.validator_raw[:-1]+b'x')
            with mock.patch.object(np,'load',side_effect=AssertionError('Decoder forbidden')), self.assertRaises(ValueError):
                adapter.load_verified_bank(custody,root=root,check=check)

    def test_12_original_card_bank_join_cannot_be_forged(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory,card_change=lambda c:c['bank'].update(sha256='1'*64))
            with self.assertRaises(adapter.AdapterError):
                adapter.load_verified_bank(custody,root=root,check=check)

    def test_13_complete_card_audit_equality_required(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory,card_change=lambda c:c['array_audit']['audio_overlap'].update(bitwise_equal=False))
            with self.assertRaises(adapter.AdapterError):
                adapter.load_verified_bank(custody,root=root,check=check)

    def test_14_extra_and_duplicate_archive_member_rejected_before_decode(self):
        raw=archive(self.bank,mutate=lambda n,f,p: ('audio.npy',p) if n=='mel' else (f,p))
        extra=io.BytesIO(self.bank_raw)
        with zipfile.ZipFile(extra,'a') as output:
            output.writestr('unbound.npy',b'private')
        for payload in (raw,extra.getvalue()):
            with self.subTest(size=len(payload)), self.assertRaises(adapter.AdapterError):
                adapter._preflight(payload,lambda:None)

    def test_15_missing_member_rejected_before_decode(self):
        bank=dict(self.bank);bank.pop('speaker')
        with self.assertRaises(adapter.AdapterError):adapter._preflight(archive(bank),lambda:None)

    def test_16_object_pickle_dtype_refused_before_np_load(self):
        bank=dict(self.bank);bank['speaker']=np.full((4,16,1),'private',dtype=object)
        with self.assertRaises(adapter.AdapterError):adapter._preflight(archive(bank),lambda:None)

    def test_17_float64_conditions_rejected_before_decode(self):
        bank=dict(self.bank);bank['mel']=bank['mel'].astype(np.float64)
        with self.assertRaises(adapter.AdapterError):adapter._preflight(archive(bank),lambda:None)

    def test_18_fortran_arrays_rejected_before_decode(self):
        bank=dict(self.bank);bank['mel']=np.asfortranarray(bank['mel'])
        with self.assertRaises(adapter.AdapterError):adapter._preflight(archive(bank),lambda:None)

    def test_19_wrong_shape_rejected_before_decode(self):
        bank=dict(self.bank);bank['speaker']=bank['speaker'].reshape(64)
        with self.assertRaises(adapter.AdapterError):adapter._preflight(archive(bank),lambda:None)

    def test_20_archive_comments_and_unknown_compression_rejected(self):
        for raw in (archive(self.bank,comment=b'unbound'),archive(self.bank,method=zipfile.ZIP_BZIP2)):
            with self.assertRaises(adapter.AdapterError):adapter._preflight(raw,lambda:None)

    def test_21_oversized_npy_header_rejected(self):
        def change(name,filename,raw):
            if name=='speaker':
                raw=b'\x93NUMPY\x02\x00'+struct.pack('<I',adapter.MAX_HEADER_BYTES+1)+b' '* (adapter.MAX_HEADER_BYTES+1)+raw[128:]
            return filename,raw
        with self.assertRaises(adapter.AdapterError):adapter._preflight(archive(self.bank,mutate=change),lambda:None)

    def test_22_trailing_array_bytes_or_truncation_rejected(self):
        for delta in (b'private',None):
            def change(name,filename,raw):
                return filename,(raw+b'private' if delta else raw[:-4]) if name=='speaker' else raw
            with self.assertRaises(adapter.AdapterError):adapter._preflight(archive(self.bank,mutate=change),lambda:None)

    def test_23_nonfinite_condition_rejected(self):
        self.rejected_bank(lambda b:b['hubert'].__setitem__((3,15,33,1023),np.inf))

    def test_24_all_window_speaker_identity_checked(self):
        self.rejected_bank(lambda b:b['speaker'].__setitem__((2,15,0),1))

    def test_25_wrong_source_clip_order_checked(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory,clips=list(reversed(self.clips)))
            with self.assertRaises(ValueError):adapter.load_verified_bank(custody,root=root,check=check)

    def test_26_target_overlap_requires_bitwise_signed_zero_identity(self):
        self.rejected_bank(lambda b:b['target'].__setitem__((0,1,0,0),np.float32(-0.)))

    def test_27_target_joined_last_unsubmitted_tail_checked(self):
        self.rejected_bank(lambda b:b['target_joined'].__setitem__((3,183,191),np.float32(1)))

    def test_28_physical_audio_floor_overlap_checked(self):
        self.rejected_bank(lambda b:b['audio'].__setitem__((0,3,slice(None)),b['audio'][0,3]+1))

    def test_29_physical_rotation_gt_checked(self):
        self.rejected_bank(lambda b:b['raw_gt_axis_angle'].__setitem__((0,0,0),b['raw_gt_axis_angle'][0,0,0]+1e-4))

    def test_30_physical_face_gt_checked(self):
        self.rejected_bank(lambda b:b['raw_gt_face'].__setitem__((3,183,50),b['raw_gt_face'][3,183,50]+2e-6))

    def test_31_read_phase_guard_failure_is_preserved_without_retry(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,_ = self.prepared(directory)
            failure=RuntimeError('private-original-stop');calls=[]
            def stop():
                calls.append(1)
                if len(calls)==12:raise failure
            with self.assertRaises(RuntimeError) as found:
                adapter.load_verified_bank(custody,root=root,check=stop)
            self.assertIs(found.exception,failure);self.assertEqual(len(calls),12)

    def test_32_decode_time_original_bank_replacement_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory)
            target=root/role(custody.receipt()['profile'],'bank')['path'];original_load=np.load
            def replace(*args,**kwargs):
                target.rename(target.with_name('private-before-decode.npz'));target.write_bytes(self.bank_raw)
                return original_load(*args,**kwargs)
            with mock.patch.object(np,'load',side_effect=replace),self.assertRaises(ValueError):
                adapter.load_verified_bank(custody,root=root,check=check)

    def test_33_cpu_verified_token_never_issues_real_authority(self):
        for value in (True,{},lambda:True,object.__new__(adapter.VerifiedBank)):
            with self.assertRaises(adapter.AdapterError):adapter.require_real_capability(value)

    def test_34_receipt_copy_cannot_mutate_original_audit(self):
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check = self.prepared(directory)
            token=adapter.load_verified_bank(custody,root=root,check=check)
            receipt=token.receipt();receipt['physical_array_audit'].clear();receipt['actual_authority']=True
            self.assertEqual(token.receipt()['physical_array_audit'],self.audit)
            self.assertFalse(token.receipt()['actual_authority'])

    def test_35_preflight_preserves_original_guard_exception_identity(self):
        for failure in (RuntimeError('private-original-stop'),OSError('private-original-resource-read')):
            calls=[]
            def stop():
                calls.append(1)
                if len(calls)==9:raise failure
            with self.assertRaises(type(failure)) as found:
                adapter._preflight(self.bank_raw,stop)
            self.assertIs(found.exception,failure)
            self.assertEqual(len(calls),9)

    def test_36_malformed_zip_central_directory_rejected(self):
        with self.assertRaises(adapter.AdapterError):
            adapter._preflight(b'private invalid archive',lambda:None)

    def test_37_live_foreign_material_registry_cannot_substitute(self):
        namespace={'__name__':'_e189_private_foreign_material', '__file__':str(ROOT/'assets/development_sampling_full_material_v2.py')}
        source=(ROOT/'assets/development_sampling_full_material_v2.py').read_bytes()
        exec(compile(source,namespace['__file__'],'exec',dont_inherit=True),namespace)
        with tempfile.TemporaryDirectory(prefix='e189-adapter-private-') as directory:
            root,custody,check=self.prepared(directory)
            foreign=namespace['capture_material_files'](root,custody.receipt()['profile'],fixture_only=True,check=check)
            self.assertTrue(foreign.receipt()['raw_checkpoint_bytes_verified'])
            with mock.patch.object(Path,'open',side_effect=AssertionError('Cross-registry read forbidden')),self.assertRaises(adapter.AdapterError):
                adapter.load_verified_bank(foreign,root=root,check=check)


if __name__=='__main__':
    unittest.main(verbosity=2)
