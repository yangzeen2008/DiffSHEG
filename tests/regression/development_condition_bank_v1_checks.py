"""Actual-shape synthetic NumPy controls; no actual cache or predictions read."""
import builtins
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import development_condition_bank_v1 as core


def fixture():
    clips=[]
    for ci,name in enumerate(("wayne","scott","solomon","lawrence")):
        start=ci*1000
        clips.append({"clip":f"{ci+1}_{name}_0_19_19","speaker":ci,"start":start,"count":98,
            "target_frames":1005,"full_seconds_frames":1005,"end_index_exclusive":start+98,
            "window_indices":list(range(start+10,start+26)),"source_start_frame15":100,"common_frames":180})
    joined=np.empty((4,184,192),dtype=np.float32)
    values=np.arange(184,dtype=np.float32)[:,None]/1000+np.arange(192,dtype=np.float32)[None,:]/10000
    for ci in range(4):joined[ci]=values+np.float32(ci/10)
    joined[:,10,0]=0. # signed-zero negative control in an overlapping frame
    targets=np.stack([joined[:,10*wi:10*wi+34] for wi in range(16)],axis=1)
    # Synthetic waveform covers the physical support with unique exact f32
    # integer values. No duplicated neighbouring samples can hide a shift.
    starts=[(100+10*wi)*16000//15 for wi in range(16)]
    audio=np.empty((4,16,36266),dtype=np.float32)
    for ci in range(4):
        wave=np.arange(starts[0],starts[-1]+36266,dtype=np.float32)+ci*1000000
        for wi,sample in enumerate(starts):audio[ci,wi]=wave[sample-starts[0]:sample-starts[0]+36266]
    mel=np.empty((4,16,34,128),dtype=np.float32);hubert=np.empty((4,16,34,1024),dtype=np.float32)
    for ci in range(4):
        for wi in range(16):
            mel[ci,wi]=ci*100+wi+1;hubert[ci,wi]=ci*1000+2*wi+1
    aa_mean=np.linspace(-.1,.1,141,dtype=np.float32);aa_std=np.full(141,.025,dtype=np.float32)
    face_mean=np.linspace(.05,.1,51,dtype=np.float32);face_std=np.full(51,.4,dtype=np.float32)
    bank={"audio":audio,"mel":mel,"hubert":hubert,"speaker":np.repeat(np.arange(4,dtype=np.int32)[:,None,None],16,axis=1),
        "target":targets,"target_joined":joined,"aa_mean":aa_mean,"aa_std":aa_std,"face_mean":face_mean,"face_std":face_std,
        "raw_gt_axis_angle":joined[...,:141].astype(np.float64)*aa_std.astype(np.float64)+aa_mean.astype(np.float64),
        "raw_gt_face":joined[...,141:].astype(np.float64)*face_std.astype(np.float64)+face_mean.astype(np.float64),
        "official_aa_mean":np.linspace(-.1,.1,141,dtype=np.float64),"official_aa_std":np.full(141,.025,dtype=np.float64),
        "official_face_mean":np.linspace(.05,.1,51,dtype=np.float64),"official_face_std":np.full(51,.4,dtype=np.float64)}
    return bank,clips


class ConditionBankChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank,cls.clips=fixture();cls.audit=core.validate_bank(cls.bank,cls.clips)

    def rejected(self,mutate,*,metadata=False):
        if metadata:
            clips=copy.deepcopy(self.clips);mutate(clips);bank=self.bank
        else:
            bank={k:v.copy() for k,v in self.bank.items()};mutate(bank);clips=self.clips
        with self.assertRaises(core.BankError):core.validate_bank(bank,clips)

    def test_actual_shapes_positive_numeric_audit_and_metadata_bounds(self):
        audit=self.audit
        self.assertEqual(audit["status"],"PASS_NUMPY_CONDITION_BANK_METADATA_AND_VALUES")
        self.assertEqual(len(audit["arrays"]),16)
        self.assertEqual(audit["arrays"]["hubert"]["shape"],[4,16,34,1024])
        self.assertEqual(audit["physical_gt"]["rotation_comparisons"],4*184*47)
        self.assertLess(audit["physical_gt"]["maximum_rotation_error_deg"],1e-10)
        self.assertEqual(audit["physical_gt"]["maximum_face_abs_error"],0.)
        self.assertEqual(audit["target_overlap"]["coefficient_comparisons"],4*15*24*192)
        self.assertTrue(all(c["source_bounds_checked_in_this_core"] for c in audit["clips"]))

    def test_joined_two_ownership_expressions_equal_bitwise(self):
        target=self.bank["target"]
        alternate=np.concatenate([target[:,0,:30]]+[target[:,wi,20:30] for wi in range(1,16)]+[target[:,-1,30:34]],axis=1)
        self.assertEqual(alternate.shape,(4,184,192))
        self.assertEqual(alternate.tobytes(),self.bank["target_joined"].tobytes())
        self.assertEqual(self.audit["clips"][0]["visible_source_frame_intervals15"],[[100,284]])
        self.assertEqual(self.audit["clips"][0]["committed_source_frame_intervals15"],[[100,280]])

    def test_floor_audio_offsets_are_mixed_and_not_fixed10667(self):
        audio=self.audit["audio_overlap"]
        self.assertEqual(audio["start_samples"][:4],[106666,117333,128000,138666])
        self.assertEqual(audio["adjacent_offsets_samples"][:4],[10667,10667,10666,10667])
        self.assertEqual(set(audio["adjacent_offsets_samples"]),{10666,10667})
        self.assertEqual(audio["sample_comparisons"],4*sum(36266-d for d in audio["adjacent_offsets_samples"]))
        self.rejected(lambda b:b["audio"].__setitem__((0,3,slice(None)),b["audio"][0,3]+1))

    def test_independent_mel_hubert_crop_values_need_not_overlap(self):
        self.assertFalse(np.array_equal(self.bank["mel"][:,1:,:24],self.bank["mel"][:,:-1,10:34]))
        self.assertFalse(np.array_equal(self.bank["hubert"][:,1:,:24],self.bank["hubert"][:,:-1,10:34]))
        self.assertEqual(self.audit["independent_crop_features"],{"mel_overlap_equality_required":False,"hubert_overlap_equality_required":False})

    def test_exact_missing_extra_key_and_dtype_shape_fail_closed(self):
        self.rejected(lambda b:b.pop("official_face_std"))
        self.rejected(lambda b:b.update(unbound_extra=np.zeros(1)))
        self.rejected(lambda b:b.update(audio=b["audio"].astype(np.float64)))
        self.rejected(lambda b:b.update(hubert=b["hubert"][:,:,:,:1023]))

    def test_nonfinite_rawgt_and_conditions_rejected(self):
        self.rejected(lambda b:b["raw_gt_face"].__setitem__((0,0,0),np.nan))
        self.rejected(lambda b:b["hubert"].__setitem__((3,15,33,1023),np.inf))

    def test_speaker_allwindows_and_wrong_metadata_order_rejected(self):
        self.rejected(lambda b:b["speaker"].__setitem__((2,15,0),1))
        self.rejected(lambda c:c.reverse(),metadata=True)
        self.rejected(lambda c:c[0].update(speaker=True),metadata=True)

    def test_metadata_bounds_start_count_targetframes_mandatory(self):
        for key in ("start","count","target_frames"):
            with self.subTest(key=key):self.rejected(lambda c:c[0].pop(key),metadata=True)
        self.rejected(lambda c:c[0].update(count=26),metadata=True)
        self.rejected(lambda c:c[0].update(target_frames=280),metadata=True)
        self.rejected(lambda c:c[0].update(start=1),metadata=True)

    def test_metadata_fixed_stage_and_strict16_source_indices(self):
        self.rejected(lambda c:c[0].update(source_start_frame15=110),metadata=True)
        self.rejected(lambda c:c[0].update(common_frames=184),metadata=True)
        self.rejected(lambda c:c[0]["window_indices"].__setitem__(4,True),metadata=True)
        self.rejected(lambda c:c[0]["window_indices"].__setitem__(4,14.),metadata=True)
        self.rejected(lambda c:c[0]["window_indices"].__setitem__(4,15),metadata=True)

    def test_metadata_different_sources_cannot_share_original_cache_rows(self):
        def wrong(clips):
            clips[2].update(start=0,end_index_exclusive=98,window_indices=list(range(10,26)))
        self.rejected(wrong,metadata=True)

    def test_target_shift_overlap_and_last_unsubmitted_tail_checked(self):
        self.rejected(lambda b:b["target"].__setitem__((0,1,slice(None),slice(None)),np.roll(b["target"][0,1],1,axis=0)))
        self.rejected(lambda b:b["target_joined"].__setitem__((3,183,191),b["target_joined"][3,183,191]+.1))

    def test_signed_zero_overlap_requires_bits_not_numeric_equality(self):
        self.assertEqual(self.bank["target"][0,1,0,0],0.)
        self.rejected(lambda b:b["target"].__setitem__((0,1,0,0),np.float32(-0.)))

    def test_effective_and_official_statistics_validation(self):
        self.rejected(lambda b:b["aa_std"].__setitem__(0,np.float32(.0099)))
        self.rejected(lambda b:b["face_std"].__setitem__(0,0.))
        self.rejected(lambda b:b["official_aa_std"].__setitem__(0,0.))
        self.rejected(lambda b:b["official_face_std"].__setitem__(0,-.1))

    def test_rotational_gt_wrong_axis_and_face_wrong_units_rejected(self):
        self.rejected(lambda b:b["raw_gt_axis_angle"].__setitem__((0,0,0),b["raw_gt_axis_angle"][0,0,0]+1e-4))
        self.rejected(lambda b:b["raw_gt_face"].__setitem__((3,183,50),b["raw_gt_face"][3,183,50]+2e-6))

    def test_pi_antipodal_and_two_pi_rotation_equivalence(self):
        bank={k:v.copy() for k,v in self.bank.items()}
        # A rotation near pi can use the opposite principal axis; comparing
        # raw vectors would report a spurious2pi disagreement.
        bank["aa_mean"][:3]=0;bank["aa_std"][:3]=1
        bank["target"][:,:,:,:3]=[np.float32(np.pi),0,0]
        bank["target_joined"][...,:3]=[np.float32(np.pi),0,0]
        bank["raw_gt_axis_angle"][...,:3]=[-np.pi,0,0]
        audit=core.validate_bank(bank,self.clips)
        self.assertLess(audit["physical_gt"]["maximum_rotation_error_deg"],1e-4)
        # Exact equivalent branch using a2pi shift of the same axis.
        bank["raw_gt_axis_angle"][...,:3]=[float(np.float32(np.pi))-2*np.pi,0,0]
        self.assertLess(core.validate_bank(bank,self.clips)["physical_gt"]["maximum_rotation_error_deg"],1e-10)

    def test_rotation_tolerance_resolves_sub_micro_degree_error(self):
        left=np.zeros((4,184,141),dtype=np.float64);right=left.copy();right[...,0]=1e-10
        errors=core.rotation_error_deg(left,right)
        self.assertAlmostEqual(float(np.max(errors)),np.rad2deg(1e-10),places=15)
        self.assertGreater(float(np.max(errors)),0.)
        self.assertEqual(float(np.max(core.rotation_error_deg(left,left))),0.)

    def test_pure_numpy_core_no_io_framework_and_no_mutation(self):
        before={k:v.tobytes() for k,v in self.bank.items()};metadata=copy.deepcopy(self.clips)
        with patch.object(builtins,"open",side_effect=AssertionError("I/O forbidden")):
            core.validate_bank(self.bank,self.clips)
        self.assertEqual(metadata,self.clips)
        for name in self.bank:self.assertEqual(before[name],self.bank[name].tobytes())
        self.assertNotIn("torch",sys.modules);self.assertNotIn("lmdb",sys.modules)


if __name__=="__main__":unittest.main(verbosity=2)
