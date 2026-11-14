"""Synthetic conditioning and full-backend refusal controls, no real model."""
from pathlib import Path
import copy
import sys
import unittest
from unittest import mock
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from assets import development_sampling_full_backend_v1 as full

def bank():
    mel=np.zeros((4,16,34,128),np.float32);hubert=np.zeros((4,16,34,1024),np.float32)
    for wi in range(16):mel[:,wi]=wi+1;hubert[:,wi]=100+wi
    return dict(mel=mel,hubert=hubert,speaker=np.broadcast_to(np.arange(4,dtype=np.int32)[:,None,None],(4,16,1)).copy())

class BackendChecks(unittest.TestCase):
    def test_cold_window_uses_own_audio_without_gt_mask(self):
        value=full.prepare_arrays(bank(),0,None,fixture_only=True)
        self.assertFalse(value['mask'].any());self.assertFalse(value['context'].any())
        self.assertTrue((value['mel']==1).all());self.assertTrue((value['hubert']==100).all());self.assertFalse(value['gt_used'])
    def test_all15_later_windows_select_correct_features_and_exact_full192_history(self):
        b=bank();prefix=np.arange(4*20*192,dtype=np.float32).reshape(4,20,192)
        for wi in range(1,16):
            with self.subTest(wi=wi):
                value=full.prepare_arrays(b,wi,prefix,fixture_only=True)
                self.assertEqual(value['context'][:,:20].tobytes(),prefix.tobytes())
                self.assertTrue(value['mask'][:,:20].all());self.assertFalse(value['mask'][:,20:].any())
                self.assertFalse(value['context'][:,20:].any());self.assertTrue((value['mel']==wi+1).all());self.assertTrue((value['hubert']==wi+100).all())
    def test_caller_prefix_and_condition_bank_not_mutated(self):
        b=bank();prefix=np.ones((4,20,192),np.float32);value=full.prepare_arrays(b,3,prefix,fixture_only=True)
        value['context'][:,:20]=7;value['mel'][:]=99;value['speaker'][:]=7
        self.assertTrue((prefix==1).all());self.assertTrue((b['mel'][:,3]==4).all())
        self.assertEqual(b['speaker'][:,3].reshape(-1).tolist(),[0,1,2,3])
    def test_gt_arrays_are_not_conditions(self):
        b=bank();b['gt']=object();a=full.prepare_arrays(b,0,None,fixture_only=True);b['gt']=None;c=full.prepare_arrays(b,0,None,fixture_only=True)
        self.assertEqual(a['context'].tobytes(),c['context'].tobytes())
    def test_window_bool_negative_and_out_of_range_rejected_before_array_import(self):
        for wi in (True,-1,16,1.0):
            with self.subTest(wi=wi),self.assertRaises(full.BackendError):full.prepare_arrays({},wi,None,fixture_only=True)
    def test_cold_prefix_or_later_without_history_rejected(self):
        for wi,prefix in ((0,np.zeros((4,20,192),np.float32)),(1,None)):
            with self.subTest(wi=wi),self.assertRaises(full.BackendError):full.prepare_arrays(bank(),wi,prefix,fixture_only=True)
    def test_bad_prefix_dtype_shape_or_nonfinite_rejected(self):
        for prefix in (np.zeros((4,20,192),np.float64),np.zeros((4,19,192),np.float32),np.full((4,20,192),np.nan,np.float32)):
            with self.assertRaises(full.BackendError):full.prepare_arrays(bank(),1,prefix,fixture_only=True)
    def test_wrong_feature_dtype_shape_or_speaker_rejected(self):
        for key,bad in [('mel',np.zeros((4,15,34,128),np.float32)),('hubert',np.zeros((4,16,34,1024),np.float64)),('speaker',np.zeros((4,16,1),np.int32))]:
            value=bank();value[key]=bad
            with self.subTest(key=key),self.assertRaises(full.BackendError):full.prepare_arrays(value,0,None,fixture_only=True)
    def test_paired_seed_rule_all_windows_both_seeds(self):
        for base in full.SEEDS:
            for wi in range(16):full.validate_seed(base+wi,wi)
        for seed,wi in ((144123,1),(244140,15),(True,0),(144123,16)):
            with self.subTest(seed=seed),self.assertRaises(full.BackendError):full.validate_seed(seed,wi)
    def test_actual_factory_rejects_before_inference_loading(self):
        from assets import development_sampling_job_admission_v1 as admission
        for capability in (None,True,{},lambda:True):
            with self.subTest(capability=type(capability).__name__),mock.patch.object(full.importlib,'import_module',side_effect=AssertionError('Forbidden inference import')) as imports,mock.patch.object(Path,'read_bytes',side_effect=AssertionError('Forbidden material read')) as reads:
                with self.assertRaisesRegex(admission.AdmissionError,'Concrete native full-job admission is not connected'):
                    full.build_real_backend(capability,None,None,root=ROOT)
                imports.assert_not_called();reads.assert_not_called()
        self.assertNotIn('torch',sys.modules);self.assertNotIn('models',sys.modules)
    def test_solver_steps_and_postprocessing_guards(self):
        from contextlib import nullcontext
        seen=[]
        diffusion=SimpleNamespace(solver='rk4',sample_steps=50,transition_blend=0,rotation_speed_limit_deg=0,rotation_smoothing_strength=0)
        diffusion.sample_with_inpaint=lambda *a,**k:seen.append(diffusion.sample_steps) or 'synthetic'
        obj=object.__new__(full._FullTorchBackend);obj.core=SimpleNamespace(diffusion=diffusion,model=object(),device='fixture',assert_readonly=lambda:None)
        obj.torch=SimpleNamespace(no_grad=nullcontext)
        for steps in (50,25,50):self.assertEqual(obj.sample(steps,dict(kwargs={},condition={})), 'synthetic')
        self.assertEqual(seen,[50,25,50])
        for steps in (True,1,100):
            with self.assertRaises(full.BackendError):obj.sample(steps,dict(kwargs={},condition={}))
        diffusion.rotation_speed_limit_deg=1
        with self.assertRaises(full.BackendError):obj.sample(25,dict(kwargs={},condition={}))
        self.assertEqual(seen,[50,25,50])

if __name__=='__main__':unittest.main(verbosity=2)
