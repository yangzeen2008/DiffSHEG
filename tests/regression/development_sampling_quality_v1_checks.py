"""Meaningful synthetic E176 checks; no datasets, prediction files or model calls."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets import development_sampling_quality_v1 as q


def metadata():
    return [{**row,'window_indices':list(range(row['start']+10,row['start']+26)),
             'source_start_frame15':100,'common_frames':180,'target_frames':2000} for row in q.FIXED_CLIPS]


def pack(sequence):
    return np.stack([sequence[:,:,wi*10:wi*10+34] for wi in range(16)],axis=2).astype(np.float32)


def bank_zero():
    return {'aa_mean':np.zeros(141,np.float32),'aa_std':np.ones(141,np.float32),
            'face_mean':np.zeros(51,np.float32),'face_std':np.ones(51,np.float32),
            'raw_gt_axis_angle':np.zeros((4,184,141),np.float64),'raw_gt_face':np.zeros((4,184,51),np.float64)}


def profile_fixture():
    t=np.arange(184,dtype=float);bank=bank_zero();sequence=np.zeros((2,4,184,192),np.float64)
    for ci in range(4):
        for joint in range(47):
            bank['raw_gt_axis_angle'][ci,:,joint*3]=.08*(ci+1)*np.sin(.08*t+.01*joint)
        bank['raw_gt_face'][ci]=.3+.08*np.sin(.11*t[:,None]+.03*np.arange(51)[None,:])
        base=np.concatenate((bank['raw_gt_axis_angle'][ci],bank['raw_gt_face'][ci]),axis=-1)
        for si in range(2):
            sequence[si,ci]=base
            sequence[si,ci,:,:141:3]+=(1 if si==0 else -1)*.005
            sequence[si,ci,:,141:]+=(1 if si==0 else -1)*.01
    a=pack(sequence)
    return {'step_50':a,'step_25':a.copy()},bank,metadata()


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays,cls.bank,cls.clips=profile_fixture()
        cls.reference=q.evaluate_quality(cls.arrays,cls.bank,cls.clips)

    def reject(self,call):
        with self.assertRaises(q.QualityError):call()

    def test_equal_condition_is_engineering_pass_not_admission(self):
        result=q.strict0_screen(self.reference)
        self.assertEqual(result['status'],'PASS_FINITE_SOURCE_ENGINEERING_SCREEN')
        self.assertEqual(result['supported_check_count'],2960);self.assertEqual(result['not_applicable_check_count'],160)
        self.assertEqual(result['formal_margin'],'NOT_SET')
        self.assertFalse(result['scientific_admission']);self.assertFalse(result['statistical_noninferiority'])
        self.assertFalse(self.reference['strict0_screen_evaluated'])
        self.assertEqual(self.reference['decision_protocol'],q.POLICY)

    def test_complete_counts_real_denominators(self):
        quality=self.reference['quality']
        self.assertEqual([len(quality[k]) for k in ('condition_panels','paired_changes','gt_identity_controls',
                                                 'two_seed_responses','paired_two_seed_responses')],[90,45,12,24,12])
        pooled=next(r for r in quality['condition_panels'] if r['steps']==50 and r['stage']=='full' and r['scope']=='pooled')
        self.assertEqual(pooled['unique_gt_frames'],720);self.assertEqual(pooled['statistics']['frame_slots'],1440)
        self.assertEqual(pooled['statistics']['pose']['arm']['angle_sample_count'],11520)
        self.assertEqual(pooled['dynamics']['pose']['arm']['speed']['sample_count'],8*179*8*3)
        self.assertEqual(pooled['dynamics']['pose']['arm']['amplitude']['sample_count'],8*180*8)
        self.assertEqual(pooled['dynamics']['face']['jawOpen']['amplitude']['sample_count'],8*180)

    def test_input_identity_dtype_nonfinite_and_history_guards(self):
        a={**self.arrays,'step_25':self.arrays['step_25'].astype(np.float64)}
        self.reject(lambda:q.evaluate_quality(a,self.bank,self.clips))
        a={**self.arrays,'step_25':self.arrays['step_25'].copy()};a['step_25'][0,0,1,0,0]+=1
        self.reject(lambda:q.evaluate_quality(a,self.bank,self.clips))
        a={**self.arrays,'step_25':self.arrays['step_25'].copy()};a['step_25'][0,0,0,0,0]=np.nan
        self.reject(lambda:q.evaluate_quality(a,self.bank,self.clips))
        clips=copy.deepcopy(self.clips);clips[0]['speaker']=False
        self.reject(lambda:q.evaluate_quality(self.arrays,self.bank,clips))
        clips=copy.deepcopy(self.clips);clips[0]['window_indices'][-1]+=1
        self.reject(lambda:q.evaluate_quality(self.arrays,self.bank,clips))

    def test_signed_zero_own_history_is_not_bitwise_equal(self):
        a=np.zeros(q.ARRAY_SHAPE,np.float32);a[0,0,1,0,0]=-0.
        self.reject(lambda:q.evaluate_quality({'step_50':a,'step_25':a.copy()},bank_zero(),metadata()))

    def test_so3_principal_wrap_pi_and_noncommuting_oracle(self):
        from scipy.spatial.transform import Rotation
        a=np.array([[0,0,0],[math.pi,0,0],[.4,-.7,.2],[0,0,0]],float)
        b=np.array([[2*math.pi,0,0],[-math.pi,0,0],[-.2,.3,1.1],[0,0,0]],float)
        expected=(Rotation.from_rotvec(a).inv()*Rotation.from_rotvec(b)).as_rotvec()
        np.testing.assert_allclose(q.local_relative(a,b),expected,atol=1e-13,rtol=1e-12)
        self.assertLess(float(q.rotation_angles(a[:2],b[:2]).max()),1e-12)
        self.assertEqual(float(q.rotation_angles(a[-1:],b[-1:])[0]),0.)

    def test_pck_equality_is_unmatched(self):
        p=np.zeros((30,47,3));g=p.copy();p[:,0,0]=.5;p[:,1,0]=.5-1e-10
        face=np.zeros((30,51))
        stats,_=q.summarize_samples([q.sequence_samples(p,face,g,face,0,30)])
        self.assertEqual(stats['pose']['all']['pck_unmatched_count'],30)
        self.assertEqual(stats['pose']['all']['pck_matched_count'],30*46)

    def test_analytic_speed_amplitude_units_and_component_counts(self):
        t=np.arange(180,dtype=float);p=np.zeros((180,47,3));p[:,:,0]=t[:,None]*.01
        face=np.repeat((t*.01)[:,None],51,axis=1);zero=np.zeros_like(p);zero_face=np.zeros_like(face)
        _,dyn=q.summarize_samples([q.sequence_samples(p,face,zero,zero_face,0,180)])
        expected_speed=np.rad2deg(.01)*15/math.sqrt(3)
        expected_amplitude=np.rad2deg(.01)*math.sqrt(float(np.mean(np.arange(30,dtype=float)**2)))
        self.assertAlmostEqual(dyn['pose']['all']['speed']['prediction_rms'],expected_speed,places=10)
        self.assertAlmostEqual(dyn['pose']['all']['amplitude']['prediction_rms'],expected_amplitude,places=10)
        self.assertAlmostEqual(dyn['face']['all']['speed']['prediction_rms'],.15,places=12)
        self.assertLess(dyn['pose']['all']['jerk']['prediction_rms'],1e-9)
        self.assertIsNone(dyn['pose']['all']['amplitude']['ratio_to_gt'])
        self.assertEqual(dyn['pose']['all']['amplitude']['absolute_rms_deviation_from_gt'],dyn['pose']['all']['amplitude']['prediction_rms'])

    def test_stage_boundary_differences_do_not_cross(self):
        p=np.zeros((180,47,3));p[30:,:,0]=.2;g=np.zeros_like(p);f=np.zeros((180,51));f[30:]=.4;gf=np.zeros_like(f)
        for stage,(start,end) in q.STAGES.items():
            samples=q.sequence_samples(p,f,g,gf,start,end)
            support=q.STAGE_SUPPORT[stage]
            self.assertEqual(samples['p_speed'].shape[0],support['edges'])
            self.assertEqual(int(samples['seam'].sum()),support['seam_stencils'])
            self.assertEqual(len(samples['seam'])-int(samples['seam'].sum()),support['interior_stencils'])
            if stage=='full':self.assertGreater(float(np.abs(samples['p_jerk']).sum()),0)
            else:
                self.assertEqual(float(np.abs(samples['p_speed']).sum()),0)
                self.assertEqual(float(np.abs(samples['p_face_jerk']).sum()),0)

    def test_pool_raw_energies_and_pck_not_mean_rms(self):
        sequence=np.zeros((2,4,184,192),np.float64);offsets=np.array([0,.4,.6,.8],np.float32)
        for ci,offset in enumerate(offsets):sequence[:,ci,:,:141:3]=offset
        a=pack(sequence);report=q.evaluate_quality({'step_50':a,'step_25':a.copy()},bank_zero(),metadata())
        row=next(r for r in report['quality']['condition_panels'] if r['steps']==50 and r['stage']=='full' and r['scope']=='pooled')
        expected=float(np.rad2deg(np.sqrt(np.mean(offsets.astype(np.float64)**2))))
        self.assertAlmostEqual(row['statistics']['pose']['all']['pose_rms_deg'],expected,places=12)
        self.assertEqual(row['statistics']['pose']['all']['pck_strict'],.5)
        self.assertNotAlmostEqual(expected,float(np.rad2deg(offsets.astype(np.float64).mean())),places=3)
        self.assertEqual(row['dynamics']['pose']['all']['speed']['sample_count'],8*179*47*3)

    def test_pooled_improvement_cannot_hide_single_source_failure(self):
        base=np.zeros((2,4,184,192),np.float64)
        for ci,offset in enumerate([1,.1,.1,.1]):base[:,ci,:,:141:3]=offset
        candidate=base.copy();candidate[:,0,:,:141:3]=0;candidate[:,1,:,:141:3]=.2
        report=q.evaluate_quality({'step_50':pack(base),'step_25':pack(candidate)},bank_zero(),metadata())
        pair=next(r for r in report['quality']['paired_changes'] if r['stage']=='full' and r['scope']=='pooled')
        self.assertLess(pair['metrics']['pose/all/pose_rms_deg']['difference'],0)
        screen=q.strict0_screen(report)
        self.assertFalse(screen['all_supported_checks_passed'])
        self.assertTrue(any(r['clip']==q.FIXED_CLIPS[1]['clip'] and r['metric']=='pose/arm/pose_rms_deg' for r in screen['failed_checks']))

    def test_low_jerk_collapse_fails_error_activity_and_diversity(self):
        arrays={**self.arrays,'step_25':np.zeros_like(self.arrays['step_25'])}
        report=q.evaluate_quality(arrays,self.bank,self.clips)
        pair=next(r for r in report['quality']['paired_changes'] if r['stage']=='full' and r['scope']=='clip_seed' and
                  r['clip']==q.FIXED_CLIPS[0]['clip'] and r['seed']==q.SEEDS[0])
        self.assertLess(pair['metrics']['dynamics/pose/finger/jerk/prediction_rms']['difference'],0)
        screen=q.strict0_screen(report);failed={r['metric'] for r in screen['failed_checks']}
        self.assertIn('pose/finger/pose_rms_deg',failed)
        self.assertIn('dynamics/pose/finger/amplitude/absolute_rms_deviation_from_gt',failed)
        self.assertIn('two_seed_response/pose/finger',failed)
        self.assertFalse(screen['scientific_admission'])

    def test_zero_support_null_is_valid_but_supported_null_is_rejected(self):
        row=next(r for r in self.reference['quality']['condition_panels'] if r['stage']=='first30')
        self.assertEqual(row['dynamics']['pose']['all']['seam_jerk']['sample_count'],0)
        self.assertIsNone(row['dynamics']['pose']['all']['seam_jerk']['matched_error_rms'])
        bad=copy.deepcopy(self.reference)
        bad['quality']['condition_panels'][0]['dynamics']['pose']['arm']['speed']['matched_error_rms']=None
        self.reject(lambda:q.strict0_screen(bad))

    def test_strict0_no_epsilon_allowance(self):
        bad=copy.deepcopy(self.reference)
        candidate=next(r for r in bad['quality']['condition_panels'] if r['steps']==25 and r['stage']=='full' and r['scope']=='clip_seed')
        value=candidate['statistics']['pose']['arm']['pose_rms_deg']
        candidate['statistics']['pose']['arm']['pose_rms_deg']=float(np.nextafter(value,np.inf))
        screen=q.strict0_screen(bad)
        self.assertTrue(any(r['metric']=='pose/arm/pose_rms_deg' and r['difference']>0 for r in screen['failed_checks']))

    def test_derived_activity_and_gt_contradictions_rejected(self):
        bad=copy.deepcopy(self.reference)
        bad['quality']['condition_panels'][0]['dynamics']['pose']['arm']['speed']['absolute_rms_deviation_from_gt']+=1
        self.reject(lambda:q.strict0_screen(bad))
        bad=copy.deepcopy(self.reference)
        candidate=next(r for r in bad['quality']['condition_panels'] if r['steps']==25 and r['stage']=='full' and r['scope']=='clip_seed')
        energy=candidate['dynamics']['pose']['arm']['speed'];energy['gt_rms']+=1
        energy['absolute_rms_deviation_from_gt']=abs(energy['prediction_rms']-energy['gt_rms'])
        energy['ratio_to_gt']=q.safe_ratio(energy['prediction_rms'],energy['gt_rms'])
        self.reject(lambda:q.strict0_screen(bad))

    def test_duplicate_missing_count_or_wrong_stage_report_rejected(self):
        for alteration in ('duplicate','missing','count','stage'):
            bad=copy.deepcopy(self.reference)
            if alteration=='duplicate':bad['quality']['condition_panels'][1]=copy.deepcopy(bad['quality']['condition_panels'][0])
            elif alteration=='missing':bad['quality']['two_seed_responses'].pop()
            elif alteration=='count':bad['quality']['condition_panels'][0]['statistics']['pose']['arm']['angle_sample_count']-=1
            else:bad['quality']['condition_panels'][0]['frame_range']=[0,30]
            self.reject(lambda:q.strict0_screen(bad))

    def test_guard_nonfinite_negative_and_tuned_margin_rejected(self):
        for value in (math.inf,math.nan,-1.):
            bad=copy.deepcopy(self.reference)
            row=next(r for r in bad['quality']['condition_panels'] if r['steps']==25 and r['scope']=='clip_seed')
            row['statistics']['face']['all']['rmse']=value
            self.reject(lambda:q.strict0_screen(bad))
        bad=copy.deepcopy(self.reference);bad['decision_protocol']['numerical_quality_margin']=.01
        self.reject(lambda:q.strict0_screen(bad))

    def test_no_input_mutation_and_json_finite_output(self):
        before={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in self.arrays.items()}
        report=q.evaluate_quality(self.arrays,self.bank,self.clips)
        encoded=json.dumps(report,allow_nan=False,sort_keys=True)
        prior=json.dumps(report,allow_nan=False,sort_keys=True)
        screen=q.strict0_screen(report)
        self.assertEqual(json.dumps(report,allow_nan=False,sort_keys=True),prior)
        self.assertEqual(before,{key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in self.arrays.items()})
        self.assertIn('NOT_SET',encoded);self.assertFalse(screen['input_report_mutated'])


if __name__=='__main__':
    started=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({'status':'PASS_SYNTHETIC_DEVELOPMENT_SAMPLING_QUALITY_CONTROLS' if result.wasSuccessful() else 'FAIL',
                      'groups':result.testsRun,'elapsed_seconds':time.monotonic()-started,
                      'actual_predictions_read':False,'actual_gt_or_media_read':False,'model_calls':0,'cuda_calls':0},sort_keys=True))
    raise SystemExit(0 if result.wasSuccessful() else 1)
