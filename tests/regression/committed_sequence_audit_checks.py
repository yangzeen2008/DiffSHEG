"""Regression discovery: emitted joins, immutable history and ignored lookahead."""
import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'assets'))
import v5_committed_sequence_audit as s


class CommittedSequenceTests(unittest.TestCase):
    def setUp(self):
        self.bank={'aa_mean':np.zeros(141),'aa_std':np.ones(141)}
        t=np.arange(64,dtype=np.float64)
        raw=np.zeros((2,64,192))
        raw[:,:,0]=.15*np.sin(t/8);raw[:,:,1]=.07*np.cos(t/5)
        raw[:,:,142]=t/100
        self.raw=raw
        self.windows=np.stack([raw[:,i*10:i*10+34] for i in range(4)],axis=1)

    def test_exact_physical_timeline_and_own_history(self):
        self.assertEqual(s.require_self_history(self.windows)['exact_edges'],6)
        np.testing.assert_array_equal(s.committed_sequence(self.windows),self.raw[:,20:60])
        local,emitted=s.boundary_supports(self.windows)
        np.testing.assert_array_equal(local,emitted)

    def test_lookahead_never_committed_or_used_as_prefix(self):
        changed=self.windows.copy();changed[:,:,30:]+=100
        np.testing.assert_array_equal(s.committed_sequence(changed),s.committed_sequence(self.windows))
        self.assertEqual(s.require_self_history(changed)['status'],'PASS')

    def test_one_inconsistent_history_edge_fails_closed(self):
        changed=self.windows.copy();changed[0,2,0,0]+=.01
        self.assertEqual(s.history_contract(changed)['mismatched_edges'],1)
        with self.assertRaisesRegex(ValueError,'SELF_HISTORY_MISMATCH'):
            s.require_self_history(changed)

    def test_window_local_zero_seam_can_hide_emitted_jump(self):
        changed=np.zeros((1,2,34,192))
        changed[:,:,23:30,0]=np.linspace(.01,.07,7)
        local,emitted=s.boundary_supports(changed)
        truth=np.zeros_like(local)
        self.assertEqual(s.boundary_metrics(local,truth,self.bank,[0])['jerk'],0)
        self.assertGreater(s.boundary_metrics(emitted,truth,self.bank,[0])['jerk'],1)
        self.assertEqual(s.history_contract(changed)['mismatched_edges'],1)

    def test_constant_chain_left_rotation_preserves_motion(self):
        changed=self.windows.copy()
        base=Rotation.from_rotvec(self.windows[...,:3].reshape(-1,3))
        constant=Rotation.from_rotvec([.2,-.1,.3])
        changed[...,:3]=(constant*base).as_rotvec().reshape(*self.windows.shape[:-1],3)
        self.assertEqual(s.require_self_history(changed)['status'],'PASS')
        before=s.sequence_metrics(self.windows,self.windows,self.bank,[0])
        after=s.sequence_metrics(changed,self.windows,self.bank,[0])
        for name in ('speed','jerk','interior_jerk','boundary_jerk'):
            self.assertAlmostEqual(before[name],after[name],places=10)
        self.assertGreater(after['pose_rms_deg'],10)

    def test_jerk_partition_has_no_missing_or_duplicated_stencils(self):
        r=s.sequence_metrics(self.windows,self.windows,self.bank,[0])
        self.assertEqual((r['jerk_stencils_per_clip'],r['interior_jerk_stencils_per_clip'],r['boundary_jerk_stencils_per_clip']),(37,28,9))
        self.assertAlmostEqual(r['jerk']**2,(28*r['interior_jerk']**2+9*r['boundary_jerk']**2)/37,places=12)

    def test_invalid_shape_and_nonfinite_rejected(self):
        for arr in (self.windows[:,0],self.windows[:,:1],self.windows[:,:,:33],self.windows[:0]):
            with self.assertRaises(ValueError):s.committed_sequence(arr)
        changed=self.windows.copy();changed[0,0,0,0]=np.nan
        with self.assertRaises(ValueError):s.require_self_history(changed)


if __name__=='__main__':unittest.main()
