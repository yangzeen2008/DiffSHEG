"""Selection and evaluation boundaries for frozen-history diagnostics."""
import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'assets'))
from assets.diagnose_local_v5_prefix import select_windows,grouped_metrics


class TargetedPrefixChecks(unittest.TestCase):
    def test_selection_excludes_starts_and_is_distinct(self):
        jerk=np.zeros(100);mouth=np.zeros(100)
        jerk[[0,60]]=1e9;mouth[[0,60]]=1e9
        jerk[9]=4;jerk[69]=5;mouth[9]=10;mouth[5]=6;mouth[61]=7
        cases=select_windows(jerk,mouth)
        self.assertEqual([c['cache_index'] for c in cases],[9,5,3009,3001])
        self.assertEqual(len({c['output_index'] for c in cases}),4)

    def test_negative_delta_is_preserved_not_called_positive(self):
        cases=select_windows(-np.ones(100),-np.ones(100))
        self.assertTrue(all(c['jerk_energy_delta']==-1 for c in cases))
        self.assertEqual([c['offset'] for c in cases],[1,2,1,2])

    def test_metrics_ignore_known_and_lookahead(self):
        stats={'stats__axis_angle_mean.npy':np.zeros(141),'stats__axis_angle_std.npy':np.ones(141),
            'stats__facial52__json_std.npy':np.ones(51)}
        target=np.random.default_rng(123).normal(0,.1,(2,34,192))
        prediction=target.copy();a=grouped_metrics(prediction,target,stats)
        prediction[:,:20]=99;prediction[:,30:]=-99
        self.assertEqual(grouped_metrics(prediction,target,stats),a)
        self.assertEqual(a['mouth_jaw_mse'],0)
        self.assertEqual(a['upper_face_mse'],0)


if __name__=='__main__':unittest.main()
