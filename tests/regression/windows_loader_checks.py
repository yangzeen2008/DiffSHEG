"""Exercise the actual BEAT reader through Windows-style spawn workers."""
import os
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest

import lmdb
import numpy as np
import torch
from datasets.beat import BeatDataset


def fixture(directory):
    path=Path(directory)/'motion'
    env=lmdb.open(str(path),map_size=4*1024**2)
    with env.begin(write=True) as txn:
        for i in range(4):
            values=[np.full((34,141),i,dtype=np.float32),np.full((34,141),i,dtype=np.float32),
                np.zeros(36266,np.float32),np.zeros((34,128),np.float32),np.zeros((34,51),np.float32),
                np.zeros(1,np.int64),np.zeros(1,np.int64),np.zeros(34,np.float32),np.array([i],np.int64)]
            txn.put(f'{i:05d}'.encode(),pickle.dumps(values))
    env.close()
    dataset=BeatDataset.__new__(BeatDataset)
    dataset.opt=SimpleNamespace(rot_6d=False,use_aud_feat=None,expAddHubert=False,addHubert=False)
    dataset.loader_type='train'
    dataset.n_samples=4
    dataset._lmdb_path=str(path)
    dataset._lmdb_owner_pid=os.getpid()
    dataset.lmdb_env=lmdb.open(str(path),readonly=True,lock=False)
    return dataset


class WindowsLoaderTests(unittest.TestCase):
    def test_pickling_drops_handle_without_closing_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset=fixture(directory)
            encoded=pickle.dumps(dataset)
            restored=pickle.loads(encoded)
            self.assertIsNone(restored.lmdb_env)
            self.assertIsNone(restored._lmdb_owner_pid)
            torch.testing.assert_close(dataset[2]['pose_axis_angle'],torch.full((34,141),2.))
            dataset.lmdb_env.close()
            # Same-process lazy reopen after releasing the original handle.
            torch.testing.assert_close(restored[3]['pose_axis_angle'],torch.full((34,141),3.))
            restored.lmdb_env.close()

    def test_actual_spawn_worker_matches_main_process(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset=fixture(directory)
            expected=torch.stack([dataset[i]['pose_axis_angle'] for i in range(4)])
            loader=torch.utils.data.DataLoader(dataset,batch_size=2,num_workers=1,multiprocessing_context='spawn')
            actual=torch.cat([row['pose_axis_angle'] for row in loader])
            torch.testing.assert_close(actual,expected)
            # Parent handle remains usable after worker shutdown.
            self.assertEqual(dataset[1]['id'].item(),1)
            dataset.lmdb_env.close()


if __name__=='__main__':unittest.main()
